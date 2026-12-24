"""Smooth the final class-7 surface within the existing TIN constraints."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from math import ceil, isfinite
from operator import index

import numpy as np
import shapely

from terrain_breakline_clearance import DEFAULT_BREAKLINE_CLEARANCE_M, outside_breakline_clearance
from terrain_drainage import _edge_graph, _protected_rows
from topo_tin import TinMesh


DEFAULT_GROUND_SMOOTHING_MAX_M = .1 * .3048
DEFAULT_GROUND_SMOOTHING_PASSES = 2
DEFAULT_ROUGHNESS_NEIGHBORS = 12
DEFAULT_ROUGHNESS_THRESHOLD_M = .05 * .3048
_BATCH_ROWS = 16_384
_BATCH_MEMORY = 32 * 1024**2


@dataclass(frozen=True)
class GroundSmoothingResult:
    mesh: TinMesh
    adjusted_vertices: int = 0
    max_adjustment_m: float = 0.


def _edge_rows(graph, rows):
    starts, stops = graph.indptr[rows], graph.indptr[rows + 1]
    count = stops - starts
    offsets = np.cumsum(count) - count
    edges = np.repeat(starts - offsets, count) + np.arange(count.sum())
    return np.repeat(np.arange(len(rows)), count), edges


def _respect_breaklines(graph, xy, breaklines, check_cancel):
    if not breaklines:
        return
    lines = shapely.STRtree([shapely.LineString(line[:, :2]) for line in breaklines])
    for start in range(0, len(xy), _BATCH_ROWS):
        if check_cancel is not None:
            check_cancel()
        rows = np.arange(start, min(start + _BATCH_ROWS, len(xy)))
        local, edge = _edge_rows(graph, rows)
        segments = shapely.linestrings(np.stack((xy[rows[local]], xy[graph.indices[edge]]), axis=1))
        crossing, _ = lines.query(segments, predicate="crosses")
        graph.data[edge[crossing]] = 0.
    graph.eliminate_zeros()


def _smooth_batch(xy, source, original, graph, rows, limit, check_cancel):
    if check_cancel is not None:
        check_cancel()
    local, edge = _edge_rows(graph, rows)
    target, neighbor = rows[local], graph.indices[edge]
    dx, dy = (xy[neighbor] - xy[target]).T
    dz = source[neighbor] - source[target]
    weight = 1. / graph.data[edge]
    total = np.bincount(local, weights=weight, minlength=len(rows))

    def mean(value):
        return np.bincount(local, weights=weight * value, minlength=len(rows)) / total

    mx, my, mz = mean(dx), mean(dy), mean(dz)
    xx, yy = mean(dx * dx) - mx * mx, mean(dy * dy) - my * my
    xy_cov = mean(dx * dy) - mx * my
    xz, yz = mean(dx * dz) - mx * mz, mean(dy * dz) - my * mz
    determinant = xx * yy - xy_cov * xy_cov
    supported = determinant > 1e-8 * (xx + yy)**2
    residual = np.zeros(len(rows))
    s = supported
    slope_x = (yy[s] * xz[s] - xy_cov[s] * yz[s]) / determinant[s]
    slope_y = (xx[s] * yz[s] - xy_cov[s] * xz[s]) / determinant[s]
    residual[s] = mz[s] - slope_x * mx[s] - slope_y * my[s]
    residual[np.abs(residual) < 1e-10] = 0.
    lower, upper = source[rows].copy(), source[rows].copy()
    np.minimum.at(lower, local, source[neighbor])
    np.maximum.at(upper, local, source[neighbor])
    updated = np.clip(source[rows] + .5 * residual, lower, upper)
    return np.clip(updated, original[rows] - limit, original[rows] + limit)


def _roughness_neighbors(graph, center, count, boundaries):
    """Nearest neighbors by XY travel on connected TIN edges."""
    pending = [(0., center)]
    distances = {center: 0.}
    neighbors = []
    while pending:
        cost, row = heappop(pending)
        if cost != distances[row]:
            continue
        if row != center:
            neighbors.append(row)
            if len(neighbors) == count:
                return neighbors
            # Use a surveyed station as support without walking to its far flank.
            if boundaries[row]:
                continue
        first, last = graph.indptr[row:row + 2]
        for target, length in zip(graph.indices[first:last], graph.data[first:last], strict=True):
            distance = cost + length
            if distance < distances.get(target, np.inf):
                distances[target] = distance
                heappush(pending, (distance, target))
    return neighbors


def _rough_vertices(vertices, graph, rows, boundaries, neighbors, threshold, check_cancel):
    """Retain vertices that depart vertically from a supported neighbor plane."""
    rough = np.zeros(len(rows), dtype=bool)
    for index, row in enumerate(rows):
        if check_cancel is not None and index % 128 == 0:
            check_cancel()
        neighborhood = _roughness_neighbors(graph, row, neighbors, boundaries)
        if len(neighborhood) < neighbors:
            continue
        local = vertices[neighborhood] - vertices[row]
        scale = float(np.linalg.norm(local[:, :2], axis=1).max())
        if scale <= 1e-10:
            continue
        design = np.column_stack((np.ones(len(local)), local[:, :2] / scale))
        fit, _, rank, _ = np.linalg.lstsq(design, local[:, 2], rcond=1e-6)
        if rank < 3:
            continue
        residual = np.abs(local[:, 2] - design @ fit)
        median = np.median(residual)
        robust_margin = max(threshold, 3. * 1.4826 * np.median(np.abs(residual - median)))
        reliable = residual <= median + robust_margin
        if 3 <= reliable.sum() < len(reliable):
            refined, _, rank, _ = np.linalg.lstsq(design[reliable], local[reliable, 2], rcond=1e-6)
            if rank == 3:
                fit = refined
        rough[index] = abs(fit[0]) > threshold
    return rows[rough]


def smooth_clean_ground(mesh, *, max_adjust_m=DEFAULT_GROUND_SMOOTHING_MAX_M,
                        passes=DEFAULT_GROUND_SMOOTHING_PASSES, breaklines=(), fixed_xyz=(),
                        breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, eligible_vertices=None,
                        roughness_threshold_m=None, roughness_neighbors=DEFAULT_ROUGHNESS_NEIGHBORS,
                        check_cancel=None, resources=None):
    """Fit local slopes on the final surface and bound the total vertical adjustment."""
    passes = index(passes)
    limit = float(max_adjust_m)
    if passes < 0 or not isfinite(limit) or limit < 0.:
        raise ValueError("Ground smoothing needs a nonnegative pass count and adjustment limit.")
    if roughness_threshold_m is not None:
        roughness_neighbors = index(roughness_neighbors)
        if (not isfinite(roughness_threshold_m) or roughness_threshold_m <= 0.
                or not 3 <= roughness_neighbors <= 64):
            raise ValueError("Surface roughness needs a positive elevation threshold and 3 to 64 TIN neighbors.")
    if check_cancel is not None:
        check_cancel()
    if not passes or limit == 0. or not len(mesh.triangles):
        return GroundSmoothingResult(mesh)
    graph, boundary = _edge_graph(mesh)
    graph.eliminate_zeros()
    vertices = mesh.vertices
    xy, original = vertices[:, :2], vertices[:, 2]
    paths = tuple(np.asarray(line, dtype=float) for line in breaklines if len(line) >= 2)
    protected = _protected_rows(vertices, boundary, paths, fixed_xyz, check_cancel)
    if paths:
        protected |= ~outside_breakline_clearance(vertices, paths, breakline_clearance_m, check_cancel=check_cancel)
        _respect_breaklines(graph, xy, paths, check_cancel)
    fixed = protected if eligible_vertices is None else protected | ~eligible_vertices
    eligible = np.flatnonzero(~fixed & (np.diff(graph.indptr) >= 3))
    if roughness_threshold_m is not None:
        eligible = _rough_vertices(vertices, graph, eligible, protected, roughness_neighbors,
                                   roughness_threshold_m, check_cancel)
    if not len(eligible):
        return GroundSmoothingResult(mesh)
    batches = ceil(len(eligible) / _BATCH_ROWS)
    blocks = np.array_split(eligible, batches)
    workers = 1
    if resources is not None:
        worker_ram = max(0, resources.memory_bytes - vertices.nbytes - graph.data.nbytes - graph.indices.nbytes)
        workers = max(1, min(batches, resources.cpu_workers, worker_ram // _BATCH_MEMORY))

    current = original

    def smooth_pass(pool=None):
        def fit(rows):
            return _smooth_batch(xy, current, original, graph, rows, limit, check_cancel)

        result = current.copy()
        updated = map(fit, blocks) if pool is None else pool.map(fit, blocks)
        for rows, heights in zip(blocks, updated, strict=True):
            result[rows] = heights
        return result

    if workers > 1:
        with ThreadPoolExecutor(workers, thread_name_prefix="Ground smoothing") as pool:
            for _ in range(passes):
                current = smooth_pass(pool)
    else:
        for _ in range(passes):
            current = smooth_pass()
    changed = np.count_nonzero(current != original)
    if not changed:
        return GroundSmoothingResult(mesh)
    result = replace(mesh, vertices=np.column_stack((xy, current)))
    return GroundSmoothingResult(result, int(changed), float(np.max(np.abs(current - original))))
