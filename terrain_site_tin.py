"""Build supported whole-site terrain TINs with surveyed breaklines."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from math import ceil
from threading import local

import numpy as np
import shapely
from scipy.spatial import Delaunay, QhullError, cKDTree

from terrain_breakline_clearance import DEFAULT_BREAKLINE_CLEARANCE_M, outside_breakline_clearance
from topo_tin import TinMesh, TinVertexLimitError, _XY_EPSILON, _constrain, _densify, _xy_unique


_DENSE_TILE_TARGET = 75_000
_FOOTPRINT_BATCH = 65_536
_TIN_VERTEX_BYTES = 640
_CONSTRAINED_TIN_VERTEX_BYTES = 1_536
_COVERAGE_FACE_BYTES = 768


@dataclass(frozen=True)
class SiteTin:
    mesh: TinMesh
    raised_count: int
    lowered_count: int
    effective_breaklines: tuple | None = None
    resolved_crossings: int = 0
    ambiguous_crossings: int = 0
    reordered_wall_sections: int = 0

    @property
    def smoothed_count(self):
        return self.raised_count + self.lowered_count


@dataclass(frozen=True)
class SmoothedGround:
    elevations: np.ndarray
    raised_count: int
    lowered_count: int

    @property
    def smoothed_count(self):
        return self.raised_count + self.lowered_count


@dataclass(frozen=True)
class FinalGround:
    samples: np.ndarray
    coverage: shapely.Geometry
    measured_count: int
    interpolated_count: int
    raised_count: int
    lowered_count: int

    @property
    def smoothed_count(self):
        return self.raised_count + self.lowered_count


@dataclass(frozen=True)
class _FinalSampling:
    spacing: float
    breaklines: tuple
    barriers: shapely.STRtree | None
    budget: int | None
    preserve_measured: bool
    interpolate_gaps: bool
    breakline_clearance_m: float
    protect_breakline_interpolation: bool


def select_ground_support(xyz, breaklines, *, support_mode, final_low_cell_m, selected_ground_spacing_m=None,
                          breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, check_cancel=None, notify=None):
    """Select original measured XYZ and return the count rejected by breakline clearance."""
    from terrain_ground_sampling import sparse_ground_indices

    if support_mode not in {"last_low", "measured"}:
        raise ValueError("Choose last-low or measured ground support.")
    breaklines = tuple(breaklines)
    observations = np.asarray(xyz, dtype=np.float64)
    selected = observations
    if support_mode == "last_low":
        if notify is not None:
            notify(.80, "Selecting the lowest Class 7 return in each final-low cell")
        rows = sparse_ground_indices(selected, final_low_cell_m, lowest_xy=True, check_cancel=check_cancel)
        selected = selected[rows]
    rejected = 0
    if breaklines:
        if notify is not None:
            notify(.845, f"Applying ground clearance around {len(breaklines):,} surveyed breaklines")
        eligible = outside_breakline_clearance(selected, breaklines, breakline_clearance_m, check_cancel=check_cancel)
        rejected = len(selected) - int(eligible.sum())
        if rejected:
            if support_mode == "last_low":
                source = _refill_cleared_low_cells(observations, selected[~eligible], final_low_cell_m, breaklines,
                                                   breakline_clearance_m, check_cancel)
                selected = observations[np.sort(np.r_[rows[eligible], source])]
            else:
                selected = selected[eligible]
    if support_mode == "measured" and selected_ground_spacing_m is not None:
        if notify is not None:
            notify(.865, "Selecting measured returns at the requested spacing")
        rows = sparse_ground_indices(selected, selected_ground_spacing_m, check_cancel=check_cancel)
        selected = selected[rows]
    return selected, rejected


def _refill_cleared_low_cells(observations, rejected, spacing, breaklines, clearance, check_cancel):
    """Find the next lowest eligible measured return in each affected XY cell."""
    from terrain_ground_sampling import _cell_representatives

    origin = np.floor(observations[:, :2].min(axis=0) / spacing) * spacing

    def cells(xyz):
        return np.floor((xyz[:, :2] - origin) / spacing).astype(np.int64)

    rejected_cells = cells(rejected)
    # A cell fully inside clearance cannot contain a valid replacement.
    # Distance to the nearest hard line changes by at most the cell radius.
    extent = np.max(np.abs(rejected[:, :2]))
    margin = max(2e-8, 8. * np.spacing(max(extent, spacing)))
    inner = clearance - np.sqrt(.5) * spacing - margin
    if inner > 0.:
        centers = origin + (rejected_cells + .5) * spacing
        fringe = outside_breakline_clearance(np.column_stack((centers, np.zeros(len(centers)))), breaklines, inner,
                                             check_cancel=check_cancel)
        rejected_cells = rejected_cells[fringe]
        if not len(rejected_cells):
            return np.empty(0, dtype=np.intp)
    key_type = np.dtype("V16")
    rejected_keys = np.sort(rejected_cells.view(key_type).ravel())
    low, high = rejected_cells.min(axis=0), rejected_cells.max(axis=0)
    parts = []
    for start in range(0, len(observations), _FOOTPRINT_BATCH):
        if check_cancel is not None:
            check_cancel()
        block = observations[start:start + _FOOTPRINT_BATCH]
        block_cells = cells(block)
        nearby = np.flatnonzero(((block_cells >= low) & (block_cells <= high)).all(axis=1))
        lookups = block_cells[nearby].view(key_type).ravel()
        match = np.searchsorted(rejected_keys, lookups).clip(max=len(rejected_keys) - 1)
        nearby = nearby[lookups == rejected_keys[match]]
        if not len(nearby):
            continue
        kept = nearby[outside_breakline_clearance(block[nearby], breaklines, clearance, check_cancel=check_cancel)]
        if len(kept):
            favored = _cell_representatives(block[kept], origin, spacing, None, True)
            parts.append(start + kept[favored])
    if not parts:
        return np.empty(0, dtype=np.intp)
    candidates = np.concatenate(parts)
    return candidates[_cell_representatives(observations[candidates], origin, spacing, None, True)]


def _lowest_vertices(samples):
    # A terrain TIN can represent only one height at each XY.
    if not len(samples):
        return samples
    xy = np.rint(samples[:, :2] / _XY_EPSILON).astype(np.int64)
    order = np.lexsort((samples[:, 2], xy[:, 1], xy[:, 0]))
    ordered = xy[order]
    first = np.r_[True, (ordered[1:] != ordered[:-1]).any(axis=1)]
    return samples[order[first]]


def _triangulate(xy):
    if len(xy) < 3:
        raise ValueError("At least three sampled terrain points with distinct XY are required to build a TIN.")
    try:
        return Delaunay(xy)
    except QhullError as error:
        raise ValueError("The sampled terrain points do not cover a two-dimensional area. Use closer sampling.") from error


def _candidate_support(xy, triangles, breaklines, cell_size_m, max_gap_m=None,
                       breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, *, check_cancel=None, progress=None):
    # Adjacent occupied grid cells may have returns near opposite corners.
    max_edge = max(2.75 * cell_size_m, max_gap_m or 0.)
    shapes = (shapely.STRtree([shapely.linestrings(line[:, :2]) for line in breaklines])
              if breaklines and breakline_clearance_m else None)
    supported = np.empty(len(triangles), dtype=bool)
    for start in range(0, len(triangles), _FOOTPRINT_BATCH):
        if check_cancel is not None:
            check_cancel()
        stop = min(len(triangles), start + _FOOTPRINT_BATCH)
        corners = xy[triangles[start:stop]]
        length = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=-1).max(axis=1)
        subset = length <= max_edge
        if shapes is not None:
            # Extra clearance width only applies to triangles a line crosses.
            candidates = np.flatnonzero(~subset & (length <= max_edge + 2 * breakline_clearance_m))
            if len(candidates):
                affected, _ = shapes.query(shapely.polygons(corners[candidates]), predicate="intersects")
                subset[candidates[affected]] = True
        supported[start:stop] = subset
        if progress is not None:
            progress(stop / len(triangles), "Checking which triangles have ground support")
    return supported


def _smooth_spikes(vertices, triangles, *, core=None):
    """Replace isolated extrema simultaneously, keeping all coverage boundaries fixed."""
    sides = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    boundary = np.zeros(len(vertices), dtype=bool)
    boundary[edges[counts == 1]] = True
    first, second = edges.T
    around = np.r_[first, second]
    neighbors = np.r_[second, first]
    z = vertices[:, 2]
    neighbor_z = z[neighbors]
    low = np.full(len(vertices), np.inf)
    high = np.full(len(vertices), -np.inf)
    np.minimum.at(low, around, neighbor_z)
    np.maximum.at(high, around, neighbor_z)
    interior = ~boundary & np.isfinite(low)
    raised = interior & (z < low - 1e-8)
    lowered = interior & (z > high + 1e-8)
    changed = raised | lowered
    if not changed.any():
        return vertices, 0, 0
    weights = 1. / np.linalg.norm(vertices[first, :2] - vertices[second, :2], axis=1)
    weights = np.tile(weights, 2)
    total = np.bincount(around, weights, minlength=len(vertices))
    weighted = np.bincount(around, weights * neighbor_z, minlength=len(vertices))
    smoothed = vertices.copy()
    smoothed[changed, 2] = weighted[changed] / total[changed]
    if core is not None:
        raised &= core
        lowered &= core
    return smoothed, int(raised.sum()), int(lowered.sum())


def _smooth_ground_relief(vertices, triangles, barriers, core):
    """Blend heights toward local planes across the supported TIN edge graph."""
    sides = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    boundary = np.zeros(len(vertices), dtype=bool)
    boundary[edges[counts == 1]] = True
    if barriers is not None:
        corners = vertices[edges, :2]
        affected, _ = barriers.query(shapely.linestrings(corners), predicate="intersects")
        keep = np.ones(len(edges), dtype=bool)
        keep[affected] = False
        edges = edges[keep]
    first, second = edges.T
    around = np.r_[first, second]
    neighbors = np.r_[second, first]
    # Work with local offsets so every affine surface is unchanged even with
    # irregular triangles and large project coordinates.
    x, y, dz = (vertices[neighbors] - vertices[around]).T
    weights = 1. / np.hypot(x, y)
    count = len(vertices)
    total = np.bincount(around, weights, minlength=count)
    total[total == 0.] = 1.

    def mean(value):
        return np.bincount(around, weights * value, minlength=count) / total

    mx, my, mz = mean(x), mean(y), mean(dz)
    xx = mean(x * x) - mx * mx
    yy = mean(y * y) - my * my
    xy = mean(x * y) - mx * my
    xz = mean(x * dz) - mx * mz
    yz = mean(y * dz) - my * mz
    determinant = xx * yy - xy * xy
    stable = (determinant > 1e-8 * (xx + yy) ** 2) & ~boundary
    fit = np.zeros(count)
    fit[stable] = mz[stable] - ((yy * xz - xy * yz) * mx + (xx * yz - xy * xz) * my)[stable] / determinant[stable]
    low, high = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(low, around, dz)
    np.maximum.at(high, around, dz)
    isolated = stable & ((low > 1e-8) | (high < -1e-8))
    # Correct isolated extrema fully. Dampen smaller fluctuations in one
    # pass and bound each adjustment by the adjacent heights.
    adj = np.zeros(count)
    adj[stable] = np.clip(fit[stable], np.minimum(0., low[stable]), np.maximum(0., high[stable])) * .65
    adj[isolated] = np.clip(fit[isolated], low[isolated], high[isolated])
    smoothed = vertices.copy()
    smoothed[:, 2] += np.where(np.abs(adj) > 1e-8, adj, 0.)
    counted = adj if core is None else adj[core]
    return smoothed, int(np.count_nonzero(counted > 1e-8)), int(np.count_nonzero(counted < -1e-8))


def _supported_in_original(xy, triangles, original, supported):
    """Keep constrained faces inside the supported area of the sampled terrain."""
    corners = xy[triangles]
    center = corners.mean(axis=1)
    probes = (center, *(0.49 * (corners[:, a] + corners[:, b]) + .02 * center
                        for a, b in ((0, 1), (1, 2), (2, 0))))
    valid = np.ones(len(triangles), dtype=bool)
    for query in probes:
        source = original.find_simplex(query, tol=1e-9)
        valid &= (source >= 0) & supported[source]
    return valid


def _dense_support(vertices, triangles, diameter):
    """Bound circumcircles so a tile halo contains all relevant neighbors."""
    corners = vertices[triangles, :2]
    ab, ac = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area2 = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    distances = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=-1)
    return (area2 > 0.) & (np.prod(distances, axis=1) <= diameter * area2)


def _coverage_union(parts):
    if not parts:
        return shapely.Polygon()
    if len(parts) == 1:
        return parts[0]
    return shapely.union_all(parts)


def tin_coverage(mesh, *, check_cancel=None):
    """Return the footprint of the supported triangles, including interior holes."""
    parts = []
    for start in range(0, len(mesh.triangles), _FOOTPRINT_BATCH):
        if check_cancel is not None:
            check_cancel()
        faces = mesh.triangles[start:start + _FOOTPRINT_BATCH]
        polygons = shapely.polygons(mesh.vertices[faces, :2])
        try:
            footprint = shapely.coverage_union_all(polygons)
        except shapely.errors.GEOSException:
            # Coverage union can fail when distinct shells touch at one
            # vertex. The general union also handles that topology.
            footprint = shapely.union_all(polygons)
        else:
            if not footprint.is_valid:
                footprint = shapely.union_all(polygons)
        parts.append(footprint)
    return _coverage_union(parts)


def _dense_coverage(triangulated, supported, vertices, triangles, check_cancel):
    """Polygonize just the supported Delaunay boundary, including hole rings."""
    if check_cancel is not None:
        check_cancel()
    neighbors = triangulated.neighbors[supported]
    boundary = (neighbors < 0) | ~supported[np.maximum(neighbors, 0)]
    # SciPy stores each 2D simplex counterclockwise. Slot k is opposite
    # vertex k, so each selected edge has supported ground on its left.
    faces, slots = np.nonzero(boundary)
    ends = np.column_stack((triangles[faces, (slots + 1) % 3], triangles[faces, (slots + 2) % 3]))
    segments = vertices[ends, :2]
    direct = {tuple(edge) for edge in segments.reshape(-1, 4)}
    reverse = {tuple(edge) for edge in segments[:, ::-1].reshape(-1, 4)}
    try:
        parts = shapely.get_parts(shapely.polygonize(shapely.linestrings(segments)))
        rings = shapely.get_exterior_ring(parts)
        xy, ids = shapely.get_coordinates(rings, return_index=True)
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1] if len(ids) else np.empty(0, dtype=np.intp)
        ring_edges = [tuple(edge) for edge in np.column_stack((xy[starts], xy[starts + 1]))]
        if len(ring_edges) == len(parts) and all(edge in direct or edge in reverse for edge in ring_edges):
            left = np.fromiter((edge in direct for edge in ring_edges), count=len(parts), dtype=bool)
            coverage = shapely.MultiPolygon(parts[shapely.is_ccw(rings) == left])
            if not coverage.is_empty and coverage.is_valid:
                return coverage
    except shapely.errors.GEOSException:
        pass
    return tin_coverage(TinMesh(vertices, triangles), check_cancel=check_cancel)


def _covered_faces(xy, triangles, coverage, check_cancel, *, resources=None, progress=None):
    if coverage is None:
        return np.ones(len(triangles), dtype=bool)
    contained = np.empty(len(triangles), dtype=bool)
    workers = 1
    if resources is not None:
        workspace = max(0, resources.memory_bytes - _TIN_VERTEX_BYTES * len(xy))
        each = _COVERAGE_FACE_BYTES * _FOOTPRINT_BATCH + 512 * int(shapely.get_num_coordinates(coverage))
        workers = max(1, min(resources.cpu_workers, workspace // each,
                             ceil(len(triangles) / _FOOTPRINT_BATCH)))

    def record(start, result):
        end = start + len(result)
        contained[start:end] = result
        if progress is not None:
            progress(end / len(triangles), "Clipping TIN faces to supported ground")

    starts = range(0, len(triangles), _FOOTPRINT_BATCH)
    if workers == 1:
        shapely.prepare(coverage)
        for start in starts:
            if check_cancel is not None:
                check_cancel()
            faces = shapely.polygons(xy[triangles[start:start + _FOOTPRINT_BATCH], :2])
            record(start, shapely.covers(coverage, faces))
        return contained

    # Give each worker its own prepared GEOS coverage and keep at most one
    # face batch queued per permitted worker.
    thread_state = local()
    serialized = shapely.to_wkb(coverage)

    def evaluate(start):
        if not hasattr(thread_state, "coverage"):
            thread_state.coverage = shapely.from_wkb(serialized)
            shapely.prepare(thread_state.coverage)
        faces = shapely.polygons(xy[triangles[start:start + _FOOTPRINT_BATCH], :2])
        return shapely.covers(thread_state.coverage, faces)

    pending = deque()
    with ThreadPoolExecutor(workers, thread_name_prefix="TIN coverage") as pool:
        try:
            for start in starts:
                if check_cancel is not None:
                    check_cancel()
                if len(pending) == workers:
                    row, future = pending.popleft()
                    record(row, future.result())
                pending.append((start, pool.submit(evaluate, start)))
            while pending:
                if check_cancel is not None:
                    check_cancel()
                row, future = pending.popleft()
                record(row, future.result())
        finally:
            for _, future in pending:
                future.cancel()
    return contained


def _grid_blocks(coverage, spacing, check_cancel):
    xmin, ymin, xmax, ymax = np.asarray(coverage.bounds) / spacing - .5
    blocks = [(ceil(xmin), ceil(ymin), int(np.floor(xmax)), int(np.floor(ymax)))]
    shapely.prepare(coverage)
    while blocks:
        if check_cancel is not None:
            check_cancel()
        i, j, last_i, last_j = blocks.pop()
        width, height = last_i - i + 1, last_j - j + 1
        if width <= 0 or height <= 0:
            continue
        a, b, c, d = (np.asarray((i, j, last_i, last_j)) + .5) * spacing
        if not shapely.intersects(coverage, shapely.box(a - spacing / 2, b - spacing / 2,
                                                       c + spacing / 2, d + spacing / 2)):
            continue
        if width * height > _FOOTPRINT_BATCH:
            if width >= height:
                middle = (i + last_i) // 2
                blocks.extend(((middle + 1, j, last_i, last_j), (i, j, middle, last_j)))
            else:
                middle = (j + last_j) // 2
                blocks.extend(((i, middle + 1, last_i, last_j), (i, j, last_i, middle)))
            continue
        x, y = np.meshgrid(np.arange(i, last_i + 1, dtype=np.int64), np.arange(j, last_j + 1, dtype=np.int64))
        yield np.column_stack((x.ravel(), y.ravel()))


def _interpolation_faces(triangles, supported, vertices, sampling, check_cancel):
    if not sampling.protect_breakline_interpolation or sampling.barriers is None:
        return supported
    eligible = supported.copy()
    rows = np.flatnonzero(supported)
    lines = sampling.barriers.geometries
    batch_size = _FOOTPRINT_BATCH if sampling.budget is None else max(
        1, min(_FOOTPRINT_BATCH, sampling.budget // _COVERAGE_FACE_BYTES))
    for first in range(0, len(rows), batch_size):
        if check_cancel is not None:
            check_cancel()
        batch = rows[first:first + batch_size]
        polygons = shapely.polygons(vertices[triangles[batch], :2])
        faces, paths = sampling.barriers.query(polygons, predicate="intersects")
        # A line touching a vertex or coinciding with an edge does not cut
        # the face. A line segment contained inside it does cut its interior.
        cut = shapely.relate_pattern(polygons[faces], lines[paths], "T********")
        eligible[batch[faces[cut]]] = False
    return eligible


def _add_grid_support(coverage, occupied, triangulated, supported, vertices, sampling, check_cancel):
    if coverage.is_empty:
        return np.empty((0, 3))
    spacing = sampling.spacing
    cells = np.floor(occupied / spacing).astype(np.int64)
    cell_type = np.dtype([("i", np.int64), ("j", np.int64)])
    keys = np.ascontiguousarray(cells).view(cell_type).ravel()
    parts = []
    added = 0
    grid_sampler = None
    for grid in _grid_blocks(coverage, spacing, check_cancel):
        missing = ~np.isin(grid.view(cell_type).ravel(), keys)
        xy = (grid[missing] + .5) * spacing
        rows = shapely.intersects_xy(coverage, xy[:, 0], xy[:, 1])
        xy = xy[rows]
        if sampling.breaklines:
            fit = outside_breakline_clearance(np.column_stack((xy, np.zeros(len(xy)))), sampling.breaklines,
                                              sampling.breakline_clearance_m, check_cancel=check_cancel)
            xy = xy[fit]
        if not len(xy):
            continue
        if grid_sampler is None:
            from site_profile_classification import TinElevationSampler

            supported = _interpolation_faces(triangulated.simplices, supported, vertices, sampling, check_cancel)
            if not supported.any():
                return np.empty((0, 3))
            grid_sampler = TinElevationSampler(TinMesh(vertices, triangulated.simplices[supported]))
        # A handful of grid queries do not need barycentric transforms for
        # every Delaunay face. Reuse the index of actual supported faces.
        z = grid_sampler.elevations(xy)
        # Preserve the tolerant lookup at mesh edges affected by roundoff.
        missed = ~np.isfinite(z)
        if missed.any():
            z[missed] = _sample_dense_faces(triangulated, supported, vertices, xy[missed], measured=False)
        rows = np.isfinite(z)
        piece = np.column_stack((xy[rows], z[rows]))
        if len(piece):
            added += len(piece)
            if sampling.budget is not None and added * 192 > sampling.budget:
                raise ValueError("The final ground grid exceeds the terrain RAM budget. Increase the final ground spacing or RAM limit.")
            parts.append(piece)
    return np.concatenate(parts) if parts else np.empty((0, 3))


def _dense_tile_queries(cloud, queries, overlap, *, spacing=None):
    if len(cloud) <= _DENSE_TILE_TARGET:
        yield cloud, np.arange(len(queries), dtype=np.intp), None
        return
    from processing import metric_tile_groups

    extent = np.ptp(cloud[:, :2], axis=0)
    width = max(overlap, np.sqrt(extent.prod() * _DENSE_TILE_TARGET / len(cloud)))
    if spacing is not None:
        width = ceil(width / spacing) * spacing
    ground = dict(metric_tile_groups(cloud[:, :2], width))
    requested = dict(metric_tile_groups(queries, width))
    empty = np.empty(0, dtype=np.intp)
    for key in sorted(ground.keys() | requested.keys()):
        lo = np.asarray(key) * width
        hi = lo + width
        lower, upper = lo - overlap, hi + overlap
        pieces = []
        for x in range(key[0] - 1, key[0] + 2):
            for y in range(key[1] - 1, key[1] + 2):
                if (x, y) in ground:
                    piece = cloud[ground[(x, y)]]
                    pieces.append(piece[((piece[:, :2] >= lower) & (piece[:, :2] <= upper)).all(axis=1)])
        extended = np.concatenate(pieces) if pieces else np.empty((0, 3))
        yield extended, requested.get(key, empty), (key, width)


def _sample_dense_faces(mesh, supported, vertices, xy, *, measured=True):
    """Interpolate in supported Delaunay faces, including edges and vertices."""
    result = np.full(len(xy), np.nan)
    if not len(xy):
        return result
    # Minimum-cell XYs come from the ground itself. Read their smoothed
    # vertex heights before constructing interpolation transforms.
    if measured:
        _, nearest = cKDTree(vertices[:, :2]).query(xy, distance_upper_bound=2 * _XY_EPSILON)
        at_vertex = nearest < len(vertices)
        used = np.zeros(len(vertices), dtype=bool)
        used[mesh.simplices[supported]] = True
        hits = np.flatnonzero(at_vertex)
        hits = hits[used[nearest[hits]]]
        result[hits] = vertices[nearest[hits], 2]
        other = np.flatnonzero(~at_vertex)
    else:
        other = np.arange(len(xy), dtype=np.intp)
    if not len(other):
        return result
    faces = mesh.find_simplex(xy[other], tol=1e-10)
    inside = (faces >= 0) & supported[faces]
    if inside.any():
        selected = faces[inside]
        transform = mesh.transform[selected]
        rows = other[inside]
        weights = np.einsum("ijk,ik->ij", transform[:, :2], xy[rows] - transform[:, 2])
        weights = np.column_stack((weights, 1 - weights.sum(axis=1)))
        result[rows] = np.einsum("ij,ij->i", weights, vertices[mesh.simplices[selected], 2])
    return result


def _smooth_dense_tile(extended, rows, tile, queries, diameter, check_cancel, sampling=None):
    if check_cancel is not None:
        check_cancel()
    vertices = _lowest_vertices(extended)
    if len(vertices) < 3:
        return None
    try:
        triangulated = Delaunay(vertices[:, :2])
    except QhullError:
        return None
    supported = _dense_support(vertices, triangulated.simplices, diameter)
    if not supported.any():
        return None
    if check_cancel is not None:
        check_cancel()
    core = None
    if tile is not None:
        key, width = tile
        core = (np.floor(vertices[:, :2] / width).astype(np.int64) == key).all(axis=1)
    triangles = triangulated.simplices[supported]
    preserve_measured = sampling is not None and sampling.preserve_measured
    if sampling is None:
        vertices, raised, lowered = _smooth_spikes(vertices, triangles, core=core)
    elif preserve_measured:
        raised = lowered = 0
    else:
        vertices, raised, lowered = _smooth_ground_relief(vertices, triangles, sampling.barriers, core)
    elevations = None if preserve_measured else _sample_dense_faces(triangulated, supported, vertices, queries[rows])
    if sampling is not None:
        coverage = _dense_coverage(triangulated, supported, vertices, triangles, check_cancel)
        if tile is not None:
            start = np.asarray(key) * width
            end = start + width
            coverage = shapely.intersection(coverage, shapely.box(*start, *end))
        grid = (_add_grid_support(coverage, queries[rows], triangulated, supported, vertices, sampling, check_cancel)
                if sampling.interpolate_gaps else np.empty((0, 3)))
        return rows, elevations, raised, lowered, coverage, grid
    return rows, elevations, raised, lowered


def _smooth_dense_tiles(cloud, queries, diameter, check_cancel, resources, sampling=None):
    tiles = _dense_tile_queries(cloud, queries, 2 * diameter, spacing=None if sampling is None else sampling.spacing)
    # Reserve storage for the input, row indexes and final results. Account
    # for each halo separately because a dense tile can exceed the target.
    workers = 1
    if resources is not None and len(cloud) > _DENSE_TILE_TARGET:
        workspace = max(0, resources.memory_bytes - 3 * cloud.nbytes - 4 * queries.nbytes)
        workers = min(resources.cpu_workers, max(1, workspace // (64 * 1024**2)))
    if workers == 1:
        for extended, rows, tile in tiles:
            yield _smooth_dense_tile(extended, rows, tile, queries, diameter, check_cancel, sampling)
        return
    pending = deque()
    reserved = 0
    with ThreadPoolExecutor(workers, thread_name_prefix="Terrain sampling") as pool:
        try:
            for extended, rows, tile in tiles:
                weight = 1024 * len(extended) + 128 * len(rows)
                while pending and (len(pending) == workers or reserved + weight > workspace):
                    size, future = pending.popleft()
                    yield future.result()
                    reserved -= size
                future = pool.submit(_smooth_dense_tile, extended, rows, tile, queries, diameter, check_cancel, sampling)
                pending.append((weight, future))
                reserved += weight
            while pending:
                _, future = pending.popleft()
                yield future.result()
        finally:
            for _, future in pending:
                future.cancel()


def sample_smoothed_ground(xyz, query_xy, cell_size_m, *, check_cancel=None, progress=None, resources=None):
    """Smooth the full measured terrain once and return Z at requested metric XY."""
    if not np.isfinite(cell_size_m) or cell_size_m <= 0.:
        raise ValueError("Ground sampling cell size must be positive and finite.")
    cloud, queries = np.asarray(xyz, dtype=float), np.asarray(query_xy, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
        raise ValueError("Measured terrain needs finite XYZ coordinates.")
    if queries.ndim != 2 or queries.shape[1] != 2 or not np.isfinite(queries).all():
        raise ValueError("Terrain sampling needs finite XY coordinates.")
    if check_cancel is not None:
        check_cancel()
    if len(cloud) < 3:
        raise ValueError("At least three classified ground observations are required to build a terrain TIN.")

    if progress is not None:
        progress(0., "Triangulating the measured class 7 ground")
    diameter = 2.75 * cell_size_m
    output = np.full(len(queries), np.nan)
    raised = lowered = processed = 0
    with closing(_smooth_dense_tiles(cloud, queries, diameter, check_cancel, resources)) as tiles:
        for fitted in tiles:
            if check_cancel is not None:
                check_cancel()
            if fitted is None:
                continue
            rows, elevations, higher, lower = fitted
            raised += higher
            lowered += lower
            output[rows] = elevations
            processed += len(rows)
            if progress is not None:
                progress(min(1., processed / max(1, len(queries))), "Reading elevations from the smoothed terrain TIN")
    if check_cancel is not None:
        check_cancel()
    return SmoothedGround(output, raised, lowered)


def sample_final_ground(xyz, eligible_low, spacing_m, max_gap_m, *, breaklines=(), check_cancel=None, progress=None,
                        resources=None, preserve_measured=False, interpolate_gaps=True,
                        breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, protect_breakline_interpolation=False):
    """Use source coverage from xyz and keep the caller's selected XYZ in preserve mode."""
    if not np.isfinite([spacing_m, max_gap_m]).all() or spacing_m <= 0. or max_gap_m <= 0.:
        raise ValueError("Ground spacing and maximum interpolation gap must be positive distances.")
    if not np.isfinite(breakline_clearance_m) or breakline_clearance_m < 0.:
        raise ValueError("Manual breakline clearance must be finite and nonnegative.")
    cloud, low = np.asarray(xyz, dtype=float), np.asarray(eligible_low, dtype=float)
    for points in cloud, low:
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Measured terrain needs finite XYZ coordinates.")
    if len(cloud) < 3:
        raise ValueError("At least three classified ground observations are required to build a terrain TIN.")
    breaklines = tuple(line for line in breaklines if len(line) >= 2)
    if preserve_measured:
        queries = low[:, :2]
    else:
        from terrain_ground_sampling import sparse_ground_indices

        rows = sparse_ground_indices(low, spacing_m, lowest_xy=True, check_cancel=check_cancel)
        queries = low[rows, :2]
    barriers = (shapely.STRtree([shapely.LineString(line[:, :2]) for line in breaklines])
                if breaklines and (not preserve_measured or (interpolate_gaps and protect_breakline_interpolation)) else None)
    budget = None if resources is None else resources.memory_bytes
    if preserve_measured and budget is not None and len(queries) * 192 > budget:
        raise ValueError("The measured ground points exceed the terrain RAM budget. "
                         "Increase the RAM limit or explicitly thin the ground points.")
    sampling = _FinalSampling(spacing_m, breaklines, barriers, budget, preserve_measured, interpolate_gaps,
                              breakline_clearance_m, protect_breakline_interpolation)
    status = ("Preparing support from unsmoothed class 7 ground" if preserve_measured
              else "Sampling supported elevations from the conditioned source TIN")
    if progress is not None:
        progress(0., status)
    heights = None if preserve_measured else np.full(len(queries), np.nan)
    coverage, parts = [], []
    raised = lowered = processed = interpolated = 0
    with closing(_smooth_dense_tiles(cloud, queries, max_gap_m, check_cancel, resources, sampling)) as tiles:
        for fitted in tiles:
            if check_cancel is not None:
                check_cancel()
            if fitted is None:
                continue
            rows, elevations, higher, lower, footprint, grid = fitted
            if heights is not None:
                heights[rows] = elevations
            coverage.append(footprint)
            if len(grid):
                interpolated += len(grid)
                if budget is not None and (interpolated + len(queries)) * 192 > budget:
                    raise ValueError("The final ground grid exceeds the terrain RAM budget. Increase the final ground spacing or RAM limit.")
                parts.append(grid)
            raised += higher
            lowered += lower
            processed += len(rows)
            if progress is not None:
                progress(min(1., processed / max(1, len(queries))), status)
    if check_cancel is not None:
        check_cancel()
    if heights is None:
        measured = low
    else:
        found = np.isfinite(heights)
        measured = np.column_stack((queries[found], heights[found]))
    samples = np.concatenate((measured, *parts)) if parts else measured
    return FinalGround(samples, _coverage_union(coverage), len(measured), interpolated, raised, lowered)


def build_site_tin(xyz, breaklines, cell_size_m, *, smooth=True, max_gap_m=None, coverage=None, breakline_spacing_m=None,
                   breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, check_cancel=None, resources=None,
                   progress=None, prepared_breaklines=(), resolve_crossings=True, crossing_support_xyz=None,
                   wall_profile_spacing_m=None, wall_profile_reach_m=None):
    """Triangulate the sampled ground and enforce the exact surveyed XYZ edges."""
    if not np.isfinite(cell_size_m) or cell_size_m <= 0.:
        raise ValueError("TIN sample spacing must be positive and finite.")
    if max_gap_m is not None and (not np.isfinite(max_gap_m) or max_gap_m <= 0.):
        raise ValueError("The maximum TIN interpolation gap must be positive and finite.")
    if breakline_spacing_m is not None and (not np.isfinite(breakline_spacing_m) or breakline_spacing_m <= 0.):
        raise ValueError("TIN breakline spacing must be a positive horizontal distance.")
    if not np.isfinite(breakline_clearance_m) or breakline_clearance_m < 0.:
        raise ValueError("Manual breakline clearance must be finite and nonnegative.")
    if wall_profile_reach_m is not None:
        if not np.isfinite(wall_profile_reach_m) or wall_profile_reach_m <= _XY_EPSILON:
            raise ValueError("Wall profile reach must be finite and positive.")
        if wall_profile_spacing_m is None:
            wall_profile_spacing_m = cell_size_m
    samples = np.asarray(xyz, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3 or not np.isfinite(samples).all():
        raise ValueError("Sampled terrain needs finite XYZ coordinates.")
    breaklines = tuple(breaklines)
    prepared_breaklines = tuple(prepared_breaklines)

    def cancelled():
        if check_cancel is not None:
            check_cancel()
        return False

    def update(fraction, message):
        if progress is not None:
            progress(fraction, message)

    def phase(start, end):
        return None if progress is None else lambda fraction, message: progress(start + (end - start) * fraction, message)

    cancelled()
    update(0., "Indexing measured ground locations")
    budget_error = ("The estimated TIN exceeds the terrain RAM budget. Increase the RAM limit "
                    "or choose measured point spacing to thin the ground explicitly.")
    if resources is not None and len(samples) * 160 > resources.memory_bytes:
        raise ValueError(budget_error)
    vertices = _lowest_vertices(samples)
    if len(vertices) < 3:
        raise ValueError("At least three sampled terrain points with distinct XY are required to build a TIN.")
    maximum = np.iinfo(np.intp).max
    if resources is not None:
        # Hard edges temporarily need both triangulations and the indexed geometry
        # used to split affected faces. Estimate those together before meshing.
        bytes_per_vertex = _CONSTRAINED_TIN_VERTEX_BYTES if breaklines or prepared_breaklines else _TIN_VERTEX_BYTES
        maximum = resources.memory_bytes // bytes_per_vertex
        if len(vertices) > maximum:
            raise ValueError(budget_error)
    spacing = cell_size_m if breakline_spacing_m is None else breakline_spacing_m
    try:
        existing = sum(map(len, prepared_breaklines))
        if len(vertices) + existing > maximum:
            raise ValueError(budget_error)
        paths = (*_densify(breaklines, spacing, cancelled, maximum - len(vertices) - existing,
                          fixed_interval=breakline_spacing_m is not None), *prepared_breaklines)
    except TinVertexLimitError as error:
        raise ValueError(budget_error) from error
    cancelled()
    if coverage is not None and not coverage.is_empty:
        coverage = shapely.buffer(coverage, 2 * _XY_EPSILON)
    effective_breaklines = None
    crest_segments = None
    resolved_crossings = ambiguous_crossings = 0
    reordered_wall_sections = 0
    if wall_profile_spacing_m is not None and paths and not prepared_breaklines:
        from terrain_wall_constraints import orient_wall_constraints

        update(.02, "Matching modeled wall edges to the ground on each side")
        walls, reordered_wall_sections, crest_segments = orient_wall_constraints(
            paths, samples, wall_profile_spacing_m, measured_xyz=crossing_support_xyz,
            profile_reach_m=wall_profile_reach_m,
            resources=resources, check_cancel=check_cancel, return_crests=True)
        if reordered_wall_sections or crest_segments is not None:
            if len(vertices) + sum(map(len, walls)) > maximum:
                raise ValueError(budget_error)
            paths = effective_breaklines = walls

    def reconcile(source_paths, vote_mesh):
        from terrain_breakline_loft import resolve_tin_breakline_crossings

        observations = samples if crossing_support_xyz is None else crossing_support_xyz
        radius = max(1.5 * spacing, 1.5 * cell_size_m, breakline_clearance_m + cell_size_m)
        footprint = coverage
        if footprint is None:
            footprint = shapely.box(*vertices[:, :2].min(axis=0), *vertices[:, :2].max(axis=0))
        return resolve_tin_breakline_crossings(
            observations, source_paths, station_spacing_m=spacing, mesh=vote_mesh, footprint=footprint,
            prepared=True, support_radius_m=radius, provisional_face_spacing_m=cell_size_m,
            resources=resources, check_cancel=check_cancel, crest_segments=crest_segments)

    # A saved source footprint lets the hard-edge pass start without
    # constructing a second triangulation just for crossing votes.
    early_votes = coverage is not None and not smooth
    if resolve_crossings and paths and early_votes:
        update(.04, "Checking surveyed crossings against nearby measured ground")
        vote = reconcile(paths, None)
        paths = vote.constraints
        resolved_crossings, ambiguous_crossings = vote.resolved_crossings, vote.ambiguous_crossings
        if resolved_crossings or ambiguous_crossings:
            effective_breaklines = paths
    raised = lowered = 0
    vote_mesh = None
    # The existing source footprint supplies the same support test after
    # surveyed vertices are inserted. Build the initial Delaunay only if it
    # is needed for spike smoothing, as fallback coverage, or as final faces.
    if smooth or coverage is None or not paths:
        update(.08, "Triangulating measured ground")
        original = _triangulate(vertices[:, :2])
        supported = _candidate_support(vertices[:, :2], original.simplices, paths, cell_size_m, max_gap_m,
                                       breakline_clearance_m, check_cancel=check_cancel,
                                       progress=phase(.2, .25 if paths else .4))
        if coverage is not None:
            candidates = np.flatnonzero(supported)
            supported[candidates] = _covered_faces(vertices, original.simplices[candidates], coverage, check_cancel,
                                                   resources=resources, progress=phase(.42, .5 if paths else .84))
        triangles = original.simplices[supported]
        if not len(triangles):
            raise ValueError("The sampled terrain is too sparse to form supported TIN triangles. Use closer sampling.")
        if resolve_crossings and paths and not early_votes:
            vote_mesh = TinMesh(vertices, triangles)
        if smooth:
            update(.52 if paths else .86, "Checking terrain spikes")
            vertices, raised, lowered = _smooth_spikes(vertices, triangles)
    cancelled()
    if vote_mesh is not None:
        update(.54, "Checking surveyed crossings against nearby measured ground")
        vote = reconcile(paths, vote_mesh)
        paths = vote.constraints
        resolved_crossings, ambiguous_crossings = vote.resolved_crossings, vote.ambiguous_crossings
        if resolved_crossings or ambiguous_crossings:
            effective_breaklines = paths
    if paths:
        # Insert the measured line vertices only after smoothing the TIN.
        # At coincident XY, this order gives surveyed Z priority.
        update(.55 if smooth or coverage is None else .08, "Triangulating ground and surveyed breakline vertices")
        merged, _ = _xy_unique(np.concatenate((*paths, vertices)))
        retriangulated = _triangulate(merged[:, :2])
        faces = retriangulated.simplices
        keep_altered = None
        if coverage is None:
            update(.63, "Checking support for constrained terrain faces")
            faces = faces[_supported_in_original(merged[:, :2], faces, original, supported)]
        else:
            # Source coverage is a stronger bound than the original sparse
            # triangulation. Test new faces after inserting hard vertices so
            # a surveyed edge can restore supported areas near a concavity.
            potential = _candidate_support(merged[:, :2], faces, paths, cell_size_m, max_gap_m, breakline_clearance_m,
                                           check_cancel=check_cancel, progress=phase(.58, .64))
            faces = faces[potential]
            faces = faces[_covered_faces(merged, faces, coverage, check_cancel, resources=resources,
                                         progress=phase(.64, .78))]

            def keep_altered(xy, triangles):
                return _covered_faces(xy, triangles, coverage, check_cancel)
        cancelled()
        if not len(faces):
            raise ValueError("The surveyed breaklines do not leave any supported TIN triangles.")
        mesh = _constrain(merged, faces, retriangulated, paths, cancelled, max_vertices=None,
                          face_batch=_FOOTPRINT_BATCH, progress=phase(.78, .94), keep_altered=keep_altered)
    else:
        mesh = TinMesh(vertices, triangles)
    if not len(mesh.triangles):
        raise ValueError("Could not build a supported terrain TIN.")
    update(.96, "Finalizing TIN point and face indexes")
    used, remapped = np.unique(mesh.triangles, return_inverse=True)
    cancelled()
    update(1., "Final ground TIN ready")
    notices = [mesh.notice] if mesh.notice else []
    if resolved_crossings:
        notices.append(f"Crossings resolved by ground majority · {resolved_crossings:,}.")
    if ambiguous_crossings:
        notices.append(f"Crossings with inconclusive ground support left unforced · {ambiguous_crossings:,}.")
    result = TinMesh(mesh.vertices[used], remapped.reshape(-1, 3), " ".join(notices))
    return SiteTin(result, raised, lowered, effective_breaklines, resolved_crossings, ambiguous_crossings,
                   reordered_wall_sections)
