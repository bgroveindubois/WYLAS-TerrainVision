"""Align legal TIN diagonals to a measured last-low ground neighborhood."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import repeat
from math import ceil

import numpy as np
import shapely

from terrain_grade_reference import TerrainGradeReference
from topo_tin import TinMesh, _XY_EPSILON


DEFAULT_EDGE_SHIFT_M = .03048
_BATCH_SIZE = 2048
_WORK_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class TerrainEdgeAlignment:
    mesh: TinMesh
    flipped_count: int = 0
    max_shift_m: float = 0.
    considered_count: int = 0
    skipped_reason: str = ""


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _cross(left, right):
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _edge_keys(first, second, size):
    return np.minimum(first, second).astype(np.int64, copy=False) * size + np.maximum(first, second)


def _interior_pairs(faces, vertex_count):
    """Find manifold face pairs and alternate diagonals absent from this mesh."""
    starts = faces.ravel()
    ends = faces[:, [1, 2, 0]].ravel()
    keys = _edge_keys(starts, ends, vertex_count)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    runs = np.r_[0, 1 + np.flatnonzero(np.diff(keys)), len(keys)]
    counts = np.diff(runs)
    pair_starts = runs[:-1][counts == 2]
    left, right = order[pair_starts], order[pair_starts + 1]
    if (counts > 2).any():
        unsafe = np.zeros(len(faces), dtype=bool)
        repeated = np.repeat(counts > 2, counts)
        unsafe[order[repeated] // 3] = True
        keep = ~(unsafe[left // 3] | unsafe[right // 3])
        left, right = left[keep], right[keep]
    a, b = starts[left], ends[left]
    c = faces[left // 3, (left + 2) % 3]
    d = faces[right // 3, (right + 2) % 3]
    alternate = _edge_keys(c, d, vertex_count)
    positions = np.minimum(np.searchsorted(keys, alternate), len(keys) - 1)
    keep = (c != d) & (keys[positions] != alternate)
    return np.column_stack((left[keep] // 3, right[keep] // 3, a[keep], b[keep], c[keep], d[keep],
                            alternate[keep]))


def _survey_tree(paths):
    edges = []
    for path in paths:
        xy = np.asarray(path, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 3 or not np.isfinite(xy).all():
            raise ValueError("Terrain edge alignment requires finite surveyed XYZ.")
        if len(xy) >= 2:
            edges.append(np.stack((xy[:-1, :2], xy[1:, :2]), axis=1))
    if not edges:
        return None
    segments = np.concatenate(edges)
    vertical = np.all(segments[:, 0] == segments[:, 1], axis=1)
    geometry = np.concatenate((shapely.linestrings(segments[~vertical]), shapely.points(segments[vertical, 0])))
    return shapely.STRtree(geometry)


def _protected_quads(xy, survey, fixed):
    masked = np.zeros(len(xy), dtype=bool)
    if survey is not None:
        diagonals = xy.reshape(-1, 2, 2)
        vector = diagonals[:, 1] - diagonals[:, 0]
        step = vector * (4. * _XY_EPSILON / np.linalg.norm(vector, axis=1))[:, None]
        inner = np.stack((diagonals[:, 0] + step, diagonals[:, 1] - step), axis=1)
        pairs, _ = survey.query(shapely.linestrings(inner), predicate="dwithin", distance=2. * _XY_EPSILON)
        masked[pairs // 2] = True
    if fixed is not None:
        remaining = np.flatnonzero(~masked)
        quads = shapely.polygons(xy[remaining][:, [0, 2, 1, 3]])
        pairs, _ = fixed.query(quads, predicate="contains_properly")
        masked[remaining[pairs]] = True
    return masked


def _triangle_grades(corners):
    delta = corners[..., 1, :] - corners[..., 0, :]
    span = corners[..., 2, :] - corners[..., 0, :]
    area = _cross(delta, span)
    grad = np.stack((delta[..., 2] * span[..., 1] - span[..., 2] * delta[..., 1],
                     span[..., 2] * delta[..., 0] - delta[..., 2] * span[..., 0]), axis=-1)
    grad /= area[..., None]
    sides = corners[..., :2] - np.roll(corners[..., :2], 1, axis=-2)
    quality = 2. * np.sqrt(3.) * np.abs(area) / np.sum(sides**2, axis=(-1, -2))
    return grad, np.abs(area), quality


def _candidates(rows, vertices, grade, survey, fixed, shift_limit, bounds, check_cancel):
    _check(check_cancel)
    corners = vertices[rows[:, 2:6]]
    if bounds is not None:
        inside = ((corners[:, :, :2] >= bounds[:2]) & (corners[:, :, :2] <= bounds[2:])).all(axis=(1, 2))
        rows, corners = rows[inside], corners[inside]
    a, b, c, d = corners.transpose(1, 0, 2)
    u, v, relative = b - a, d - c, c - a
    denominator = _cross(u, v)
    valid = np.abs(denominator) > _XY_EPSILON**2
    with np.errstate(invalid="ignore", divide="ignore"):
        t, s = _cross(relative, v) / denominator, _cross(relative, u) / denominator
    # The diagonals must cross strictly in their interiors. In a 2.5D
    # manifold TIN this is also the convexity and same-footprint check.
    valid &= (t > 1e-7) & (t < 1. - 1e-7) & (s > 1e-7) & (s < 1. - 1e-7)
    corners, rows = corners[valid], rows[valid]
    a, c, u, v, t, s = a[valid], c[valid], u[valid], v[valid], t[valid], s[valid]
    old = a + u * t[:, None]
    new_z = c[:, 2] + v[:, 2] * s
    shift = np.abs(old[:, 2] - new_z)
    # Both planes agree along the quadrilateral boundary. The largest Z
    # change is at the diagonal crossing, the only new overlay vertex.
    valid = ((shift > max(1e-7, .01 * shift_limit)) & (shift <= shift_limit)
             & (np.linalg.norm(u[:, :2], axis=1) > 8 * _XY_EPSILON)
             & (np.linalg.norm(v[:, :2], axis=1) > 8 * _XY_EPSILON))
    if not valid.any():
        return rows[:0], np.empty(0), np.empty(0)
    rows, corners, old, new_z, shift, u, v = (array[valid] for array in (rows, corners, old, new_z, shift, u, v))
    safe = ~_protected_quads(corners[:, :, :2], survey, fixed)
    if not safe.any():
        return rows[:0], np.empty(0), np.empty(0)
    rows, corners, old, new_z, shift, u, v = (array[safe] for array in (rows, corners, old, new_z, shift, u, v))
    sample = grade.sample(old[:, :2], check_cancel=check_cancel)
    supported = sample.supported
    if not supported.any():
        return rows[:0], np.empty(0), np.empty(0)
    rows, corners, old, new_z, shift, u, v = (
        array[supported] for array in (rows, corners, old, new_z, shift, u, v))
    direction = sample.gradient[supported]
    elevation = sample.elevation[supported].reshape(-1)
    old_grad, old_area, old_quality = _triangle_grades(corners[:, [[0, 1, 2], [1, 0, 3]]])
    new_grad, new_area, new_quality = _triangle_grades(corners[:, [[2, 3, 1], [3, 2, 0]]])
    quality_ok = new_quality.min(axis=1) >= np.minimum(.075, old_quality.min(axis=1))
    old_grade_error = np.average(np.linalg.norm(old_grad - direction[:, None], axis=-1), axis=1, weights=old_area)
    new_grade_error = np.average(np.linalg.norm(new_grad - direction[:, None], axis=-1), axis=1, weights=new_area)
    old_z_error = np.abs(old[:, 2] - elevation)
    new_z_error = np.abs(new_z - elevation)
    grade_win = old_grade_error - new_grade_error
    z_win = old_z_error - new_z_error
    slope = np.linalg.norm(direction, axis=1)
    downslope = direction / slope[:, None]
    old_across = abs(np.sum(u[:, :2] * downslope, axis=1)) / np.linalg.norm(u[:, :2], axis=1)
    new_across = abs(np.sum(v[:, :2] * downslope, axis=1)) / np.linalg.norm(v[:, :2], axis=1)
    contour_win = old_across - new_across
    z_improvement = max(.0005, .025 * shift_limit)
    grade_improvement = np.maximum(.002, .025 * slope)
    # Keep the measured grade and observed Z dominant. Favor a tangent
    # contour direction when both models already agree with the ground.
    safe_z = (z_win >= -z_improvement) & (new_z_error <= shift_limit)
    safe_grade = grade_win >= -grade_improvement
    improves = ((z_win > z_improvement) | (grade_win > grade_improvement) | (contour_win > .15))
    score = z_win / shift_limit + grade_win / (.03 + slope) + .125 * contour_win
    accept = quality_ok & safe_z & safe_grade & improves & (score > 1e-4)
    return rows[accept], score[accept], shift[accept]


def _ordered_faces(corners, vertices):
    faces = corners[:, [[2, 3, 1], [3, 2, 0]]]
    xy = vertices[faces, :2]
    reverse = _cross(xy[:, :, 1] - xy[:, :, 0], xy[:, :, 2] - xy[:, :, 0]) < 0.
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return faces


def align_terrain_edges(mesh, reference_xyz, reference_spacing_m, *, breaklines=(),
                        max_shift_m=DEFAULT_EDGE_SHIFT_M, fixed_xyz=(), bounds=None, resources=None,
                        check_cancel=None, progress=None):
    """Return revised faces using measured slope evidence and the original vertex XYZ."""
    if (not np.isfinite(max_shift_m) or max_shift_m < 0. or not np.isfinite(reference_spacing_m)
            or reference_spacing_m <= 0.):
        raise ValueError("Terrain edge alignment requires valid metric spacing and elevation tolerance.")
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all() or (bounds[2:] <= bounds[:2]).any():
            raise ValueError("Terrain edge alignment needs a valid horizontal rectangle.")
    _check(check_cancel)
    if len(mesh.triangles) < 2 or len(reference_xyz) < 5 or not max_shift_m:
        return TerrainEdgeAlignment(mesh)
    # Account for sorted half-edges, one topology copy and the reference
    # arrays before scheduling additional per-worker fit buffers.
    size = len(mesh.vertices)
    base_bytes = 192 * len(mesh.triangles) + 32 * size + 144 * len(reference_xyz)
    if resources is not None and base_bytes + _WORK_BYTES > resources.memory_bytes:
        reason = "Terrain edge alignment exceeded the selected RAM limit."
        if progress is not None:
            progress(1., reason)
        return TerrainEdgeAlignment(mesh, skipped_reason=reason)
    grade = TerrainGradeReference(reference_xyz, reference_spacing_m, resources=resources,
                                  check_cancel=check_cancel, max_roughness_m=max_shift_m)
    survey = _survey_tree(breaklines)
    controls = np.asarray(fixed_xyz, dtype=float)
    if controls.size and (controls.ndim != 2 or controls.shape[1] not in (2, 3) or not np.isfinite(controls).all()):
        raise ValueError("Terrain edge alignment requires finite protected survey coordinates.")
    fixed = shapely.STRtree(shapely.points(controls[:, :2])) if controls.size else None
    vertices = mesh.vertices
    rows = _interior_pairs(mesh.triangles, size)
    if not len(rows):
        return TerrainEdgeAlignment(mesh)
    blocks = ceil(len(rows) / _BATCH_SIZE)
    workers = 1 if resources is None else max(1, min(
        blocks, resources.cpu_workers, (resources.memory_bytes - base_bytes) // _WORK_BYTES))
    # Score source-mesh patches in parallel, then commit only disjoint
    # interiors. This bounds the input-to-output elevation change everywhere.
    pool = ThreadPoolExecutor(workers) if workers > 1 else nullcontext()
    winners, scores, deltas = [], [], []
    blocks_of_rows = (rows[start:start + _BATCH_SIZE] for start in range(0, len(rows), _BATCH_SIZE))
    with pool as executor:
        arguments = (blocks_of_rows, repeat(vertices), repeat(grade), repeat(survey), repeat(fixed),
                     repeat(max_shift_m), repeat(bounds), repeat(check_cancel))
        work = map if executor is None else executor.map
        for batch, (candidates, score, shift) in enumerate(work(_candidates, *arguments), 1):
            _check(check_cancel)
            if len(candidates):
                winners.append(candidates)
                scores.append(score)
                deltas.append(shift)
            if progress is not None:
                progress(.95 * batch / blocks, "Checking measured terrain direction along TIN edges")
    if not winners:
        if progress is not None:
            progress(1., "No supported terrain edges improved")
        return TerrainEdgeAlignment(mesh, considered_count=len(rows))

    pending = np.concatenate(winners)
    order = np.argsort(-np.concatenate(scores), kind="stable")
    shifts = np.concatenate(deltas)
    occupied = np.zeros(len(mesh.triangles), dtype=bool)
    selected, edges = [], set()
    for first in range(0, len(order), _BATCH_SIZE):
        _check(check_cancel)
        for index in order[first:first + _BATCH_SIZE]:
            left, right, *_, edge = pending[index]
            if occupied[left] or occupied[right] or edge in edges:
                continue
            selected.append(index)
            occupied[left] = occupied[right] = True
            edges.add(edge)
    accepted = pending[selected]
    faces = mesh.triangles.copy()
    faces[accepted[:, :2]] = _ordered_faces(accepted[:, 2:6], vertices)
    if progress is not None:
        progress(1., f"Aligned {len(accepted):,} supported terrain edges")
    return TerrainEdgeAlignment(replace(mesh, triangles=faces), len(accepted), float(shifts[selected].max()), len(rows))
