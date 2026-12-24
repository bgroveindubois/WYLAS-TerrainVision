"""Apply a continuous, local brush stroke to the inputs of a project TIN."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree
import shapely

from terrain_breakline_clearance import outside_breakline_clearance
from terrain_drainage import DEFAULT_DRAINAGE_RADIUS_M, condition_tin_drainage
from terrain_ground_finish import DEFAULT_GROUND_SMOOTHING_MAX_M, DEFAULT_ROUGHNESS_NEIGHBORS, smooth_clean_ground
from terrain_ground_sampling import sparse_ground_cell_size, sparse_ground_indices
from topo_tin import TinMesh, TinVertexLimitError, _XY_EPSILON, _densify

if TYPE_CHECKING:
    from site_profile_export import SiteProfileSettings


_BATCH = 65_536
_EDIT_OPERATIONS = {"delete", "smooth", "restore", "drainage", "thin", "recover"}
_NO_BREAKLINE_SUPPORT = "The painted area has no class 7 returns or supported area between surveyed breaklines."


@dataclass(frozen=True)
class TerrainRecoveryOptions:
    mode: str = "double-grid"
    profile: SiteProfileSettings | None = None
    classify_distance_m: float = .03048
    cloth_resolution_m: float = 1.524
    cloth_threshold_m: float = .0762
    cloth_iterations: int = 500
    cloth_slope: bool = True
    sor_neighbors: int = 15
    sor_sigma: float = .25
    loft_max_span_m: float = 4.572
    loft_spacing_m: float | None = None


@dataclass(frozen=True)
class TerrainBrushStroke:
    operation: str
    centers_xy: np.ndarray
    radius_m: float
    strength_m: float = DEFAULT_GROUND_SMOOTHING_MAX_M
    sphere_radius_m: float = DEFAULT_DRAINAGE_RADIUS_M
    octree_cell_size_m: float | None = None
    octree_level: int = 17
    recovery: TerrainRecoveryOptions | None = None
    roughness_threshold_m: float | None = None
    roughness_neighbors: int = DEFAULT_ROUGHNESS_NEIGHBORS


@dataclass(frozen=True)
class TerrainBrushResult:
    samples: np.ndarray
    manual_samples: np.ndarray
    removed_count: int = 0
    adjusted_count: int = 0
    restored_count: int = 0
    interpolated_count: int = 0
    notice: str = ""
    mesh: TinMesh | None = None
    affected_footprint: shapely.Geometry | None = None

    @property
    def changed(self):
        return bool(self.removed_count or self.adjusted_count or self.restored_count or self.interpolated_count)


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _vertices(points):
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.size == 0:
        return np.empty((0, 3))
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Terrain brush points need finite XYZ coordinates.")
    return xyz


def _require_memory(resources, estimate):
    if resources is not None and estimate > resources.memory_bytes:
        raise ValueError("This terrain edit exceeds the RAM limit. Use a smaller brush or increase the terrain RAM limit.")


def brush_footprint(stroke):
    """Buffer the continuous polyline, including a disk for a single click."""
    centers = np.asarray(stroke.centers_xy, dtype=np.float64)
    radius = stroke.radius_m
    if (centers.ndim != 2 or centers.shape[1] != 2 or not len(centers) or not np.isfinite(centers).all()
            or not isfinite(radius) or radius <= 0.):
        raise ValueError("The terrain brush needs finite XY coordinates and a positive radius.")
    path = shapely.Point(centers[0]) if (centers == centers[0]).all() else shapely.LineString(centers)
    return shapely.buffer(path, radius, quad_segs=24)


def brush_mask(xy, footprint, *, check_cancel=None):
    """Select footprint points in bounded chunks without building point geometries."""
    points = np.asarray(xy, dtype=np.float64)
    keep = np.zeros(len(points), dtype=bool)
    if footprint.is_empty:
        return keep
    shapely.prepare(footprint)
    min_x, min_y, max_x, max_y = footprint.bounds
    for first in range(0, len(points), _BATCH):
        _check(check_cancel)
        block = points[first:first + _BATCH]
        x, y = block[:, 0], block[:, 1]
        candidates = np.flatnonzero((x >= min_x) & (x <= max_x) & (y >= min_y) & (y <= max_y))
        if len(candidates):
            keep[first + candidates] = shapely.intersects_xy(footprint, x[candidates], y[candidates])
    return keep


def _protected(xyz, fixed_xyz, breaklines, check_cancel):
    protected = ~outside_breakline_clearance(xyz, breaklines, 2 * _XY_EPSILON, check_cancel=check_cancel)
    if len(fixed_xyz):
        distance, _ = cKDTree(fixed_xyz[:, :2]).query(xyz[:, :2], distance_upper_bound=2 * _XY_EPSILON)
        protected |= np.isfinite(distance)
    return protected


def _local_surface(mesh, footprint, padding, resources, check_cancel):
    extended = brush_mask(mesh.vertices, shapely.buffer(footprint, padding), check_cancel=check_cancel)
    faces = mesh.triangles
    kept = np.zeros(len(faces), dtype=bool)
    for first in range(0, len(faces), _BATCH):
        _check(check_cancel)
        block = faces[first:first + _BATCH]
        kept[first:first + len(block)] = extended[block].any(axis=1)
    _require_memory(resources, int(kept.sum()) * 256 + extended.nbytes + kept.nbytes)
    rows, topology = np.unique(faces[kept], return_inverse=True)
    return TinMesh(mesh.vertices[rows], topology.reshape(-1, 3)), rows


def _adjust_surface(samples, manual, mesh, chosen, footprint, stroke, spacing_m, gap, breaklines,
                    resources, check_cancel):
    rolling = stroke.operation == "drainage"
    radius = stroke.sphere_radius_m
    if rolling and (not isfinite(radius) or radius <= 0.):
        raise ValueError("The rolling-ball brush needs a positive sphere radius.")
    padding = max(gap, spacing_m * 2, 2 * radius if rolling else 0.)
    local, mesh_rows = _local_surface(mesh, footprint, padding, resources, check_cancel)
    if not len(local.triangles):
        return TerrainBrushResult(samples, manual, notice="The painted area has no supported TIN faces.")
    local_rows = np.flatnonzero(brush_mask(local.vertices, footprint, check_cancel=check_cancel))
    if not len(local_rows):
        return TerrainBrushResult(samples, manual, notice="The stroke covers no editable TIN vertices.")
    distance, nearest = cKDTree(local.vertices[local_rows, :2]).query(
        samples[chosen, :2], distance_upper_bound=2 * _XY_EPSILON)
    coincident = np.isfinite(distance)
    if not coincident.any():
        return TerrainBrushResult(samples, manual, notice="The stroke covers no editable TIN vertices.")
    sample_rows = chosen[coincident]
    local_rows = local_rows[nearest[coincident]]
    selected = np.zeros(len(local.vertices), dtype=bool)
    selected[local_rows] = True
    if rolling:
        result = condition_tin_drainage(local, radius, max_raise_m=stroke.strength_m, breaklines=breaklines,
                                       fixed_xyz=samples[manual], eligible_vertices=selected, check_cancel=check_cancel)
    else:
        result = smooth_clean_ground(local, max_adjust_m=stroke.strength_m, breaklines=breaklines,
                                     fixed_xyz=samples[manual], breakline_clearance_m=0.,
                                     roughness_threshold_m=stroke.roughness_threshold_m,
                                     roughness_neighbors=stroke.roughness_neighbors,
                                     eligible_vertices=selected, resources=resources, check_cancel=check_cancel)
    delta = result.mesh.vertices[:, 2] - local.vertices[:, 2]
    altered = np.flatnonzero(delta)
    if not len(altered):
        notice = ("No supported elevations changed above the roughness threshold."
                  if not rolling and stroke.roughness_threshold_m is not None
                  else "No eligible elevations changed in the painted area.")
        return TerrainBrushResult(samples, manual, notice=notice)
    xyz = samples.copy()
    xyz[sample_rows, 2] += delta[local_rows]
    vertices = mesh.vertices.copy()
    vertices[mesh_rows[altered], 2] = result.mesh.vertices[altered, 2]
    affected = None
    if not rolling and stroke.roughness_threshold_m is not None:
        from terrain_site_tin import tin_coverage

        faces = local.triangles[np.any(delta[local.triangles] != 0., axis=1)]
        affected = tin_coverage(replace(local, triangles=faces), check_cancel=check_cancel)
    return TerrainBrushResult(xyz, manual, adjusted_count=len(altered), mesh=replace(mesh, vertices=vertices),
                              affected_footprint=affected)


def _local_breaklines(paths, footprint, padding, check_cancel):
    # Clip by XY so line elevations at the edge of the search area stay exact.
    from topo_surface import clip_pairs

    min_x, min_y, max_x, max_y = footprint.bounds
    bounds = (np.array([min_x - padding, min_y - padding, -np.inf]),
              np.array([max_x + padding, max_y + padding, np.inf]))
    segments = []
    for path in paths:
        _check(check_cancel)
        start, end, _ = clip_pairs(path[:-1], path[1:], bounds)
        segments.extend(np.stack((start, end), axis=1))
    return tuple(segments)


def _breakline_grid(samples, fixed, breaklines, footprint, spacing, gap, resources, check_cancel):
    from site_profile_classification import TinElevationSampler
    from terrain_site_tin import _grid_blocks, build_site_tin

    paths = _local_breaklines(breaklines, footprint, gap, check_cancel)
    if not paths:
        return np.empty((0, 3))

    def cancelled():
        _check(check_cancel)
        return False

    budget = np.iinfo(np.intp).max if resources is None else resources.memory_bytes // 1_536
    try:
        supports = np.concatenate(_densify(paths, spacing, cancelled, budget))
    except TinVertexLimitError as error:
        raise ValueError("The surveyed breakline support exceeds the brush RAM budget.") from error
    if len(supports) < 3 or np.linalg.matrix_rank(supports[:, :2] - supports[0, :2], tol=_XY_EPSILON) < 2:
        return np.empty((0, 3))
    try:
        surface = build_site_tin(supports, paths, spacing, smooth=False, max_gap_m=gap,
                                 breakline_spacing_m=spacing, breakline_clearance_m=0.,
                                 resources=resources, check_cancel=check_cancel).mesh
    except ValueError as error:
        if not any(message in str(error) for message in ("too sparse", "supported TIN triangles")):
            raise
        return np.empty((0, 3))
    sampler = TinElevationSampler(surface)
    positions = cKDTree(samples[:, :2]) if len(samples) else None
    parts = []
    added = 0
    for cells in _grid_blocks(footprint, spacing, check_cancel):
        xy = (cells + .5) * spacing
        xy = xy[brush_mask(xy, footprint, check_cancel=check_cancel)]
        if positions is not None:
            distance, _ = positions.query(xy, distance_upper_bound=2 * _XY_EPSILON)
            xy = xy[~np.isfinite(distance)]
        if not len(xy):
            continue
        z = sampler.elevations(xy, cancelled=cancelled)
        finite = np.isfinite(z)
        xyz = np.column_stack((xy[finite], z[finite]))
        xyz = xyz[~_protected(xyz, fixed, paths, check_cancel)]
        added += len(xyz)
        _require_memory(resources, surface.vertices.nbytes + surface.triangles.nbytes + added * 96)
        parts.append(xyz)
    return np.concatenate(parts) if parts else np.empty((0, 3))


def _keys(points):
    quantized = np.rint(points / _XY_EPSILON).astype(np.int64)
    return np.ascontiguousarray(quantized).view(f"V{quantized.shape[1] * 8}").ravel()


def _restore(samples, manual, chosen, class7, footprint, breaklines, spacing, gap, resources, check_cancel,
             *, recover=False, loft=False):
    fixed = samples[manual]
    measured = class7[brush_mask(class7, footprint, check_cancel=check_cancel)]
    if not len(measured):
        if recover:
            return TerrainBrushResult(samples, manual)
        grid = _breakline_grid(samples[chosen], fixed, breaklines, footprint, spacing, gap, resources, check_cancel)
        if not len(grid):
            return TerrainBrushResult(samples, manual, notice=_NO_BREAKLINE_SUPPORT)
        return TerrainBrushResult(np.vstack((samples, grid)), np.r_[manual, np.zeros(len(grid), dtype=bool)],
                                  interpolated_count=len(grid))
    new = measured[~_protected(measured, fixed, breaklines, check_cancel)]
    existing = samples[chosen]
    if loft:
        new = new[~np.isin(_keys(new[:, :2]), _keys(existing[:, :2]))]
        return TerrainBrushResult(np.vstack((samples, new)), np.r_[manual, np.zeros(len(new), dtype=bool)],
                                  interpolated_count=len(new))
    existing_keys, new_keys = _keys(existing), _keys(new)
    additions = new[~np.isin(new_keys, existing_keys)]
    replaced = np.isin(_keys(existing[:, :2]), _keys(new[:, :2])) & ~np.isin(existing_keys, new_keys)
    if not len(additions) and not replaced.any():
        return TerrainBrushResult(samples, manual, notice="The eligible class 7 returns are already in the painted area.")
    keep = np.ones(len(samples), dtype=bool)
    keep[chosen[replaced]] = False
    return TerrainBrushResult(np.vstack((samples[keep], additions)),
                              np.r_[manual[keep], np.zeros(len(additions), dtype=bool)],
                              removed_count=int(replaced.sum()), restored_count=len(additions))


def apply_terrain_brush(samples, manual_samples, mesh, stroke, *, breaklines=(), class7_xyz=(),
                        spacing_m, max_gap_m=None, resources=None, check_cancel=None):
    """Return edited metric XYZ without mutating the source points or TIN."""
    if stroke.operation not in _EDIT_OPERATIONS:
        raise ValueError("Choose a terrain brush operation.")
    spacing = float(spacing_m)
    gap = spacing * 3. if max_gap_m is None else float(max_gap_m)
    if not all(isfinite(value) and value > 0. for value in (spacing, gap)):
        raise ValueError("Terrain brush spacing and support gap must be finite positive distances.")
    _check(check_cancel)
    xyz, class7 = _vertices(samples), _vertices(class7_xyz)
    manual = np.asarray(manual_samples, dtype=bool)
    if manual.shape != (len(xyz),):
        raise ValueError("Protected terrain point flags do not match the sample count.")
    _require_memory(resources, len(xyz) * 64 + mesh.vertices.nbytes + mesh.triangles.nbytes + class7.nbytes)
    footprint = brush_footprint(stroke)
    paths = tuple(_vertices(path) for path in breaklines)
    chosen = np.flatnonzero(brush_mask(xyz, footprint, check_cancel=check_cancel) & ~manual)
    chosen = chosen[~_protected(xyz[chosen], xyz[manual], paths, check_cancel)]
    if stroke.operation in {"restore", "recover"}:
        recover = stroke.operation == "recover"
        loft = recover and stroke.recovery is not None and stroke.recovery.mode == "bridge"
        return _restore(xyz, manual, chosen, class7, footprint, paths, spacing, gap, resources, check_cancel,
                        recover=recover, loft=loft)
    if not len(chosen):
        return TerrainBrushResult(xyz, manual, notice="The brush covers no editable terrain points.")
    if stroke.operation in {"smooth", "drainage"}:
        return _adjust_surface(xyz, manual, mesh, chosen, footprint, stroke, spacing, gap, paths,
                               resources, check_cancel)
    keep = np.ones(len(xyz), dtype=bool)
    keep[chosen] = False
    if stroke.operation == "thin":
        cell = stroke.octree_cell_size_m
        if cell is None:
            cell = sparse_ground_cell_size(spacing, stroke.octree_level)
        _require_memory(resources, len(chosen) * 160 + len(xyz) * 64 + mesh.vertices.nbytes + mesh.triangles.nbytes)
        selected = sparse_ground_indices(xyz[chosen], cell, octree_level=stroke.octree_level,
                                         check_cancel=check_cancel)
        keep[chosen[selected]] = True
    removed = int(np.count_nonzero(~keep))
    if not removed:
        return TerrainBrushResult(xyz, manual, notice="The selected octree spacing retained every painted point.")
    return TerrainBrushResult(xyz[keep], manual[keep], removed_count=removed)
