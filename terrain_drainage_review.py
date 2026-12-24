"""Preview rolling-ball edits against the current TIN without committing a revision."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree
import shapely

from terrain_brush import TerrainBrushStroke, brush_footprint, brush_mask
from terrain_drainage import (DEFAULT_DRAINAGE_MAX_RAISE_M, DEFAULT_DRAINAGE_RADIUS_M, DrainageResult,
                              condition_tin_drainage, validate_drainage)
from terrain_engine import ExtractionCancelled
from topo_tin import _XY_EPSILON


_BATCH = 65_536
_PREVIEW_MARKERS = 20_000


@dataclass(frozen=True)
class DrainageReviewOptions:
    mode: str = "automatic"
    paths_xy: tuple = ()
    selection_radius_m: float = DEFAULT_DRAINAGE_RADIUS_M
    outlet_xy: np.ndarray | None = None
    sphere_radius_m: float = DEFAULT_DRAINAGE_RADIUS_M
    max_raise_m: float = DEFAULT_DRAINAGE_MAX_RAISE_M
    path_radii_m: tuple = ()
    remove_high_islands: bool = False


@dataclass(frozen=True)
class DrainageReviewPreview:
    model: object
    result: DrainageResult
    changed_xyz: np.ndarray
    outlet_xyz: np.ndarray | None
    routes_xyz: tuple = ()
    high_islands_removed: int = 0
    lowered_count: int = 0


def _selection(vertices, options, check_cancel):
    if options.mode == "automatic":
        return None
    if options.mode not in {"path", "paint"}:
        raise ValueError("Choose the full TIN, a flow path, or a painted area for drainage review.")
    if not len(options.paths_xy):
        raise ValueError("Draw a flow path or paint the area to review first.")
    footprints = []
    radii = options.path_radii_m or (options.selection_radius_m,) * len(options.paths_xy)
    for path, radius in zip(options.paths_xy, radii, strict=True):
        if check_cancel is not None:
            check_cancel()
        xy = np.asarray(path, dtype=float)
        shape = brush_footprint(TerrainBrushStroke("drainage", xy, radius))
        if options.mode == "path" and np.all(xy == xy[0]):
            raise ValueError("Draw at least two distinct points for a flow path.")
        footprints.append(shape)
    return brush_mask(vertices, shapely.union_all(footprints), check_cancel=check_cancel)


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _find_outlet(mesh, xy, check_cancel):
    if xy is None:
        return None
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Choose a finite XY drain location on the TIN.")
    best_row = None
    best_distance = np.inf
    for first in range(0, len(mesh.triangles), _BATCH):
        if check_cancel is not None:
            check_cancel()
        faces = mesh.triangles[first:first + _BATCH]
        vertices = mesh.vertices[faces, :2]
        nearby = ((vertices.min(axis=1) <= xy + _XY_EPSILON)
                  & (vertices.max(axis=1) >= xy - _XY_EPSILON)).all(axis=1)
        faces, vertices = faces[nearby], vertices[nearby]
        anchor = vertices[:, 0]
        first_edge, second_edge = vertices[:, 1] - anchor, vertices[:, 2] - anchor
        area = _cross(first_edge, second_edge)
        valid = area != 0.
        offsets = xy - anchor[valid]
        u = _cross(offsets, second_edge[valid]) / area[valid]
        v = _cross(first_edge[valid], offsets) / area[valid]
        inside = (u >= -1.e-9) & (v >= -1.e-9) & (u + v <= 1. + 1.e-9)
        rows = np.unique(faces[valid][inside])
        if not len(rows):
            continue
        distance = np.linalg.norm(mesh.vertices[rows, :2] - xy, axis=1)
        nearest = int(distance.argmin())
        if distance[nearest] < best_distance:
            best_row, best_distance = int(rows[nearest]), distance[nearest]
    if best_row is None:
        raise ValueError("The selected drain falls outside the supported TIN. Pick a point on the terrain.")
    return best_row


def review_drainage_mesh(mesh, options, *, breaklines=(), fixed_xyz=(), resources=None,
                          progress=None, check_cancel=None):
    """Return a detached drainage result and the snapped outlet vertex index."""
    radius, raise_limit = validate_drainage(options.sphere_radius_m, options.max_raise_m)
    if not radius:
        raise ValueError("The rolling-ball sphere radius must be positive.")
    selected = _selection(mesh.vertices, options, check_cancel)
    outlet = _find_outlet(mesh, options.outlet_xy, check_cancel)
    if selected is not None and not selected.any():
        return DrainageResult(mesh), outlet
    result = condition_tin_drainage(
        mesh, radius, max_raise_m=raise_limit, breaklines=breaklines, fixed_xyz=fixed_xyz,
        eligible_vertices=selected, outlet_rows=None if outlet is None else (outlet,), include_routes=True,
        progress=progress, resources=resources, check_cancel=check_cancel,
    )
    return result, outlet


def _apply_sample_deltas(samples, manual, vertices, delta, changed, resources, check_cancel):
    tree = cKDTree(vertices[changed, :2])
    for first in range(0, len(samples), _BATCH):
        check_cancel()
        rows = np.arange(first, min(first + _BATCH, len(samples)))
        rows = rows[~manual[rows]]
        workers = resources.cpu_workers if resources is not None and len(rows) > 8_192 else 1
        distance, nearest = tree.query(samples[rows, :2], distance_upper_bound=2 * _XY_EPSILON, workers=workers)
        hits = np.isfinite(distance)
        samples[rows[hits], 2] += delta[changed[nearest[hits]]]


def preview_project_drainage(project, model, folder, options, progress, cancelled, resources):
    """Stage a new TIN and contour preview while leaving the editable project untouched."""
    from project_tin import load_project_tin, project_tin_frame, stage_tin_elevations

    def check_cancel():
        if cancelled():
            raise ExtractionCancelled("Terrain drainage review cancelled.")

    progress(.01, "Reading the editable terrain for drainage review")
    check_cancel()
    estimated = 256 * model.vertex_count + 208 * model.face_count + 80 * model.point_count
    if resources is not None and estimated > resources.memory_bytes:
        raise ValueError("Drainage review exceeds the terrain RAM limit. Raise the limit or use a smaller TIN.")
    frame = project_tin_frame(project, model)
    saved = load_project_tin(model)
    samples = frame.project_to_metric(saved.samples)
    mesh = replace(saved.mesh, vertices=frame.project_to_metric(saved.mesh.vertices))
    constraints = tuple(frame.project_to_metric(path) for path in saved.breaklines)
    result, outlet = review_drainage_mesh(
        mesh, options, breaklines=constraints, fixed_xyz=samples[saved.manual_samples], resources=resources,
        progress=lambda fraction, text: progress(.04 + .67 * fraction, text), check_cancel=check_cancel,
    )
    outlet_xyz = None if outlet is None else frame.from_metric(mesh.vertices[outlet:outlet + 1])[0]
    final_mesh = result.mesh
    removed_islands = lowered_count = 0
    if options.remove_high_islands:
        from terrain_island_cleanup import clean_tin_contour_islands

        eligible = _selection(mesh.vertices, options, check_cancel)
        if outlet is not None:
            if eligible is None:
                eligible = np.ones(len(mesh.vertices), dtype=bool)
            eligible[outlet] = False
        progress(.705, "Checking isolated high contours and retaining basins")
        islands = clean_tin_contour_islands(
            final_mesh, model.contour_interval_m, frame.origin_m[2], min_vertices=model.min_contour_vertices,
            min_island_area_m2=model.min_island_area_m2, breaklines=constraints, fixed_xyz=samples[saved.manual_samples],
            resources=resources, high_only=True, eligible_vertices=eligible, max_adjustment_m=options.max_raise_m,
            check_cancel=check_cancel)
        final_mesh = islands.mesh
        removed_islands = islands.removed_islands
        lowered_count = islands.adjusted_vertices
    if not result.raised_count and not lowered_count:
        return DrainageReviewPreview(model, result, np.empty((0, 3)), outlet_xyz)
    check_cancel()
    delta = final_mesh.vertices[:, 2] - mesh.vertices[:, 2]
    changed = np.flatnonzero(delta)
    progress(.72, "Applying accepted elevations to matching terrain samples")
    _apply_sample_deltas(samples, saved.manual_samples, mesh.vertices, delta, changed, resources, check_cancel)
    stride = max(1, (len(changed) + _PREVIEW_MARKERS - 1) // _PREVIEW_MARKERS)
    markers = frame.from_metric(final_mesh.vertices[changed[::stride]])
    routes = tuple(frame.from_metric(final_mesh.vertices[path]) for path in result.routes)
    revision = stage_tin_elevations(
        project, model, folder, saved, frame, final_mesh.vertices, samples, constraints,
        resources=resources, progress=lambda fraction, text: progress(.74 + .25 * fraction, text),
        check_cancel=check_cancel,
    )
    return DrainageReviewPreview(revision, result, markers, outlet_xyz, routes, removed_islands, lowered_count)
