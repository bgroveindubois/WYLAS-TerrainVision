"""Replace a TIN patch while keeping its shared boundary exact."""

from dataclasses import dataclass

import numpy as np
import shapely

from terrain_breakline_clearance import DEFAULT_BREAKLINE_SPACING_M
from terrain_site_tin import build_site_tin, tin_coverage
from topo_tin import TinMesh, _XY_EPSILON, _densify


_BATCH = 65_536


@dataclass(frozen=True)
class LocalTinPatch:
    mesh: TinMesh
    old_face_rows: np.ndarray
    new_face_rows: np.ndarray
    footprint: shapely.Geometry


def _face_edges(faces):
    return faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)


def _boundary(faces):
    pairs = _face_edges(faces)
    unique, counts = np.unique(np.sort(pairs, axis=1), return_counts=True, axis=0)
    return unique[counts == 1]


def _keys(points):
    cells = np.rint(points[:, :2] / _XY_EPSILON).astype(np.int64)
    return tuple(map(tuple, cells))


def _edge_keys(xyz, edges):
    points = _keys(xyz)
    return {tuple(sorted((points[a], points[b]))) for a, b in edges}


def _lines_in_patch(constraints, patch, spacing, resources, check, *, prepared=False):
    def cancelled():
        check()
        return False

    close = [path for path in constraints if patch.intersects(shapely.LineString(path[:, :2]))]
    max_rows = np.iinfo(np.intp).max if resources is None else max(0, resources.memory_bytes // 1536)
    paths = close if prepared else _densify(close, spacing, cancelled, max_rows, fixed_interval=True)
    for path in paths:
        check()
        for a, b in zip(path[:-1], path[1:], strict=True):
            direction = b[:2] - a[:2]
            length = direction @ direction
            if length <= _XY_EPSILON**2:
                continue
            piece = patch.intersection(shapely.LineString((a[:2], b[:2])))
            for line in shapely.get_parts(piece):
                if line.geom_type != "LineString" or line.length <= _XY_EPSILON:
                    continue
                xy = np.asarray(line.coords)
                fraction = np.clip((xy - a[:2]) @ direction / length, 0., 1.)
                yield np.column_stack((xy, a[2] + fraction * (b[2] - a[2])))


def _select_faces(mesh, affected, check):
    bounds = np.asarray(affected.bounds).reshape(2, 2)
    current = mesh.vertices
    faces = mesh.triangles
    select = np.zeros(len(faces), dtype=bool)
    shapely.prepare(affected)
    for start in range(0, len(faces), _BATCH):
        check()
        block = current[faces[start:start + _BATCH], :2]
        nearby = np.flatnonzero(((block.max(axis=1) >= bounds[0]) & (block.min(axis=1) <= bounds[1])).all(axis=1))
        if len(nearby):
            select[start + nearby] = shapely.intersects(affected, shapely.polygons(block[nearby]))
    return select


def _shared_boundary(mesh, select, boundary, check):
    candidates = np.zeros(len(mesh.vertices), dtype=bool)
    candidates[np.unique(boundary)] = True
    shared = set()
    for start in range(0, len(mesh.triangles), _BATCH):
        check()
        stop = start + _BATCH
        block = mesh.triangles[start:stop][~select[start:stop]]
        block = block[np.count_nonzero(candidates[block], axis=1) >= 2]
        edges = _face_edges(block)
        shared.update(map(tuple, np.sort(edges[np.all(candidates[edges], axis=1)], axis=1)))
    return boundary[[tuple(edge) in shared for edge in boundary]]


def _inside(points, polygon, check):
    shapely.prepare(polygon)
    mask = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), _BATCH):
        check()
        block = points[start:start + _BATCH, :2]
        mask[start:start + len(block)] = shapely.intersects_xy(polygon, *block.T)
    return mask


def _stitch_patch(mesh, replacement, select, seam, check):
    current, faces = mesh.vertices, mesh.triangles
    seam_rows = np.unique(seam)
    check()
    original_edges = _edge_keys(current[seam_rows], np.searchsorted(seam_rows, seam))
    patch_edges = _edge_keys(replacement.vertices, _boundary(replacement.triangles))
    if not original_edges <= patch_edges:
        return None

    seam_ids = dict(zip(_keys(current[seam_rows]), seam_rows, strict=True))
    new_vertices, ids = [], []
    for row, key in enumerate(_keys(replacement.vertices)):
        if row % _BATCH == 0:
            check()
        old = seam_ids.get(key)
        value = replacement.vertices[row]
        if old is None:
            old = len(current) + len(new_vertices)
            new_vertices.append(value)
        elif not np.isclose(value[2], current[old, 2], rtol=0., atol=_XY_EPSILON):
            return None
        ids.append(old)
    vertices = np.vstack((current, np.asarray(new_vertices).reshape(-1, 3)))
    combined = np.concatenate((faces[~select], np.asarray(ids, dtype=np.intp)[replacement.triangles]))
    kept = np.zeros(len(vertices), dtype=bool)
    kept[combined] = True
    indices = np.cumsum(kept, dtype=np.intp) - 1
    return TinMesh(vertices[kept], indices[combined], mesh.notice)


def _rebuild_patch(mesh, samples, constraints, affected, model, *, brush=False, removed_coverage=None,
                   added_coverage=None, prepared_constraints=False, crossing_support_xyz=None, check_cancel=None,
                   progress=None, resources=None):
    def check():
        if check_cancel is not None:
            check_cancel()

    if affected.is_empty or not affected.is_valid:
        return None
    if brush:
        regions = tuple(region for region in (affected, removed_coverage, added_coverage) if region is not None)
        if any(not region.is_valid for region in regions):
            return None
        halo = min(model.cell_size_m, model.max_gap_m or model.cell_size_m)
        scope = shapely.union_all(regions).buffer(halo)
    else:
        scope = affected
    select = _select_faces(mesh, scope, check)
    selected = mesh.triangles[select]
    if not len(selected) or len(selected) >= len(mesh.triangles) / 2:
        return None
    boundary = _boundary(selected)
    seam = _shared_boundary(mesh, select, boundary, check) if brush else boundary
    seam_rows = np.unique(seam)
    current = mesh.vertices
    # Replacing a shared edge inside the edit would also require rebuilding
    # its retained face. Let the full builder handle that case.
    if not len(seam) or _inside(current[seam_rows], affected, check).any():
        return None
    before = tin_coverage(replace_triangles(mesh, selected), check_cancel=check)
    if before.is_empty or not before.is_valid:
        return None
    patch = before if added_coverage is None else before.union(added_coverage)
    if removed_coverage is not None:
        patch = patch.difference(removed_coverage)
    has_cutouts = bool(getattr(model, "building_mask_wkb", ""))
    if has_cutouts:
        patch = model.mesh_through_buildings(patch)
    if patch.is_empty or not patch.is_valid:
        return None
    # The shared edges keep their original coordinates. Samples on them
    # could split their segments or replace the original elevation.
    seam_lines = shapely.multilinestrings(shapely.linestrings(current[seam, :2])) if brush else patch.boundary
    inside = samples[_inside(samples, patch, check)]
    local = np.vstack((current[seam_rows], inside[~_inside(inside, seam_lines, check)]))
    spacing = model.breakline_spacing_m or DEFAULT_BREAKLINE_SPACING_M
    observations = None
    if crossing_support_xyz is not None:
        observations = crossing_support_xyz[_inside(crossing_support_xyz, scope, check)]
    try:
        lines = tuple(_lines_in_patch(constraints, patch, spacing, resources, check, prepared=prepared_constraints))
        fitted = build_site_tin(local, (), model.cell_size_m, coverage=patch, smooth=False,
                               prepared_breaklines=(*lines, *current[seam]),
                               max_gap_m=model.meshing_gap(patch.bounds) if getattr(model, "raster_recipe", None)
                               else model.max_gap_m, breakline_clearance_m=model.breakline_clearance_m,
                               resolve_crossings=not prepared_constraints, crossing_support_xyz=observations,
                               check_cancel=check, resources=resources, progress=progress)
        if fitted.effective_breaklines is not None:
            return None
        fitted_mesh = model.cut_building_faces(fitted.mesh, check_cancel=check, resources=resources) if has_cutouts else fitted.mesh
        replacement = _stitch_patch(mesh, fitted_mesh, select, seam, check)
        if replacement is None:
            return None
        old_rows = np.flatnonzero(select)
        start = len(mesh.triangles) - len(old_rows)
        new_rows = np.arange(start, start + len(fitted_mesh.triangles), dtype=np.intp)
        return LocalTinPatch(replacement, old_rows, new_rows, before.union(patch))
    except (ValueError, shapely.errors.GEOSException):
        return None


def retriangulate_survey_patch(mesh, samples, constraints, affected, model, *, check_cancel=None,
                               progress=None, resources=None):
    """Return a stitched survey patch or None when its boundary cannot be preserved."""
    result = _rebuild_patch(mesh, samples, constraints, affected, model, check_cancel=check_cancel,
                            resources=resources, progress=progress)
    return None if result is None else result.mesh


def retriangulate_brush_patch(mesh, samples, constraints, affected, model, *, removed_coverage=None, added_coverage=None,
                              prepared_constraints=False, crossing_support_xyz=None, check_cancel=None,
                              progress=None, resources=None):
    """Replace faces around a brush edit and identify the old and new groups for contour updates."""
    return _rebuild_patch(mesh, samples, constraints, affected, model, brush=True, removed_coverage=removed_coverage,
                          added_coverage=added_coverage, prepared_constraints=prepared_constraints,
                          crossing_support_xyz=crossing_support_xyz, check_cancel=check_cancel,
                          resources=resources, progress=progress)


def replace_triangles(mesh, triangles):
    return TinMesh(mesh.vertices, triangles)
