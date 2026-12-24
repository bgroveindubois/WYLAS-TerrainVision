"""Edit a saved terrain vertex and keep the surrounding TIN geometry intact."""

from dataclasses import dataclass
from functools import partial

import numpy as np
import shapely

from terrain_breakline_clearance import outside_breakline_clearance
from terrain_local_retin import (LocalTinPatch, _boundary, _select_faces, _shared_boundary, _stitch_patch,
                                 replace_triangles)
from terrain_site_tin import _triangulate, tin_coverage
from topo_tin import TinMesh, _XY_EPSILON, _constrain
from viewport_tin_pick import TinBrushPicker


_FACE_BATCH = 65_536
_NEAR = 2 * _XY_EPSILON


@dataclass(frozen=True)
class DirectedTinPatch:
    patch: LocalTinPatch
    connection: np.ndarray
    constraints: tuple[np.ndarray, ...]


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _point(mesh, vertex_row):
    if not isinstance(vertex_row, (int, np.integer)) or not 0 <= vertex_row < len(mesh.vertices):
        raise ValueError("Select a vertex on this terrain model.")
    return mesh.vertices[vertex_row]


def _incident_faces(mesh, vertex_row, check):
    rows = []
    for start in range(0, len(mesh.triangles), _FACE_BATCH):
        check()
        faces = mesh.triangles[start:start + _FACE_BATCH]
        rows.append(np.flatnonzero((faces == vertex_row).any(axis=1)) + start)
    if rows and any(map(len, rows)):
        return np.concatenate(rows)
    raise ValueError("The selected point is not part of a terrain triangle.")


def _closest_on_path(path, xy):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Select a breakline with finite XYZ coordinates.")
    direction = np.diff(path, axis=0)
    squared = np.einsum("ij,ij->i", direction[:, :2], direction[:, :2])
    segments = squared > _XY_EPSILON ** 2
    if not segments.any():
        raise ValueError("Select a breakline with horizontal length to interpolate its elevation.")
    origin, direction = path[:-1][segments], direction[segments]
    along = np.einsum("ij,ij->i", xy - origin[:, :2], direction[:, :2]) / squared[segments]
    candidates = origin + np.clip(along, 0., 1.)[:, None] * direction
    return candidates[np.argmin(np.sum((candidates[:, :2] - xy) ** 2, axis=1))]


def tin_path_elevation(source_path, xy):
    """Read the surveyed Z at the nearest horizontal projection on a path."""
    xy = np.atleast_1d(np.asarray(xy, dtype=float))[:2]
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Pick a finite position for the source breakline elevation.")
    return float(_closest_on_path(source_path, xy)[2])


def tin_surface_elevation(mesh, xy, *, check_cancel=None):
    """Interpolate the Z at XY inside an actual TIN triangle."""
    xy = np.atleast_1d(np.asarray(xy, dtype=float))[:2]
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Pick a finite position on the source terrain surface.")
    check = partial(_check, check_cancel)
    select = _select_faces(mesh, shapely.Point(xy), check)
    faces = mesh.triangles[select]
    if len(faces):
        bounds = np.stack((mesh.vertices[faces].min(axis=(0, 1)), mesh.vertices[faces].max(axis=(0, 1))))
        hit = TinBrushPicker(mesh.vertices, faces, bounds).drape(xy[None, :], np.nan)[0, 2]
        if np.isfinite(hit):
            return float(hit)
    raise ValueError("The selected position is outside the source terrain surface.")


def _without_ring_vertex(ring, xy):
    coords = shapely.get_coordinates(ring)[:-1]
    return coords[np.any(coords != xy, axis=1)]


def _fill_after_delete(mesh, incident, footprint, vertex):
    # The vertex star's perimeter fixes the seam. At an outer or hole edge,
    # discard candidate facets that would extend the old coverage.
    xy = mesh.vertices[vertex, :2]
    local = np.unique(mesh.triangles[incident])
    local = local[local != vertex]
    available = {tuple(mesh.vertices[row, :2]): row for row in local}
    new_faces = []
    for part in shapely.get_parts(footprint):
        shell = _without_ring_vertex(part.exterior, xy)
        if len(shell) < 3:
            continue
        holes = [_without_ring_vertex(ring, xy) for ring in part.interiors]
        polygon = shapely.Polygon(shell, [ring for ring in holes if len(ring) >= 3])
        if not polygon.is_valid:
            polygon = shapely.make_valid(polygon)
        for face in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
            if not footprint.covers(face):
                continue
            nodes = shapely.get_coordinates(face.exterior)[:3]
            rows = [available.get(tuple(node)) for node in nodes]
            if None not in rows:
                new_faces.append(rows)
    return np.asarray(new_faces, dtype=np.intp).reshape((-1, 3))


def edit_tin_point(mesh, vertex_row, *, operation, elevation=None, hard_paths=(), fixed_xyz=(), check_cancel=None):
    """Delete an unconstrained point or assign it a new Z without altering distant facets."""
    check = partial(_check, check_cancel)
    check()
    point = _point(mesh, vertex_row)
    controls = np.asarray(fixed_xyz, dtype=float).reshape((-1, 3))
    if (not outside_breakline_clearance(point[None, :], hard_paths, _NEAR, check_cancel=check)[0]
            or np.any(np.linalg.norm(controls[:, :2] - point[:2], axis=1) <= _NEAR)):
        raise ValueError("This vertex is fixed by a surveyed breakline or control point.")
    old_rows = _incident_faces(mesh, vertex_row, check)
    footprint = tin_coverage(replace_triangles(mesh, mesh.triangles[old_rows]), check_cancel=check)
    if operation == "set_elevation":
        if elevation is None or not np.isfinite(elevation):
            raise ValueError("Enter a finite terrain point elevation.")
        vertices = mesh.vertices.copy()
        vertices[vertex_row, 2] = elevation
        return LocalTinPatch(TinMesh(vertices, mesh.triangles, mesh.notice), old_rows, old_rows, footprint)
    if operation != "delete":
        raise ValueError("Choose Delete or Set Elevation for this terrain point.")
    local = _fill_after_delete(mesh, old_rows, footprint, vertex_row)
    check()
    if footprint.contains(shapely.Point(point[:2])):
        after = tin_coverage(replace_triangles(mesh, local), check_cancel=check)
        if footprint.symmetric_difference(after).area > _NEAR * footprint.length:
            raise ValueError("The terrain around this point cannot be reconnected without leaving a gap.")
    retained = np.delete(mesh.triangles, old_rows, axis=0)
    if not len(retained) and not len(local):
        raise ValueError("Deleting this point would leave no terrain triangles.")
    combined = np.vstack((retained, local))
    combined[combined > vertex_row] -= 1
    vertices = np.delete(mesh.vertices, vertex_row, axis=0)
    new_rows = np.arange(len(retained), len(combined), dtype=np.intp)
    return LocalTinPatch(TinMesh(vertices, combined, mesh.notice), old_rows, new_rows, footprint)


def _check_connection(connection, hard_paths, fixed_xyz, check):
    geometry = shapely.LineString(connection[:, :2])
    for path in hard_paths:
        check()
        path = np.asarray(path, dtype=float)
        hard_line = shapely.LineString(path[:, :2])
        overlap = geometry.intersection(hard_line)
        if (overlap.length > _NEAR
                or any(np.min(np.linalg.norm(connection[:, :2] - xy, axis=1)) > _NEAR
                       for xy in shapely.get_coordinates(overlap))):
            raise ValueError("The interpolation connection would cross a surveyed breakline.")
        for point in connection:
            if hard_line.distance(shapely.Point(point[:2])) <= _NEAR:
                projected = _closest_on_path(path, point[:2])
                if abs(point[2] - projected[2]) > _NEAR:
                    raise ValueError("The interpolation connection would change a surveyed breakline elevation.")
    controls = np.asarray(fixed_xyz, dtype=float).reshape((-1, 3))
    if len(controls):
        near = controls[shapely.dwithin(geometry, shapely.points(controls[:, :2]), _NEAR)]
        if any(abs(point[2] - tin_path_elevation(connection, point[:2])) > _NEAR for point in near):
            raise ValueError("The interpolation connection would change a surveyed control elevation.")


def _insert_source(vertices, triangles, target):
    distances = np.linalg.norm(vertices[:, :2] - target[:2], axis=1)
    nearest = int(np.argmin(distances))
    if distances[nearest] <= _NEAR:
        target[:2] = vertices[nearest, :2]
        vertices[nearest, 2] = target[2]
        return vertices, triangles

    target_point = shapely.Point(target[:2])
    faces = shapely.polygons(vertices[triangles, :2])
    adjacent = np.flatnonzero(shapely.dwithin(faces, target_point, _NEAR))
    if not len(adjacent):
        raise ValueError("The breakline source is outside the terrain surface.")
    candidate_edges = np.unique(np.sort(triangles[adjacent][:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2)), axis=1), axis=0)
    edges = shapely.linestrings(vertices[candidate_edges, :2])
    gaps = shapely.distance(edges, target_point)
    edge_row = int(np.argmin(gaps))
    edge = candidate_edges[edge_row]
    on_edge = gaps[edge_row] <= _NEAR
    if on_edge:
        target[:2] = _closest_on_path(vertices[edge], target[:2])[:2]
        meets = np.isin(triangles[adjacent], edge).sum(axis=1) == 2
    else:
        meets = shapely.covers(faces[adjacent], target_point)
    split = adjacent[meets]
    if not len(split):
        raise ValueError("The breakline source is outside the terrain surface.")

    sides = triangles[split][:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2))
    if on_edge:
        sides = sides[np.any(~np.isin(sides, edge), axis=1)]
    appended = np.column_stack((sides, np.full(len(sides), len(vertices), dtype=np.intp)))
    return np.vstack((vertices, target)), np.vstack((np.delete(triangles, split, axis=0), appended))


def _connection_is_edge(mesh, connection):
    edge_ids = np.unique(np.sort(mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2)), axis=1), axis=0)
    edges = mesh.vertices[edge_ids]
    geometry = shapely.LineString(connection[:, :2])
    distance = shapely.distance(geometry, shapely.points(edges[:, :, :2].reshape((-1, 2))))
    possible = edges[(distance.reshape((-1, 2)) <= _NEAR).all(axis=1)]
    if not len(possible):
        return False
    along = connection[1, :2] - connection[0, :2]
    fractions = ((possible[:, :, :2] - connection[0, :2]) @ along) / (along @ along)
    levels = connection[0, 2] + fractions * (connection[1, 2] - connection[0, 2])
    intervals = np.sort(fractions[(np.abs(levels - possible[:, :, 2]) <= _NEAR).all(axis=1)], axis=1)
    covered = 0.
    epsilon = _NEAR / geometry.length
    for start, stop in intervals[np.argsort(intervals[:, 0])]:
        if start > covered + epsilon:
            break
        covered = max(covered, stop)
    return covered >= 1. - epsilon


def direct_tin_interpolation(mesh, vertex_row, source_path, *, hard_paths=(), fixed_xyz=(), check_cancel=None):
    """Connect a ground vertex to a surveyed source edge while preserving its original XYZ."""
    check = partial(_check, check_cancel)
    check()
    point = _point(mesh, vertex_row)
    source = _closest_on_path(source_path, point[:2])
    connection = np.stack((point, source))
    if np.linalg.norm(source[:2] - point[:2]) <= _NEAR:
        raise ValueError("Pick a surveyed source away from this terrain vertex.")
    geometry = shapely.LineString(connection[:, :2])
    select = _select_faces(mesh, geometry.buffer(_NEAR), check)
    selected = mesh.triangles[select]
    if not len(selected) or vertex_row not in selected:
        raise ValueError("The selected point is not part of a terrain triangle.")
    footprint = tin_coverage(replace_triangles(mesh, selected), check_cancel=check)
    if geometry.difference(footprint.buffer(_NEAR)).length > _NEAR:
        raise ValueError("The interpolation connection crosses a gap in terrain coverage.")
    seam = _shared_boundary(mesh, select, _boundary(selected), check)
    used, remapped = np.unique(selected, return_inverse=True)
    vertices, triangles = _insert_source(mesh.vertices[used], remapped.reshape((-1, 3)), connection[1])
    if np.linalg.norm(connection[1, :2] - point[:2]) <= _NEAR:
        raise ValueError("Pick a surveyed source away from this terrain vertex.")
    hard_paths = tuple(hard_paths)
    _check_connection(connection, hard_paths, fixed_xyz, check)

    def cancelled():
        check()
        return False

    output = _constrain(vertices, triangles, _triangulate(vertices[:, :2]), (connection,), cancelled, max_vertices=None)
    if not _connection_is_edge(output, connection):
        raise ValueError("The source connection could not be fitted as a terrain edge.")
    after = tin_coverage(output, check_cancel=check)
    if footprint.symmetric_difference(after).area > _NEAR * footprint.length:
        raise ValueError("The source connection could not preserve the existing terrain coverage.")
    revised = _stitch_patch(mesh, output, select, seam, check)
    if revised is None:
        raise ValueError("The source connection could not preserve the neighboring terrain edges.")
    old_rows = np.flatnonzero(select)
    new_rows = np.arange(len(mesh.triangles) - len(old_rows), len(revised.triangles), dtype=np.intp)
    return DirectedTinPatch(LocalTinPatch(revised, old_rows, new_rows, footprint), connection, (*hard_paths, connection))
