"""Replace contours through a terrain edit without retracing the rest of the site."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np
from scipy.spatial import cKDTree
import shapely

from terrain_contour_spacing import spaced_contour_paths
from terrain_contour_spline import _MAX_VERTICAL_ERROR_M, _Surface
from terrain_products import DEFAULT_MIN_CONTOUR_VERTICES, contour_vertex_count, keep_contour
from terrain_site_contours import contours_from_site_tin
from terrain_site_tin import tin_coverage


_BATCH = 16_384
_SEAM_TOLERANCE = 2e-7
_MAX_BLEND_SHIFT_M = .01524
_SHORT_CONTOUR_LENGTH_M = 4.572


@dataclass(frozen=True)
class LocalContourResult:
    paths: tuple
    footprint: shapely.Geometry
    face_count: int
    removed_isolated: int = 0
    used_level_retrace: bool = False


def _face_footprints(mesh, rows, check):
    for start in range(0, len(rows), _BATCH):
        check()
        faces = mesh.triangles[rows[start:start + _BATCH]]
        polygons = shapely.polygons(mesh.vertices[faces, :2])
        try:
            shape = shapely.coverage_union_all(polygons)
        except shapely.errors.GEOSException:
            shape = shapely.union_all(polygons)
        yield shape if shape.is_valid else shapely.union_all(polygons)


def rows_touching_contour_patch(mesh, patch, *, check_cancel=None):
    """Return face indexes that meet the requested horizontal patch."""
    if patch.is_empty:
        return np.empty(0, dtype=np.intp)
    shapely.prepare(patch)
    bounds = np.asarray(patch.bounds).reshape(2, 2)
    blocks = []
    for start in range(0, len(mesh.triangles), _BATCH):
        if check_cancel is not None:
            check_cancel()
        xy = mesh.vertices[mesh.triangles[start:start + _BATCH], :2]
        nearby = np.flatnonzero(((xy.max(axis=1) >= bounds[0]) & (xy.min(axis=1) <= bounds[1])).all(axis=1))
        if len(nearby):
            overlap = shapely.intersects(patch, shapely.polygons(xy[nearby]))
            blocks.append(start + nearby[overlap])
    return np.concatenate(blocks) if blocks else np.empty(0, dtype=np.intp)


def _changed_rows(before, after, old_rows, new_rows, check):
    if old_rows is not None and new_rows is not None:
        return np.asarray(old_rows, dtype=np.intp), np.asarray(new_rows, dtype=np.intp)
    if (before.vertices.shape != after.vertices.shape or not np.array_equal(before.triangles, after.triangles)
            or not np.array_equal(before.vertices[:, :2], after.vertices[:, :2])):
        return None
    changed = np.abs(before.vertices[:, 2] - after.vertices[:, 2]) > 1e-10
    blocks = []
    if changed.any():
        for start in range(0, len(after.triangles), _BATCH):
            check()
            rows = after.triangles[start:start + _BATCH]
            blocks.append(start + np.flatnonzero(changed[rows].any(axis=1)))
    same = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.intp)
    return same, same


def _split_geometry(shape, z):
    for part in shapely.get_parts(shape):
        if part.geom_type == "LineString" and part.length > _SEAM_TOLERANCE:
            xy = np.asarray(part.coords)
            yield np.column_stack((xy, np.full(len(xy), z)))


def _touches_area(path, patch, bounds):
    xy = path[:, :2]
    if ((xy.max(axis=0) < bounds[0]) | (xy.min(axis=0) > bounds[1])).any():
        return None
    shape = shapely.LineString(xy)
    # Mere tangent contact adds no replacement or joining work.
    return shape if shapely.relate_pattern(patch, shape, "1********") else None


def _cut_contours(paths, patch, level, check):
    bounds = np.asarray(patch.bounds).reshape(2, 2)
    exterior, unaffected = defaultdict(list), []
    for path in paths:
        check()
        line = _touches_area(path, patch, bounds)
        if line is None:
            unaffected.append(path)
        else:
            exterior[level(path)].extend(_split_geometry(line.difference(patch), path[0, 2]))
    return exterior, unaffected


def _isolated_pieces(paths, tips, coverage_boundary):
    protected = shapely.dwithin(coverage_boundary, shapely.points(tips), _SEAM_TOLERANCE).reshape(-1, 2).any(axis=1)
    neighbors = cKDTree(tips).query_ball_point(tips, _SEAM_TOLERANCE, return_length=True).reshape(-1, 2)
    return {row for row, path in enumerate(paths)
            if not protected[row] and (neighbors[row] <= (2 if np.array_equal(path[0], path[-1]) else 1)).all()}


def _match_ends(ends, outside, inside, blend_distance):
    search = cKDTree(ends[inside]).query_ball_point(ends[outside], _SEAM_TOLERANCE)
    if any(len(matches) > 1 for matches in search):
        return None
    matches = np.asarray([inside[rows[0]] if rows else -1 for rows in search], dtype=np.intp)
    missing = matches < 0
    if missing.any():
        if blend_distance <= _SEAM_TOLERANCE:
            return None
        available = inside[~np.isin(inside, matches[~missing])]
        search = cKDTree(ends[available]).query_ball_point(ends[outside[missing]], blend_distance)
        if any(len(rows) != 1 for rows in search):
            return None
        matches[missing] = [available[rows[0]] for rows in search]
    return matches if len(np.unique(matches)) == len(matches) else None


def _blend_tip(piece, exterior, inside_end, outside_end, check_geometry):
    inside = piece[::-1] if inside_end else piece
    outside = exterior[::-1] if outside_end else exterior
    offset = outside[0, :2] - inside[0, :2]
    dx = np.linalg.norm(offset)
    outward, inward = outside[1, :2] - outside[0, :2], inside[1, :2] - inside[0, :2]
    if outward @ inward > -.25 * np.linalg.norm(outward) * np.linalg.norm(inward):
        return None
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(inside[:, :2], axis=0), axis=1))]
    length = min(.30, stations[-1] / 3.)
    if length < 3. * dx:
        return None
    stations_in = np.unique(np.r_[stations[stations < length], np.linspace(0., length, 5)])
    original = np.column_stack([np.interp(stations_in, stations, axis) for axis in inside[:, :2].T])
    fraction = stations_in / length
    xy = original + (1. - 3. * fraction**2 + 2. * fraction**3)[:, None] * offset
    xy[0] = outside[0, :2]
    if not check_geometry(original, xy, inside[0, 2]):
        return None
    modified = np.vstack((np.column_stack((xy, np.full(len(xy), inside[0, 2]))), inside[stations > length]))
    modified[0] = outside[0]
    return modified[::-1] if inside_end else modified


def _stitch(exterior, interior, raw, boundary, coverage_boundary, minimum_length, minimum_vertices, keep, check,
            blend_distance, check_blend):
    pieces = [*exterior, *interior]
    if not pieces:
        return (), 0
    ends = np.asarray([piece[[0, -1], :2] for piece in pieces]).reshape(-1, 2)
    on_boundary = shapely.dwithin(boundary, shapely.points(ends), _SEAM_TOLERANCE)
    split = 2 * len(exterior)
    outside = np.flatnonzero(on_boundary[:split])
    inside = split + np.flatnonzero(on_boundary[split:])
    if len(outside) != len(inside):
        return None
    possible_islands = (_isolated_pieces(interior, ends[split:], coverage_boundary)
                        if minimum_length and interior else ())
    connections = {}
    if len(inside):
        matches = _match_ends(ends, outside, inside, blend_distance)
        if matches is None:
            return None
        for left, right in zip(outside, matches, strict=True):
            a, b = int(left), int(right)
            connections[a], connections[b] = b, a
            exterior_end = pieces[a // 2][0 if a % 2 == 0 else -1]
            row = b // 2
            if np.linalg.norm(ends[a] - ends[b]) <= _SEAM_TOLERANCE:
                pieces[row] = pieces[row].copy()
                pieces[row][0 if b % 2 == 0 else -1] = exterior_end
                continue
            blended = _blend_tip(pieces[row], pieces[a // 2], b % 2, a % 2,
                                 lambda old, new, z: check_blend(old, new, z, pieces, a // 2, row))
            if blended is None:
                return None
            pieces[row] = blended

    visited, result, removed = set(), [], 0
    starts = [end for end in range(len(ends)) if end not in connections]
    starts.extend(range(0, len(ends), 2))
    for first in starts:
        check()
        end = first
        parts = []
        contains_exterior = False
        while end // 2 not in visited:
            row = end // 2
            visited.add(row)
            part = pieces[row][::-1] if end % 2 else pieces[row]
            parts.append(part[1:] if parts else part)
            contains_exterior |= row < len(exterior)
            if (end ^ 1) not in connections:
                break
            end = connections[end ^ 1]
        if not parts:
            continue
        path = np.concatenate(parts) if len(parts) > 1 else parts[0]
        if len(parts) > 1:
            shape = shapely.LineString(path[:, :2])
            if not shape.is_simple:
                return None
        if contains_exterior:
            result.append(path)
            continue
        traced = raw[first // 2 - len(exterior)] if len(parts) == 1 else path
        if first // 2 - len(exterior) in possible_islands and _too_short(traced, minimum_length, minimum_vertices):
            removed += 1
            continue
        if keep(traced):
            result.append(path)
    return tuple(result), removed


def _too_short(path, minimum_length, minimum_vertices):
    return (contour_vertex_count(path) < minimum_vertices
            and np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum() < minimum_length)


def filter_blend_contours(paths, mesh, footprint, minimum_vertices, *, check_cancel=None):
    """Reapply the saved brush fragment rule during an explicit contour retrace."""
    if footprint.is_empty:
        yield from paths
        return
    shapely.prepare(footprint)
    boundary = None
    for _, contours in groupby(paths, key=lambda path: path[0, 2]):
        if check_cancel is not None:
            check_cancel()
        contours = tuple(contours)
        candidates = {row for row, path in enumerate(contours)
                      if _too_short(path, _SHORT_CONTOUR_LENGTH_M, minimum_vertices)
                      and footprint.covers(shapely.LineString(path[:, :2]))}
        if candidates:
            if boundary is None:
                rows = rows_touching_contour_patch(mesh, footprint, check_cancel=check_cancel)
                local = replace(mesh, triangles=mesh.triangles[rows])
                boundary = tin_coverage(local, check_cancel=check_cancel).boundary
            ends = np.asarray([path[[0, -1], :2] for path in contours]).reshape(-1, 2)
            candidates &= _isolated_pieces(contours, ends, boundary)
        yield from (path for row, path in enumerate(contours) if row not in candidates)


def _face_levels(mesh, rows, interval, datum, check):
    levels = set()
    tolerance = min(1e-8, interval * 1e-6)
    for first in range(0, len(rows), _BATCH):
        check()
        elevation = mesh.vertices[mesh.triangles[rows[first:first + _BATCH]], 2] + datum
        lo = np.ceil((elevation.min(axis=1) - tolerance) / interval).astype(np.int64)
        hi = np.floor((elevation.max(axis=1) + tolerance) / interval).astype(np.int64)
        active = hi >= lo
        if not active.any():
            continue
        lo, hi = lo[active], hi[active]
        start, end = int(lo.min()), int(hi.max())
        if end - start >= 10_000:
            raise ValueError("The contour interval generates too many levels. Use a larger interval.")
        changes = np.bincount(lo - start, minlength=end - start + 2) - np.bincount(
            hi - start + 1, minlength=end - start + 2)
        levels.update((start + np.flatnonzero(np.cumsum(changes) > 0)).tolist())
    return levels


def _retrace_levels(mesh, existing, levels, interval, datum, patch, coverage_boundary, *, keep, minimum_length,
                    minimum_vertices, level, spacing, breaklines, fixed_xyz, resources, check, progress):
    groups = defaultdict(list)
    traced = contours_from_site_tin(mesh, interval, datum, filter_paths=False, level_indices=levels,
                                   resources=resources, check_cancel=check, progress=progress)
    with closing(traced):
        for path in traced:
            groups[level(path)].append(path)
    result = [path for path in existing if level(path) not in levels]
    removed = 0
    for paths in groups.values():
        check()
        ends = np.asarray([path[[0, -1], :2] for path in paths]).reshape(-1, 2)
        independent = _isolated_pieces(paths, ends, coverage_boundary) if minimum_length else ()
        retained = []
        for row, path in enumerate(paths):
            if (row in independent and _too_short(path, minimum_length, minimum_vertices)
                    and patch.covers(shapely.LineString(path[:, :2]))):
                removed += 1
            elif keep(path):
                retained.append(path)
        result.extend(spaced_contour_paths(retained, spacing, breaklines=breaklines,
                                           fixed_xyz=fixed_xyz, check_cancel=check))
    return tuple(result), removed


def patch_site_contours(old_mesh, new_mesh, existing_paths, interval_m, datum_m=0., *, footprint=None,
                        old_face_rows=None, new_face_rows=None, min_vertices=DEFAULT_MIN_CONTOUR_VERTICES,
                        min_island_area_m2=0., filter_paths=True, min_open_contour_length_m=None,
                        vertex_spacing_m=0., min_isolated_length_m=0., breaklines=(), fixed_xyz=(), resources=None,
                        check_cancel=None, progress=None):
    """Return locally restitched working XYZ contours or None if seams cannot be verified.

    With unchanged XY and topology, changed Z rows locate the edit. A local
    remesher can supply the replaced face rows on both versions instead.
    Retrace only the affected elevation levels if a seam cannot be verified.
    """
    def check():
        if check_cancel is not None:
            check_cancel()

    def level(path):
        return round((path[0, 2] + datum_m) / interval_m)

    def keep(path):
        return not filter_paths or keep_contour(path, min_vertices, min_island_area_m2,
                                                min_open_contour_length_m=min_open_contour_length_m)

    check()
    if not np.isfinite(min_isolated_length_m) or min_isolated_length_m < 0.:
        raise ValueError("The isolated contour length must be finite and nonnegative.")
    minimum_length = min_isolated_length_m if filter_paths else 0.
    changed = _changed_rows(old_mesh, new_mesh, old_face_rows, new_face_rows, check)
    if changed is None:
        return None
    shapes = [*_face_footprints(old_mesh, changed[0], check), *_face_footprints(new_mesh, changed[1], check)]
    if footprint is not None and not footprint.is_empty:
        shapes.append(footprint)
    if not shapes:
        return LocalContourResult(tuple(existing_paths), shapely.Polygon(), 0)
    # Clip in the unchanged terrain surrounding the altered faces, away from
    # the exact mesh edge that might itself have a contour along it.
    patch = shapely.union_all(shapes).buffer(max(.15, vertex_spacing_m / 2.), quad_segs=2)
    if patch.is_empty or not patch.is_valid:
        return None
    existing_paths = tuple(existing_paths)
    shapely.prepare(patch)
    selected = rows_touching_contour_patch(new_mesh, patch, check_cancel=check)
    exterior, unaffected = _cut_contours(existing_paths, patch, level, check)
    faces = new_mesh.triangles[selected]
    used, compressed = np.unique(faces, return_inverse=True)
    mesh = replace(new_mesh, vertices=new_mesh.vertices[used], triangles=compressed.reshape(-1, 3))
    traced = contours_from_site_tin(mesh, interval_m, datum_m, filter_paths=False, resources=resources,
                                   check_cancel=check_cancel, progress=progress)
    inside = defaultdict(list)
    with closing(traced):
        for path in traced:
            check()
            line = shapely.LineString(path[:, :2])
            inside[level(path)].extend(_split_geometry(line.intersection(patch), path[0, 2]))

    boundary = patch.boundary
    coverage_boundary = tin_coverage(mesh, check_cancel=check).boundary if minimum_length else None
    # Clip and splice first to verify actual ends. Keep spacing local and
    # respect the exact exterior and splice stations when simplifying.
    tolerance_patch = patch.buffer(_SEAM_TOLERANCE)
    shapely.prepare(tolerance_patch)
    surface = constraints = None

    def check_blend(before, after, z, pieces, outside_id, inside_id):
        nonlocal surface, constraints
        check()
        original, changed_line = shapely.LineString(before), shapely.LineString(after)
        if not changed_line.is_simple or not tolerance_patch.covers(changed_line):
            return False
        if constraints is None:
            constraints = shapely.STRtree([*(shapely.LineString(line[:, :2]) for line in breaklines),
                                           *(shapely.points(np.asarray(fixed_xyz)[:, :2]) if len(fixed_xyz) else ())])
        if len(constraints.query(changed_line, predicate="intersects")) or len(
                constraints.query(original, predicate="intersects")):
            return False
        bounds = np.asarray(changed_line.bounds).reshape(2, 2)
        for row, piece in enumerate(pieces):
            if row not in (outside_id, inside_id) and _touches_area(piece, tolerance_patch, bounds) is not None:
                if changed_line.intersects(shapely.LineString(piece[:, :2])):
                    return False
        if surface is None:
            if resources is not None and 768 * len(mesh.triangles) > resources.memory_bytes // 4:
                return False
            surface = _Surface(mesh)
        return surface.deviation(after, z, min(_MAX_VERTICAL_ERROR_M, interval_m * .1), check) is not None

    paths, removed = list(unaffected), 0
    for elevation in sorted(exterior.keys() | inside.keys()):
        check()
        raw = inside[elevation]
        if vertex_spacing_m and raw:
            spaced = spaced_contour_paths(raw, vertex_spacing_m, breaklines=breaklines,
                                          fixed_xyz=fixed_xyz, check_cancel=check_cancel)
            fitted = [candidate if tolerance_patch.covers(shapely.LineString(candidate[:, :2])) else prior
                      for prior, candidate in zip(raw, spaced, strict=True)]
        else:
            fitted = raw
        joined = _stitch(exterior[elevation], fitted, raw, boundary, coverage_boundary, minimum_length,
                         min_vertices, keep, check, min(_MAX_BLEND_SHIFT_M, vertex_spacing_m / 4.), check_blend)
        if joined is None:
            old_near = rows_touching_contour_patch(old_mesh, patch, check_cancel=check)
            levels = _face_levels(old_mesh, old_near, interval_m, datum_m, check)
            levels.update(_face_levels(new_mesh, selected, interval_m, datum_m, check))
            if progress is not None:
                progress(1., f"Reconnecting {len(levels):,} contour levels through the patch")
            result, removed = _retrace_levels(
                new_mesh, existing_paths, levels, interval_m, datum_m, patch, coverage_boundary, keep=keep,
                minimum_length=minimum_length, minimum_vertices=min_vertices, level=level, spacing=vertex_spacing_m,
                breaklines=breaklines, fixed_xyz=fixed_xyz, resources=resources, check=check, progress=None)
            return LocalContourResult(result, patch, len(selected), removed, used_level_retrace=True)
        local, count = joined
        removed += count
        paths.extend(local)
    return LocalContourResult(tuple(paths), patch, len(selected), removed)
