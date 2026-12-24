"""Local terrain gap elevations pinned to surveyed breaklines."""

from math import isfinite

import numpy as np
from scipy.spatial import cKDTree
import shapely

from terrain_breakline_loft import _MAX_UNOBSERVED_GRADE, _STACKED_Z_TOLERANCE_M, _candidate_pairs, _cross, _station_lines
from topo_tin import _XY_EPSILON


_SEGMENT_BATCH = 128
_QUERY_BATCH = 4_096
_JUNCTION_TERRAIN_TOLERANCE_M = .15
_MAX_TRANSVERSE_RAIL_GRADE = 4.
_MATE_PARALLEL_LIMIT = np.sin(np.deg2rad(15.))
_WALL_FACE_GRADE = 1. / np.tan(np.deg2rad(15.))
_MIN_WALL_RISE_M = .04
_NARROW_WALL_WIDTH_M = .3048
_MEASURED_GRADE_MARGIN = .005


def _available_faces(polygons, barriers, building):
    """Allow edge contact while rejecting faces cut by a surveyed edge or building."""
    eligible = np.ones(len(polygons), dtype=bool)
    faces, lines = barriers.query(polygons, predicate="intersects")
    cuts = shapely.relate_pattern(polygons[faces], barriers.geometries[lines], "T********")
    if cuts.any():
        faces, lines = faces[cuts], lines[cuts]
        # Projected strip corners at large eastings can differ from the
        # original boundary by roundoff, appearing to cut their own rail.
        first, inverse = np.unique(faces, return_inverse=True)
        interior = shapely.buffer(polygons[first], -_XY_EPSILON)
        crosses = shapely.intersects(interior[inverse], barriers.geometries[lines])
        eligible[faces[crosses]] = False
    if building is not None:
        near = np.flatnonzero(eligible & shapely.intersects(building, polygons))
        eligible[near] = ~shapely.relate_pattern(polygons[near], building, "T********")
    return eligible


class _ProfileSurface:
    def __init__(self, triangles, polygons, rails, grades, *, measured=None, tie_distance=0.):
        self._tree = shapely.STRtree(polygons)
        self._origin = triangles[:, 0]
        self._ab = triangles[:, 1] - self._origin
        self._ac = triangles[:, 2] - self._origin
        self._area = _cross(self._ab[:, :2], self._ac[:, :2])
        self._rails = rails
        self._grades = grades
        self._measured = measured
        self._tie_distance = tie_distance

    @property
    def face_count(self):
        return len(self._area)

    def sample(self, xy, result):
        missing = np.flatnonzero(np.isnan(result))
        if not len(missing) or not len(self._tree):
            return
        points = shapely.points(xy[missing])
        queries, faces = self._tree.query(points, predicate="covered_by")
        found = np.zeros(len(missing), dtype=bool)
        found[queries] = True
        misses = np.flatnonzero(~found)
        if len(misses):
            close, near = self._tree.query(points[misses], predicate="dwithin", distance=_XY_EPSILON)
            queries, faces = np.r_[queries, misses[close]], np.r_[faces, near]
        # At comparable setbacks use measured support on the side of the
        # section that contains this point. Hard crossed edges have already
        # stopped those sections before the next terrain surface.
        distance = shapely.distance(points[queries], self._rails[faces])
        nearest = np.full(len(missing), np.inf)
        np.minimum.at(nearest, queries, distance)
        near = distance <= nearest[queries] + _XY_EPSILON
        has_measured = np.zeros(len(missing), dtype=bool)
        if self._measured is not None:
            observed = self._measured[faces] & (distance <= nearest[queries] + self._tie_distance)
            has_measured[queries[observed]] = True
            near = np.where(has_measured[queries], observed, near)
        queries, faces = queries[near], faces[near]
        grades = self._grades[faces]
        best = np.full(len(missing), np.inf)
        np.minimum.at(best, queries, grades)
        margin = np.where(has_measured[queries], _MEASURED_GRADE_MARGIN, _XY_EPSILON)
        consistent = grades <= best[queries] + margin
        queries, faces = queries[consistent], faces[consistent]
        rows = missing[queries]
        origin = self._origin[faces]
        ab, ac = self._ab[faces], self._ac[faces]
        delta = xy[rows] - origin[:, :2]
        b = _cross(delta, ac[:, :2]) / self._area[faces]
        c = _cross(ab[:, :2], delta) / self._area[faces]
        weights = np.clip(np.column_stack((1. - b - c, b, c)), 0., 1.)
        elevations = origin[:, 2] + (weights[:, 1] * ab[:, 2] + weights[:, 2] * ac[:, 2]) / weights.sum(axis=1)
        _assign_sections(result, rows, elevations)


def _assign_sections(result, rows, elevations):
    lowest, highest = np.full(len(result), np.inf), np.full(len(result), -np.inf)
    np.minimum.at(lowest, rows, elevations)
    np.maximum.at(highest, rows, elevations)
    found = np.isfinite(lowest)
    agree = found & (highest - lowest <= _STACKED_Z_TOLERANCE_M)
    result[agree] = lowest[agree] + (highest[agree] - lowest[agree]) * .5
    result[found & ~agree] = np.inf


class _GroundNeighbors:
    def __init__(self, xyz, workers):
        self.xyz = xyz
        self.tree = cKDTree(xyz[:, :2])
        self.workers = workers


def _project_measured_cells(origins, tangents, across, ground, spacing, reach, require):
    """Project nearby measured cells into the rotated section at each station."""
    search_radius = np.hypot(reach, spacing) + _XY_EPSILON
    counts = ground.tree.query_ball_point(origins[:, :2], search_radius, return_length=True, workers=ground.workers)
    require(int(counts.sum()) * 144)
    groups = ground.tree.query_ball_point(origins[:, :2], search_radius, workers=ground.workers)
    station = np.repeat(np.arange(len(origins)), counts)
    points = ground.xyz[np.concatenate(groups).astype(np.intp)]
    offset = points - origins[station]
    along = np.einsum("ij,ij->i", offset[:, :2], tangents[station])
    distance = np.einsum("ij,ij->i", offset[:, :2], across[station])
    inside = ((abs(along) <= spacing + _XY_EPSILON) & (abs(distance) > _XY_EPSILON)
              & (np.hypot(along, distance) <= reach + _XY_EPSILON))
    return station[inside], distance[inside], along[inside], points[inside, 2]


def _measured_anchors(origins, tangents, across, ground, spacing, reach, require):
    """Find the first measured cell in each station's rotated profile on both sides."""
    station, distance, along, heights = _project_measured_cells(
        origins, tangents, across, ground, spacing, reach, require)
    side = station * 2 + (distance > 0.)
    nearest = np.lexsort((abs(along), abs(distance), side))
    _, first = np.unique(side[nearest], return_index=True)
    selected = nearest[first]
    widths = np.full(2 * len(origins), np.inf)
    z = np.full(2 * len(origins), np.nan)
    widths[side[selected]], z[side[selected]] = abs(distance[selected]), heights[selected]
    offset_along = np.zeros(2 * len(origins))
    offset_along[side[selected]] = along[selected]
    return widths, z, offset_along


def _surveyed_anchors(origins, directions, measured_width, measured_z, reach, barriers, spans):
    """Intersect the same cross section with the nearest surveyed line on each side."""
    rays = shapely.linestrings(np.stack((origins[:, :2], origins[:, :2] + reach * directions), axis=1))
    station, line = barriers.query(rays, predicate="intersects")
    edges = spans[line]
    delta = edges[:, 1] - edges[:, 0]
    offset = edges[:, 0, :2] - origins[station, :2]
    denominator = _cross(directions[station], delta[:, :2])
    transverses = abs(denominator) > _XY_EPSILON
    station, delta, edges = station[transverses], delta[transverses], edges[transverses]
    denominator, offset = denominator[transverses], offset[transverses]
    distances = _cross(offset, delta[:, :2]) / denominator
    fraction = _cross(offset, directions[station]) / denominator
    valid = ((distances > _XY_EPSILON) & (distances <= np.minimum(reach, measured_width[station]) + _XY_EPSILON)
             & (fraction >= -_XY_EPSILON) & (fraction <= 1. + _XY_EPSILON))
    station, distances = station[valid], distances[valid]
    heights = edges[valid, 0, 2] + np.clip(fraction[valid], 0., 1.) * delta[valid, 2]
    nearest = np.full(len(origins), np.inf)
    np.minimum.at(nearest, station, distances)
    first = distances <= nearest[station] + _XY_EPSILON
    station, heights = station[first], heights[first]
    along_edge = delta[valid][first, :2]
    transverse = abs(np.einsum("ij,ij->i", along_edge, directions[station]))
    parallel = np.ones(len(origins), dtype=bool)
    parallel[station[transverse > _MATE_PARALLEL_LIMIT * np.linalg.norm(along_edge, axis=1)]] = False
    # Compare the target to the source elevation unless measurements actually
    # meet the surveyed edge. A point beyond that edge can be on another grade.
    at_edge = np.isfinite(measured_z) & (measured_width <= nearest + _XY_EPSILON)
    observed = np.where(at_edge, measured_z, origins[:, 2])
    residual = abs(heights - observed[station])
    best = np.full(len(origins), np.inf)
    np.minimum.at(best, station, residual)
    tied = residual <= best[station] + _STACKED_Z_TOLERANCE_M
    result = np.full(len(origins), np.nan)
    _assign_sections(result, station[tied], heights[tied])
    return nearest, result, parallel


def _station_pairs(values):
    """Group the two neighboring section stations for each side of a segment."""
    return values.reshape(-1, 2, 2, *values.shape[1:]).swapaxes(1, 2).reshape(-1, 2, *values.shape[1:])


def _mate_ground_matches(z, width, source, mate, survey_width):
    difference = abs(z - source)
    return ((difference + .15 < abs(z - mate)) & (difference <= _MAX_UNOBSERVED_GRADE * width)
            & (survey_width + 2. * _XY_EPSILON < width))


def _same_wall_sector(origins, tangent, across, rows, setbacks, along, barriers, require):
    """Reject a projected return when a hard edge lies between it and the section."""
    keep = np.ones(len(rows), dtype=bool)
    shifted = np.flatnonzero(abs(along) > 2. * _XY_EPSILON)
    for first in range(0, len(shifted), _QUERY_BATCH):
        batch = shifted[first:first + _QUERY_BATCH]
        require(len(batch) * 384)
        station = rows[batch]
        projected = origins[station, :2] + across[station] * setbacks[batch, None]
        tangent_to_return = tangent[station] * np.sign(along[batch, None])
        start = projected + tangent_to_return * _XY_EPSILON
        end = projected + tangent_to_return * (abs(along[batch, None]) - _XY_EPSILON)
        connectors = shapely.linestrings(np.stack((start, end), axis=1))
        blocked, _ = barriers.query(connectors, predicate="intersects")
        keep[batch[blocked]] = False
    return keep


def _next_matching_wall_ground(origins, tangent, across, rail_grade, survey_width, survey_z,
                               ground, spacing, reach, barriers, building, require):
    """Skip inconsistent observations only within the wall's usual 9× clearance."""
    row, setback, along, z = _project_measured_cells(origins, tangent, across, ground, spacing, reach, require)
    on_side = setback > survey_width[row] + 2. * _XY_EPSILON
    row, setback, along = row[on_side], setback[on_side], along[on_side]
    same_sector = _same_wall_sector(origins, tangent, across, row, setback, along, barriers, require)
    row, setback, along, z = row[same_sector], setback[same_sector], along[same_sector], z[on_side][same_sector]
    z -= along * rail_grade[row]
    matching = _mate_ground_matches(z, setback, origins[row, 2], survey_z[row], survey_width[row])
    stop = np.full(len(origins), np.inf)
    conflicting = ~matching & (setback > spacing + _XY_EPSILON)
    np.minimum.at(stop, row[conflicting], setback[conflicting])
    candidates = np.flatnonzero(matching & (setback < stop[row] - _XY_EPSILON))
    ranked = candidates[np.lexsort((abs(along[candidates]), setback[candidates], row[candidates]))]
    _, first = np.unique(row[ranked], return_index=True)
    nearest = ranked[first]
    selected = row[nearest]
    start = origins[selected, :2] + across[selected] * (survey_width[selected, None] + 2. * _XY_EPSILON)
    end = origins[selected, :2] + across[selected] * setback[nearest, None]
    rays = shapely.linestrings(np.stack((start, end), axis=1))
    obstruction, _ = barriers.query(rays, predicate="intersects")
    clear = np.ones(len(selected), dtype=bool)
    clear[obstruction] = False
    if building is not None:
        clear &= ~shapely.intersects(building, rays)
    return selected[clear], setback[nearest[clear]], z[nearest[clear]]


def _measured_mate_panels(origins, tangent, across, rail_grade, widths, z, survey_width, survey_z, parallel,
                          ground, spacing, reach, barriers, building, require):
    """Continue beyond a nearly coincident surveyed mate only with same-side terrain evidence."""
    gap = abs(survey_z - origins[:, 2])
    close = (parallel & np.isfinite(survey_z) & (survey_width <= min(.05, .05 * spacing))
             & (gap >= np.maximum(.15, _MAX_TRANSVERSE_RAIL_GRADE * survey_width)))
    matching = _mate_ground_matches(z, widths, origins[:, 2], survey_z, survey_width)
    retry = np.flatnonzero(close & ~matching & (widths <= spacing + _XY_EPSILON))
    if len(retry):
        selected, farther_widths, farther_z = _next_matching_wall_ground(
            origins[retry], tangent[retry], across[retry], rail_grade[retry], survey_width[retry], survey_z[retry],
            ground, spacing, reach, barriers, building, require)
        matched = retry[selected]
        widths, z = widths.copy(), z.copy()
        widths[matched], z[matched], matching[matched] = farther_widths, farther_z, True
    supported = close & matching
    sides = np.flatnonzero(_station_pairs(supported).all(axis=1))
    rows = _station_pairs(np.arange(len(origins)))[sides]
    direction = across[rows]
    # Preserve the original surveyed strip between the two hard lines. The
    # measured continuation starts just beyond its far surveyed boundary.
    start = origins[rows].copy()
    end = start.copy()
    beginning = survey_width[rows] + 2. * _XY_EPSILON
    start[:, :, :2] += direction * beginning[:, :, None]
    end[:, :, :2] += direction * widths[rows, None]
    start[:, :, 2] += (z[rows] - start[:, :, 2]) * beginning / widths[rows]
    end[:, :, 2] = z[rows]
    slope = abs(z[rows] - origins[rows, 2]) / widths[rows]
    return sides, np.concatenate((start, end[:, ::-1]), axis=1), slope.mean(axis=1)


def _profile_wall_mates(widths, rise, eligible):
    """Keep one competing wall anchor across a narrow profile station."""
    mate = eligible.reshape(-1, 2).copy()
    opposing = np.flatnonzero(mate.all(axis=1))
    widths = widths.reshape(-1, 2)
    rise = rise.reshape(-1, 2)
    narrow = opposing[widths[opposing].sum(axis=1) < _NARROW_WALL_WIDTH_M]
    if len(narrow):
        # A larger vertical rise per unit of cross-wall run is a steeper face.
        left, right = (widths[narrow] / abs(rise[narrow])).T
        left_width, right_width = widths[narrow].T
        tied = abs(left - right) <= 1e-12
        mate[narrow, 0] = (left + 1e-12 < right) | (tied & (left_width + _XY_EPSILON < right_width))
        mate[narrow, 1] = (right + 1e-12 < left) | (tied & (right_width + _XY_EPSILON < left_width))
    return mate


def _wall_extreme_panels(origins, tangents, directions, grades, ground, spacing, reach, barriers,
                         spans, require):
    """Use distinct upper and lower ground returns to continue detected walls."""
    count = len(origins)
    available = np.full(count, np.inf)
    widths, elevations, parallel = _surveyed_anchors(
        origins, directions, available, np.full(count, np.nan), reach, barriers, spans)
    rise = origins[:, 2] - elevations
    near_wall = (parallel & np.isfinite(widths) & np.isfinite(elevations) & (widths <= spacing)
                 & (abs(rise) >= np.maximum(_MIN_WALL_RISE_M, _WALL_FACE_GRADE * widths)))
    mate = _profile_wall_mates(widths, rise, near_wall)
    stations = np.flatnonzero(mate.sum(axis=1) == 1)
    if not len(stations):
        return np.empty(0, dtype=np.intp), np.empty((0, 4, 3)), np.empty(0)
    directions_rows = (2 * stations[:, None] + [0, 1]).ravel()
    mate_rows = 2 * stations + np.argmax(mate[stations], axis=1)
    mate_z = np.repeat(elevations[mate_rows], 2)
    parent = origins[directions_rows]
    upper = parent[:, 2] > mate_z
    across = directions[directions_rows]
    cross_mate = np.isin(directions_rows, mate_rows)
    beginning = np.where(cross_mate, widths[directions_rows] + 4. * _XY_EPSILON, 4. * _XY_EPSILON)
    # Limit the section to the next surveyed edge after the wall. A distant
    # sample on the other side of an intervening break cannot set the grade.
    starts = parent.copy()
    starts[:, :2] += beginning[:, None] * across
    stop, _, _ = _surveyed_anchors(starts, across, np.full(len(starts), np.inf),
                                   np.full(len(starts), np.nan), reach, barriers, spans)
    stop = np.minimum(reach, stop + beginning)
    rows, distance, along, observed = _project_measured_cells(
        parent, tangents[directions_rows], across, ground, spacing, reach, require)
    inside = (distance > beginning[rows]) & (distance < stop[rows])
    rows, distance, along, observed = rows[inside], distance[inside], along[inside], observed[inside]
    same_sector = _same_wall_sector(parent, tangents[directions_rows], across, rows, distance, along, barriers,
                                    require)
    rows, distance, along, observed = (rows[same_sector], distance[same_sector], along[same_sector],
                                        observed[same_sector])
    observed = observed - along * grades[directions_rows[rows]]
    error = abs(observed - parent[rows, 2])
    agreement = ((error + .025 < abs(observed - mate_z[rows]))
                 & (error <= _MAX_UNOBSERVED_GRADE * distance + _STACKED_Z_TOLERANCE_M))
    conflict = ~agreement & (distance > spacing + _XY_EPSILON)
    np.minimum.at(stop, rows[conflict], distance[conflict])
    agreement &= distance < stop[rows]
    rows, distance, observed = rows[agreement], distance[agreement], observed[agreement]
    nearest = np.full(len(parent), np.inf)
    np.minimum.at(nearest, rows, distance)
    local = distance <= nearest[rows] + spacing
    rows, distance, observed = rows[local], distance[local], observed[local]
    # Pick the highest nearby cell at the crest and the lowest at the toe.
    # Give the direction away from the mate priority on identical evidence.
    extreme = np.where(upper[rows], -observed, observed)
    order = np.lexsort((distance, cross_mate[rows], extreme, rows // 2))
    _, first = np.unique(rows[order] // 2, return_index=True)
    chosen = order[first]
    active = directions_rows[rows[chosen]]
    mapped = np.full(count, -1, dtype=np.intp)
    mapped[active] = chosen
    panel_rows = np.flatnonzero(_station_pairs(mapped >= 0).all(axis=1))
    pair = _station_pairs(np.arange(count))[panel_rows]
    chosen = mapped[pair]
    run, heights = distance[chosen], observed[chosen]
    offsets = beginning[rows[chosen]]
    start, end = origins[pair].copy(), origins[pair].copy()
    start[:, :, :2] += offsets[:, :, None] * directions[pair]
    end[:, :, :2] += run[:, :, None] * directions[pair]
    start[:, :, 2] += (heights - start[:, :, 2]) * offsets / run
    end[:, :, 2] = heights
    slope = abs(heights - origins[pair, 2]) / run
    return panel_rows, np.concatenate((start, end[:, ::-1]), axis=1), slope.mean(axis=1)


def _profile_surface(lines, ground, spacing, reach, barriers, building, require, check, *, enforce_wall_faces=False):
    """Join adjacent cross sections only over their surveyed-to-measured brackets."""
    triangles, polygons, rails, grades, measured = [], [], [], [], []
    used = 0
    for first in range(0, len(lines.spans), _SEGMENT_BATCH):
        check()
        edges = lines.spans[first:first + _SEGMENT_BATCH]
        delta = edges[:, 1] - edges[:, 0]
        length = np.linalg.norm(delta[:, :2], axis=1)
        # A wall or step segment still participates in surveyed intersections.
        # Projecting a measured station along its vertical grade can put the
        # ground of either side artificially high or low.
        rise = abs(delta[:, 2])
        supported_segment = rise <= _MAX_TRANSVERSE_RAIL_GRADE * length
        if enforce_wall_faces:
            supported_segment &= rise < np.maximum(_MIN_WALL_RISE_M, _WALL_FACE_GRADE * length - _XY_EPSILON)
        active = np.flatnonzero(supported_segment)
        if not len(active):
            continue
        edges, delta, length = edges[active], delta[active], length[active]
        direction = delta[:, :2] / length[:, None]
        tangents = np.repeat(direction, 2, axis=0)
        normals = tangents[:, [1, 0]] * [-1., 1.]
        stations = edges.reshape(-1, 3)
        require(used * 896 + len(stations) * 512)
        widths, z, along = _measured_anchors(
            stations, tangents, normals, ground, spacing, reach, lambda extra: require(used * 896 + extra))
        # Project nearby measured returns into the rotated section at the
        # corresponding breakline station, preserving the rail's along grade.
        rail_grade = np.repeat(delta[:, 2] / length, 4)
        z -= along * rail_grade
        origins = np.repeat(stations, 2, axis=0)
        across = np.repeat(normals, 2, axis=0) * np.tile([-1., 1.], len(stations))[:, None]
        survey_width, survey_z, parallel = _surveyed_anchors(origins, across, widths, z, reach, barriers, lines.spans)
        surveyed = np.isfinite(survey_width)
        profile_width = np.where(surveyed, survey_width, widths)
        profile_z = np.where(surveyed, survey_z, z)
        rise = abs(profile_z - origins[:, 2])
        supported = np.isfinite(profile_z) & (surveyed | (rise <= profile_width * _MAX_UNOBSERVED_GRADE
                                                          + _STACKED_Z_TOLERANCE_M))
        if not supported.any():
            continue
        anchors = origins.copy()
        anchors[supported, :2] += across[supported] * profile_width[supported, None]
        anchors[supported, 2] = profile_z[supported]
        # When both profiles share XY but different source heights, prefer
        # the branch with smaller departure from the same observations.
        scores = np.zeros(len(origins))
        scores[supported] = rise[supported] / profile_width[supported]
        side_valid = _station_pairs(supported)
        side_measured = _station_pairs(supported & ~surveyed)
        backed = side_measured.any(axis=1)
        evidence = np.where(backed[:, None], side_measured, side_valid)
        grade = (_station_pairs(scores) * evidence).sum(axis=1) / np.maximum(1, evidence.sum(axis=1))
        side_edges = np.repeat(edges, 2, axis=0)
        across_edges = _station_pairs(anchors)
        corners = np.concatenate((side_edges, across_edges[:, ::-1]), axis=1)
        mate_sides, mate_corners, mate_grade = _measured_mate_panels(
            origins, np.repeat(tangents, 2, axis=0), across, rail_grade, widths, z, survey_width, survey_z, parallel,
            ground, spacing, reach, barriers, building, lambda extra: require(used * 896 + extra))
        if enforce_wall_faces:
            wall_sides, wall_corners, wall_grade = _wall_extreme_panels(
                origins, np.repeat(tangents, 2, axis=0), across, rail_grade, ground, spacing, reach, barriers,
                lines.spans, lambda extra: require(used * 896 + extra))
            # Use one panel on the supported wall flank. Keep the ordinary
            # profile up to the opposite surveyed bank.
            corners[wall_sides] = wall_corners
            grade[wall_sides] = wall_grade
            backed[wall_sides] = True
            extra = ~np.isin(mate_sides, wall_sides)
            mate_sides, mate_corners, mate_grade = mate_sides[extra], mate_corners[extra], mate_grade[extra]
        source = np.r_[np.arange(len(corners)), mate_sides] // 2
        corners = np.concatenate((corners, mate_corners))
        grade = np.r_[grade, mate_grade]
        backed = np.r_[backed, np.ones(len(mate_sides), dtype=bool)]
        faces = corners[:, [[0, 1, 2], [0, 2, 3]], :].reshape(-1, 3, 3)
        valid = abs(_cross(faces[:, 1, :2] - faces[:, 0, :2], faces[:, 2, :2] - faces[:, 0, :2])) > _XY_EPSILON**2
        candidates = np.flatnonzero(valid)
        shapes = shapely.polygons(faces[candidates, :, :2])
        keep = _available_faces(shapes, barriers, building)
        selected = candidates[keep]
        if len(selected):
            panel = selected // 2
            triangles.append(faces[selected])
            polygons.append(shapes[keep])
            rails.append(lines.shapes[first + active[source[panel]]])
            grades.append(grade[panel])
            measured.append(backed[panel])
            used += len(selected)
    require(used * 896)
    if not used:
        return _ProfileSurface(np.empty((0, 3, 3)), np.empty(0, object), np.empty(0, object), np.empty(0))
    return _ProfileSurface(np.concatenate(triangles), np.concatenate(polygons), np.concatenate(rails),
                           np.concatenate(grades), measured=np.concatenate(measured), tie_distance=spacing * .5)


def _junction_faces(xy, edges):
    """Use consecutive surveyed arms only where every incident height agrees."""
    delta = edges[:, 1] - edges[:, 0]
    fraction = np.einsum("ij,ij->i", delta[:, :2], xy - edges[:, 0, :2])
    fraction /= np.einsum("ij,ij->i", delta[:, :2], delta[:, :2])
    height = edges[:, 0, 2] + np.clip(fraction, 0., 1.) * delta[:, 2]
    if np.ptp(height) > _STACKED_Z_TOLERANCE_M:
        return np.empty((0, 3, 3))
    ends = edges.reshape(-1, 3)
    delta = ends[:, :2] - xy
    reach = np.linalg.norm(delta, axis=1)
    forward = reach > _XY_EPSILON
    ends, delta, reach = ends[forward], delta[forward], reach[forward]
    axis = delta / reach[:, None]
    angle = np.arctan2(axis[:, 1], axis[:, 0])
    ordered = np.lexsort((reach, angle))
    ends, angle = ends[ordered], angle[ordered]
    # Duplicate rays can carry different longitudinal grades. The established
    # profile support can still resolve them from measurements on either side.
    separation = (np.roll(angle, -1) - angle) % (2. * np.pi)
    if len(ends) < 3 or (separation <= _XY_EPSILON).any():
        return np.empty((0, 3, 3))
    junction = np.r_[xy, height.min() + np.ptp(height) * .5]
    steep = abs(ends[:, 2] - junction[2]) > _MAX_TRANSVERSE_RAIL_GRADE * np.linalg.norm(ends[:, :2] - xy, axis=1)
    adjacent = (separation < np.pi - _XY_EPSILON) & ~steep & ~np.roll(steep, -1)
    roots = np.broadcast_to(junction, (int(adjacent.sum()), 3))
    return np.stack((roots, ends[adjacent], np.roll(ends, -1, axis=0)[adjacent]), axis=1)


def _terrain_agrees_with_sector(face, ground, station, reach, tree, building, require):
    """Check the local 9× terrain in this sector and along unobstructed sight lines."""
    root = face[0]
    a, b = face[1:] - root
    radius = min(reach, station + max(np.linalg.norm(a[:2]), np.linalg.norm(b[:2])))
    count = ground.tree.query_ball_point(root[:2], radius, return_length=True)
    if count < 3:
        return True
    require(int(count) * 384)
    measured = ground.xyz[ground.tree.query_ball_point(root[:2], radius)]
    offset = measured[:, :2] - root[:2]
    area = _cross(a[:2], b[:2])
    u, v = _cross(offset, b[:2]) / area, _cross(a[:2], offset) / area
    # Keep the same wedge, extending a station beyond the surveyed triangle.
    length = np.linalg.norm(offset, axis=1)
    beyond = length * (1. - 1. / np.maximum(1., u + v))
    inside = (u > _XY_EPSILON) & (v > _XY_EPSILON) & (beyond <= station + _XY_EPSILON)
    if inside.sum() < 3:
        return True
    measured, offset, u, v = measured[inside], offset[inside], u[inside], v[inside]
    # The sight lines begin just inside the wedge so a shared root does not
    # count as an obstruction from another sector.
    trim = np.minimum(.5, 2. * _XY_EPSILON / length[inside])
    rays = shapely.linestrings(np.stack((root[:2] + offset * trim[:, None], measured[:, :2]), axis=1))
    blocked, _ = tree.query(rays, predicate="intersects")
    visible = np.ones(len(measured), dtype=bool)
    visible[blocked] = False
    if building is not None:
        visible &= ~shapely.intersects(building, rays)
    observed = int(visible.sum())
    if observed < 3:
        return True
    residual = abs(measured[:, 2] - (root[2] + u * a[2] + v * b[2]))
    return 2 * np.count_nonzero(visible & (residual <= _JUNCTION_TERRAIN_TOLERANCE_M)) >= observed


def _junction_surface(lines, ground, station, reach, tree, building, require, check):
    """Support the apex when perpendicular profile rays diverge at a junction."""
    junctions = [lines.spans.reshape(-1, 3)[:, :2]]
    count = len(junctions[0])
    for left, right in _candidate_pairs(lines.shapes, "crosses", check):
        xy = shapely.get_coordinates(shapely.intersection(lines.shapes[left], lines.shapes[right]))
        if len(xy):
            count += len(xy)
            require(count * 128)
            junctions.append(xy)
    xy = np.unique(np.concatenate(junctions), axis=0)
    triangles, polygons = [], []
    used = rejected = 0
    for first in range(0, len(xy), _SEGMENT_BATCH):
        check()
        block = xy[first:first + _SEGMENT_BATCH]
        nodes, incident = tree.query(shapely.points(block), predicate="dwithin", distance=_XY_EPSILON)
        if not len(nodes):
            continue
        order = np.argsort(nodes, kind="stable")
        _, starts, counts = np.unique(nodes[order], return_index=True, return_counts=True)
        for start, size in zip(starts[counts > 1], counts[counts > 1], strict=True):
            rows = order[start:start + size]
            faces = _junction_faces(block[nodes[rows[0]]], lines.spans[incident[rows]])
            if len(faces):
                shapes = shapely.polygons(faces[:, :, :2])
                keep = _available_faces(shapes, tree, building)
                # Match the existing loft evidence threshold on each sector
                # independently. A measured disagreement cannot close a fan.
                for sector in np.flatnonzero(keep):
                    if not _terrain_agrees_with_sector(faces[sector], ground, station, reach, tree, building,
                                                       lambda extra: require(count * 128 + used * 896 + extra)):
                        keep[sector] = False
                        rejected += 1
                triangles.append(faces[keep])
                polygons.append(shapes[keep])
                used += int(keep.sum())
                require(count * 128 + used * 896)
    if not used:
        empty = _ProfileSurface(np.empty((0, 3, 3)), np.empty(0, object), np.empty(0, object), np.empty(0))
        return empty, rejected
    faces = np.concatenate(triangles)
    controls = shapely.linestrings(faces[:, [1, 0, 2], :2])
    return _ProfileSurface(faces, np.concatenate(polygons), controls, np.zeros(used)), rejected


def terrain_gradebreak_support(measured_xyz, breaklines, *, spacing_m, max_distance_m, buildings=(),
                               resources=None, check_cancel=None, enforce_wall_faces=False):
    """Build a reusable XY-to-Z sampler for missing terrain cells.

    Align each profile to its surveyed segment. Interpolate toward the next
    measured grid point or intervening surveyed vertex on that side.
    The caller retains measured cells and supplies fallback Z where this
    sampler returns NaN.
    """
    spacing, radius = float(spacing_m), float(max_distance_m)
    if not all(isfinite(value) and value > _XY_EPSILON for value in (spacing, radius)):
        raise ValueError("Gradebreak fill needs finite positive grid spacing and support distance.")
    measured = np.asarray(measured_xyz, dtype=float)
    if measured.ndim != 2 or measured.shape[1] != 3 or not np.isfinite(measured).all():
        raise ValueError("Gradebreak fill needs finite measured XYZ coordinates.")
    workers = 1 if resources is None else resources.cpu_workers
    base_bytes = len(measured) * 48

    def check():
        if check_cancel is not None:
            check_cancel()

    def require(extra):
        if resources is not None and base_bytes + extra > resources.memory_bytes:
            raise ValueError("Gradebreak gap interpolation exceeds the terrain RAM limit.")

    check()
    station = min(radius, spacing)
    lines = _station_lines(breaklines, station, None, resources, check)
    if enforce_wall_faces and lines.paths:
        from terrain_wall_constraints import orient_continuous_wall_constraints

        effective, adjusted = orient_continuous_wall_constraints(
            lines.paths, measured, spacing, profile_reach_m=radius, resources=resources, check_cancel=check)
        if adjusted:
            lines = _station_lines(effective, station, None, resources, check, prepared=True)
    base_bytes += 768 * len(lines.spans)
    require(0)
    building = shapely.union_all(buildings) if len(buildings) else None
    if building is not None:
        shapely.prepare(building)
    ground = _GroundNeighbors(measured, workers)
    tree = shapely.STRtree(lines.shapes)
    profiles = _profile_surface(lines, ground, spacing, radius, tree, building, require, check,
                                enforce_wall_faces=enforce_wall_faces)
    base_bytes += profiles.face_count * 896
    junctions, rejected = _junction_surface(lines, ground, station, radius, tree, building, require, check)

    def sample(query_xy):
        xy = np.asarray(query_xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("Gradebreak fill queries require XY coordinates.")
        result = np.full(len(xy), np.nan)
        for start in range(0, len(xy), _QUERY_BATCH):
            check()
            points = xy[start:start + _QUERY_BATCH]
            allowed = np.isfinite(points).all(axis=1)
            if building is not None:
                allowed &= ~shapely.intersects_xy(building, points[:, 0], points[:, 1])
            if not allowed.any() or not len(lines.spans):
                continue
            rows = np.flatnonzero(allowed)
            candidates = points[rows]
            values = np.full(len(rows), np.nan)
            exact, paths = tree.query(shapely.points(candidates), predicate="dwithin", distance=_XY_EPSILON)
            if len(exact):
                edges = lines.spans[paths]
                delta = edges[:, 1] - edges[:, 0]
                offsets = candidates[exact] - edges[:, 0, :2]
                share = np.einsum("ij,ij->i", offsets, delta[:, :2])
                share /= np.einsum("ij,ij->i", delta[:, :2], delta[:, :2])
                heights = edges[:, 0, 2] + np.clip(share, 0., 1.) * delta[:, 2]
                _assign_sections(values, exact, heights)
            profiles.sample(candidates, values)
            junctions.sample(candidates, values)
            values[np.isinf(values)] = np.nan
            result[start + rows] = values
        return result

    sample.rejected_junction_sectors = rejected
    return sample
