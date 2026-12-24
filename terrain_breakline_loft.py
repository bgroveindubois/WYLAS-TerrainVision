"""Bridge nearby surveyed 3D breaklines within a painted terrain region."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import shapely

from terrain_brush import brush_mask
from topo_tin import _XY_EPSILON, _densify


DEFAULT_LOFT_MAX_SPAN_M = 15. * .3048
_MAX_DIRECTION_CHANGE = np.cos(np.deg2rad(30.))
_STACKED_Z_TOLERANCE_M = .001
_MAX_UNOBSERVED_GRADE = 1.5
_QUERY_BATCH = 128
_POINT_BATCH = 65_536


@dataclass(frozen=True)
class BreaklineLoftResult:
    samples: np.ndarray
    coverage: object
    constraints: tuple
    band_count: int = 0
    resolved_crossings: int = 0
    ambiguous_crossings: int = 0


@dataclass(frozen=True)
class BreaklineCrossingResult:
    constraints: tuple
    resolved_crossings: int = 0
    ambiguous_crossings: int = 0


@dataclass(frozen=True)
class _Lines:
    paths: tuple
    spans: np.ndarray
    owners: np.ndarray
    stations: np.ndarray
    shapes: np.ndarray


def _no_points():
    return np.empty((0, 3), dtype=float)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _require_memory(resources, required):
    if resources is not None and required > resources.memory_bytes:
        raise ValueError("Breakline bridging exceeds the terrain RAM limit. Use a smaller painted area or a larger RAM limit.")


def _station_lines(breaklines, spacing, region, resources, check, *, prepared=False):
    # Densify the original rails at their actual survey intervals. Retain the
    # rail vertices even when one segment has less than a complete interval.
    def cancelled():
        check()
        return False

    budget = np.iinfo(np.intp).max if resources is None else resources.memory_bytes // 384
    paths = breaklines if prepared else tuple(_densify(breaklines, spacing, cancelled, budget, fixed_interval=True))
    if not paths:
        return _Lines(paths, np.empty((0, 2, 3)), np.empty(0, int), np.empty(0, int), np.empty(0, object))
    sizes = np.array([len(path) - 1 for path in paths], dtype=np.intp)
    spans = np.concatenate([np.stack((path[:-1], path[1:]), axis=1) for path in paths])
    lengths = np.linalg.norm(spans[:, 1, :2] - spans[:, 0, :2], axis=1)
    active = lengths > _XY_EPSILON
    if region is not None:
        min_x, min_y, max_x, max_y = region.bounds
        lower, upper = spans[:, :, :2].min(axis=1), spans[:, :, :2].max(axis=1)
        active &= (lower <= [max_x, max_y]).all(axis=1) & (upper >= [min_x, min_y]).all(axis=1)
    owners = np.repeat(np.arange(len(paths)), sizes)[active]
    stations = (np.arange(len(spans)) - np.repeat(np.cumsum(sizes) - sizes, sizes))[active]
    spans = spans[active]
    shapes = shapely.linestrings(spans[:, :, :2])
    return _Lines(paths, spans, owners, stations, shapes)


def _candidate_pairs(shapes, predicate, check, *, distance=None):
    tree = shapely.STRtree(shapes)
    batch = min(_QUERY_BATCH, max(1, _POINT_BATCH // max(1, len(shapes))))
    for first in range(0, len(shapes), batch):
        check()
        left, right = tree.query(shapes[first:first + batch], predicate=predicate, distance=distance)
        left += first
        single = left < right
        yield left[single], right[single]


def _line_z(span, xy, *, clamp=False):
    delta = span[1] - span[0]
    fraction = (xy - span[0, :2]) @ delta[:2] / (delta[:2] @ delta[:2])
    if clamp:
        fraction = np.clip(fraction, 0., 1.)
    return span[0, 2] + fraction * delta[2]


class _GroundSupport:
    def __init__(self, xyz, mesh, region, resources, check, provisional_spacing=None):
        self.points = xyz[brush_mask(xyz, region, check_cancel=check)]
        required = 160 * len(self.points)
        _require_memory(resources, required)
        self.points_tree = cKDTree(self.points[:, :2])
        faces, locations = [], []
        if mesh is not None:
            vertices = brush_mask(mesh.vertices, region, check_cancel=check)
            count = 0
            for start in range(0, len(mesh.triangles), _POINT_BATCH):
                check()
                block = mesh.triangles[start:start + _POINT_BATCH]
                used = block[vertices[block].any(axis=1)]
                if len(used):
                    count += len(used)
                    _require_memory(resources, required + 112 * count)
                    faces.append(used)
                    locations.append(mesh.vertices[used].mean(axis=1))
        self.faces = np.concatenate(faces) if faces else np.empty((0, 3), dtype=np.intp)
        self.centers = np.concatenate(locations) if locations else _no_points()
        self.face_tree = cKDTree(self.centers[:, :2])
        self.provisional_spacing = provisional_spacing
        self.resources = resources
        self.check = check

    def points_near(self, xy, radius):
        rows = self.points_tree.query_ball_point(xy, radius)
        return self.points[np.asarray(rows, dtype=np.intp)]

    def connected_centers(self, xy, radius):
        rows = np.asarray(self.face_tree.query_ball_point(xy, radius), dtype=np.intp)
        if not len(rows):
            if self.provisional_spacing is None:
                return None
            return self._provisional_faces(xy, radius)
        return self._connected_group(self.faces[rows], self.centers[rows])

    def _provisional_faces(self, xy, radius):
        from terrain_site_tin import _candidate_support, _lowest_vertices, _triangulate

        self.check()
        rows = self.points_near(xy, radius)
        _require_memory(self.resources, 160 * len(self.points) + 640 * len(rows))
        vertices = _lowest_vertices(rows)
        if len(vertices) < 3:
            return None
        try:
            triangulated = _triangulate(vertices[:, :2])
        except ValueError:
            return None
        spacing = self.provisional_spacing
        faces = triangulated.simplices
        supported = _candidate_support(vertices[:, :2], faces, (), spacing, 2.75 * spacing)
        faces = faces[supported]
        if not len(faces):
            return None
        return self._connected_group(faces, vertices[faces].mean(axis=1))

    @staticmethod
    def _connected_group(faces, centers):
        _, vertices = np.unique(faces, return_inverse=True)
        # A bipartite face/vertex graph gives connected ground observations
        # without permitting disconnected faces to vote as one surface.
        face_rows = np.repeat(np.arange(len(faces)), 3)
        neighbors = vertices.ravel() + len(faces)
        size = int(neighbors.max()) + 1
        graph = csr_matrix((np.ones(len(face_rows), dtype=bool), (face_rows, neighbors)), shape=(size, size))
        _, components = connected_components(graph, directed=False)
        labels = components[:len(faces)]
        sizes = np.bincount(labels)
        biggest = np.flatnonzero(sizes == sizes.max())
        return centers[labels == biggest[0]] if len(biggest) == 1 else _no_points()


def _majority(observations, left, right, tolerance):
    if not len(observations):
        return 0
    query, measured = observations[:, :2], observations[:, 2]
    left_error, right_error = abs(_line_z(left, query) - measured), abs(_line_z(right, query) - measured)
    left_support = np.count_nonzero((left_error <= tolerance) & (left_error + .005 < right_error))
    right_support = np.count_nonzero((right_error <= tolerance) & (right_error + .005 < left_error))
    if max(left_support, right_support) * 2 <= len(observations):
        return 0
    return int(np.sign(left_support - right_support))


def _crossing_winner(left, right, xy, support, radius):
    gap = abs(_line_z(left, xy, clamp=True) - _line_z(right, xy, clamp=True))
    tolerance = min(.30, max(.025, gap * .20))
    faces = support.connected_centers(xy, radius)
    observations = support.points_near(xy, radius) if faces is None else faces
    return _majority(observations, left, right, tolerance)


def _crossing_position(left, right, geometry):
    xy = shapely.get_coordinates(geometry)
    if not len(xy):
        return None
    difference = abs(_line_z(left, xy, clamp=True) - _line_z(right, xy, clamp=True))
    if difference.max() <= _STACKED_Z_TOLERANCE_M:
        return None
    # Classify an overlapping XY interval at its center when the elevations
    # remain separated there, otherwise at the most separated endpoint.
    center = xy.mean(axis=0)
    if abs(_line_z(left, center, clamp=True) - _line_z(right, center, clamp=True)) > _STACKED_Z_TOLERANCE_M:
        return center
    return xy[difference.argmax()]


def _crossing_contacts(lines, footprint, resources, check):
    contacts_found = []
    for left, right in _candidate_pairs(lines.shapes, "intersects", check):
        same_neighbor = ((lines.owners[left] == lines.owners[right])
                         & (lines.stations[right] - lines.stations[left] == 1))
        left, right = left[~same_neighbor], right[~same_neighbor]
        if not len(left):
            continue
        contacts = shapely.intersection(lines.shapes[left], lines.shapes[right])
        if footprint is not None:
            selected = shapely.intersects(footprint, contacts)
            left, right, contacts = left[selected], right[selected], contacts[selected]
        for first, second, location in zip(left, right, contacts, strict=True):
            a, b = lines.spans[first], lines.spans[second]
            xy = _crossing_position(a, b, location)
            if xy is not None:
                contacts_found.append((first, second, xy))
                _require_memory(resources, 192 * len(contacts_found))
    return contacts_found


def _crossing_key(lines, first, second, xy):
    owners = (int(lines.owners[first]), int(lines.owners[second]))
    branches = (int(lines.stations[first]), int(lines.stations[second])) if owners[0] == owners[1] else ()
    return owners, branches, *np.rint(xy / _XY_EPSILON).astype(np.int64)


def _crest_crossings(lines, contacts, crest_spans, check):
    """Give an established wall crest priority over a lower branch in plan."""
    ranked = {}
    for first, second, xy in contacts:
        check()
        if not (crest_spans[first] or crest_spans[second]):
            continue
        left, right = (_line_z(lines.spans[row], xy, clamp=True) for row in (first, second))
        if crest_spans[first] and left > right + _STACKED_Z_TOLERANCE_M:
            elevation, winner = left, 1
        elif crest_spans[second] and right > left + _STACKED_Z_TOLERANCE_M:
            elevation, winner = right, -1
        else:
            continue
        key = _crossing_key(lines, first, second, xy)
        if key not in ranked or elevation > ranked[key][0]:
            ranked[key] = elevation, winner
    return {key: winner for key, (_, winner) in ranked.items()}


def _resolve_crossings(lines, contacts, support, radius, check, *, crest_spans=None):
    blocked = np.zeros(len(lines.spans), dtype=bool)
    outcomes = {}
    priority = {} if crest_spans is None else _crest_crossings(lines, contacts, crest_spans, check)
    for first, second, xy in contacts:
        check()
        key = _crossing_key(lines, first, second, xy)
        if key not in outcomes:
            winner = priority.get(key)
            if winner is None:
                a, b = lines.spans[first], lines.spans[second]
                winner = _crossing_winner(a, b, xy, support, radius)
            outcomes[key] = xy, winner
        _, winner = outcomes[key]
        blocked[first] |= winner <= 0
        blocked[second] |= winner >= 0
    return blocked, tuple(outcomes.values())


def _vertical_constraints(paths, footprint):
    stations, locations = {}, set()
    for owner, path in enumerate(paths):
        delta = np.diff(path, axis=0)
        vertical = np.flatnonzero((np.linalg.norm(delta[:, :2], axis=1) <= _XY_EPSILON)
                                  & (abs(delta[:, 2]) > _STACKED_Z_TOLERANCE_M))
        if footprint is not None:
            xy = path[vertical, :2]
            vertical = vertical[shapely.intersects_xy(footprint, xy[:, 0], xy[:, 1])]
        if len(vertical):
            stations[owner] = vertical.tolist()
            locations.update(map(tuple, np.rint(path[vertical, :2] / _XY_EPSILON).astype(np.int64)))
    return stations, locations


def _effective_constraints(lines, blocked, vertical):
    removed = {}
    for owner, stations in vertical.items():
        removed[owner] = list(stations)
    for owner, station in zip(lines.owners[blocked], lines.stations[blocked], strict=True):
        removed.setdefault(owner, []).append(station)
    result = []
    for owner, path in enumerate(lines.paths):
        if owner not in removed:
            result.append(path)
            continue
        cursor = 0
        for station in sorted(set(removed[owner])):
            if station > cursor:
                result.append(path[cursor:station + 1])
            cursor = station + 1
        if len(path) - cursor > 1:
            result.append(path[cursor:])
    return tuple(result)


def _crossing_counts(crossings, vertical_locations):
    accounted = {tuple(np.rint(xy / _XY_EPSILON).astype(np.int64)) for xy, _ in crossings}
    winners = sum(bool(winner) for _, winner in crossings)
    unproven = len(crossings) - winners + len(vertical_locations - accounted)
    return winners, unproven


def resolve_tin_breakline_crossings(ground_xyz, breaklines, *, station_spacing_m, mesh=None, footprint=None,
                                    prepared=False, support_radius_m=None, provisional_face_spacing_m=None,
                                    resources=None, check_cancel=None, crest_segments=None):
    """Select one supported branch at stacked XY constraints for an ordinary TIN."""
    spacing = float(station_spacing_m)
    radius = spacing * 1.5 if support_radius_m is None else float(support_radius_m)
    if not all(isfinite(value) and value > _XY_EPSILON for value in (spacing, radius)):
        raise ValueError("Breakline station spacing and crossing support radius must be finite positive distances.")
    provisional = None if provisional_face_spacing_m is None else float(provisional_face_spacing_m)
    if provisional is not None and (not isfinite(provisional) or provisional <= _XY_EPSILON):
        raise ValueError("Provisional face spacing must be a finite positive distance.")
    original = tuple(np.asarray(path, dtype=float) for path in breaklines if len(path) >= 2)
    crest_spans = None
    if crest_segments is not None:
        flags = tuple(np.asarray(rows, dtype=bool) for rows in crest_segments)
        sizes = [len(path) - 1 for path in original]
        if not prepared or tuple(row.shape for row in flags) != tuple((size,) for size in sizes):
            raise ValueError("Wall crest flags must identify the segments of the prepared TIN breaklines.")

    def check():
        if check_cancel is not None:
            check_cancel()

    check()
    if not len(original) or (footprint is not None and footprint.is_empty):
        return BreaklineCrossingResult(original)
    lines = _station_lines(original, spacing, footprint, resources, check, prepared=prepared)
    if crest_segments is not None:
        offsets = np.r_[0, np.cumsum(sizes)]
        crest_spans = np.concatenate(flags)[offsets[lines.owners] + lines.stations]
    vertical, vertical_locations = _vertical_constraints(lines.paths, footprint)
    contacts = _crossing_contacts(lines, footprint, resources, check)
    if not contacts and not vertical:
        return BreaklineCrossingResult(original)
    if contacts:
        locations = shapely.points([xy for _, _, xy in contacts])
        local = shapely.union_all(shapely.buffer(locations, radius + _XY_EPSILON))
        xyz = np.asarray(ground_xyz, dtype=float).reshape(-1, 3)
        support = _GroundSupport(xyz, mesh, local, resources, check, provisional_spacing=provisional)
        blocked, crossings = _resolve_crossings(lines, contacts, support, radius, check, crest_spans=crest_spans)
    else:
        blocked, crossings = np.zeros(len(lines.spans), dtype=bool), ()
    winners, unproven = _crossing_counts(crossings, vertical_locations)
    return BreaklineCrossingResult(_effective_constraints(lines, blocked, vertical), winners, unproven)


def _band(a, b, max_span):
    delta_a, delta_b = a[1] - a[0], b[1] - b[0]
    direction_a = delta_a[:2] / np.linalg.norm(delta_a[:2])
    direction_b = delta_b[:2] / np.linalg.norm(delta_b[:2])
    agreement = direction_a @ direction_b
    if abs(agreement) < _MAX_DIRECTION_CHANGE:
        return None
    if agreement < 0.:
        b = b[::-1]
        direction_b = -direction_b
    axis = direction_a + direction_b
    axis /= np.linalg.norm(axis)
    origin = a[0, :2]
    station_a, station_b = (a[:, :2] - origin) @ axis, (b[:, :2] - origin) @ axis
    first, last = max(station_a[0], station_b[0]), min(station_a[1], station_b[1])
    if last - first <= _XY_EPSILON:
        return None

    def across(points, stations):
        share = (np.asarray([first, last]) - stations[0]) / (stations[1] - stations[0])
        return points[0] + share[:, None] * (points[1] - points[0])

    edge_a, edge_b = across(a, station_a), across(b, station_b)
    offsets = edge_b[:, :2] - edge_a[:, :2]
    width = _cross(axis, offsets)
    if ((np.abs(width) <= _XY_EPSILON).any() or width[0] * width[1] <= 0.
            or np.max(np.abs(width)) > max_span + _XY_EPSILON):
        return None
    corners = np.concatenate((edge_a, edge_b[::-1]))
    grade = abs(edge_a[:, 2] - edge_b[:, 2]) / abs(width)
    return corners, float(abs(width).mean()), float(grade.max())


def _band_z(corners, xy):
    heights = np.full(len(xy), np.nan)
    for triangle in (corners[[0, 1, 2]], corners[[0, 2, 3]]):
        origin = triangle[0]
        left, right = triangle[1:] - origin
        area = _cross(left[:2], right[:2])
        if abs(area) <= _XY_EPSILON**2:
            continue
        offset = xy - origin[:2]
        u, v = _cross(offset, right[:2]) / area, _cross(left[:2], offset) / area
        inside = (u >= -_XY_EPSILON) & (v >= -_XY_EPSILON) & (u + v <= 1. + _XY_EPSILON)
        heights[inside] = origin[2] + u[inside] * left[2] + v[inside] * right[2]
    return heights


def _consistent_grade(corners, polygon, grade, support, radius):
    center = np.asarray(polygon.centroid.coords[0])
    measured = support.points_near(center, radius)
    heights = _band_z(corners, measured[:, :2])
    close = np.isfinite(heights) & shapely.contains_xy(polygon, measured[:, 0], measured[:, 1])
    if close.sum() < 3:
        return grade <= _MAX_UNOBSERVED_GRADE
    difference = abs(measured[close, 2] - heights[close])
    return np.count_nonzero(difference <= .15) * 2 >= len(difference)


def _strips(lines, footprint, blocked, contested, support, max_span, resources, check):
    tree = shapely.STRtree(lines.shapes)
    strips = []
    for left, right in _candidate_pairs(lines.shapes, "dwithin", check, distance=max_span):
        available = ~blocked[left] & ~blocked[right] & (lines.owners[left] != lines.owners[right])
        for a, b in zip(left[available], right[available], strict=True):
            strip = _band(lines.spans[a], lines.spans[b], max_span)
            if strip is None:
                continue
            corners, width, grade = strip
            polygon = shapely.Polygon(corners[:, :2])
            if not polygon.is_valid or not polygon.intersects(footprint):
                continue
            if contested is not None and polygon.intersects(contested):
                continue
            others = tree.query(polygon, predicate="intersects")
            others = others[(others != a) & (others != b)]
            if shapely.relate_pattern(polygon, lines.shapes[others], "T********").any():
                continue
            if not _consistent_grade(corners, polygon, grade, support, max_span * 1.5):
                continue
            target = polygon.intersection(footprint)
            if target.area > _XY_EPSILON**2:
                strips.append((width, a, b, corners, target))
                _require_memory(resources, len(strips) * 1_024)
    return sorted(strips, key=lambda strip: strip[:3])


def _band_samples(corners, region, spacing, resources, check):
    from terrain_site_tin import _grid_blocks

    pieces = []
    size = 0
    for cells in _grid_blocks(region, spacing, check):
        xy = (cells + .5) * spacing
        inside = shapely.contains_xy(region, xy[:, 0], xy[:, 1])
        if inside.any():
            piece = xy[inside]
            pieces.append(piece)
            size += len(piece)
            _require_memory(resources, size * 128)
    if pieces:
        xy = np.concatenate(pieces)
    else:
        # A valid narrow band or small brush still adds genuine interpolated
        # ground even when the normal station grid misses its interior.
        xy = np.asarray(region.representative_point().coords)
    elevations = _band_z(corners, xy)
    finite = np.isfinite(elevations)
    return np.column_stack((xy[finite], elevations[finite]))


def build_breakline_loft(ground_xyz, mesh, breaklines, footprint, *, station_spacing_m, sample_spacing_m=None,
                         max_span_m=DEFAULT_LOFT_MAX_SPAN_M, prepared=False,
                         resources=None, check_cancel=None, progress=None):
    """Return only supported metric loft ground and effective TIN constraints."""
    spacing, span = float(station_spacing_m), float(max_span_m)
    sample_spacing = spacing if sample_spacing_m is None else float(sample_spacing_m)
    if not all(isfinite(value) and value > _XY_EPSILON for value in (spacing, sample_spacing, span)):
        raise ValueError("Breakline station spacing, sample spacing and bridge width must be finite positive distances.")
    xyz = np.asarray(ground_xyz, dtype=float).reshape(-1, 3)
    original = tuple(np.asarray(path, dtype=float) for path in breaklines if len(path) >= 2)
    empty = shapely.Polygon()
    if not len(original) or footprint.is_empty:
        return BreaklineLoftResult(_no_points(), empty, original)

    def check():
        if check_cancel is not None:
            check_cancel()

    check()
    if progress is not None:
        progress(.05, "Locating surveyed rails around the painted terrain")
    region = footprint.buffer(span)
    lines = _station_lines(original, spacing, region, resources, check, prepared=prepared)
    vertical, vertical_locations = _vertical_constraints(lines.paths, footprint)
    if not len(lines.spans):
        if vertical:
            constraints = _effective_constraints(lines, np.empty(0, dtype=bool), vertical)
            return BreaklineLoftResult(_no_points(), empty, constraints, ambiguous_crossings=len(vertical_locations))
        return BreaklineLoftResult(_no_points(), empty, original)
    support = _GroundSupport(xyz, mesh, region, resources, check)
    radius = min(span, spacing * 1.5)
    contacts = _crossing_contacts(lines, footprint, resources, check)
    blocked, crossings = _resolve_crossings(lines, contacts, support, radius, check)
    constraints = _effective_constraints(lines, blocked, vertical)
    winners, unproven = _crossing_counts(crossings, vertical_locations)
    contested = (shapely.union_all(shapely.buffer(shapely.points([xy for xy, _ in crossings]), spacing / 2.))
                 if crossings else None)
    if progress is not None:
        progress(.45, "Finding compatible adjacent surveyed rails")
    strips = _strips(lines, footprint, blocked, contested, support, span, resources, check)
    if not strips:
        return BreaklineLoftResult(_no_points(), empty, constraints, 0, winners, unproven)

    regions = [strip[-1] for strip in strips]
    tree = shapely.STRtree(regions)
    accepted = np.zeros(len(strips), dtype=bool)
    pieces = []
    size = 0
    for row, (_, _, _, corners, region) in enumerate(strips):
        check()
        neighbors = tree.query(region, predicate="intersects")
        earlier = neighbors[accepted[neighbors]]
        if len(earlier) and (shapely.area(shapely.intersection(region, tree.geometries[earlier])) > _XY_EPSILON**2).any():
            continue
        samples = _band_samples(corners, region, sample_spacing, resources, check)
        if len(samples):
            accepted[row] = True
            pieces.append(samples)
            size += len(samples)
            _require_memory(resources, 128 * size + 1_024 * len(strips))
    samples = np.concatenate(pieces) if pieces else _no_points()
    coverage = shapely.union_all(tree.geometries[accepted]) if accepted.any() else empty
    if progress is not None:
        progress(.95, "Staged interpolated ground between surveyed rails")
    return BreaklineLoftResult(samples, coverage, constraints, int(accepted.sum()), winners, unproven)
