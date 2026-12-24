"""Fit contour runs while enforcing a narrow corridor on the source TIN."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
import shapely

from project_data import UNITS
from terrain_breakline_clearance import DEFAULT_BREAKLINE_CLEARANCE_M
from topo_tin import _XY_EPSILON


_FOOT = UNITS["foot"]
_FIT_SPACINGS_M = np.asarray([15., 10., 5., 2.25]) * _FOOT
_MAX_TURN = np.deg2rad(5.)
_XY_CORRIDOR_M = .25 * _FOOT
_MAX_VERTICAL_ERROR_M = .025 * _FOOT
_MAX_RUN_VERTICES = 125_000
_REFINEMENT_STEPS = 8
_MIN_SEGMENT_M = 1e-9
_FACE_TOLERANCE = 1e-10
_FACE_BATCH = 4_096


@dataclass(frozen=True)
class ContourSplineResult:
    paths: tuple
    smoothed_paths: int = 0
    preserved_paths: int = 0
    max_deviation_m: float = 0.


def _segments(xy):
    return np.stack((xy[:-1], xy[1:]), axis=1)


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _turns(xy, closed):
    directions = np.diff(xy, axis=0)
    if closed:
        first, second = directions, np.roll(directions, -1, axis=0)
    else:
        first, second = directions[:-1], directions[1:]
    return np.arctan2(np.abs(_cross(first, second)), (first * second).sum(axis=1))


class _Surface:
    """Validate the entire polyline against the actual supported TIN faces."""

    def __init__(self, mesh):
        faces = np.asarray(mesh.vertices)[mesh.triangles]
        origin = faces[:, 0]
        ab, ac = faces[:, 1] - origin, faces[:, 2] - origin
        area = _cross(ab[:, :2], ac[:, :2])
        valid = area != 0.
        self.origin, self.ab, self.ac = origin[valid], ab[valid], ac[valid]
        self.area = area[valid]
        self.tree = shapely.STRtree(shapely.polygons(faces[valid, :, :2]))

    def _weights(self, xy, faces):
        direction = xy - self.origin[faces, :2]
        b = _cross(direction, self.ac[faces, :2]) / self.area[faces]
        c = _cross(self.ab[faces, :2], direction) / self.area[faces]
        return np.column_stack((1. - b - c, b, c))

    def segment_deviations(self, segments, elevation, check):
        """Yield the worst vertical error per chord, including any coverage gap."""
        for offset in range(0, len(segments), _FACE_BATCH):
            check()
            block = segments[offset:offset + _FACE_BATCH]
            segment, face = self.tree.query(shapely.linestrings(block))
            begin = self._weights(block[segment, 0], face)
            finish = self._weights(block[segment, 1], face)
            change = finish - begin
            with np.errstate(divide="ignore", invalid="ignore"):
                events = (-_FACE_TOLERANCE - begin) / change
            low = np.maximum(0., np.where(change > 0., events, -np.inf).max(axis=1))
            high = np.minimum(1., np.where(change < 0., events, np.inf).min(axis=1))
            supported = (low <= high) & ((change != 0.) | (begin >= -_FACE_TOLERANCE)).all(axis=1)
            segment, face = segment[supported], face[supported]
            low, high = low[supported], high[supported]
            begin, change = begin[supported], change[supported]
            start, finish = np.full(len(block), np.inf), np.zeros(len(block))
            np.minimum.at(start, segment, low)
            np.maximum.at(finish, segment, high)
            # Intervals must join end-to-end. The segment offset resets the
            # cumulative maximum at each new segment without a Python walk.
            order = np.lexsort((low, segment))
            positions = segment[order]
            ends = np.maximum.accumulate(positions + high[order])
            gaps = (positions[1:] == positions[:-1]) & (
                positions[1:] + low[order[1:]] > ends[:-1] + _FACE_TOLERANCE)
            maximum = np.zeros(len(block))
            maximum[(start > _FACE_TOLERANCE) | (finish < 1. - _FACE_TOLERANCE)] = np.inf
            maximum[positions[1:][gaps]] = np.inf
            for end in (low, high):
                weights = begin + end[:, None] * change
                z = self.origin[face, 2] + weights[:, 1] * self.ab[face, 2] + weights[:, 2] * self.ac[face, 2]
                np.maximum.at(maximum, segment, np.abs(z - elevation))
            yield maximum

    def deviation(self, xy, elevation, limit, check):
        """Clip each segment to every incident triangle in parameter space."""
        maximum = 0.
        for errors in self.segment_deviations(_segments(xy), elevation, check):
            maximum = max(maximum, float(errors.max()))
            if maximum > limit:
                return None
        return maximum


class _Constraints:
    def __init__(self, mesh, breaklines, fixed_xyz, breakline_clearance_m, footprint=None):
        edges = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        edges, occurrences = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        exterior = shapely.linestrings(mesh.vertices[edges[occurrences == 1], :2])
        fixed = shapely.points(np.asarray(fixed_xyz)[:, :2]) if len(fixed_xyz) else []
        self.boundary = shapely.STRtree([*exterior, *fixed])
        paths = [_segments(np.asarray(path)[:, :2]) for path in breaklines if len(path) > 1]
        edges = np.concatenate(paths) if paths else np.empty((0, 2, 2))
        keep = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1) > _MIN_SEGMENT_M
        self.breaklines = shapely.STRtree(shapely.linestrings(edges[keep]))
        self.clearance = max(2. * _XY_EPSILON, breakline_clearance_m)
        self.footprint = None if footprint is None else footprint.buffer(2. * _XY_EPSILON)
        if self.footprint is not None:
            shapely.prepare(self.footprint)

    def locked(self, xy):
        return self.locked_segments(_segments(xy))

    def locked_segments(self, segments):
        edges = shapely.linestrings(segments)
        locked = (np.zeros(len(edges), dtype=bool) if self.footprint is None
                  else ~shapely.covers(self.footprint, edges))
        if len(self.boundary.geometries):
            rows = self.boundary.query(edges, predicate="dwithin", distance=2. * _XY_EPSILON)[0]
            locked[rows] = True
        if len(self.breaklines.geometries):
            rows = self.breaklines.query(edges, predicate="dwithin", distance=self.clearance)[0]
            locked[rows] = True
        return locked


def _split_footprint_path(path, boundary):
    """Insert exact stations where the existing contour enters or leaves the brush."""
    segments = _segments(path[:, :2])
    edges = shapely.linestrings(segments)
    rows = np.flatnonzero(shapely.intersects(boundary, edges))
    if not len(rows):
        return path
    xy, index = shapely.get_coordinates(shapely.intersection(edges[rows], boundary), return_index=True)
    edge = rows[index]
    vectors = segments[edge, 1] - segments[edge, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    station = np.einsum("ij,ij->i", xy - segments[edge, 0], vectors) / np.maximum(lengths, _MIN_SEGMENT_M)
    keep = (station > _XY_EPSILON) & (station < lengths - _XY_EPSILON)
    if not keep.any():
        return path
    edge, station, xy = edge[keep], station[keep], xy[keep]
    order = np.lexsort((station, edge))
    unique = np.r_[True, (np.diff(edge[order]) != 0) | (np.diff(station[order]) > _XY_EPSILON)]
    order = order[unique]
    added = np.column_stack((xy[order], path[edge[order], 2]))
    return np.insert(path, edge[order] + 1, added, axis=0)


def _sample_spline(spline, parameters, closed):
    for _ in range(_REFINEMENT_STEPS):
        xy = spline(parameters)
        sharp = np.flatnonzero(_turns(xy, closed) > _MAX_TURN)
        if not len(sharp):
            return xy
        segments = np.unique(np.r_[sharp, (sharp + 1) % (len(parameters) - 1)])
        if len(parameters) + len(segments) > _MAX_RUN_VERTICES:
            return None
        mid = .5 * (parameters[segments] + parameters[segments + 1])
        parameters = np.sort(np.r_[parameters, mid])
    return None


def _fit_run(path, surface, constraints, closed, limit, check):
    xy = path[:, :2]
    if len(xy) < 3 or np.max(_turns(xy, closed)) <= _MAX_TURN:
        return None
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if np.any(steps <= _MIN_SEGMENT_M):
        return None
    distance = np.r_[0., np.cumsum(steps)]
    length = distance[-1]
    original = shapely.LineString(xy)
    if not original.is_simple:
        return None
    corridor = original.buffer(_XY_CORRIDOR_M)
    # Spline controls sample the source at the requested spacing. The output
    # chords can be finer than these controls to resolve bends smoothly.
    for spacing in _FIT_SPACINGS_M:
        check()
        count = int(np.ceil(length / spacing))
        if count < (3 if closed else 2) or count * 4 > _MAX_RUN_VERTICES:
            continue
        stations = np.linspace(0., length, count + 1)
        controls = np.column_stack([np.interp(stations, distance, coordinate) for coordinate in xy.T])
        if closed:
            boundary = "periodic"
        else:
            boundary = ((1, (xy[1] - xy[0]) / steps[0]), (1, (xy[-1] - xy[-2]) / steps[-1]))
        spline = CubicSpline(stations, controls, bc_type=boundary, axis=0)
        candidate = _sample_spline(spline, np.linspace(0., length, count * 4 + 1), closed)
        if candidate is None:
            continue
        candidate[[0, -1]] = xy[[0, -1]]
        if ((np.linalg.norm(np.diff(candidate, axis=0), axis=1) <= _MIN_SEGMENT_M).any()
                or np.max(_turns(candidate, closed)) > _MAX_TURN):
            continue
        line = shapely.LineString(candidate)
        if (not line.is_simple or not corridor.covers(line)
                or not line.buffer(_XY_CORRIDOR_M).covers(original) or constraints.locked(candidate).any()):
            continue
        deviation = surface.deviation(candidate, path[0, 2], limit, check)
        if deviation is not None:
            return np.column_stack((candidate, np.full(len(candidate), path[0, 2]))), deviation
    return None


def _fit_path(path, constraints, fit):
    locked = constraints.locked(path[:, :2])
    closed = np.array_equal(path[0], path[-1])
    if not locked.any():
        return fit(path, closed)
    if locked.all():
        return None
    # Cut a closed path at a locked edge so none of its protected portions is
    # replaced by the seam of an open spline.
    if closed and not locked[0]:
        start = np.flatnonzero(locked)[0]
        path = np.r_[path[start:-1], path[:start + 1]]
        locked = np.roll(locked, -start)
    boundaries = np.r_[0, np.flatnonzero(locked[1:] != locked[:-1]) + 1, len(locked)]
    result, deviation, changed = [], 0., False
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        section = path[start:end + 1]
        adjusted = None if locked[start] else fit(section, False)
        segment, maximum = (section, 0.) if adjusted is None else adjusted
        result.append(segment[:-1])
        deviation = max(deviation, maximum)
        changed |= adjusted is not None
    if not changed:
        return None
    combined = np.concatenate((*result, path[-1:]))
    if shapely.LineString(combined[:, :2]).is_simple:
        return combined, deviation
    return None


def _near_level_peers(paths, corridor, check):
    # Same-level lines can meet at surveyed saddles. Keep close peers as
    # traced so two independent XY corridors cannot cross or swap components.
    groups = defaultdict(list)
    for index, path in enumerate(paths):
        if len(path) >= 2:
            groups[path[0, 2]].append(index)
    near_peer = set()
    for indices in groups.values():
        check()
        if len(indices) < 2:
            continue
        peers = [shapely.LineString(paths[index][:, :2]) for index in indices]
        tree = shapely.STRtree(peers)
        for row, peer in enumerate(peers):
            if len(tree.query(peer, predicate="dwithin", distance=2. * corridor)) > 1:
                near_peer.add(indices[row])
    return near_peer


def _straighten_run(path, surface, constraints, closed, corridor, limit, check):
    """Use longest available chords first and refine only rejected spans."""
    xy = path[:, :2]
    if len(xy) < 3:
        return None
    original = shapely.LineString(xy)
    if not original.is_simple:
        return None
    proposed = shapely.get_coordinates(shapely.simplify(original, corridor, preserve_topology=True))
    if len(proposed) >= len(xy) or not np.array_equal(proposed[[0, -1]], xy[[0, -1]]):
        return None
    indices = {tuple(point): row for row, point in enumerate(xy[:-1])}
    retained = np.asarray([*(indices[tuple(point)] for point in proposed[:-1]), len(xy) - 1])
    if (np.diff(retained) <= 0).any():
        return None
    spans = np.column_stack((retained[:-1], retained[1:]))
    spans = spans[(spans[:, 1] - spans[:, 0]) > 1]
    keep = np.ones(len(xy), dtype=bool)
    error = 0.
    for _ in range(4):
        check()
        if not len(spans):
            break
        first, last = spans.T
        endpoints = xy[spans]
        axes = endpoints[:, 1] - endpoints[:, 0]
        lengths2 = np.einsum("ij,ij->i", axes, axes)
        counts = last - first + 1
        owner = np.repeat(np.arange(len(spans)), counts)
        positions = np.arange(len(owner)) + np.repeat(first - (counts.cumsum() - counts), counts)
        offsets = xy[positions] - endpoints[owner, 0]
        lengths = lengths2[owner]
        fractions = np.divide(np.einsum("ij,ij->i", offsets, axes[owner]), lengths,
                              out=np.zeros(len(owner)), where=lengths > _MIN_SEGMENT_M**2)
        perpendicular = offsets - axes[owner] * np.clip(fractions, 0., 1.)[:, None]
        deflection = np.zeros(len(spans))
        np.maximum.at(deflection, owner, np.linalg.norm(perpendicular, axis=1))
        plausible = np.flatnonzero((deflection <= corridor) & (lengths2 > _MIN_SEGMENT_M**2))
        plausible = plausible[~constraints.locked_segments(endpoints[plausible])]
        accepted = np.zeros(len(spans), dtype=bool)
        if len(plausible):
            deviations = np.concatenate(tuple(surface.segment_deviations(endpoints[plausible], path[0, 2], check)))
            within = deviations <= limit
            accepted[plausible[within]] = True
            if within.any():
                error = max(error, float(deviations[within].max()))
                for a, b in spans[accepted]:
                    keep[a + 1:b] = False
        first, last = spans[~accepted].T
        middle = (first + last) // 2
        spans = np.column_stack((np.r_[first, middle], np.r_[middle, last]))
        spans = spans[(spans[:, 1] - spans[:, 0]) > 1]
    if keep.all():
        return None
    candidate = path[keep]
    line = shapely.LineString(candidate[:, :2])
    if line.is_simple and (not closed or line.is_ring):
        return candidate, error
    return None


def straighten_contour_paths(paths, mesh, interval_m, max_deflection_m, *, breaklines=(), fixed_xyz=(),
                             resources=None, check_cancel=None):
    """Simplify existing eligible contour paths with supported straight chords."""
    if not np.isfinite(interval_m) or interval_m <= 0.:
        raise ValueError("Contour interval must be finite and positive.")
    if not np.isfinite(max_deflection_m) or max_deflection_m <= 0.:
        raise ValueError("Contour straightening requires a positive horizontal distance.")
    paths = tuple(paths)
    needed = 768 * len(mesh.triangles)
    if (not len(mesh.triangles) or not paths or (resources is not None and needed > resources.memory_bytes // 4)):
        return ContourSplineResult(paths, preserved_paths=len(paths))

    def check():
        if check_cancel is not None:
            check_cancel()

    # Disjoint vertical error corridors also prevent different contours from
    # crossing. Same-level peers need their own planar clearance.
    limit = .5 * (1. - 1e-8) * interval_m
    near_peer = _near_level_peers(paths, max_deflection_m, check)
    surface = constraints = None
    result, fitted, maximum = list(paths), 0, 0.
    for index, path in enumerate(paths):
        check()
        if len(path) < 3 or index in near_peer:
            continue
        if surface is None:
            surface = _Surface(mesh)
            constraints = _Constraints(mesh, breaklines, fixed_xyz, 0.)
        adjusted = _fit_path(path, constraints, lambda section, closed: _straighten_run(
            section, surface, constraints, closed, max_deflection_m, limit, check))
        if adjusted is not None:
            result[index], deviation = adjusted
            maximum = max(maximum, deviation)
            fitted += 1
    return ContourSplineResult(tuple(result), fitted, len(paths) - fitted, maximum)


def smooth_contour_paths(paths, mesh, interval_m, *, breaklines=(), fixed_xyz=(),
                         breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, footprint=None, resources=None,
                         check_cancel=None):
    """Return tolerance-checked metric contour chords and preserve ineligible paths."""
    if not np.isfinite(interval_m) or interval_m <= 0.:
        raise ValueError("Contour interval must be finite and positive.")
    paths = tuple(paths)
    needed = 768 * len(mesh.triangles)
    if (not len(mesh.triangles) or not paths or (footprint is not None and footprint.is_empty)
            or (resources is not None and needed > resources.memory_bytes // 4)):
        return ContourSplineResult(paths, preserved_paths=len(paths))

    def check():
        if check_cancel is not None:
            check_cancel()

    near_peer = _near_level_peers(paths, _XY_CORRIDOR_M, check)

    surface = constraints = None
    boundary = None if footprint is None else footprint.boundary
    if footprint is not None:
        shapely.prepare(footprint)
        shapely.prepare(boundary)
    limit = min(_MAX_VERTICAL_ERROR_M, interval_m * .1)
    fitted_paths, fitted, maximum = list(paths), 0, 0.
    for index, path in enumerate(paths):
        check()
        if len(path) < 3 or index in near_peer:
            continue
        if footprint is not None:
            if not footprint.intersects(shapely.LineString(path[:, :2])):
                continue
            path = _split_footprint_path(path, boundary)
        if surface is None:
            surface = _Surface(mesh)
            constraints = _Constraints(mesh, breaklines, fixed_xyz, breakline_clearance_m, footprint)
        result = _fit_path(path, constraints,
                           lambda run, closed: _fit_run(run, surface, constraints, closed, limit, check))
        if result is not None:
            fitted_paths[index], deviation = result
            maximum = max(maximum, deviation)
            fitted += 1
    return ContourSplineResult(tuple(fitted_paths), fitted, len(paths) - fitted, maximum)
