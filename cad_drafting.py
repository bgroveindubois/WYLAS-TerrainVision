"""Geometry and command state for manual CAD drafting in uniform linear units."""

from dataclasses import dataclass
from math import acos, atan2, ceil, pi

import numpy as np

from cad_cogo import bearing_distance_point, non_tangent_curve, tangent_curve


def _samples(center, first, second, start, end, sweep):
    radius = np.linalg.norm(start - center)
    step = min(pi / 30, 2 * acos(max(-1., 1 - .003 / radius)))
    count = min(1440, max(2, ceil(abs(sweep) / max(step, 1e-6))))
    angle = np.linspace(0, sweep, count + 1)
    path = center + radius * (np.cos(angle)[:, None] * first + np.sin(angle)[:, None] * second)
    path[0], path[-1] = start, end
    return path


def _three_point_arc(start, middle, end):
    start, middle, end = (np.asarray(value, dtype=float) for value in (start, middle, end))
    u, v = middle - start, end - start
    normal = np.cross(u, v)
    magnitude = np.linalg.norm(normal)
    if magnitude <= max(1e-12, np.linalg.norm(u) * np.linalg.norm(v) * 1e-7):
        raise ValueError("Choose three distinct arc points with a visible change of direction.")
    center = start + (np.dot(u, u) * np.cross(v, normal) + np.dot(v, v) * np.cross(normal, u)) / (2 * magnitude**2)
    radial = start - center
    first = radial / np.linalg.norm(radial)
    second = np.cross(normal / magnitude, first)

    def bearing(point):
        offset = point - center
        return atan2(np.dot(offset, second), np.dot(offset, first)) % (2 * pi)

    turn, finish = bearing(middle), bearing(end)
    if turn >= finish:
        second = -second
        turn, finish = bearing(middle), bearing(end)
    left = _samples(center, first, second, start, middle, turn)
    right = _samples(center, (middle - center) / np.linalg.norm(radial),
                     -np.sin(turn) * first + np.cos(turn) * second, middle, end, finish - turn)
    tangent = -np.sin(finish) * first + np.cos(finish) * second
    return np.vstack((left, right[1:])), tangent


def arc_through(start, middle, end):
    """Sample the circular arc through three ordered, coplanar XYZ positions."""
    return _three_point_arc(start, middle, end)[0]


def _arc_tangent(start, end, tangent):
    chord = end - start
    tangent = tangent / np.linalg.norm(tangent)
    across = chord - np.dot(chord, tangent) * tangent
    height = np.linalg.norm(across)
    if height <= max(1e-8, np.linalg.norm(chord) * 1e-7):
        raise ValueError("The end lies on the tangent. Choose a curved endpoint or use S for a second point.")
    center = start + across / height * (np.dot(chord, chord) / (2 * height))
    radial = (start - center) / np.linalg.norm(start - center)
    final = end - center
    turn = atan2(np.dot(final, tangent), np.dot(final, radial)) % (2 * pi)
    half = turn / 2
    middle_basis = np.cos(half) * radial + np.sin(half) * tangent
    middle = center + np.linalg.norm(start - center) * middle_basis
    left = _samples(center, radial, tangent, start, middle, half)
    right = _samples(center, middle_basis, -np.sin(half) * radial + np.cos(half) * tangent, middle, end, half)
    end_tangent = -np.sin(turn) * radial + np.cos(turn) * tangent
    return np.vstack((left, right[1:])), middle, end_tangent


@dataclass
class Segment:
    path: np.ndarray
    tangent: np.ndarray
    midpoint: np.ndarray | None = None
    measured_midpoint: bool = False


class PolylineCommand:
    def __init__(self, standalone_arc=False, *, initial_tangent=None):
        self.standalone_arc = standalone_arc
        self.mode = "second" if standalone_arc else "line"
        self.start = None
        self.second = None
        self.segments = []
        self.closed = False
        self._initial_tangent = None
        if initial_tangent is not None:
            tangent = np.asarray(initial_tangent, dtype=float)
            if tangent.shape != (3,) or not np.isfinite(tangent).all() or np.linalg.norm(tangent) <= 1e-12:
                raise ValueError("Continue from a finite, nonzero incoming tangent.")
            self._initial_tangent = tangent.copy()

    @property
    def current_vertex(self):
        return self.segments[-1].path[-1] if self.segments else self.start

    @property
    def last_tangent(self):
        return self.segments[-1].tangent if self.segments else self._initial_tangent

    @property
    def prompt(self):
        if self.start is None:
            return "Pick the start point or enter coordinates."
        if self.mode == "second":
            return "Pick the arc end point." if self.second is not None else "Pick a second point on the arc."
        if self.mode == "arc":
            return "Pick a tangent arc endpoint or enter S for a second point. L returns to line."
        return "Pick the next vertex. BD for bearing and distance, TC or NTC for a curve, A for arc, U to undo, C to close, or Enter to finish."

    def option(self, key):
        if key == "A" and not self.standalone_arc:
            self.mode = "arc" if self.last_tangent is not None else "second"
            self.second = None
        elif key == "S" and self.mode != "line":
            self.mode, self.second = "second", None
        elif key == "L" and not self.standalone_arc:
            self.mode, self.second = "line", None
        elif key == "U":
            if self.second is not None:
                self.second = None
            elif self.segments:
                self.segments.pop()
                if self.last_tangent is None and self.mode == "arc":
                    self.mode = "second"
            else:
                self.start = None
        else:
            raise ValueError("That option is unavailable in the current command.")

    def add(self, xyz):
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Enter finite easting, northing and elevation.")
        if self.start is None:
            self.start = point
            return False
        start = self.current_vertex
        if np.linalg.norm(point - start) < 1e-8:
            raise ValueError("Pick a point distinct from the current vertex.")
        if self.mode == "second":
            if self.second is None:
                self.second = point
                return False
            path, tangent = _three_point_arc(start, self.second, point)
            self.segments.append(Segment(path, tangent, self.second, True))
            self.second = None
            if not self.standalone_arc:
                self.mode = "arc"
        elif self.mode == "arc" and self.last_tangent is not None:
            path, middle, tangent = _arc_tangent(start, point, self.last_tangent)
            self.segments.append(Segment(path, tangent, middle))
        else:
            self.segments.append(Segment(np.vstack((start, point)), point - start))
        return self.standalone_arc

    def _cogo_start(self):
        if self.current_vertex is None:
            raise ValueError("Pick or enter the polyline start before adding a bearing-distance segment or curve.")
        if self.second is not None:
            raise ValueError("Complete or undo the pending second arc point before entering another segment.")
        return self.current_vertex

    def add_bearing_distance(self, azimuth_deg, distance_m, *, grade=0.):
        """Add a straight line from the active vertex using a metric horizontal distance."""
        start = self._cogo_start()
        if self.standalone_arc:
            raise ValueError("Use the polyline command to add a straight bearing-distance segment.")
        point = bearing_distance_point(start, azimuth_deg, distance_m, grade=grade)
        if np.linalg.norm(point - start) < 1e-8:
            raise ValueError("The bearing and distance must reach a distinct point.")
        self.segments.append(Segment(np.vstack((start, point)), point - start))
        self.mode = "line"
        return False

    def add_tangent_curve(self, radius_m, arc_length_m, side, *, grade=None):
        """Add a signed plan curve relative to the previous segment's horizontal tangent."""
        start = self._cogo_start()
        if self.last_tangent is None:
            raise ValueError("A tangent curve needs a preceding line or curve. Use NTC to start with a chord-defined curve.")
        curve = tangent_curve(start, self.last_tangent, radius_m, arc_length_m, side, grade=grade)
        self.segments.append(Segment(curve.path, curve.end_tangent, curve.midpoint))
        if not self.standalone_arc:
            self.mode = "line"
        return self.standalone_arc

    def add_nontangent_curve(self, azimuth_deg, chord_m, radius_m, side, *, grade=0., major=False):
        """Add a plan curve defined by a chord bearing, chord distance, radius and side."""
        curve = non_tangent_curve(self._cogo_start(), azimuth_deg, chord_m, radius_m, side, grade=grade, major=major)
        self.segments.append(Segment(curve.path, curve.end_tangent, curve.midpoint))
        if not self.standalone_arc:
            self.mode = "line"
        return self.standalone_arc

    def arc_spans(self):
        """Return inclusive sampled vertex indexes for each authored curve."""
        start = 0
        spans = []
        for segment in self.segments:
            end = start + len(segment.path) - 1
            if segment.midpoint is not None:
                spans.append([start, end])
            start = end
        return spans

    def coordinates(self, preview=False):
        if self.start is None:
            return []
        points = [self.start]
        for segment in self.segments:
            points.extend(segment.path[1:])
        if preview and self.second is not None:
            points.append(self.second)
        return np.asarray(points)

    def finish(self, close=False):
        if self.second is not None or not self.segments:
            raise ValueError("Complete the segment before finishing the command.")
        if close and (self.standalone_arc or len(self.segments) < 2):
            raise ValueError("A closed polyline needs at least three vertices.")
        self.closed = close
        points = self.coordinates()
        return np.vstack((points, self.start)) if close and not np.allclose(points[-1], self.start, rtol=0, atol=1e-8) else points

    def control_points(self):
        """Return the measured knots, arc midpoints and figure controls in shot order."""
        points = [(self.start, ["begin"], True)]
        for segment in self.segments:
            if segment.midpoint is not None:
                points[-1][1].append("begin_curve")
                points.append((segment.midpoint, ["point_on_curve"], segment.measured_midpoint))
                points.append((segment.path[-1], ["end_curve"], True))
            else:
                points.append((segment.path[-1], ["continue"], True))
        _, roles, _ = points[-1]
        if "continue" in roles:
            roles.remove("continue")
        roles.append("close" if self.closed else "end")
        return points
