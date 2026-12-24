"""Coordinate geometry and survey curve calculations in linear, metric XYZ."""

from dataclasses import dataclass
from math import acos, asin, atan, atan2, ceil, cos, degrees, isfinite, pi, radians, sin, sqrt
import re

import numpy as np
from scipy.optimize import brentq


_DMS = re.compile(r"([0-9]{1,3})(?:\.([0-9]{1,8})(?:\.([0-9]{1,4}))?)?\Z")
_QUADRANTS = {"NE": (0., 1.), "SE": (180., -1.), "SW": (180., 1.), "NW": (360., -1.)}
_CURVE_ALIASES = {"delta": "delta_deg", "angle": "delta_deg", "length": "arc_length", "sagitta": "middle_ordinate"}
_CURVE_LENGTHS = {"radius", "arc_length", "chord", "tangent", "external", "middle_ordinate"}


def parse_dms(angle, *, maximum=360.):
    """Convert DD.MMSS.SSSS or compact DD.MMSSSSSS to decimal degrees."""
    match = _DMS.fullmatch(str(angle).strip())
    if match is None or (match[3] is not None and len(match[2]) != 4):
        raise ValueError("Enter the angle as DD.MMSS.SSSS, with minutes and seconds from 00 to 59.")
    degree = int(match[1])
    digits = (match[2] or "").ljust(4, "0")
    minute, second = int(digits[:2]), int(digits[2:4])
    decimals = match[3] or digits[4:]
    fractional = int(decimals) / 10 ** len(decimals) if decimals else 0.
    angle_deg = degree + minute / 60. + (second + fractional) / 3600.
    if minute >= 60 or second >= 60:
        raise ValueError("Bearing minutes and seconds must be less than 60.")
    if angle_deg > maximum:
        raise ValueError(f"Use an angle no larger than {maximum:g} degrees.")
    return angle_deg


def parse_bearing(angle, quadrant):
    """Convert a quadrant bearing to a clockwise-from-north azimuth in decimal degrees."""
    try:
        base, sign = _QUADRANTS[str(quadrant).strip().upper()]
    except KeyError as error:
        raise ValueError("Choose a bearing quadrant of NE, SE, SW or NW.") from error
    return (base + sign * parse_dms(angle, maximum=90.)) % 360.


def bearing_from_xy(origin, target):
    """Get a clockwise-from-north bearing between two distinct horizontal locations."""
    first, last = (np.asarray(point, dtype=float) for point in (origin, target))
    if any(point.shape not in {(2,), (3,)} or not np.isfinite(point[:2]).all() for point in (first, last)):
        raise ValueError("Choose two finite easting and northing locations.")
    east, north = last[:2] - first[:2]
    if east == north == 0.:
        raise ValueError("Choose a bearing point with a different XY location.")
    return degrees(atan2(east, north)) % 360.


def parse_grade(value):
    """Read a signed percentage or H:V as a dimensionless elevation rise per horizontal run."""
    text = "" if value is None else str(value).strip().replace("−", "-")
    if not text:
        return 0.
    try:
        if ":" in text:
            horizontal, vertical = (float(field) for field in text.split(":"))
            if not isfinite(horizontal) or horizontal == 0.:
                raise ValueError
            grade = vertical / horizontal
        else:
            grade = float(text.removesuffix("%")) / 100.
        if not isfinite(grade):
            raise ValueError
    except ValueError as error:
        raise ValueError("Enter a finite grade as percent (−2.5%) or horizontal:vertical (4:−1).") from error
    return grade


def _metric_point(xyz):
    point = np.asarray(xyz, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Use a finite easting, northing and elevation.")
    return point


def _direction(azimuth_deg):
    angle = float(azimuth_deg)
    if not isfinite(angle):
        raise ValueError("Enter a finite horizontal bearing.")
    theta = radians(angle % 360.)
    return np.array([sin(theta), cos(theta)])


def _positive(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be positive and finite.") from error
    if not isfinite(number) or number <= 0.:
        raise ValueError(f"{label} must be positive and finite.")
    return number


def _finite_grade(grade):
    grade = float(grade)
    if not isfinite(grade):
        raise ValueError("Use a finite elevation grade.")
    return grade


def bearing_distance_point(start_metric, azimuth_deg, horizontal_distance_m, *, grade=0.):
    """Return the endpoint at horizontal plan distance and the selected elevation grade."""
    start = _metric_point(start_metric)
    distance = _positive(horizontal_distance_m, "Horizontal distance")
    return _metric_point(start + distance * np.r_[_direction(azimuth_deg), _finite_grade(grade)])


@dataclass(frozen=True)
class PlanCurve:
    path: np.ndarray
    midpoint: np.ndarray
    end_tangent: np.ndarray


def _turn_sign(side):
    token = str(side).strip().lower()
    if token in {"left", "l"}:
        return 1.
    if token in {"right", "r"}:
        return -1.
    raise ValueError("Choose Left or Right for the direction of turn.")


def _plan_curve(start, forward, radius, sweep, side, grade):
    """Sample a circular plan arc with elevation rising linearly by arc chainage."""
    if not 0. < sweep < 2. * pi:
        raise ValueError("Arc length must be less than one complete circle at the given radius.")
    normal = side * np.array([-forward[1], forward[0]])
    step = min(pi / 30., 4. * asin(min(1., sqrt(.003 / (2. * radius)))))
    half_steps = min(720, max(1, ceil(sweep / (2. * max(step, 1e-6)))))
    angles = np.linspace(0., sweep, 2 * half_steps + 1)
    offsets = radius * (np.sin(angles)[:, None] * forward + 2. * np.sin(angles[:, None] / 2.) ** 2 * normal)
    path = np.column_stack((start[:2] + offsets, start[2] + (grade * radius) * angles))
    if not np.isfinite(path).all() or np.linalg.norm(path[-1, :2] - start[:2]) <= 1e-8:
        raise ValueError("The curve must produce a finite endpoint distinct from its start.")
    end_tangent = np.r_[cos(sweep) * forward + sin(sweep) * normal, grade]
    return PlanCurve(path, path[half_steps].copy(), end_tangent)


def tangent_curve(start_metric, tangent_metric, radius_m, arc_length_m, side, *, grade=None):
    """Create a left or right arc tangent to the incoming metric XY heading."""
    start, tangent = _metric_point(start_metric), _metric_point(tangent_metric)
    run = np.linalg.norm(tangent[:2])
    if run <= 1e-12:
        raise ValueError("A tangent curve needs an incoming segment with a horizontal direction.")
    radius = _positive(radius_m, "Radius")
    sweep = _positive(arc_length_m, "Arc length") / radius
    slope = tangent[2] / run if grade is None else _finite_grade(grade)
    return _plan_curve(start, tangent[:2] / run, radius, sweep, _turn_sign(side), slope)


def non_tangent_curve(start_metric, azimuth_deg, chord_m, radius_m, side, *, grade=0., major=False):
    """Create the selected minor or major arc joining the two ends of a bearing and chord."""
    start = _metric_point(start_metric)
    radius = _positive(radius_m, "Radius")
    chord = _positive(chord_m, "Chord")
    half = _chord_half_delta(chord / (2. * radius), major)
    turn = _turn_sign(side)
    bearing = _direction(azimuth_deg)
    forward = cos(half) * bearing - turn * sin(half) * np.array([-bearing[1], bearing[0]])
    return _plan_curve(start, forward, radius, 2. * half, turn, _finite_grade(grade))


@dataclass(frozen=True)
class CurveParameters:
    radius: float
    delta_deg: float
    arc_length: float
    chord: float
    tangent: float | None
    external: float | None
    middle_ordinate: float


def _chord_half_delta(ratio, major):
    if ratio > 1. + 1e-12:
        raise ValueError("Chord length cannot be greater than twice the radius.")
    half = asin(min(1., ratio))
    return pi - half if major else half


def _unit_lengths(half):
    sine, cosine = sin(half), cos(half)
    ordinate = 2. * sin(half / 2.) ** 2
    # These are geometric distances on the chosen arc branch; at a semicircle the tangents are parallel.
    tangent = abs(sine / cosine) if half != pi / 2. else None
    external = ordinate / abs(cosine) if half != pi / 2. else None
    return {"radius": 1., "arc_length": 2. * half, "chord": 2. * sine,
            "middle_ordinate": ordinate, "tangent": tangent, "external": external}


def _known_radius_half(radius, kind, value, major):
    ratio = value / radius
    if kind == "arc_length":
        return ratio / 2.
    if kind == "chord":
        return _chord_half_delta(ratio / 2., major)
    if kind == "tangent":
        return pi - atan(ratio) if major else atan(ratio)
    if kind == "external":
        if major and ratio <= 2.:
            raise ValueError("A major-arc external distance must exceed twice the radius.")
        return acos(-1. / (ratio - 1.)) if major else 2. * asin(sqrt(ratio / (2. * (1. + ratio))))
    if ratio >= 2.:
        raise ValueError("Middle ordinate must be less than twice the radius.")
    return 2. * asin(sqrt(ratio / 2.))


def _solve_half(first, first_value, second, second_value, major):
    scale = max(first_value, second_value)
    measured_first, measured_second = first_value / scale, second_value / scale
    lower, upper = (pi / 2., pi) if major else (0., pi / 2.)
    epsilon = 1e-11
    parallel = bool({first, second} & {"tangent", "external"})
    if lower == 0. or (major and parallel):
        lower += epsilon
    if upper == pi or (not major and parallel):
        upper -= epsilon

    def difference(half):
        shapes = _unit_lengths(half)
        return measured_first * shapes[second] - measured_second * shapes[first]

    probes = np.r_[np.linspace(lower, upper, 241), lower + np.geomspace(epsilon, 1e-3, 24),
                   upper - np.geomspace(epsilon, 1e-3, 24)]
    roots = []
    if {first, second} == {"tangent", "middle_ordinate"} and not major:
        stationary = acos((sqrt(5.) - 1.) / 2.)
        probes = np.r_[probes, stationary]
        if abs(difference(stationary)) <= 1e-14:
            roots.append(stationary)
    probes = np.unique(probes)
    values = [difference(half) for half in probes]
    roots.extend(half for half, value in zip(probes, values, strict=True) if value == 0.)
    if lower == pi / 2. and abs(values[0]) < 1e-12:
        roots.append(lower)
    if upper == pi / 2. and abs(values[-1]) < 1e-12:
        roots.append(upper)
    for left, right, a, b in zip(probes[:-1], probes[1:], values[:-1], values[1:], strict=True):
        if (a < 0. < b) or (a > 0. > b):
            roots.append(brentq(difference, left, right, xtol=1e-13))
    unique = []
    for root in sorted(roots):
        if not unique or root - unique[-1] > 1e-8:
            unique.append(float(root))
    if not unique:
        raise ValueError("The two values do not define a curve on this arc branch.")
    if len(unique) > 1:
        raise ValueError("The two values allow more than one curve. Use a different known value to choose the curve.")
    return unique[0]


def curve_parameters(*, major=False, **known):
    """Calculate a circular curve from exactly two independent values in consistent units."""
    inputs = {_CURVE_ALIASES.get(name, name): value for name, value in known.items()}
    if len(inputs) != 2 or len(known) != 2 or not inputs.keys() <= _CURVE_LENGTHS | {"delta_deg"}:
        raise ValueError("Supply two different known curve values: radius, delta, arc, chord, tangent, external or middle ordinate.")
    values = {name: _positive(value, name.replace("_", " ").capitalize()) for name, value in inputs.items()}
    if "delta_deg" in values:
        half = radians(values.pop("delta_deg")) / 2.
    elif "radius" in values:
        kind, value = next((name, value) for name, value in values.items() if name != "radius")
        half = _known_radius_half(values["radius"], kind, value, major)
    else:
        (first, first_value), (second, second_value) = values.items()
        half = _solve_half(first, first_value, second, second_value, major)
    if not 0. < half < pi:
        raise ValueError("Delta must be greater than 0 and less than 360 degrees.")
    shapes = _unit_lengths(half)
    name, value = next(iter(values.items()))
    if shapes[name] is None:
        raise ValueError("A semicircle has parallel tangents and no finite tangent or external distance.")
    radius = value / shapes[name]
    distances = {kind: length * radius if length is not None else None for kind, length in shapes.items()}
    if not all(isfinite(length) for length in distances.values() if length is not None):
        raise ValueError("The two values cannot produce finite curve distances.")
    return CurveParameters(delta_deg=degrees(2. * half), **distances)
