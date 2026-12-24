"""Remove isolated outliers corroborated by crossed fitted terrain profiles."""

from dataclasses import replace

import numpy as np

from topo_profiles import _check


_XY_EPSILON_M = 1e-8


def _isolated_turns(along, heights, max_gap, tolerance):
    turns = np.zeros(len(along), dtype=bool)
    if len(along) < 3:
        return turns
    gaps = np.diff(along)
    forward = gaps > _XY_EPSILON_M
    nearby = forward & (gaps <= max_gap)
    distinct = np.r_[True, forward, True]
    # Keep the shoulders of coincident or vertical breaks intact as well.
    local = nearby[:-1] & nearby[1:] & distinct[:-3] & distinct[3:]
    peak = heights[1:-1] > np.maximum(heights[:-2], heights[2:]) + tolerance
    dip = heights[1:-1] < np.minimum(heights[:-2], heights[2:]) - tolerance
    turns[1:-1] = local & (peak | dip)
    return turns


def _cross_height(paths, location, max_gap):
    # A station can have several fitted pieces where measured coverage is broken.
    # Interpolate within a single piece and leave ambiguous overlapping pieces alone.
    covering = [(along, heights, turns) for along, heights, turns in paths
                if along[0] <= location <= along[-1]]
    if len(covering) != 1:
        return None
    along, heights, turns = covering[0]
    right = int(np.searchsorted(along, location - _XY_EPSILON_M))
    if along[right] <= location + _XY_EPSILON_M:
        if right == 0 or right == len(along) - 1 or turns[right]:
            return None
        gaps = np.diff(along[right - 1:right + 2])
        return heights[right] if np.all((gaps > _XY_EPSILON_M) & (gaps <= max_gap)) else None
    left = right - 1
    if (left < 0 or turns[left] or turns[right] or along[right] - along[left] > max_gap
            or (left > 0 and along[left] - along[left - 1] <= _XY_EPSILON_M)
            or (right + 1 < len(along) and along[right + 1] - along[right] <= _XY_EPSILON_M)):
        return None
    return np.interp(location, along[left:right + 1], heights[left:right + 1])


def _corroborates(stations, sections, location, cross_location, neighbors, height, interval, tolerance):
    right = int(np.searchsorted(stations, location - _XY_EPSILON_M))
    if right < len(stations) and stations[right] <= location + _XY_EPSILON_M:
        nearby = stations[right:right + 1]
    elif 0 < right < len(stations) and stations[right] - stations[right - 1] <= interval + _XY_EPSILON_M:
        nearby = stations[right - 1:right + 1]
    else:
        return False
    along, heights = neighbors.T
    if nearby[0] < along[0] - _XY_EPSILON_M or nearby[-1] > along[-1] + _XY_EPSILON_M:
        return False
    estimates = [_cross_height(sections[station], cross_location, 2. * interval + _XY_EPSILON_M)
                 for station in nearby]
    if any(estimate is None for estimate in estimates):
        return False
    bridge = np.interp(nearby, along, heights)
    return (np.all(np.abs(np.asarray(estimates) - bridge) <= tolerance)
            and abs(np.interp(location, nearby, estimates) - height) > tolerance)


def clean_profile_outliers(profiles, *, interval_m, tolerance_m, cancelled=lambda: False):
    """Make one cleanup pass and keep all retained XYZ and fit metadata intact."""
    _check(cancelled)
    if not all(np.isfinite(value) and value > 0. for value in (interval_m, tolerance_m)):
        raise ValueError("Section interval and fit tolerance must be positive distances.")
    profiles = tuple(profiles)
    sections = ({}, {})
    turns_by_profile = []
    max_gap = 2. * interval_m + _XY_EPSILON_M
    for profile in profiles:
        _check(cancelled)
        along, heights = profile.xyz[:, [profile.axis, 2]].T
        turns = _isolated_turns(along, heights, max_gap, tolerance_m)
        turns_by_profile.append(turns)
        if len(along) >= 2 and np.all(np.diff(along) >= 0.):
            sections[profile.axis].setdefault(profile.station_m, []).append((along, heights, turns))
    stations = tuple(np.asarray(sorted(axis_sections)) for axis_sections in sections)
    if not all(len(values) for values in stations):
        return profiles, 0

    cleaned = []
    removed = 0
    for profile, turns in zip(profiles, turns_by_profile, strict=True):
        _check(cancelled)
        axis = profile.axis
        along, heights = profile.xyz[:, [axis, 2]].T
        outliers = np.zeros(len(along), dtype=bool)
        for index in np.flatnonzero(turns):
            _check(cancelled)
            outliers[index] = _corroborates(stations[1 - axis], sections[1 - axis], along[index], profile.station_m,
                                            profile.xyz[[index - 1, index + 1]][:, [axis, 2]],
                                            heights[index], interval_m, tolerance_m)
        # Never create a longer unsupported bridge by removing adjacent vertices.
        adjacent = outliers[1:] & outliers[:-1]
        outliers[:-1] &= ~adjacent
        outliers[1:] &= ~adjacent
        count = int(outliers.sum())
        removed += count
        cleaned.append(replace(profile, xyz=profile.xyz[~outliers]) if count else profile)
    return tuple(cleaned), removed
