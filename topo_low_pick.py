"""Estimate a locally low TOPO elevation without moving the picked XY."""

from dataclasses import dataclass, field
from itertools import product
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from topo_render import VIEWS, _PlanRotation, _check


def low_pick_radii(initial_m):
    """Use successive threefold scales for the minimum and both averages."""
    return initial_m, 3 * initial_m, 9 * initial_m


LOW_PICK_RADII_M = low_pick_radii(.1 * .3048)
LOW_PICK_PROFILE_WIDTH_M = .3048
LOW_PICK_SLICE_WIDTH_M = .25 * .3048
_NEIGHBOR_BATCH = 512
_PAIR_BATCH_LIMIT = 2_000_000
_MAX_PROFILE_BINS = 201


@dataclass(frozen=True)
class LowPickFit:
    """A fitted XYZ, the number of contributing returns, and oriented slices."""

    xyz: np.ndarray
    support_count: int
    profiles: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)


def _validated_radii(radii_m):
    radii = np.asarray(radii_m, dtype=float)
    if radii.shape != (3,) or not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("Set positive distances for all three low-pick radii.")
    return radii


def _validate_profile_widths(profile_width_m, slice_width_m):
    widths = np.asarray([profile_width_m, slice_width_m], dtype=float)
    if not np.isfinite(widths).all() or (widths <= 0).any():
        raise ValueError("Set positive low-pick profile and slice widths.")


def _profile_support(radii, mode):
    if mode == "mid_average":
        return radii[1], radii[0]
    if mode == "last_low":
        return radii[2], 0.
    raise ValueError("Choose Mid average or Last low for the low-pick profile.")


def _xy_margin(center, horizontal_factor, margin_m):
    center = np.asarray(center, dtype=float)
    if center.shape not in {(2,), (3,)} or not np.isfinite(center).all():
        raise ValueError("Provide a finite center for the low pick.")
    if not np.isfinite(horizontal_factor) or horizontal_factor <= 0:
        raise ValueError("Provide a positive project horizontal unit factor.")
    margin = margin_m / horizontal_factor
    return (*np.nextafter(center[:2] - margin, -np.inf), *np.nextafter(center[:2] + margin, np.inf))


def low_pick_seed_bounds(center, horizontal_factor, *, radii_m=LOW_PICK_RADII_M):
    """Return the project XY rectangle for the independent initial-height estimate."""
    return _xy_margin(center, horizontal_factor, sum(_validated_radii(radii_m)))


def low_pick_bounds(center, horizontal_factor, *, radii_m=LOW_PICK_RADII_M,
                    profile_width_m=LOW_PICK_PROFILE_WIDTH_M, slice_width_m=LOW_PICK_SLICE_WIDTH_M,
                    profile_mode=None):
    """Return the project XY rectangle containing every cascade neighborhood."""
    radii = _validated_radii(radii_m)
    _validate_profile_widths(profile_width_m, slice_width_m)
    if profile_mode is None:
        profile_radius = max(radii[0] + radii[1], radii[2])
    else:
        profile_radius = sum(_profile_support(radii, profile_mode))
    return _xy_margin(center, horizontal_factor, max(sum(radii), profile_width_m / 2 + profile_radius))


def _filter_values(tree, rows, values, radius, *, average, cancelled):
    filtered = np.empty(len(rows))
    radius = np.nextafter(radius, np.inf)
    # Bound intermediate neighbor pairs even if a dense patch fits a single circle.
    batch_size = max(1, min(_NEIGHBOR_BATCH, _PAIR_BATCH_LIMIT // len(values)))
    for first in range(0, len(rows), batch_size):
        _check(cancelled)
        batch = rows[first:first + batch_size]
        queries = cKDTree(tree.data[batch], compact_nodes=False, balanced_tree=False)
        pairs = queries.sparse_distance_matrix(tree, radius, output_type="ndarray")
        indices, heights = pairs["i"], values[pairs["j"]]
        if average:
            sums = np.bincount(indices, weights=heights, minlength=len(batch))
            result = sums / np.bincount(indices, minlength=len(batch))
        else:
            result = np.full(len(batch), np.inf)
            np.minimum.at(result, indices, heights)
        filtered[first:first + len(batch)] = result
    return filtered


def _profile(rotated, axis, radii, span, slice_width_m, mode, rotation, seed, factors, cancelled):
    radius_m, minimum_m = _profile_support(radii, mode)
    start, stop = span
    half_slice = slice_width_m / 2
    distances = np.hypot(rotated[:, 0], rotated[:, 1])
    targets = np.nextafter(max(abs(start), abs(stop)) + radius_m, np.inf)
    within_slice = np.abs(rotated[:, 1 - axis]) <= half_slice
    rows = rotated[within_slice & (distances <= np.nextafter(targets + minimum_m, np.inf))]
    if not len(rows):
        return ()
    reduce = np.min
    heights = rows[:, 2]
    if mode == "mid_average":
        # Keep the minimum neighborhoods within the same slice as their average.
        eligible = np.flatnonzero(np.hypot(rows[:, 0], rows[:, 1]) <= targets)
        if not len(eligible):
            return ()
        tree = cKDTree(rows[:, :2], compact_nodes=False, balanced_tree=False)
        heights = _filter_values(tree, eligible, heights, minimum_m, average=False, cancelled=cancelled)
        rows, reduce = rows[eligible], np.mean

    bins = min(_MAX_PROFILE_BINS, 2 * ceil((stop - start) / (2 * min(radii))) + 1)
    edges = np.linspace(start, stop, bins + 1)
    stations = (edges[:-1] + edges[1:]) / 2
    along = rows[:, axis]
    across_sq = np.square(rows[:, 1 - axis])
    radius_sq = np.nextafter(radius_m ** 2, np.inf)
    inside = (along >= start) & (along <= stop)
    positions = (np.searchsorted(edges, along[inside], side="right") - 1).clip(0, bins - 1)
    populated = np.unique(positions)
    if not len(populated):
        return ()

    def height(station):
        _check(cancelled)
        nearby = np.square(along - station) + across_sq <= radius_sq
        return float(reduce(heights[nearby])) if nearby.any() else np.nan

    runs = np.split(populated, np.flatnonzero(np.diff(populated) > 1) + 1)
    paths = []
    for run in runs:
        stations_in_run = np.r_[edges[run[0]], stations[run], edges[run[-1] + 1]]
        station_z = np.asarray([height(station) for station in stations_in_run])
        valid = np.flatnonzero(np.isfinite(station_z))
        for indices in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
            if len(indices) >= 2:
                xyz = np.zeros((len(indices), 3))
                xyz[:, axis], xyz[:, 2] = stations_in_run[indices], station_z[indices]
                paths.append(rotation.apply(xyz, inverse=True) / factors + seed)
    return tuple(paths)


def _local_returns(points, seed_xyz, factors):
    seed = np.asarray(seed_xyz, dtype=float)
    factors = np.asarray(factors, dtype=float)
    points = np.asarray(points, dtype=float)
    if seed.shape != (3,) or not np.isfinite(seed).all():
        raise ValueError("Provide a finite XYZ for the low pick.")
    if factors.shape != (3,) or not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Provide positive project XYZ unit factors.")
    if points.size and (points.ndim != 2 or points.shape[1] != 3):
        raise ValueError("Provide XYZ returns for the low pick.")
    points = points.reshape(-1, 3)
    return (points[np.isfinite(points).all(axis=1)] - seed) * factors, seed, factors


def _estimate(local, seed, factors, radii, cancelled):
    minimum, smoothing, final = radii
    distances = np.hypot(local[:, 0], local[:, 1])
    in_range = distances <= np.nextafter(sum(radii), np.inf)
    neighborhood, distances = local[in_range], distances[in_range]
    inside_final = distances <= np.nextafter(final, np.inf)
    count = int(inside_final.sum())
    if not count:
        return None

    target_rows = np.flatnonzero(inside_final)
    # Values outside the second stage's support can be read for the minimum
    # calculation but never enter a subsequent mean directly.
    minimum_rows = np.flatnonzero(distances <= np.nextafter(final + smoothing, np.inf))
    tree = cKDTree(neighborhood[:, :2], compact_nodes=False, balanced_tree=False)
    minima = np.full(len(neighborhood), np.nan)
    minima[minimum_rows] = _filter_values(tree, minimum_rows, neighborhood[:, 2], minimum, average=False,
                                          cancelled=cancelled)
    smooth = _filter_values(tree, target_rows, minima, smoothing, average=True, cancelled=cancelled)
    _check(cancelled)

    fitted = seed.copy()
    fitted[2] += np.mean(smooth) / factors[2]
    return LowPickFit(fitted, count)


def estimate_low_pick(points, seed_xyz, factors, *, radii_m=LOW_PICK_RADII_M, cancelled=lambda: False):
    """Filter raw returns with a minimum and two means to estimate the initial height."""
    _check(cancelled)
    local, seed, factors = _local_returns(points, seed_xyz, factors)
    return _estimate(local, seed, factors, _validated_radii(radii_m), cancelled)


def fit_low_pick(points, seed_xyz, factors, *, radii_m=LOW_PICK_RADII_M, profile_width_m=LOW_PICK_PROFILE_WIDTH_M,
                 slice_width_m=LOW_PICK_SLICE_WIDTH_M, rotation_deg=0., profile_mode="mid_average",
                 cancelled=lambda: False):
    """Estimate a pick and return unbounded profile slices for the supplied rows."""
    _check(cancelled)
    radii = _validated_radii(radii_m)
    _validate_profile_widths(profile_width_m, slice_width_m)
    _profile_support(radii, profile_mode)
    local, seed, factors = _local_returns(points, seed_xyz, factors)
    result = _estimate(local, seed, factors, radii, cancelled)
    if result is None:
        return None
    rotation = _PlanRotation(rotation_deg)
    rotated = rotation.apply(local)
    span = -profile_width_m / 2, profile_width_m / 2
    profiles = {axis: _profile(rotated, axis, radii, span, slice_width_m, profile_mode, rotation, seed, factors, cancelled)
                for axis in (0, 1)}
    return LowPickFit(result.xyz, result.support_count, {view: profiles[axis] for view, (axis, vertical, *_) in VIEWS.items()
                                                       if vertical == 2})


def view_low_pick_profiles(source, cloud, local, center, radius, rotation, views, *, anchor, radii_m=LOW_PICK_RADII_M,
                           profile_width_m=LOW_PICK_PROFILE_WIDTH_M, slice_width_m=LOW_PICK_SLICE_WIDTH_M,
                           profile_mode="mid_average", cancelled=lambda: False):
    """Fit the visible side sections through the candidate using the rendered cube's full returns."""
    _check(cancelled)
    radii = _validated_radii(radii_m)
    _validate_profile_widths(profile_width_m, slice_width_m)
    halo = sum(_profile_support(radii, profile_mode))
    anchor = np.asarray(anchor, dtype=float)
    anchor_local = rotation.apply((anchor - center) * source.factors)
    half_span = profile_width_m / 2
    half_slice = min(slice_width_m / 2, halo)
    face_axes = {view: VIEWS[view][0] for view in views if VIEWS[view][1] == 2}
    spans, boxes = {}, {}
    for axis in set(face_axes.values()):
        across = 1 - axis
        start = max(-half_span, -radius - anchor_local[axis])
        stop = min(half_span, radius - anchor_local[axis])
        if stop <= start or abs(anchor_local[across]) > radius:
            continue
        spans[axis] = (start, stop)
        low = anchor_local[:2] - half_slice
        high = anchor_local[:2] + half_slice
        low[axis] = anchor_local[axis] + start - halo
        high[axis] = anchor_local[axis] + stop + halo
        boxes[axis] = np.maximum(low, -radius), np.minimum(high, radius)
    if not boxes:
        return {}
    if cloud.count != len(cloud.xyz):
        corners = np.asarray([(x, y, 0.) for low, high in boxes.values()
                              for x, y in product((low[0], high[0]), (low[1], high[1]))])
        xy = (rotation.apply(corners, inverse=True) / source.factors + center)[:, :2]
        bounds = (*np.nextafter(xy.min(axis=0), -np.inf), *np.nextafter(xy.max(axis=0), np.inf))
        measured = source.read_xy_exact(bounds, cancelled)
        local = rotation.apply((measured - center) * source.factors)
        local = local[(np.abs(local) <= radius).all(axis=1)]
    profiles = {}
    for axis, span in spans.items():
        low, high = boxes[axis]
        in_section = ((local[:, :2] >= np.nextafter(low, -np.inf))
                      & (local[:, :2] <= np.nextafter(high, np.inf))).all(axis=1)
        rows = local[in_section] - anchor_local
        profiles[axis] = _profile(rows, axis, radii, span, slice_width_m, profile_mode, rotation, anchor,
                                  source.factors, cancelled)
    return {view: profiles.get(axis, ()) for view, axis in face_axes.items()}
