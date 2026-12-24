"""Fit temporary ground profiles in the rotated TOPO cube, in physical meters."""

from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, sin, sqrt

import numpy as np


_FOOT_M = .3048
DEFAULT_SECTION_INTERVAL_M = 2 * _FOOT_M
DEFAULT_SECTION_THICKNESS_M = .5 * _FOOT_M
DEFAULT_SECTION_TOLERANCE_M = .1 * _FOOT_M
SECTION_PRESETS = {
    "standard": ("Standard", (5., 2., 1., .25)),
    "mountain": ("Mountain", (25., 2., 1., .25)),
    "heavy_vegetation": ("Heavy vegetation", (100., 50., 5., 1.)),
}
_FIRST_BUFFER_COST = 10
_BUFFER_COST_STEP = 5
_MAX_BUFFER_COST = 100
_TRAVEL_STEP_M = .25 * _FOOT_M
_MINIMUM_FIT_M = 2 * _FOOT_M
_MAX_GAP_M = 5 * _FOOT_M
_MAX_STATIONS = 256
_MAX_COST_CELLS = 1_000_000
_MAX_SECTION_ROUTE_CELLS = 32_000_000
_MAX_SECTION_ROUTE_LEVELS = 160_000
_BUFFER_BATCH = 100_000


@dataclass(frozen=True)
class GroundProfile:
    """An ordered profile in cube XYZ, along one axis at a fixed cross-axis station."""

    axis: int
    station_m: float
    xyz: np.ndarray
    rmse_m: float
    pass_counts: tuple[int, ...]


def _check(cancelled):
    if cancelled():
        raise RuntimeError("Ground profile fitting cancelled.")


def _low_points(points, width, tolerance, *, reject_outliers, origin=None):
    origin = points[0, 0] if origin is None else origin
    bins = np.floor((points[:, 0] - origin) / width).astype(np.int64)
    order = np.lexsort((points[:, 0], points[:, 1], bins))
    ordered_bins, ordered = bins[order], points[order]
    first = np.r_[0, np.flatnonzero(np.diff(ordered_bins)) + 1]
    low = ordered[first].copy()
    if not reject_outliers or len(first) < 3:
        return low

    # Reject an isolated low reading when neighboring bins bracket it and a
    # supported replacement is available in the same bin. A persistent change
    # on either side, or corroborating low returns, retains the measured low.
    cutoff = 3 * tolerance
    supported = ordered_bins[first]
    adjacent = (supported[1:-1] - supported[:-2] == 1) & (supported[2:] - supported[1:-1] == 1)
    neighbor = np.minimum(low[:-2, 1], low[2:, 1])
    outlier = adjacent & (low[1:-1, 1] < neighbor - cutoff)
    for middle in 1 + np.flatnonzero(outlier):
        first_row, next_bin = first[middle], first[middle + 1]
        evidence = ordered[first_row + 1:next_bin]
        floor_z = low[middle, 1]
        if not len(evidence) or evidence[0, 1] <= floor_z + cutoff:
            continue
        replacement = np.searchsorted(evidence[:, 1], neighbor[middle - 1] - cutoff)
        if replacement < len(evidence) and evidence[replacement, 1] <= neighbor[middle - 1] + cutoff:
            low[middle] = evidence[replacement]
    return low


def _nearest_station(stations, targets):
    right = np.searchsorted(stations, targets).clip(0, len(stations) - 1)
    left = np.maximum(0, right - 1)
    return np.where(targets - stations[left] <= stations[right] - targets, left, right)


def _pair_half_pass(negative, positive, max_spacing):
    """Intersect short cross-swath ties at the actual center of the section."""
    # Match from both directions so uneven sampling on either side can contribute.
    pairs = np.concatenate((
        np.column_stack((np.arange(len(negative)), _nearest_station(positive[:, 0], negative[:, 0]))),
        np.column_stack((_nearest_station(negative[:, 0], positive[:, 0]), np.arange(len(positive)))),
    ))
    left_rows, right_rows = np.unique(pairs, axis=0).T
    left, right = negative[left_rows], positive[right_rows]
    nearby = np.abs(left[:, 0] - right[:, 0]) <= max_spacing
    left, right = left[nearby], right[nearby]
    span = right[:, 2] - left[:, 2]
    weight = -left[:, 2] / span
    center = left[:, :2] + (right[:, :2] - left[:, :2]) * weight[:, None]
    crossfall = (right[:, 1] - left[:, 1]) / span
    return np.column_stack((center, crossfall))


def _remove_center_spikes(samples, spacing, thickness, tolerance):
    """Reject compact low dips with a sudden, unilateral change in crossfall."""
    along, z, crossfall = samples.T
    left = np.searchsorted(along, along - spacing, side="right") - 1
    right = np.searchsorted(along, along + spacing, side="left")
    bracketed = (left >= 0) & (right < len(samples))
    left = left.clip(0, len(samples) - 1)
    right = right.clip(0, len(samples) - 1)
    local = bracketed & (along - along[left] <= 2. * spacing) & (along[right] - along <= 2. * spacing)
    cutoff = 3. * tolerance
    low = z < np.minimum(z[left], z[right]) - cutoff
    # A ditch or step recorded on both sides can be low without a crossfall anomaly.
    fall = crossfall * thickness
    outside = (fall < np.minimum(fall[left], fall[right]) - 2. * cutoff) | (
        fall > np.maximum(fall[left], fall[right]) + 2. * cutoff
    )
    return ~(local & low & outside)


def _measured_center_lows(points, paired, spacing, tolerance):
    """Keep direct centerline lows when nearby measured stations support them."""
    if not len(points):
        return points
    direct = _low_points(points, spacing, tolerance, reject_outliers=True)
    near = _nearest_station(paired[:, 0], direct[:, 0])
    low = direct[:, 1] < paired[near, 1] - 3. * tolerance
    gaps = np.diff(direct[:, 0])
    adjacent = (gaps >= spacing / 4.) & (gaps <= 2. * spacing) & low[:-1] & low[1:]
    return direct[~low | np.r_[adjacent, False] | np.r_[False, adjacent]]


def _center_section(part, widths, thickness, tolerance, cancelled):
    """Project supported low returns onto the section before the final four passes."""
    negative, positive = part[part[:, 2] < 0.], part[part[:, 2] > 0.]
    if not len(negative) or not len(positive):
        return part[:, :2]
    fine = widths[-1]
    center = np.empty((0, 3))
    for level in reversed(range(len(widths))):
        _check(cancelled)
        halves = [_low_points(points, widths[level], tolerance, reject_outliers=level > 0, origin=part[0, 0])
                  for points in (negative, positive)]
        pairs = _pair_half_pass(*halves, max_spacing=fine)
        if len(center):
            # Use wider passes where finer pairs leave a gap in support.
            near = center[_nearest_station(center[:, 0], pairs[:, 0]), 0]
            pairs = pairs[np.abs(pairs[:, 0] - near) > fine / 2.]
        center = np.vstack((center, pairs))
        center = center[np.argsort(center[:, 0], kind="stable")]
    if not len(center):
        return part[:, :2]

    # Where the other half is missing, preserve observed returns instead of
    # extending a slope across a gap. Keep rejected locations covered so
    # their original low observations cannot enter the final passes again.
    near = center[_nearest_station(center[:, 0], part[:, 0]), 0]
    paired = np.abs(part[:, 0] - near) <= fine
    kept = center[_remove_center_spikes(center, fine, thickness, tolerance)]
    measured = _measured_center_lows(part[paired & (part[:, 2] == 0.), :2], kept, fine, tolerance)
    merged = np.vstack((kept[:, :2], measured, part[~paired, :2]))
    return merged[np.argsort(merged[:, 0], kind="stable")]


def _buffer_intervals(columns, source, radii, reach, cancelled):
    """Find the low and high Z of the buffer in each travel column."""
    shape = len(radii), len(columns)
    lower, upper = np.full(shape, np.inf), np.full(shape, -np.inf)
    if not len(source):
        return lower, upper

    starts, ends = (source, source) if len(source) == 1 else (source[:-1], source[1:])
    dx, dz = (ends - starts).T
    lengths = np.hypot(dx, dz)
    normal_x = np.divide(-dz, lengths, out=np.zeros_like(dz), where=lengths > 0.)
    normal_z = np.divide(dx, lengths, out=np.zeros_like(dx), where=lengths > 0.)
    first = np.searchsorted(columns, starts[:, 0] - reach)
    last = np.searchsorted(columns, ends[:, 0] + reach, side="right")
    offsets = np.r_[0, np.cumsum(last - first)]
    bands = np.arange(len(radii))[:, None]
    pair_limit = _BUFFER_BATCH // len(radii)

    for begin in range(0, int(offsets[-1]), pair_limit):
        _check(cancelled)
        pairs = np.arange(begin, min(begin + pair_limit, int(offsets[-1])))
        segments = np.searchsorted(offsets, pairs, side="right") - 1
        cols = first[segments] + pairs - offsets[segments]
        start_x = columns[cols] - starts[segments, 0]
        end_x = columns[cols] - ends[segments, 0]
        start_z, end_z = starts[segments, 1], ends[segments, 1]
        start_square = radii**2 - start_x**2
        end_square = radii**2 - end_x**2
        start_rise = np.where(start_square >= 0., np.sqrt(np.maximum(start_square, 0.)), -np.inf)
        end_rise = np.where(end_square >= 0., np.sqrt(np.maximum(end_square, 0.)), -np.inf)
        high = np.maximum(start_z + start_rise, end_z + end_rise)
        low = np.minimum(start_z - start_rise, end_z - end_rise)

        # The extrema at each column lie on the endpoint disks or the offset
        # sides. Vertical and zero-length segments need only the endpoint disks.
        shift, rise = radii * normal_x[segments], radii * normal_z[segments]
        run, height = dx[segments], dz[segments]
        for direction, bound, reduce in ((1., high, np.maximum), (-1., low, np.minimum)):
            offset = start_x - direction * shift
            valid = (offset >= 0.) & (offset <= run) & (run > 0.)
            along = np.divide(offset, run, out=np.zeros_like(offset), where=valid)
            side = start_z + along * height + direction * rise
            reduce(bound, side, out=bound, where=valid)
        np.maximum(low, np.minimum(start_z, end_z) - reach, out=low)
        np.minimum(high, np.maximum(start_z, end_z) + reach, out=high)

        # Low-return bins are ordered along the profile. Consecutive segments
        # whose buffers reach a column share their vertex disk in that column.
        np.minimum.at(lower, (bands, cols), low)
        np.maximum.at(upper, (bands, cols), high)
    return lower, upper


def _stack_costs(columns, levels, sources, tolerance, cancelled):
    """Sum the exact distance bands of the four x-monotone low-pass polylines."""
    band_count = (_MAX_BUFFER_COST - _FIRST_BUFFER_COST) // _BUFFER_COST_STEP
    reach = band_count * tolerance
    radii = (np.arange(1., band_count + 1.)[:, None] + 1e-10) * tolerance
    changes = np.zeros((len(columns), len(levels) + 1), dtype=np.int16)
    for source in sources:
        _check(cancelled)
        lower, upper = _buffer_intervals(columns, source, radii, reach, cancelled)
        first = np.searchsorted(levels, lower)
        last = np.searchsorted(levels, upper, side="right")
        bands, x = np.nonzero(first < last)
        # Each enclosing band lowers the cost by one step. Record its start
        # and end so a cumulative sum applies the interval to every depth.
        np.add.at(changes, (x, first[bands, x]), -_BUFFER_COST_STEP)
        np.add.at(changes, (x, last[bands, x]), _BUFFER_COST_STEP)
    return len(sources) * _MAX_BUFFER_COST + np.cumsum(changes[:, :-1], axis=1, dtype=float)


def _route_columns(cost, columns, levels, best, previous, cancelled, *, trace=False):
    """Advance the solver from its current cost vector through the supplied columns."""
    parents = np.empty(cost.shape, dtype=np.int32) if trace else None
    entries = np.empty_like(parents) if trace else None
    rows = np.arange(len(levels), dtype=np.int32)
    dy = np.diff(levels)
    ladder = np.zeros(len(levels))
    for index, (column, weight) in enumerate(zip(columns, cost, strict=True)):
        if index % 64 == 0:
            _check(cancelled)
        if trace:
            parents[index] = rows
        if previous is not None:
            prior_column, prior_weight = previous
            dx = column - prior_column
            diagonal = .5 * np.hypot(dx, dy)
            from_lower = best[:-1] + diagonal * (prior_weight[:-1] + weight[1:])
            from_upper = best[1:] + diagonal * (prior_weight[1:] + weight[:-1])
            best = best + .5 * dx * (prior_weight + weight)
            replace = from_lower < best[1:]
            best[1:][replace] = from_lower[replace]
            if trace:
                parents[index, 1:][replace] = rows[:-1][replace]
            replace = from_upper < best[:-1]
            best[:-1][replace] = from_upper[replace]
            if trace:
                parents[index, :-1][replace] = rows[1:][replace]
        np.cumsum(.5 * (weight[:-1] + weight[1:]) * dy, out=ladder[1:])
        up_cost, down_cost = best - ladder, best + ladder
        up_best = np.minimum.accumulate(up_cost)
        down_best = np.minimum.accumulate(down_cost[::-1])[::-1]
        if trace:
            up_row = np.maximum.accumulate(np.where(up_cost == up_best, rows, 0))
            down_row = np.minimum.accumulate(np.where(down_cost == down_best, rows, len(rows) - 1)[::-1])[::-1]
        up_best += ladder
        down_best -= ladder
        use_up = up_best <= down_best
        best = np.where(use_up, up_best, down_best)
        if trace:
            entries[index] = np.where(use_up, up_row, down_row)
        previous = (column, weight)
    return best, parents, entries


def _trace_columns(path, columns, levels, parents, entries, row):
    for column in range(len(columns) - 1, -1, -1):
        entry = int(entries[column, row])
        path.append((columns[column], levels[row]))
        if entry != row:
            path.append((columns[column], levels[entry]))
        row = int(parents[column, entry])
    return row


def _column_route(cost, columns, levels, first, last, cancelled):
    """Solve the forward raster path, allowing either direction within a vertical column."""
    best = np.full(len(levels), np.inf)
    best[first] = 0.
    _, parents, entries = _route_columns(cost, columns, levels, best, None, cancelled, trace=True)
    path = []
    _trace_columns(path, columns, levels, parents, entries, last)
    return np.asarray(path[::-1])


def _route_cost_block(columns, levels, sources, tolerance, start, stop, cancelled):
    # The preceding column is needed for diagonal moves across a block boundary.
    cost = _stack_costs(columns[max(0, start - 1):stop], levels, sources, tolerance, cancelled)
    return (cost[1:], (columns[start - 1], cost[0])) if start else (cost, None)


def _column_route_bounded(columns, levels, sources, tolerance, first, last, cancelled):
    """Keep cost blocks and tracing arrays bounded while solving a single exact route."""
    count = len(columns)
    # Balance the number of retained checkpoints with the size of each trace.
    block_size = max(1, min(ceil(sqrt(count)), _MAX_COST_CELLS // len(levels) - 1))
    checkpoints = []
    best = np.full(len(levels), np.inf)
    best[first] = 0.
    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        checkpoints.append((start, best))
        cost, previous = _route_cost_block(columns, levels, sources, tolerance, start, stop, cancelled)
        best, _, _ = _route_columns(cost, columns[start:stop], levels, best, previous, cancelled)

    path = []
    row = last
    # Recompute each block from its exact incoming cost vector. No constraint
    # is imposed on the row where the least-cost route crosses a boundary.
    for start, best in reversed(checkpoints):
        stop = min(start + block_size, count)
        cost, previous = _route_cost_block(columns, levels, sources, tolerance, start, stop, cancelled)
        _, parents, entries = _route_columns(cost, columns[start:stop], levels, best, previous, cancelled, trace=True)
        row = _trace_columns(path, columns[start:stop], levels, parents, entries, row)
    return np.asarray(path[::-1])


def _travel_path(passes, tolerance, cancelled, endpoints=None, *, edge_spacing=_TRAVEL_STEP_M):
    fine = passes[-1]
    if len(fine) < 2:
        return None
    if endpoints is None:
        coarse = passes[0]
        # The coarse minima can both land near the same end of a short surveyed
        # span. Use the finest observed endpoints when the coarse span cannot fit
        # even one minimum-length segment.
        if len(coarse) < 2 or np.linalg.norm(coarse[-1] - coarse[0]) < _MINIMUM_FIT_M:
            coarse = fine
        start, end = coarse[[0, -1]]
    else:
        edges = fine[[0, -1]]
        toward_center = fine[[1, -2]] - edges
        offset = endpoints - edges[:, 0]
        run = toward_center[:, 0]
        # Keep the site tile boundary station. Carry the local grade to it
        # when the measured support is close enough to the boundary.
        local = ((np.abs(offset) <= edge_spacing) & (np.abs(run) <= 2. * edge_spacing)
                 & (np.abs(offset) <= 4. * np.abs(run))
                 & (np.abs(toward_center[:, 1]) <= np.maximum(3. * tolerance, 4. * np.abs(run))))
        fraction = np.divide(offset, run, out=np.zeros(2), where=local & (run != 0.))
        start, end = np.column_stack((endpoints, edges[:, 1] + fraction * toward_center[:, 1]))
    if end[0] <= start[0]:
        return None
    cell = tolerance / 3.
    # Query the finer cost lattice along the requested quarter-foot travel
    # spacing. Vertical moves always retain the cost raster's cell spacing.
    steps = ceil((end[0] - start[0]) / _TRAVEL_STEP_M)
    used = [source for source in passes if len(source) >= 2]
    low = min(start[1], end[1], *(float(source[:, 1].min()) for source in used)) - 2 * tolerance
    high = max(start[1], end[1], *(float(source[:, 1].max()) for source in used)) + 2 * tolerance
    levels = ceil((high - low) / cell) + 1
    if levels > _MAX_SECTION_ROUTE_LEVELS or steps + 1 > _MAX_SECTION_ROUTE_CELLS:
        raise ValueError(f"A terrain cross section exceeds the routing limit with {steps + 1:,} travel stations "
                         f"and {levels:,} elevation levels. Reduce the cube or expanded tile width, "
                         "or increase Fit accuracy in Mesh Settings or Fit tolerance in Terrain.")
    along = np.rint(np.arange(1, steps) * (_TRAVEL_STEP_M / cell)) * cell + start[0]
    columns = np.r_[start[0], np.unique(along[(along > start[0]) & (along < end[0])]), end[0]]
    cells = len(columns) * levels
    if cells > _MAX_SECTION_ROUTE_CELLS:
        raise ValueError(f"A terrain cross section needs {cells:,} routing cells at the selected fit tolerance. "
                         "Reduce the cube or expanded tile width, or increase Fit accuracy in Mesh Settings "
                         "or Fit tolerance in Terrain.")
    elevations = low + np.arange(levels) * cell
    ix = np.rint((np.array([start[1], end[1]]) - low) / cell).astype(np.intp)
    if cells <= _MAX_COST_CELLS:
        costs = _stack_costs(columns, elevations, passes, tolerance, cancelled)
        path = _column_route(costs, columns, elevations, *ix, cancelled)
    else:
        path = _column_route_bounded(columns, elevations, passes, tolerance, *ix, cancelled)
    path[[0, -1]] = (start, end)
    return path


def _segment_moments(prefix, begin, end):
    x, z, xx, zz, xz = (prefix[end + 1] - prefix[begin]) / (end - begin + 1)
    variance_x, variance_z, covariance = xx - x * x, zz - z * z, xz - x * z
    rotation_x, rotation_y = variance_x - variance_z, 2 * covariance
    error = sqrt(max(0., .5 * (variance_x + variance_z - hypot(rotation_x, rotation_y))))
    return x, z, rotation_x, rotation_y, error


def _segment_fit(path, moments, begin, end):
    x, z, rotation_x, rotation_y, _ = moments
    angle = .5 * atan2(rotation_y, rotation_x)
    direction = np.array([cos(angle), sin(angle)])
    center = np.array([x, z])
    pair = path[[begin, end]]
    projection = center + ((pair - center) @ direction)[:, None] * direction
    # Keep the accepted station order and use the fitted heights on that span.
    fitted = np.column_stack((pair[:, 0], projection[:, 1]))
    length = float(np.linalg.norm(projection[1] - projection[0]))
    return fitted, length


def _join_fits(path, tolerance, cancelled):
    """Grow least-squares fits left to right and join successive fit endpoints."""
    x, z = path.T
    moments = np.column_stack((x, z, x * x, z * z, x * z))
    prefix = np.vstack((np.zeros(5), np.cumsum(moments, axis=0)))
    vertices, errors = [path[0]], []
    begin = 0
    while begin + 1 < len(path):
        _check(cancelled)
        good = None
        for end in range(begin + 1, len(path)):
            if end % 64 == 0:
                _check(cancelled)
            stats = _segment_moments(prefix, begin, end)
            if stats[-1] > tolerance:
                break
            good = stats
        else:
            end = len(path)
        if good is not None:
            fit, length = _segment_fit(path, good, begin, end - 1)
            if length >= _MINIMUM_FIT_M:
                vertices.extend(fit)
                errors.append(good[-1])
                begin = end
                continue
        begin += 1
    vertices.append(path[-1])
    if not errors:
        return None, None
    vertices = np.asarray(vertices)
    keep = np.r_[True, np.any(np.abs(np.diff(vertices, axis=0)) > 1e-9, axis=1)]
    return vertices[keep], max(errors)


def _profiles_along(points, axis, interval, thickness, tolerance, radius_m, cover_edges, widths_m, cancelled):
    across = 1 - axis
    order = np.argsort(points[:, across], kind="stable")
    stations = points[order, across]
    half = thickness / 2.
    lower, upper = stations[0] - half, stations[-1] + half
    if radius_m is not None:
        lower, upper = max(lower, -radius_m), min(upper, radius_m)
    first, last = ceil(lower / interval), floor(upper / interval)
    if last - first + 1 > _MAX_STATIONS:
        raise ValueError("Too many cross sections. Reduce the cube width or increase the section interval.")
    centers = np.arange(first, last + 1) * interval
    starts = np.searchsorted(stations, centers - half, side="left")
    stops = np.searchsorted(stations, centers + half, side="right")
    for station, start, stop in zip(centers, starts, stops, strict=True):
        _check(cancelled)
        if stop - start < 2:
            continue
        section = points[order[start:stop]][:, [axis, 2, across]]
        section[:, 2] -= station
        section = section[np.argsort(section[:, 0], kind="stable")]
        breaks = np.flatnonzero(np.diff(section[:, 0]) > _MAX_GAP_M) + 1
        for part in np.split(section, breaks):
            _check(cancelled)
            if len(part) < 2:
                continue
            centered = _center_section(part, widths_m, thickness, tolerance, cancelled)
            if len(centered) < 2:
                continue
            passes = [_low_points(centered, width, tolerance, reject_outliers=level > 0)
                      for level, width in enumerate(widths_m)]
            # Adjacent site tiles can share a measured station even when
            # their first and last coarse minima land away from the seam.
            endpoints = part[[0, -1], 0] if cover_edges else None
            path = _travel_path(passes, tolerance, cancelled, endpoints, edge_spacing=widths_m[-1])
            if path is None:
                continue
            fitted, rmse = _join_fits(path, tolerance, cancelled)
            if fitted is None:
                continue
            xyz = np.empty((len(fitted), 3))
            xyz[:, axis], xyz[:, 2] = fitted.T
            xyz[:, across] = station
            yield GroundProfile(axis, float(station), xyz, rmse, tuple(map(len, passes)))


def section_return_mask(xyz, interval_m, thickness_m, double=False):
    """Identify returns falling inside any of the selected cube's section slabs."""
    columns = np.asarray(xyz)[:, :2 if double else 1]
    stations = np.rint(columns / interval_m) * interval_m
    tolerance = np.spacing(np.abs(columns)) * 16
    return (np.abs(columns - stations) <= thickness_m / 2. + tolerance).any(axis=1)


def fit_cube_profiles(xyz, *, interval_m=DEFAULT_SECTION_INTERVAL_M, thickness_m=DEFAULT_SECTION_THICKNESS_M,
                      tolerance_m=DEFAULT_SECTION_TOLERANCE_M, double=False, radius_m=None, cover_edges=False,
                      preset="standard", cancelled=lambda: False):
    """Trace sections along cube Y, optionally adding crossed sections along cube X."""
    points = np.asarray(xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Ground profiles need cube XYZ observations.")
    settings = np.asarray([interval_m, thickness_m, tolerance_m])
    if not np.isfinite(settings).all() or np.any(settings <= 0.):
        raise ValueError("Section interval, thickness, and tolerance must be positive physical distances.")
    if radius_m is not None and (not np.isfinite(radius_m) or radius_m <= 0.):
        raise ValueError("Cross sections need a positive cube radius.")
    try:
        _, widths_ft = SECTION_PRESETS[preset]
    except (KeyError, TypeError) as error:
        raise ValueError("Choose a supported cross-section preset.") from error
    widths_m = tuple(width * _FOOT_M for width in widths_ft)
    _check(cancelled)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        points = points[finite]
    if len(points) < 2:
        return ()
    axes = (1, 0) if double else (1,)
    return tuple(profile for axis in axes for profile in
                 _profiles_along(points, axis, interval_m, thickness_m, tolerance_m, radius_m, cover_edges,
                                 widths_m, cancelled))
