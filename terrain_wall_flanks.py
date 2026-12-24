"""Filter isolated elevated returns in measured terrain flanks beside surveyed walls."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree
import shapely

from terrain_breakline_loft import _candidate_pairs, _station_lines
from terrain_gradebreak_fill import _MATE_PARALLEL_LIMIT, _MIN_WALL_RISE_M, _NARROW_WALL_WIDTH_M, _WALL_FACE_GRADE
from terrain_ground_cleanup import cleanup_wall_flank_groups
from topo_tin import _XY_EPSILON


_BATCH = 4_096
_MIN_NEAR_RAIL_POINTS = 6
_MIN_FLANK_POINTS = 12


@dataclass(frozen=True)
class _Flank:
    rows: np.ndarray
    fraction: np.ndarray
    support: np.ndarray
    level: int


@dataclass(frozen=True)
class _WallSwath:
    rail_ids: tuple[int, int]
    rails: np.ndarray
    flanks: tuple[_Flank, ...]


def _paired_rails(lines, spacing, check):
    """Yield common projected spans, excluding transverse and crossing rails."""
    spans = lines.spans
    delta = spans[:, 1] - spans[:, 0]
    lengths = np.linalg.norm(delta[:, :2], axis=1)
    tangent = delta[:, :2] / lengths[:, None]
    ordinary = abs(delta[:, 2]) < _WALL_FACE_GRADE * lengths
    parallel = np.sqrt(1. - _MATE_PARALLEL_LIMIT**2)
    for left, right in _candidate_pairs(lines.shapes, "dwithin", check, distance=spacing):
        similar = ordinary[left] & ordinary[right] & (abs(np.einsum("ij,ij->i", tangent[left], tangent[right])) >= parallel)
        for first, second in zip(left[similar], right[similar], strict=True):
            base = spans[first, 0, :2]
            axis = tangent[first]
            perpendicular = np.array([-axis[1], axis[0]])
            other = (spans[second, :, :2] - base) @ axis
            start = max(0., float(other.min()))
            end = min(lengths[first], float(other.max()))
            if end - start < .5 * spacing:
                continue
            station = np.array([start, end])
            a = spans[first, 0] + station[:, None] / lengths[first] * delta[first]
            b = spans[second, 0] + ((station - other[0]) / (other[1] - other[0]))[:, None] * delta[second]
            setback = (b[:, :2] - a[:, :2]) @ perpendicular
            height = b[:, 2] - a[:, 2]
            setback[abs(setback) < _XY_EPSILON] = 0.
            if (setback[0] * setback[1] < 0. or height[0] * height[1] <= 0.
                    or abs(setback).max() > spacing + _XY_EPSILON
                    or (abs(height) < np.maximum(_MIN_WALL_RISE_M, abs(setback) * _WALL_FACE_GRADE)).any()):
                continue
            toward = perpendicular * (-1. if setback.mean() < 0. else 1.)
            yield (first, second), a, b, toward


def _blocked_rays(starts, ends, barriers, building):
    rays = shapely.linestrings(np.stack((starts, ends), axis=1))
    blocked = np.zeros(len(rays), dtype=bool)
    rows, _ = barriers.query(rays, predicate="intersects")
    blocked[rows] = True
    if building is not None:
        blocked |= shapely.intersects(building, rays)
    return blocked


def _visible_flank(points, index, rail, outward, reach, barriers, building, check):
    axis = rail[1, :2] - rail[0, :2]
    length = np.linalg.norm(axis)
    axis /= length
    perpendicular = np.array([-axis[1], axis[0]])
    perpendicular *= 1. if perpendicular @ outward > 0. else -1.
    center = rail[:, :2].mean(axis=0) + .5 * reach * perpendicular
    rows = np.asarray(index.query_ball_point(center, np.hypot(.5 * length, .5 * reach) + _XY_EPSILON), dtype=np.intp)
    if len(rows) < _MIN_FLANK_POINTS:
        return rows[:0], np.empty(0), np.empty(0)
    offset = points[rows, :2] - rail[0, :2]
    along, across = offset @ axis, offset @ perpendicular
    usable = np.flatnonzero((along >= 0.) & (along <= length) & (across > 4. * _XY_EPSILON) & (across <= reach))
    visible = np.ones(len(usable), dtype=bool)
    for first in range(0, len(usable), _BATCH):
        check()
        local = usable[first:first + _BATCH]
        xy = points[rows[local], :2]
        start = xy - (across[local] - 2. * _XY_EPSILON)[:, None] * perpendicular
        visible[first:first + len(local)] = ~_blocked_rays(start, xy, barriers, building)
    local = usable[visible]
    return rows[local], along[local] / length, across[local]


def _find_flank(points, index, rail, mate, outward, reach, spacing, threshold, barriers, building, check):
    rows, fraction, distance = _visible_flank(points, index, rail, outward, reach, barriers, building, check)
    if len(rows) < _MIN_FLANK_POINTS:
        return None
    heights = rail[0, 2] + fraction * (rail[1, 2] - rail[0, 2])
    opposite = mate[0, 2] + fraction * (mate[1, 2] - mate[0, 2])
    own_error, opposite_error = abs(points[rows, 2] - heights), abs(points[rows, 2] - opposite)
    tolerance = np.minimum(max(2. * threshold, .15 * spacing), .40 * abs(heights - opposite))
    near = distance <= min(reach, 3. * spacing)
    owns = near & (own_error <= tolerance)
    others = near & (opposite_error <= tolerance)
    for selected, competing, level in ((owns, others, 0), (others, owns, 1)):
        if (selected.sum() >= max(_MIN_NEAR_RAIL_POINTS, 2 * competing.sum() + 1)
                and np.ptp(fraction[selected]) >= .20):
            return _Flank(rows, fraction, np.sort(fraction[selected]), level)
    return None


def _swath_positions(rails, fraction):
    return rails[:, :1] + (rails[:, 1:] - rails[:, :1]) * fraction[None, :, None]


def _supports_station(swath, fraction, length, spacing):
    supported = (fraction >= 0.) & (fraction <= 1.)
    for flank in swath.flanks:
        future = np.searchsorted(flank.support, fraction)
        before = flank.support[np.maximum(future - 1, 0)]
        after = flank.support[np.minimum(future, len(flank.support) - 1)]
        supported &= np.minimum(abs(before - fraction), abs(after - fraction)) * length <= spacing
    return supported


def _steeper_rows(swath, other, rail_id, fraction, spacing):
    """Compare only locally supported, same-side, narrow alternatives on a shared rail."""
    main_rail, other_rail = swath.rail_ids.index(rail_id), other.rail_ids.index(rail_id)
    own = _swath_positions(swath.rails, fraction)
    begin, end = other.rails[other_rail, :, :2]
    axis = end - begin
    length = np.linalg.norm(axis)
    unit = axis / length
    across = np.array([-unit[1], unit[0]])
    position = ((own[main_rail, :, :2] - begin) @ unit) / length
    supported = _supports_station(other, position, length, spacing)
    if not supported.any():
        return supported
    alternatives = _swath_positions(other.rails, position)
    before = own[1 - main_rail] - own[main_rail]
    after = alternatives[1 - other_rail] - alternatives[other_rail]
    first_run = np.linalg.norm(before[:, :2], axis=1)
    next_run = np.linalg.norm(after[:, :2], axis=1)
    first_side, next_side = before[:, :2] @ across, after[:, :2] @ across
    same_side = (first_side * next_side > 0.) | (abs(first_side) <= _XY_EPSILON) | (abs(next_side) <= _XY_EPSILON)
    same_rise = before[:, 2] * after[:, 2] > 0.
    compete = supported & same_side & same_rise & (first_run < _NARROW_WALL_WIDTH_M) & (next_run < _NARROW_WALL_WIDTH_M)
    if len(swath.flanks) != len(other.flanks):
        return compete & (len(swath.flanks) < len(other.flanks))
    # A comparison is meaningful only inside both swaths. Use nonzero
    # in-span rises without dividing on extrapolated zero-height endpoints.
    steeper = np.zeros(len(fraction), dtype=bool)
    rows = np.flatnonzero(compete)
    own_ratio = first_run[rows] / abs(before[rows, 2])
    other_ratio = next_run[rows] / abs(after[rows, 2])
    delta = other_ratio - own_ratio
    run_delta = next_run[rows] - first_run[rows]
    equal_grade = abs(delta) <= 1e-10
    equivalent = np.linalg.norm(after[rows] - before[rows], axis=1) <= _XY_EPSILON
    steeper[rows] = (delta < -1e-10) | (equal_grade & (
        (run_delta < -_XY_EPSILON) | (equivalent & (other.rail_ids < swath.rail_ids))))
    return steeper


def _select_flanks(swaths, spacing, check):
    by_rail = {}
    for index, swath in enumerate(swaths):
        for rail in swath.rail_ids:
            by_rail.setdefault(rail, []).append(index)
    groups = []
    for swath in swaths:
        check()
        for flank in swath.flanks:
            selected = np.ones(len(flank.rows), dtype=bool)
            for rail in swath.rail_ids:
                for other_id in by_rail[rail]:
                    other = swaths[other_id]
                    if other.rail_ids != swath.rail_ids:
                        check()
                        selected &= ~_steeper_rows(swath, other, rail, flank.fraction, spacing)
            if selected.all():
                groups.append(flank.rows)
            elif selected.sum() >= _MIN_FLANK_POINTS:
                # Avoid fitting one cloth across a winning wall in the middle
                # of a different pair's retained span.
                order = np.argsort(flank.fraction, kind="stable")
                changes = np.flatnonzero(np.diff(selected[order])) + 1
                for run in np.split(order, changes):
                    if len(run) >= _MIN_FLANK_POINTS and selected[run[0]]:
                        groups.append(flank.rows[run])
    return groups


def _flank_groups(points, lines, spacing, reach, cloth, threshold, building, resources, check):
    index = None
    barriers = shapely.STRtree(lines.shapes)
    memory = len(points) * 64 + len(lines.spans) * 256
    longest = max(8. * cloth, 16. * spacing, 2. * reach)
    swaths = []
    for rail_ids, first, second, toward in _paired_rails(lines, spacing, check):
        if index is None:
            if resources is not None and memory > resources.memory_bytes:
                raise ValueError("Wall flank filtering exceeds the selected terrain RAM limit.")
            index = cKDTree(points[:, :2])
        length = np.linalg.norm(first[1, :2] - first[0, :2])
        divisions = max(1, ceil(length / longest))
        halo = min(spacing / length, .20 / divisions)
        coincident = np.linalg.norm((first[:, :2] - second[:, :2]), axis=1).max() <= _XY_EPSILON
        for part in range(divisions):
            check()
            bounds = np.clip([part / divisions - halo, (part + 1) / divisions + halo], 0., 1.)
            a = first[0] + bounds[:, None] * (first[1] - first[0])
            b = second[0] + bounds[:, None] * (second[1] - second[0])
            left = _find_flank(points, index, a, b, -toward, reach, spacing, threshold, barriers, building, check)
            right = _find_flank(points, index, b, a, toward, reach, spacing, threshold, barriers, building, check)
            if left is not None and right is not None:
                valid = (left, right) if left.level == right.level else ()
            else:
                # A reversed or plan-coincident wall needs evidence from both sides.
                valid = tuple(item for item in (left, right) if item is not None and item.level == 0 and not coincident)
            if valid:
                memory += sum(len(flank.rows) * 32 for flank in valid)
                if resources is not None and memory > resources.memory_bytes:
                    raise ValueError("Wall flank filtering exceeds the selected terrain RAM limit.")
                swaths.append(_WallSwath(rail_ids, np.stack((a, b)), valid))
    return _select_flanks(swaths, spacing, check), barriers


def _removed_rows(points, rows, kept, barriers, building, spacing, threshold, workers, check):
    """Require several nearby visible retained returns below each proposed rejection."""
    confirmed = np.zeros(len(rows), dtype=bool)
    if len(kept) < _MIN_NEAR_RAIL_POINTS or len(kept) == len(rows):
        return confirmed
    surviving = points[rows[kept]]
    index = cKDTree(surviving[:, :2])
    rejected = np.ones(len(rows), dtype=bool)
    rejected[kept] = False
    candidates = np.flatnonzero(rejected)
    radius = max(spacing, 2. * threshold)
    for first in range(0, len(candidates), _BATCH):
        check()
        local = candidates[first:first + _BATCH]
        target = points[rows[local]]
        distance, neighbors = index.query(target[:, :2], k=_MIN_NEAR_RAIL_POINTS,
                                          distance_upper_bound=radius, workers=workers)
        hits, columns = np.nonzero(np.isfinite(distance))
        if not len(hits):
            continue
        retained = surviving[neighbors[hits, columns]]
        blocked = _blocked_rays(target[hits, :2], retained[:, :2], barriers, building)
        heights = np.full(distance.shape, np.nan)
        heights[hits[~blocked], columns[~blocked]] = retained[~blocked, 2]
        supported = np.isfinite(heights).sum(axis=1) >= 3
        if supported.any():
            local_heights = heights[supported]
            lowest = np.nanmin(local_heights, axis=1)
            highest = np.nanmax(local_heights, axis=1)
            agreed = highest - lowest <= max(3. * threshold, .30 * spacing)
            above = target[supported, 2] - highest > 2. * threshold
            confirmed[local[supported]] = agreed & above
    return confirmed


def filter_wall_flank_returns(xyz_m, breaklines, *, spacing_m, max_distance_m, cloth_resolution, cloth_threshold,
                              cloth_iterations=500, cloth_slope=True, csf_meters_per_unit=1., buildings=(),
                              resources=None, check_cancel=None, scratch=None):
    """Keep measured rows unless a supported wall-flank CSF isolates them above ground."""
    points = np.asarray(xyz_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Wall flank filtering requires metric XYZ observations.")
    sizes = (spacing_m, max_distance_m, cloth_resolution, cloth_threshold, csf_meters_per_unit)
    if not np.isfinite(sizes).all() or min(sizes) <= 0.:
        raise ValueError("Wall flank spacing, reach, and cloth settings must be finite and positive.")
    check = check_cancel if check_cancel is not None else lambda: None
    check()
    keep = np.ones(len(points), dtype=bool)
    report = {"wall_csf_flanks": 0, "wall_csf_rejected": 0}
    paths = tuple(np.asarray(path, dtype=float) for path in breaklines if len(path) >= 2)
    if not paths or len(points) < _MIN_FLANK_POINTS:
        return keep, report
    lines = _station_lines(paths, spacing_m, None, resources, check, prepared=True)
    if len(lines.spans) < 2:
        return keep, report
    building = shapely.union_all(buildings) if len(buildings) else None
    groups, barriers = _flank_groups(points, lines, spacing_m, max_distance_m, cloth_resolution,
                                      cloth_threshold, building, resources, check)
    if not groups:
        return keep, report
    results = cleanup_wall_flank_groups((points[rows] for rows in groups), cloth_resolution=cloth_resolution,
                                        cloth_iterations=cloth_iterations, cloth_threshold=cloth_threshold,
                                        cloth_slope=cloth_slope, csf_meters_per_unit=csf_meters_per_unit,
                                        check_cancel=check, scratch=scratch, resources=resources)
    protected = np.zeros(len(points), dtype=bool)
    workers = 1 if resources is None else resources.cpu_workers
    for rows, retained in zip(groups, results, strict=True):
        check()
        removed = _removed_rows(points, rows, retained, barriers, building, spacing_m, cloth_threshold, workers, check)
        keep[rows[removed]] = False
        protected[rows[~removed]] = True
    keep |= protected
    report.update(wall_csf_flanks=len(groups), wall_csf_rejected=int(np.count_nonzero(~keep)))
    return keep, report
