"""Build the recorded minimum/mean terrain raster stages from measured CSF ground."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.spatial import Delaunay, QhullError
import shapely

from site_profile_classification import TinElevationSampler
from terrain_breakline_clearance import outside_breakline_clearance
from terrain_ground_cleanup import _terrain_statistical_ground_mask
from terrain_site_contours import contours_from_site_tin
from terrain_site_tin import build_site_tin
from topo_tin import TinMesh, _XY_EPSILON


MINIMUM_STAGE = "WYLAS_Class2_Min"
AVERAGE_STAGE = "WYLAS_Class2_Min_3XAve"
CLEAN_STAGE = "WYLAS_Class2_Min_3XAve-SOR"
MEASURED_STAGE = "WYLAS_Class2_Min_3XAve_9XMin"
BREAKLINE_FILL_STAGE = "BreaklineFillPnts"
DEFAULT_INTERPOLATION_M = 200. * .3048
DEFAULT_BREAKLINE_PROFILE_REACH_M = 50. * .3048
_BLOCK = 65_536
_KEY = np.dtype([("x", np.int64), ("y", np.int64)])


@dataclass(frozen=True)
class RasterGroundStages:
    """Named stage points and enclosed gap geometry, all in the metric working frame."""

    points: dict[str, np.ndarray]
    gap_polygons: shapely.Geometry
    report: dict


def _empty():
    return np.empty((0, 3), dtype=np.float64)


def _cells(xy, origin, width):
    position = (xy - origin) / width
    # Nested grid divisions share the same origin. Allow only floating-point
    # rounding at exact boundaries, even in large projected coordinates.
    fuzz = 8. * np.spacing(np.maximum(np.abs(position), 1.))
    return np.floor(position + fuzz).astype(np.int64)


def _keys(cells):
    return np.ascontiguousarray(cells).view(_KEY).ravel()


def _lookup(cells, occupied):
    """Return positions and exact matches within a sorted cell-key array."""
    if not len(occupied):
        return np.zeros(len(cells), dtype=np.intp), np.zeros(len(cells), dtype=bool)
    rows = np.searchsorted(occupied, cells).clip(max=len(occupied) - 1)
    return rows, occupied[rows] == cells


def _minimum_rows(xyz, origin, width):
    x, y = _cells(xyz[:, :2], origin, width).T
    order = np.lexsort((xyz[:, 2], y, x))
    x, y = x[order], y[order]
    return order[np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1])]]


def _minimum_grid(xyz, origin, width, check, require):
    if not len(xyz):
        return _empty()
    parts, count = [], 0
    for first in range(0, len(xyz), 4 * _BLOCK):
        check()
        block = xyz[first:first + 4 * _BLOCK]
        require(count * 24 + len(block) * 128)
        kept = _minimum_rows(block, origin, width)
        parts.append(block[kept])
        count += len(kept)
    if len(parts) == 1:
        return parts[0]
    require(count * 144)
    candidates = np.vstack(parts)
    parts.clear()
    return candidates[_minimum_rows(candidates, origin, width)]


def _mean_grid(xyz, origin, width, check, require):
    if not len(xyz):
        return _empty()
    check()
    require(len(xyz) * 128)
    cells = _cells(xyz[:, :2], origin, width)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    cells = cells[order]
    first = np.r_[0, np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1)) + 1]
    count = np.diff(np.r_[first, len(xyz)])
    z = np.add.reduceat(xyz[order, 2], first) / count
    return np.column_stack((origin + (cells[first] + .5) * width, z))


def _grid_footprint(occupied, origin, width, check, require):
    """Build the occupied squares themselves so missing edge strips stay open."""
    if not len(occupied):
        return shapely.Polygon(), shapely.Polygon()
    check()
    require(len(occupied) * 64)
    order = np.lexsort((occupied[:, 0], occupied[:, 1]))
    x, y = occupied[order].T
    changes = np.flatnonzero((y[1:] != y[:-1]) | (x[1:] - x[:-1] != 1)) + 1
    starts, ends = np.r_[0, changes], np.r_[changes - 1, len(x) - 1]
    require(len(occupied) * 48 + len(starts) * 256)
    # Joining integer-indexed squares before applying the survey transform
    # avoids a sliver from floating-point differences at shared boundaries.
    # Reducing horizontal runs to strips also avoids a polygon per cell.
    parts = []
    for first in range(0, len(starts), _BLOCK):
        check()
        start, end = starts[first:first + _BLOCK], ends[first:first + _BLOCK]
        cells = shapely.box(x[start], y[start], x[end] + 1, y[start] + 1)
        try:
            part = shapely.coverage_union_all(cells)
        except shapely.errors.GEOSException:
            part = shapely.union_all(cells)
        parts.append(part if part.is_valid else shapely.union_all(cells))
    check()
    footprint = shapely.union_all(parts)
    regions = shapely.get_parts(footprint)
    if any(part.interiors for part in regions):
        domain = shapely.union_all([shapely.Polygon(part.exterior) if part.interiors else part for part in regions])
        gaps = domain.difference(footprint)
    else:
        domain, gaps = footprint, shapely.Polygon()

    def working(geometry):
        return shapely.transform(geometry, lambda xy: origin + xy * width)

    return working(domain), working(gaps)


def _mesh(xyz, maximum, check, require):
    if len(xyz) < 3:
        return TinMesh(xyz, np.empty((0, 3), dtype=np.intp))
    check()
    require(len(xyz) * 512)
    try:
        faces = Delaunay(xyz[:, :2]).simplices
    except QhullError:
        return TinMesh(xyz, np.empty((0, 3), dtype=np.intp))
    supported = np.empty(len(faces), dtype=bool)
    for first in range(0, len(faces), _BLOCK):
        check()
        corners = xyz[faces[first:first + _BLOCK], :2]
        delta = corners - np.roll(corners, 1, axis=1)
        supported[first:first + len(corners)] = (np.einsum("ijk,ijk->ij", delta, delta) <= maximum**2).all(axis=1)
    return TinMesh(xyz, faces[supported])


def _contour_vertices(mesh, interval, datum, spacing, check, require, resources):
    """Thin the fill guides by plan spacing while keeping contour ends and closure."""
    parts, rows = [], 0
    with np.errstate(invalid="raise"):
        for path in contours_from_site_tin(mesh, interval, datum, filter_paths=False, resources=resources,
                                           check_cancel=check):
            kept = [0]
            for row in range(1, len(path) - 1):
                if row % _BLOCK == 0:
                    check()
                offset = path[row, :2] - path[kept[-1], :2]
                if offset @ offset >= spacing**2:
                    kept.append(row)
            end = len(path) - 1
            if end > 0 and np.array_equal(path[0], path[end]):
                if len(kept) > 1 and np.linalg.norm(path[0, :2] - path[kept[-1], :2]) < spacing:
                    kept.pop()
                selected = path[kept]
            else:
                if len(kept) > 1 and np.linalg.norm(path[end, :2] - path[kept[-1], :2]) < spacing:
                    kept.pop()
                if end > 0:
                    kept.append(end)
                selected = path[kept]
            rows += len(selected)
            require(rows * 72)
            parts.append(selected)
    return np.vstack(parts) if parts else _empty()


def _grid_blocks(domain, origin, width, check):
    """Walk domain blocks without allocating a dense bounding-box raster."""
    low, high = (np.asarray(domain.bounds).reshape(2, 2) - origin) / width - .5
    first = np.ceil(low - 1.e-9).astype(np.int64)
    final = np.floor(high + 1.e-9).astype(np.int64)
    pending = [(first, final)]
    shapely.prepare(domain)
    while pending:
        check()
        start, end = pending.pop()
        extent = end - start + 1
        if (extent <= 0).any():
            continue
        minimum = origin + start * width
        maximum = origin + (end + 1) * width
        if not shapely.intersects(domain, shapely.box(*minimum, *maximum)):
            continue
        if int(extent[0]) * int(extent[1]) > _BLOCK:
            axis = int(np.argmax(extent))
            middle = start[axis] + (end[axis] - start[axis]) // 2
            a, b = end.copy(), start.copy()
            a[axis], b[axis] = middle, middle + 1
            pending.extend(((b, end), (start, a)))
            continue
        grid = np.column_stack((np.repeat(np.arange(start[0], end[0] + 1), extent[1]),
                                np.tile(np.arange(start[1], end[1] + 1), extent[0])))
        xy = origin + (grid + .5) * width
        inside = shapely.intersects_xy(domain, xy[:, 0], xy[:, 1])
        yield grid[inside], xy[inside]


def _breakline_coverage(paths, domain, reach, check, require):
    """Limit candidate cells to surveyed corridors inside the observed ground envelope."""
    parts = []
    vertices = 0
    for path in paths:
        check()
        coordinates = np.asarray(path, dtype=np.float64)
        vertices += len(coordinates)
        require(vertices * 512)
        parts.append(shapely.LineString(coordinates[:, :2]))
    corridor = shapely.union_all(shapely.buffer(parts, reach))
    return shapely.intersection(corridor, shapely.convex_hull(domain))


def _breakline_fill(coverage, sample, measured_keys, origin, width, building_mask, check, require):
    parts, row_count = [], 0
    for cells, xy in _grid_blocks(coverage, origin, width, check):
        missing = ~_lookup(_keys(cells), measured_keys)[1]
        if building_mask is not None:
            missing &= ~shapely.intersects_xy(building_mask, xy[:, 0], xy[:, 1])
        candidates = xy[missing]
        if not len(candidates):
            continue
        require(row_count * 72 + len(xy) * 112)
        z = sample(candidates)
        valid = np.isfinite(z)
        row_count += int(valid.sum())
        parts.append(np.column_stack((candidates[valid], z[valid])))
    return np.vstack(parts) if parts else _empty()


def _constrained_breakline_fill(measured, profiles, paths, coverage, measured_keys, origin, width, reach,
                                building_mask, check, require, resources, *, enforce_wall_faces=False):
    """Fill remaining corridor cells from faces tied to surveyed and measured ground."""
    check()
    support_region = shapely.buffer(coverage, width)
    if building_mask is not None:
        support_region = shapely.difference(support_region, building_mask)
    if support_region.is_empty:
        return _empty()
    shapely.prepare(support_region)
    raw_paths = (np.asarray(path, dtype=np.float64) for path in paths)
    paths = tuple(path for path in raw_paths if shapely.intersects(support_region, shapely.LineString(path[:, :2])))
    if not paths:
        return _empty()
    in_region = shapely.intersects_xy(support_region, measured[:, 0], measured[:, 1])
    observed = measured[in_region]
    source = observed[outside_breakline_clearance(observed, paths, width, check_cancel=check)]
    if len(source) < 3:
        return _empty()
    require(len(source) * 1536 + observed.nbytes)
    try:
        site = build_site_tin(source, paths, min(width, reach / 2.75), smooth=False,
                              max_gap_m=reach, coverage=support_region, breakline_spacing_m=width,
                              breakline_clearance_m=0., wall_profile_spacing_m=width,
                              wall_profile_reach_m=reach if enforce_wall_faces else None,
                              crossing_support_xyz=observed, resources=resources, check_cancel=check)
    except ValueError as error:
        # A corridor can be too narrow or sparse to supply any constrained
        # face. In that case, leave its remaining cells to the coarse stage.
        if str(error).startswith(("At least three sampled terrain points", "The sampled terrain",
                                   "The surveyed breaklines do not leave", "Could not build a supported terrain TIN")):
            return _empty()
        raise
    mesh = site.mesh
    active_paths = paths if site.effective_breaklines is None else site.effective_breaklines
    locked = ~outside_breakline_clearance(mesh.vertices, active_paths, 5. * _XY_EPSILON, check_cancel=check)
    corners = locked[mesh.triangles]
    # Ground-only faces do not carry survey elevations. Wall-only faces must
    # not spread an interpolated wall elevation into the raster ground.
    supported = mesh.triangles[corners.any(axis=1) & ~corners.all(axis=1)]
    if not len(supported):
        return _empty()
    require(len(mesh.vertices) * 32 + len(supported) * 448 + observed.nbytes)
    sampler = TinElevationSampler(TinMesh(mesh.vertices, supported))
    profile_keys = _keys(_cells(profiles[:, :2], origin, width))
    occupied = np.sort(np.r_[measured_keys, profile_keys])
    return _breakline_fill(coverage, sampler.elevations, occupied, origin, width, building_mask, check, require)


def _interpolate(average, mesh, domain, measured, measured_cells, origin, width, check, require,
                 resolved_cells=None, building_mask=None):
    if domain.is_empty:
        return _empty(), 0, 0, 0, 0
    occupied = np.sort(_keys(_cells(average[:, :2], origin, width)))
    observations = _keys(measured_cells)
    measured_order = observations.argsort()
    observations = observations[measured_order]
    keep = shapely.intersects_xy(domain, average[:, 0], average[:, 1])
    points = [average[keep]]
    row_count = int(keep.sum())
    part_count = measured_count = outside_hull = inside_hull = 0
    hull = None
    if len(mesh.triangles):
        require(len(mesh.triangles) * 448)
    sampler = TinElevationSampler(mesh) if len(mesh.triangles) else None
    for cells, xy in _grid_blocks(domain, origin, width, check):
        keys = _keys(cells)
        absent = ~_lookup(keys, occupied)[1]
        candidates = xy[absent]
        if not len(candidates):
            continue
        z = sampler.elevations(candidates) if sampler is not None else np.full(len(candidates), np.nan)
        part_count += int(np.count_nonzero(np.isfinite(z)))
        missed = np.flatnonzero(~np.isfinite(z))
        if len(missed):
            # A contour-derived surface may end just inside the surveyed edge.
            # Such occupied cells can keep their measured value without extrapolation.
            measured_rows, found = _lookup(keys[absent][missed], observations)
            z[missed[found]] = measured[measured_order[measured_rows[found]], 2]
            measured_count += int(found.sum())
        valid = np.isfinite(z)
        new_count = int(valid.sum())
        if new_count < len(candidates):
            unfilled = ~valid
            if resolved_cells is not None:
                unfilled[unfilled] = ~_lookup(keys[absent][unfilled], resolved_cells)[1]
            remaining = candidates[unfilled]
            if building_mask is not None:
                remaining = remaining[~shapely.intersects_xy(building_mask, remaining[:, 0], remaining[:, 1])]
            if len(remaining):
                if hull is None:
                    check()
                    require(len(mesh.vertices) * 192 + len(mesh.triangles) * 448)
                    hull = shapely.convex_hull(shapely.MultiPoint(mesh.vertices[:, :2]))
                    if hull.geom_type != "Polygon":
                        hull = shapely.Polygon()
                    shapely.prepare(hull)
                interior = int(np.count_nonzero(shapely.intersects_xy(hull, remaining[:, 0], remaining[:, 1])))
                inside_hull += interior
                outside_hull += len(remaining) - interior
        if new_count:
            row_count += new_count
            require(row_count * 72 + len(mesh.triangles) * 448)
            points.append(np.column_stack((candidates[valid], z[valid])))
    return np.vstack(points), part_count, measured_count, outside_hull, inside_hull


def build_raster_ground_stages(ground_xyz, initial_cell_m, *, vertical_cell_m=None,
                               max_interpolation_m=DEFAULT_INTERPOLATION_M, datum_m=0., resources=None,
                               progress=None, check_cancel=None, breakline_support=None, breakline_paths=(),
                               breakline_profile_reach_m=DEFAULT_BREAKLINE_PROFILE_REACH_M, building_exclusions=(),
                               constrain_breakline_gaps=False, enforce_wall_faces=False, wall_flank_filter=None):
    """Keep the raster intermediates and prioritize surveyed profiles near their paths.

    The optional support factory accepts measured XYZ, the 9× grid spacing,
    and the profile reach. Its sampler receives metric XY cell centers and
    returns an elevation or NaN per center. With surveyed paths, candidate
    cells can include open holes and strips near the paths inside the site.
    A sampler can also report junction sectors rejected by observed ground.
    The optional wall filter checks each measured flank before building the 9× grid.
    The optional constrained pass fills remaining cells from surveyed edges
    and measured heights within the same reach, keeping existing profile cells.
    """
    width = float(initial_cell_m)
    vertical = width if vertical_cell_m is None else float(vertical_cell_m)
    if not all(isfinite(value) and value > 0. for value in (width, vertical, max_interpolation_m)) or not isfinite(datum_m):
        raise ValueError("Terrain cell sizes and interpolation distance must be positive finite distances.")
    if not isfinite(breakline_profile_reach_m) or breakline_profile_reach_m <= 0.:
        raise ValueError("The breakline profile reach must be finite and positive.")
    ground = np.asarray(ground_xyz, dtype=np.float64)
    if ground.ndim != 2 or ground.shape[1] != 3 or len(ground) < 3:
        raise ValueError("CSF ground must contain at least three points for terrain rasterization.")
    stages = {}

    def check():
        if check_cancel is not None:
            check_cancel()

    def notify(fraction, message):
        check()
        if progress is not None:
            progress(fraction, message)

    def require(workspace):
        if resources is not None:
            retained = sum(array.nbytes for array in {id(value): value for value in stages.values()}.values())
            if workspace + retained > resources.memory_bytes:
                raise ValueError("The terrain raster stages exceed the selected RAM allowance. Increase the limit or use a larger starting cell.")

    minimum = np.full(2, np.inf)
    maximum = np.full(2, -np.inf)
    for first in range(0, len(ground), _BLOCK):
        check()
        block = ground[first:first + _BLOCK]
        if not np.isfinite(block).all():
            raise ValueError("CSF ground must contain only finite XYZ coordinates.")
        minimum = np.minimum(minimum, block[:, :2].min(axis=0))
        maximum = np.maximum(maximum, block[:, :2].max(axis=0))
    origin = np.floor(minimum / (243. * width)) * (243. * width)
    if not np.isfinite(origin).all() or np.max((maximum - origin) / width) >= 2. ** 51:
        raise ValueError("The starting cell is too small for this terrain extent.")

    notify(.02, "Rasterizing measured CSF ground at the starting cell size")
    stages[MINIMUM_STAGE] = _minimum_grid(ground, origin, width, check, require)
    notify(.17, "Averaging occupied cells at three times the starting size")
    averaged = stages[AVERAGE_STAGE] = _mean_grid(stages[MINIMUM_STAGE], origin, 3. * width, check, require)
    step = 9. * width
    wall_report = {}
    if wall_flank_filter is not None:
        notify(.23, "Checking crest and toe ground separately with cloth simulation")
        keep, wall_report = wall_flank_filter(averaged, step, breakline_profile_reach_m)
        if not keep.all():
            require(averaged.nbytes)
            averaged = averaged[keep]
    notify(.27, "Checking 15-point 3D neighborhoods for isolated elevations")
    if len(averaged) > 15:
        require(len(averaged) * 192)
        retain = _terrain_statistical_ground_mask(averaged, 15, .25, check, resources,
                                                   spacing_m=3. * width, threshold_m=vertical,
                                                   max_gap_m=9. * width)
        cleaned = averaged[retain]
    else:
        cleaned = averaged
    stages[CLEAN_STAGE] = cleaned
    notify(.39, "Rasterizing the cleaned last-low ground and tracing enclosed gaps")
    measured = stages[MEASURED_STAGE] = _minimum_grid(cleaned, origin, step, check, require)
    occupied = _cells(measured[:, :2], origin, step)
    domain, gaps = _grid_footprint(occupied, origin, step, check, require)
    occupied_keys = np.sort(_keys(occupied))
    building_mask = shapely.union_all(building_exclusions)
    if building_mask.is_empty:
        building_mask = None
    else:
        shapely.prepare(building_mask)

    breakline_fill = _empty()
    constrained_count = 0
    rejected_junction_sectors = 0
    if (breakline_support is not None or (constrain_breakline_gaps and len(breakline_paths))) and not domain.is_empty:
        notify(.43, "Filling terrain gaps with surveyed breakline profiles")
        coverage = (_breakline_coverage(breakline_paths, domain, breakline_profile_reach_m, check, require)
                    if len(breakline_paths) else gaps)
        if not coverage.is_empty:
            if breakline_support is not None:
                sample = breakline_support(measured, step, breakline_profile_reach_m)
                breakline_fill = _breakline_fill(coverage, sample, occupied_keys, origin, step, building_mask, check, require)
                rejected_junction_sectors = int(getattr(sample, "rejected_junction_sectors", 0))
            if constrain_breakline_gaps and len(breakline_paths):
                notify(.45, "Interpolating supported gaps from hard survey stations")
                extra = _constrained_breakline_fill(measured, breakline_fill, breakline_paths, coverage, occupied_keys,
                                                    origin, step, breakline_profile_reach_m, building_mask, check,
                                                    require, resources, enforce_wall_faces=enforce_wall_faces)
                constrained_count = len(extra)
                if constrained_count:
                    require((len(breakline_fill) + constrained_count) * 48)
                    breakline_fill = np.vstack((breakline_fill, extra))
    stages[BREAKLINE_FILL_STAGE] = breakline_fill
    breakline_keys = np.sort(_keys(_cells(breakline_fill[:, :2], origin, step)))

    coarse = averaged
    for factor in (27, 81, 243):
        coarse = stages[f"{factor}X"] = _minimum_grid(coarse, origin, factor * width, check, require)
    for number, factor in enumerate((243, 81, 27)):
        notify(.47 + .08 * number, f"Tracing {factor}× contour vertices for fill support")
        mesh = _mesh(stages[f"{factor}X"], max_interpolation_m, check, require)
        stages[f"{factor}X_ContVert"] = _contour_vertices(mesh, vertical / 2., datum_m, factor * width,
                                                         check, require, resources)

    notify(.72, "Interpolating the 9× fill raster within the supported distance")
    vertices = tuple(stages[f"{factor}X_ContVert"] for factor in (27, 81, 243))
    require(sum(array.nbytes for array in vertices))
    raw_fill = stages["RawFill"] = np.vstack(vertices)
    fill_average = _mean_grid(raw_fill, origin, step, check, require)
    fill_mesh = _mesh(fill_average, max_interpolation_m, check, require)
    fallback = ""
    # A flat or small site may have too few contour vertices to span any
    # triangle. Use measured grid heights only when that support is absent.
    if not len(fill_mesh.triangles) and not domain.is_empty:
        alternative = _mean_grid(cleaned, origin, step, check, require)
        fallback_mesh = _mesh(alternative, max_interpolation_m, check, require)
        if len(fallback_mesh.triangles):
            fill_mesh, fill_average = fallback_mesh, alternative
            fallback = CLEAN_STAGE
    fill, interpolated, kept_measured, outside_hull, inside_hull = _interpolate(
        fill_average, fill_mesh, domain, measured, occupied, origin, step, check, require,
        resolved_cells=breakline_keys if len(breakline_keys) else None, building_mask=building_mask)
    stages["FillPnts"] = fill
    notify(.92, "Adding raster fill to remaining enclosed gaps")
    buffer = shapely.buffer(gaps, 27. * width)
    shapely.prepare(buffer)
    extracted = fill[shapely.intersects_xy(buffer, fill[:, 0], fill[:, 1])]
    keys = _keys(_cells(extracted[:, :2], origin, step))
    missing = ~(_lookup(keys, occupied_keys)[1] | _lookup(keys, breakline_keys)[1])
    if building_mask is not None:
        missing &= ~shapely.intersects_xy(building_mask, extracted[:, 0], extracted[:, 1])
    raster_fill = stages["FillPnts_Extracted"] = extracted[missing]
    require((len(measured) + len(breakline_fill) + len(raster_fill)) * 24)
    stages["Combined"] = np.vstack((measured, breakline_fill, raster_fill))

    report = dict(stage_counts={name: len(points) for name, points in stages.items()},
                  ground_points=len(ground), sor_removed=len(averaged) - len(cleaned),
                  gap_count=len(shapely.get_parts(gaps)) if not gaps.is_empty else 0,
                  gap_area_m2=float(gaps.area), interpolated_points=interpolated,
                  unfilled_cells=outside_hull + inside_hull, unfilled_outside_guide_hull=outside_hull,
                  unfilled_inside_guide_hull=inside_hull,
                  measured_fill_edge_cells=kept_measured,
                  added_fill_points=len(breakline_fill) + len(raster_fill),
                  added_breakline_fill_points=len(breakline_fill), added_raster_fill_points=len(raster_fill),
                  added_constrained_breakline_fill_points=constrained_count,
                  rejected_junction_sectors=rejected_junction_sectors,
                  fill_source_fallback=fallback, breakline_fill_distance_m=breakline_profile_reach_m,
                  max_interpolation_m=float(max_interpolation_m), grid_origin_m=origin.tolist())
    report.update(wall_report)
    notify(1., "Raster terrain inputs ready")
    return RasterGroundStages(stages, gaps, report)
