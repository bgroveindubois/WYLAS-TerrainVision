"""Complete a raster-ground TIN while preserving surveyed grade edges."""

from contextlib import closing, nullcontext
from dataclasses import dataclass, replace
import re

import numpy as np
from scipy.spatial import cKDTree
import shapely

from survey_keymaps import KeymapProfile
from terrain_breakline_clearance import outside_breakline_clearance
from terrain_contour_spacing import spaced_contour_paths, validate_min_contour_spacing
from terrain_edge_alignment import align_terrain_edges
from terrain_ground_sampling import DEFAULT_TERRAIN_OCTREE_LEVEL, sparse_ground_indices, terrain_octree_cell_size
from terrain_island_cleanup import clean_tin_contour_islands
from terrain_products import validate_min_contour_vertices
from terrain_site_contours import contours_from_site_tin
from terrain_site_tin import build_site_tin
from topo_profile_promotion import accepted_site_tin_features
from topo_standards import standards_for
from topo_tin import TinMesh, _XY_EPSILON, _xy_unique


_FACE_BATCH = 16_384
_ABOVE_GROUND = re.compile(r"\b(?:above[\s_-]*ground|agl|roof|roofline|eaves)\b", re.IGNORECASE)
_BUILDING = re.compile(r"building|\bbldg?\d*\b|\.building[_.]", re.IGNORECASE)


@dataclass(frozen=True)
class RasterTinResult:
    products: dict
    mesh: TinMesh
    base_mesh: TinMesh
    breakline_mesh: TinMesh
    building_mesh: TinMesh
    breakline_ids: tuple
    breaklines: tuple
    effective_breaklines: tuple | None
    building_polygons: tuple
    contours: tuple
    report: dict


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _xyz(points, label):
    rows = np.asarray(points, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
        raise ValueError(f"{label} needs finite XYZ coordinates.")
    return rows


def _feature_labels(project, standards, layout, item):
    labels = [item.kind, project.rule_for(item.kind).layer, item.draft_code]
    if item.draft_code:
        try:
            code = standards.code_for(item.draft_code)
        except ValueError:
            pass
        else:
            labels.extend((code.name, code.layer, layout.feature_id(code, item.draft_code)))
    return " ".join(value for value in labels if value)


def raster_terrain_features(project, frame):
    """Collect accepted ground breaklines and enclosed building outlines separately."""
    standards = standards_for(project)
    layout = KeymapProfile.from_project(project, standards).layout
    labels = {item.id: _feature_labels(project, standards, layout, item)
              for item in project.features if item.status == "Accepted" and len(item.xyz) >= 2}
    entries = tuple((item.id, frame.project_to_metric(item.xyz))
                    for item in accepted_site_tin_features(project, standards)
                    if not _ABOVE_GROUND.search(labels[item.id].replace("_", " ")))
    outlines = []
    for item in project.features:
        if item.id not in labels or not _BUILDING.search(labels[item.id]):
            continue
        try:
            xy = np.asarray(item.xyz, dtype=float)
        except (TypeError, ValueError):
            continue
        if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy[:, :2]).all():
            continue
        # A planar outline remains a cutting boundary even without survey Z.
        xy = frame.project_to_metric(np.column_stack((xy[:, :2], np.zeros(len(xy)))))[:, :2]
        if len(xy) > 2 and np.linalg.norm(xy[0] - xy[-1]) <= _XY_EPSILON:
            xy[-1] = xy[0]
        if np.any(xy[1:] != xy[:-1]):
            outlines.append(shapely.LineString(xy))
    if not outlines:
        return entries, ()
    built = shapely.build_area(shapely.node(shapely.MultiLineString(outlines)))
    buildings = tuple(part for part in shapely.get_parts(shapely.make_valid(built))
                      if part.geom_type == "Polygon" and part.area > _XY_EPSILON**2)
    return entries, buildings


def _build_ground_mesh(points, spacing, *, breaklines=(), breakline_spacing_m=None, reference_xyz=None, clearance=0.,
                       wall_profile_reach_m=None, check_cancel=None, resources=None, progress=None):
    if len(points) < 3:
        raise ValueError("At least three terrain points are required after surface filtering.")
    # The requested final TIN has no interpolation distance cap. Passing the
    # full ground diameter leaves the Delaunay hull filled, while still
    # keeping hard lines inside that measured/fill extent.
    diameter = max(spacing, float(np.linalg.norm(np.ptp(points[:, :2], axis=0)))) * (1. + 1e-12)
    wall_options = {} if wall_profile_reach_m is None else {"wall_profile_reach_m": wall_profile_reach_m}
    return build_site_tin(points, breaklines, spacing, smooth=False, max_gap_m=diameter,
                          breakline_spacing_m=breakline_spacing_m,
                          breakline_clearance_m=clearance, crossing_support_xyz=reference_xyz,
                          wall_profile_spacing_m=clearance if clearance and breaklines else None,
                          check_cancel=check_cancel, resources=resources, progress=progress, **wall_options)


def _outside_buildings(mesh, buildings, *, check_cancel=None, resources=None, progress=None):
    """Cut only intersecting faces, interpolating their existing planes at new edges."""
    if not buildings:
        return mesh, 0
    footprint = shapely.union_all(buildings)
    polygons = shapely.get_parts(footprint)
    tree = shapely.STRtree(polygons)
    unchanged, clipped = [], []
    affected = new_count = 0
    batch = _FACE_BATCH if resources is None else max(1, min(_FACE_BATCH, resources.memory_bytes // 1024))
    for start in range(0, len(mesh.triangles), batch):
        _check(check_cancel)
        faces = mesh.triangles[start:start + batch]
        xyz = mesh.vertices[faces]
        geometry = shapely.polygons(xyz[:, :, :2])
        rows, _ = tree.query(geometry, predicate="intersects")
        rows = np.unique(rows)
        pieces = shapely.difference(geometry[rows], footprint)
        changed = ~shapely.equals(geometry[rows], pieces)
        removed_rows = rows[changed]
        affected += len(removed_rows)
        retain = np.ones(len(faces), dtype=bool)
        retain[removed_rows] = False
        unchanged.append(faces[retain])
        pieces = pieces[changed]
        if len(pieces):
            tessellated = shapely.constrained_delaunay_triangles(pieces)
            triangles, source = shapely.get_parts(tessellated, return_index=True)
            if len(triangles):
                source = xyz[removed_rows[source]]
                xy = shapely.get_coordinates(shapely.get_exterior_ring(triangles)).reshape(-1, 4, 2)[:, :3]
                anchor = source[:, 0]
                a, b = source[:, 1] - anchor, source[:, 2] - anchor
                delta = xy - anchor[:, None, :2]
                determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                u = (delta[:, :, 0] * b[:, None, 1] - delta[:, :, 1] * b[:, None, 0]) / determinant[:, None]
                v = (delta[:, :, 1] * a[:, None, 0] - delta[:, :, 0] * a[:, None, 1]) / determinant[:, None]
                z = anchor[:, None, 2] + u * a[:, None, 2] + v * b[:, None, 2]
                clipped.append(np.dstack((xy, z)).reshape(-1, 3))
                new_count += len(triangles)
                if resources is not None and 192 * (len(mesh.vertices) + 3 * new_count) > resources.memory_bytes:
                    raise ValueError("Building cutouts exceed the selected terrain RAM limit.")
        if progress is not None:
            progress((start + len(faces)) / len(mesh.triangles), "Cutting enclosed buildings from the TIN")
    if not affected:
        return mesh, 0
    suffix = np.concatenate(clipped) if clipped else np.empty((0, 3))
    vertices, remap = _xy_unique(np.concatenate((mesh.vertices, suffix)))
    faces = np.concatenate((*unchanged, np.arange(len(suffix), dtype=np.intp).reshape(-1, 3) + len(mesh.vertices)))
    faces = remap[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    if not len(faces):
        raise ValueError("The building outlines cover the entire terrain TIN.")
    used, index = np.unique(faces, return_inverse=True)
    return replace(mesh, vertices=vertices[used], triangles=index.reshape(-1, 3)), affected


def _building_contour_barriers(buildings):
    return tuple(np.column_stack((xy, np.zeros(len(xy)))) for polygon in buildings
                 for ring in (polygon.exterior, *polygon.interiors) if len(xy := np.asarray(ring.coords)))


def _contour_paths(raw, spacing, constraints, fixed_xyz, check_cancel, resources, *, progress=None):
    def guarded():
        used = 0
        for path in raw:
            used += path.nbytes + 160
            if resources is not None and used > resources.memory_bytes // 4:
                raise ValueError("The terrain contours exceed the selected RAM limit. Increase the cell resolution.")
            yield path

    paths = []
    with (closing(raw) if hasattr(raw, "close") else nullcontext()):
        for path in spaced_contour_paths(guarded(), spacing, breaklines=constraints, fixed_xyz=fixed_xyz,
                                        check_cancel=check_cancel, progress=progress):
            paths.append(path)
    return tuple(paths)


def _filter_islands(points, before, after, check_cancel):
    changed = after[np.abs(after[:, 2] - before[:, 2]) > 1e-9, :2]
    if not len(changed):
        return points
    index = cKDTree(changed)
    eligible = np.ones(len(points), dtype=bool)
    for start in range(0, len(points), _FACE_BATCH):
        _check(check_cancel)
        block = points[start:start + _FACE_BATCH, :2]
        distances, _ = index.query(block, distance_upper_bound=2 * _XY_EPSILON)
        eligible[start:start + len(block)] = ~np.isfinite(distances)
    return points[eligible]


def _profile_membership(points, profile_points, check_cancel):
    """Match generated XYZ, including after a project-coordinate round trip."""
    matched = np.zeros(len(points), dtype=bool)
    if not len(profile_points):
        return matched
    index = cKDTree(profile_points)
    for first in range(0, len(points), _FACE_BATCH):
        _check(check_cancel)
        block = points[first:first + _FACE_BATCH]
        distances, _ = index.query(block, distance_upper_bound=_XY_EPSILON)
        matched[first:first + len(block)] = np.isfinite(distances)
    return matched


def build_raster_tin(project, frame, combined, measured_9x, resolution_m, *, min_contour_vertices=25,
                     base_points=None, building_exclusions=True, add_breaklines=True, orient_faces=True,
                     breakline_profile_points=None, breakline_spacing_m=None, repair_spikes=False, contour_sor=False,
                     wall_profile_reach_m=None, max_contour_deflection_m=None, deflection_samples=2,
                     contour_straighten_m=None,
                     octree_level=DEFAULT_TERRAIN_OCTREE_LEVEL, octree_cell_m=None,
                     contour_interval_m=None, contour_vertex_spacing_m=None, min_open_contour_length_m=None,
                     min_island_area_m2=0., filter_short_contours=True, resources=None, progress=None,
                     check_cancel=None):
    """Build and trace editable TIN stages from measured and locally filled raster cells."""
    from project_tin import alignment_control_points

    if not np.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("Starting cell resolution must be positive.")
    if contour_straighten_m is not None and (not np.isfinite(contour_straighten_m) or contour_straighten_m <= 0.):
        raise ValueError("Contour straightening requires a positive horizontal distance.")
    minimum = validate_min_contour_vertices(min_contour_vertices)
    combined = _xyz(combined, "Combined ground")
    reference = _xyz(measured_9x, "Measured 9× ground")
    profiles = np.empty((0, 3)) if breakline_profile_points is None else _xyz(
        breakline_profile_points, "Breakline profile ground")
    clearance = resolution_m * 9.
    station_spacing = clearance if breakline_spacing_m is None else float(breakline_spacing_m)
    if not np.isfinite(station_spacing) or station_spacing <= 0.:
        raise ValueError("TIN breakline spacing must be a positive horizontal distance.")
    spacing = resolution_m * 3.
    if octree_cell_m is None:
        octree_cell_m = terrain_octree_cell_size(resolution_m, octree_level)
    interval = resolution_m / 2.
    final_interval = interval if contour_interval_m is None else float(contour_interval_m)
    final_spacing = spacing if contour_vertex_spacing_m is None else validate_min_contour_spacing(contour_vertex_spacing_m)
    if not np.isfinite(final_interval) or final_interval <= 0:
        raise ValueError("Final contour interval must be positive.")
    datum = frame.origin_m[2]
    entries, buildings = raster_terrain_features(project, frame)
    paths = tuple(path for _, path in entries)
    hard_paths = paths if add_breaklines else ()
    fixed = alignment_control_points(project, frame)

    def report(phase, message):
        _check(check_cancel)
        if progress is not None:
            progress(phase, message)

    def phase(start, end):
        return lambda fraction, message: report(start + fraction * (end - start), message)

    products, preparation = {}, {}
    if base_points is None:
        report(.0, "Clearing raster ground around surveyed breaklines")
        outside = outside_breakline_clearance(combined, paths, clearance, check_cancel=check_cancel)
        support = _profile_membership(combined[~outside], profiles, check_cancel)
        outside[~outside] = support
        filtered = combined[outside]
        preliminary = _build_ground_mesh(filtered, spacing, check_cancel=check_cancel, resources=resources,
                                         progress=phase(.02, .15)).mesh
        eligible = (~_profile_membership(preliminary.vertices, profiles, check_cancel) if len(profiles) else None)
        cleanup = clean_tin_contour_islands(preliminary, interval, datum, min_vertices=minimum, breaklines=paths,
                                            fixed_xyz=fixed, resources=resources, cache_contours=True,
                                            eligible_vertices=eligible,
                                            progress=phase(.16, .40), check_cancel=check_cancel)
        raw = iter(cleanup.cached_paths) if cleanup.cached_paths is not None else contours_from_site_tin(
            preliminary, interval, datum, filter_paths=False, resources=resources, progress=phase(.40, .44),
            check_cancel=check_cancel)
        milestones = iter((.40, .46))
        precontours = _contour_paths(
            raw, spacing, paths, fixed, check_cancel, resources,
            progress=lambda text: report(next(milestones, .46), f"Preliminary contours · {text}"))
        report(.48, "Applying the island filter to ground samples")
        ready = _filter_islands(filtered, preliminary.vertices, cleanup.mesh.vertices, check_cancel)
        report(.49, f"Sampling final ground with Octree {octree_level}")
        rows = sparse_ground_indices(ready, octree_cell_m, octree_level=octree_level, check_cancel=check_cancel)
        ground = ready[rows]
        if len(ground) < 3:
            raise ValueError("The octree filter kept fewer than three terrain points. Choose a smaller sampling cell.")
        products.update(_C_BreakFiltered=filtered, _PreCont=precontours, _Ready4Breaks=ready)
        preparation.update(excluded_clearance_count=len(combined) - len(filtered),
                           retained_profile_in_clearance_count=int(support.sum()),
                           removed_island_point_count=len(filtered) - len(ready), islands_removed=cleanup.removed_islands)
    else:
        report(.49, "Reading the selected terrain base points")
        ground = _xyz(base_points, "Selected base ground")
        if hard_paths:
            outside = outside_breakline_clearance(ground, hard_paths, clearance, check_cancel=check_cancel)
            support = _profile_membership(ground[~outside], profiles, check_cancel)
            outside[~outside] = support
            preparation["excluded_clearance_count"] = len(ground) - int(outside.sum())
            preparation["retained_profile_in_clearance_count"] = int(support.sum())
            ground = ground[outside]
    base_mesh = _build_ground_mesh(ground, spacing, check_cancel=check_cancel, resources=resources,
                                   progress=phase(.50, .54)).mesh
    if hard_paths:
        hard = _build_ground_mesh(ground, spacing, breaklines=hard_paths, breakline_spacing_m=station_spacing,
                                  reference_xyz=reference,
                                  clearance=clearance, wall_profile_reach_m=wall_profile_reach_m,
                                  resources=resources, check_cancel=check_cancel,
                                  progress=phase(.54, .77))
        breakline_mesh = hard.mesh
        effective = hard.effective_breaklines
    else:
        breakline_mesh, effective = base_mesh, None
        hard = None
    applied_buildings = buildings if building_exclusions else ()
    building_mesh, cut_faces = _outside_buildings(breakline_mesh, applied_buildings, resources=resources,
                                                   check_cancel=check_cancel, progress=phase(.77, .83))
    active = hard_paths if effective is None else effective
    if orient_faces:
        aligned = align_terrain_edges(building_mesh, reference, clearance, breaklines=active, fixed_xyz=fixed,
                                      resources=resources, check_cancel=check_cancel, progress=phase(.83, .90))
        mesh = aligned.mesh
    else:
        aligned, mesh = None, building_mesh
    cleaned = None
    if repair_spikes:
        from terrain_spike_repair import repair_isolated_spikes

        cleaned = repair_isolated_spikes(mesh, clearance, breaklines=active, fixed_xyz=fixed,
                                         resources=resources, check_cancel=check_cancel, progress=phase(.90, .93))
        mesh = cleaned.mesh
    # Preserve the exact contour Z and all hard-edge and building crossings.
    rings = _building_contour_barriers(applied_buildings)

    def trace_contours(surface, start, end):
        checking = start + .8 * (end - start)
        raw = contours_from_site_tin(
            surface, final_interval, datum, min_vertices=minimum, min_island_area_m2=min_island_area_m2,
            filter_paths=filter_short_contours, min_open_contour_length_m=min_open_contour_length_m,
            resources=resources, progress=phase(start, checking), check_cancel=check_cancel)
        milestones = iter((start, checking))
        return _contour_paths(raw, final_spacing, (*active, *rings), fixed, check_cancel, resources,
                              progress=lambda text: report(next(milestones, checking), f"Final contours · {text}"))

    filter_contours = contour_sor or max_contour_deflection_m is not None
    contours = trace_contours(mesh, .93 if repair_spikes else .90, .95 if filter_contours else .99)
    filtered_contours = None
    if filter_contours:
        from terrain_contour_sor import rebuild_tin_from_filtered_contours

        filtered_contours = rebuild_tin_from_filtered_contours(
            mesh, contours, breaklines=active, breakline_spacing_m=station_spacing if effective is None else None,
            sample_spacing_m=max(spacing, final_spacing), cell_size_m=spacing, fixed_xyz=fixed,
            statistical=contour_sor, max_deflection_m=max_contour_deflection_m,
            deflection_neighbors=deflection_samples, contour_barriers=rings, measured_xyz=reference,
            resources=resources, check_cancel=check_cancel, progress=phase(.95, .98))
        if filtered_contours.mesh is not mesh:
            mesh = filtered_contours.mesh
            contours = trace_contours(mesh, .98, .99)
    straightened = None
    straightened_vertices = 0
    if contour_straighten_m is not None:
        from terrain_contour_spline import straighten_contour_paths

        report(.99, "Straightening final ground contours within the supported TIN")
        straightened = straighten_contour_paths(
            contours, mesh, final_interval, contour_straighten_m, breaklines=(*active, *rings),
            fixed_xyz=fixed, resources=resources, check_cancel=check_cancel)
        straightened_vertices = sum(map(len, contours)) - sum(map(len, straightened.paths))
        contours = straightened.paths
    report(1., "Terrain TIN and contours ready")
    products.update(_GroundPnts=ground, _Contours=contours)
    counts = dict(**preparation, breakline_clearance_m=clearance, breakline_spacing_m=station_spacing,
                  ground_point_count=len(ground), octree_level=octree_level, octree_cell_m=octree_cell_m,
                  applied_breakline_count=len(hard_paths), building_count=len(applied_buildings),
                  resolved_breakline_crossings=0 if hard is None else hard.resolved_crossings,
                  unresolved_breakline_crossings=0 if hard is None else hard.ambiguous_crossings,
                  reordered_wall_sections=0 if hard is None else hard.reordered_wall_sections,
                  building_cut_face_count=cut_faces, face_count=len(mesh.triangles), contour_count=len(contours),
                  aligned_edge_count=0 if aligned is None else aligned.flipped_count,
                  edge_alignment_shift_m=0. if aligned is None else aligned.max_shift_m,
                  lowered_tin_spikes=0 if cleaned is None else cleaned.lowered_count,
                  raised_tin_pits=0 if cleaned is None else cleaned.raised_count,
                  max_tin_spike_adjustment_m=0. if cleaned is None else cleaned.max_shift_m,
                  contour_sor_samples=0 if filtered_contours is None else filtered_contours.input_count,
                  contour_filter_rejected=0 if filtered_contours is None else filtered_contours.rejected_count,
                  contour_sor_rejected=0 if filtered_contours is None else filtered_contours.sor_count,
                  contour_deflection_rejected=0 if filtered_contours is None else filtered_contours.deflection_count,
                  contour_sor_removed_ground=0 if filtered_contours is None else filtered_contours.removed_ground_count,
                  contour_sor_inserted_samples=0 if filtered_contours is None else filtered_contours.inserted_contour_count,
                  contour_sor_rebuilt_regions=0 if filtered_contours is None else filtered_contours.rebuilt_region_count,
                  contour_sor_skipped_regions=0 if filtered_contours is None else filtered_contours.skipped_region_count,
                  contour_straightened_paths=0 if straightened is None else straightened.smoothed_paths,
                  contour_straightened_vertices_removed=straightened_vertices,
                  contour_straightening_max_vertical_error_m=0. if straightened is None else straightened.max_deviation_m,
                  contour_interval_m=final_interval, contour_spacing_m=final_spacing)
    if aligned is not None and aligned.skipped_reason:
        counts["edge_alignment_skipped_reason"] = aligned.skipped_reason
    if cleaned is not None and cleaned.skipped_reason:
        counts["spike_repair_skipped_reason"] = cleaned.skipped_reason
    if filtered_contours is not None and filtered_contours.skipped_reason:
        counts["contour_sor_skipped_reason"] = filtered_contours.skipped_reason
    return RasterTinResult(products, mesh, base_mesh, breakline_mesh, building_mesh,
                           tuple(identifier for identifier, _ in entries) if add_breaklines else (),
                           hard_paths, effective, applied_buildings, contours, counts)
