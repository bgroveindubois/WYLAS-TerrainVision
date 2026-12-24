"""Persist and edit a project TIN independently of the original LAS."""

from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np
import shapely

from geo_io import CoordinateFrame
from terrain_breakline_clearance import DEFAULT_BREAKLINE_CLEARANCE_M, DEFAULT_BREAKLINE_SPACING_M, outside_breakline_clearance
from terrain_contour_spacing import DEFAULT_MIN_CONTOUR_SPACING_M, spaced_contour_paths, validate_min_contour_spacing
from terrain_contour_spline import _MAX_TURN, smooth_contour_paths, straighten_contour_paths
from terrain_drainage import (DEFAULT_DRAINAGE_MAX_RAISE_M, DrainageResult, condition_tin_drainage,
                              validate_drainage)
from terrain_ground_finish import GroundSmoothingResult, smooth_clean_ground
from terrain_island_cleanup import clean_tin_contour_islands, contours_after_island_cleanup
from terrain_products import (DEFAULT_MIN_CONTOUR_VERTICES, keep_contour, validate_min_contour_vertices,
                              validate_min_island_area)
from terrain_site_contours import contours_from_site_tin
from terrain_site_tin import build_site_tin
from topo_tin import TinMesh, _XY_EPSILON


@dataclass(frozen=True)
class TerrainTin:
    id: str
    name: str
    path: Path
    crs: str
    horizontal_unit: str
    vertical_unit: str
    origin_xyz: tuple[float, float, float]
    cell_size_m: float
    contour_interval_m: float
    point_count: int
    vertex_count: int
    face_count: int
    breakline_count: int
    contour_count: int
    notice: str = ""
    show_points: bool = False
    show_triangles: bool = False
    show_contours: bool = True
    show_surface: bool = False
    min_contour_vertices: int = DEFAULT_MIN_CONTOUR_VERTICES
    min_island_area_m2: float = 0.
    max_gap_m: float | None = None
    ground_spacing_m: float | None = None
    breakline_spacing_m: float | None = None
    drainage_radius_m: float = 0.
    drainage_max_raise_m: float = DEFAULT_DRAINAGE_MAX_RAISE_M
    drainage_raised_count: int = 0
    drainage_conditioned_basins: int = 0
    drainage_preserved_basins: int = 0
    drainage_actual_raise_m: float = 0.
    clean_contour_islands: bool = False
    islands_removed: int = 0
    islands_preserved: int = 0
    island_max_adjustment_m: float = 0.
    smooth_class7_ground: bool = False
    ground_smoothed_vertices: int = 0
    ground_smoothing_adjustment_m: float = 0.
    contour_spline_fitted: int = 0
    contour_spline_preserved: int = 0
    contour_spline_deviation_m: float = 0.
    breakline_clearance_m: float = DEFAULT_BREAKLINE_CLEARANCE_M
    preserve_measured: bool = False
    filter_short_contours: bool = True
    contour_vertex_spacing_m: float | None = None
    class7_path: Path | None = None
    cleaned_class7_path: Path | None = None
    support_mode: str = "measured"
    final_low_cell_m: float | None = None
    selected_ground_spacing_m: float | None = None
    interpolate_gaps: bool = True
    ground_offset_m: float = 0.
    project_breakline_ids: tuple[str | None, ...] | None = None
    excluded_project_breakline_ids: tuple[str, ...] = ()
    breakline_z_offsets_m: tuple[float, ...] = ()
    brush_versions: tuple[dict, ...] = ()
    brush_index: int = -1
    bridge_regions: tuple[dict, ...] = ()
    recovered_class7_count: int = 0
    min_open_contour_length_m: float = 0.
    ground_source_record: dict | None = None
    sparse_octree_level: int | None = None
    edge_alignment_limit_m: float | None = None
    edge_aligned_count: int = 0
    edge_alignment_actual_shift_m: float = 0.
    contour_smoothing_regions: tuple[dict, ...] = ()
    contour_blend_wkb: str = ""
    raster_recipe: dict = field(default_factory=dict)
    building_mask_wkb: str = ""
    map_rules: tuple[dict, ...] = ()

    @property
    def missing(self):
        return not self.path.is_file()

    @property
    def has_surface(self):
        return self.face_count > 0 and not self.missing

    @property
    def trace_open_length_m(self):
        return None if self.raster_recipe and not self.min_open_contour_length_m else self.min_open_contour_length_m

    @property
    def building_footprint(self):
        return shapely.from_wkb(self.building_mask_wkb) if self.building_mask_wkb else shapely.Polygon()

    def meshing_gap(self, bounds):
        if not self.raster_recipe or self.max_gap_m is not None:
            return self.max_gap_m
        low_x, low_y, high_x, high_y = bounds
        return max(self.cell_size_m, float(np.hypot(high_x - low_x, high_y - low_y)))

    def mesh_through_buildings(self, coverage):
        """Let remeshing cross existing holes so their exact outlines can be cut again."""
        return coverage.union(self.building_footprint.intersection(coverage.convex_hull)) if self.building_mask_wkb else coverage

    def cut_building_faces(self, mesh, *, check_cancel=None, resources=None):
        if not self.building_mask_wkb:
            return mesh
        from terrain_raster_tin import _outside_buildings

        return _outside_buildings(mesh, tuple(shapely.get_parts(self.building_footprint)),
                                  check_cancel=check_cancel, resources=resources)[0]


@dataclass(frozen=True)
class TinData:
    """Editable TIN data in the displayed project XYZ units."""

    samples: np.ndarray
    mesh: TinMesh
    breaklines: tuple[np.ndarray, ...]
    contours: tuple[np.ndarray, ...]
    manual_samples: np.ndarray
    unconditioned_z: np.ndarray | None = None
    pre_island_z: np.ndarray | None = None
    pre_smoothing_z: np.ndarray | None = None
    recovered_class7: np.ndarray | None = None
    bridge_samples: np.ndarray | None = None
    effective_breaklines: tuple[np.ndarray, ...] | None = None
    grade_reference: np.ndarray | None = None


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _packed_paths(paths):
    offsets = np.r_[0, np.cumsum([len(path) for path in paths], dtype=np.intp)]
    return (np.concatenate(paths) if paths else np.empty((0, 3))), offsets


def _xyz(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise ValueError("Project TIN geometry needs finite XYZ coordinates.")
    return result


def _paths(packed, offsets):
    vertices = _xyz(packed)
    if (offsets.ndim != 1 or not np.issubdtype(offsets.dtype, np.integer) or not len(offsets)
            or offsets[0] != 0 or offsets[-1] != len(vertices) or np.any(np.diff(offsets) < 2)):
        raise ValueError("Project TIN paths have invalid vertex offsets.")
    return tuple(vertices[start:end] for start, end in zip(offsets[:-1], offsets[1:], strict=True))


def _write_asset(path, data, check_cancel=None):
    breaklines, breakline_offsets = _packed_paths(data.breaklines)
    contours, contour_offsets = _packed_paths(data.contours)
    revisions = {key: values for key in ("unconditioned_z", "pre_island_z", "pre_smoothing_z")
                 if (values := getattr(data, key)) is not None}
    arrays = dict(samples=data.samples, vertices=data.mesh.vertices, faces=data.mesh.triangles,
                  breaklines=breaklines, breakline_offsets=breakline_offsets, contours=contours,
                  contour_offsets=contour_offsets, manual_samples=data.manual_samples, **revisions)
    for name in ("recovered_class7", "bridge_samples", "grade_reference"):
        if (points := getattr(data, name)) is not None:
            arrays[name] = points
    if data.effective_breaklines is not None:
        arrays["effective_breaklines"], arrays["effective_breakline_offsets"] = _packed_paths(data.effective_breaklines)
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in arrays.items():
            _check(check_cancel)
            with archive.open(f"{name}.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)


def load_project_tin(model, *, include_reference=True):
    try:
        with np.load(model.path, allow_pickle=False) as archive:
            samples, vertices = _xyz(archive["samples"]), _xyz(archive["vertices"])
            faces = archive["faces"]
            empty_raster = bool(model.raster_recipe) and not model.raster_recipe.get("base_layer_id")
            if (faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer)
                    or (not len(faces) and not empty_raster)
                    or (len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)))):
                raise ValueError("Project TIN faces have invalid vertex indices.")
            breaklines = _paths(archive["breaklines"], archive["breakline_offsets"])
            contours = _paths(archive["contours"], archive["contour_offsets"])
            manual = archive["manual_samples"]
            if manual.shape != (len(samples),) or manual.dtype != np.dtype(bool):
                raise ValueError("Project TIN survey sample flags do not match the points.")
            base_z = archive["unconditioned_z"] if "unconditioned_z" in archive else None
            if base_z is not None and (base_z.shape != (len(vertices),) or not np.isfinite(base_z).all()):
                raise ValueError("Project TIN drainage elevations do not match the vertices.")
            before_islands = archive["pre_island_z"] if "pre_island_z" in archive else None
            if before_islands is not None and (before_islands.shape != (len(vertices),)
                                               or not np.isfinite(before_islands).all()):
                raise ValueError("Project TIN elevations before island cleanup do not match the vertices.")
            before_smoothing = archive["pre_smoothing_z"] if "pre_smoothing_z" in archive else None
            if before_smoothing is not None and (before_smoothing.shape != (len(vertices),)
                                                 or not np.isfinite(before_smoothing).all()):
                raise ValueError("Project TIN elevations before smoothing do not match the vertices.")
            recovered = _xyz(archive["recovered_class7"]) if "recovered_class7" in archive else None
            bridge_samples = _xyz(archive["bridge_samples"]) if "bridge_samples" in archive else None
            effective = (_paths(archive["effective_breaklines"], archive["effective_breakline_offsets"])
                         if "effective_breaklines" in archive else None)
            reference = (_xyz(archive["grade_reference"])
                         if include_reference and "grade_reference" in archive else None)
    except (BadZipFile, EOFError, KeyError, TypeError) as error:
        raise ValueError("Project TIN geometry could not be read.") from error
    return TinData(samples, TinMesh(vertices, faces, model.notice), breaklines, contours, manual, base_z, before_islands,
                   before_smoothing, recovered, bridge_samples, effective, reference)


def _restore_surface_heights(mesh, elevations, frame):
    if elevations is None:
        return mesh
    points = mesh.vertices.copy()
    points[:, 2] = (elevations - frame.origin_xyz[2]) * frame.vertical_factor
    return replace(mesh, vertices=points)


def project_tin_frame(project, model):
    """Use the TIN's stored working frame and the current export settings."""
    settings = dict(project.settings, project_crs=model.crs or "local",
                    horizontal_unit=model.horizontal_unit, vertical_unit=model.vertical_unit)
    frame = CoordinateFrame(replace(project, datasets=[], settings=settings))
    frame.origin_xyz = np.asarray(model.origin_xyz)
    frame.origin_m = frame.origin_xyz * [frame.horizontal_factor, frame.horizontal_factor, frame.vertical_factor]
    return frame


def alignment_control_points(project, frame, fixed_xyz=()):
    """Collect independent control XY together with manually fixed ground."""
    from survey_store import available_controls

    points = []
    for control in available_controls(project):
        try:
            xyz = np.asarray(control.get("xyz"), dtype=float)
        except (TypeError, ValueError):
            continue
        if xyz.shape == (3,) and np.isfinite(xyz).all():
            points.append(xyz)
    return np.vstack((np.asarray(fixed_xyz, dtype=float).reshape(-1, 3),
                      frame.project_to_metric(np.asarray(points, dtype=float).reshape(-1, 3))))


def contour_smoothing_footprint(regions):
    from terrain_brush import TerrainBrushStroke, brush_footprint

    return shapely.union_all([brush_footprint(TerrainBrushStroke("smooth", region["centers"], region["radius"]))
                              for region in regions])


def raster_contour_straightening_m(raster_recipe):
    settings = (raster_recipe or {}).get("settings", {})
    enabled = settings.get("contour_straightening", settings.get("ground_input") in ("class2", "all"))
    if enabled:
        return 3. * settings["resolution_m"]
    return None


def _trace_tin_contours(mesh, frame, breaklines, fixed_xyz, interval, *, minimum, area, vertex_spacing, filter_short,
                        smooth, clearance, min_open_length=0., islands=None, progress=None, check_cancel=None,
                        resources=None, smoothing_regions=(), blend_wkb="", straightening_m=None):
    if progress is not None:
        progress(.1, "Tracing final TIN contours")
    _check(check_cancel)
    trace_progress = None if progress is None else lambda fraction, text: progress(.1 + .65 * fraction, text)
    if islands is not None:
        traced = contours_after_island_cleanup(islands, interval, frame.origin_m[2],
                                               resources=resources, progress=trace_progress, check_cancel=check_cancel)
    else:
        traced = contours_from_site_tin(mesh, interval, frame.origin_m[2], min_vertices=minimum,
                                       min_island_area_m2=area, filter_paths=filter_short,
                                       min_open_contour_length_m=min_open_length,
                                       resources=resources, progress=trace_progress, check_cancel=check_cancel)
    curves = None
    with closing(traced) as stream:
        paths = ((path for path in stream if keep_contour(path, minimum, area,
                                                          min_open_contour_length_m=min_open_length))
                 if islands is not None and filter_short else stream)
        if filter_short and blend_wkb:
            from terrain_local_contours import filter_blend_contours

            paths = filter_blend_contours(paths, mesh, shapely.from_wkb(blend_wkb), minimum, check_cancel=check_cancel)
        if smooth:
            raw_paths = tuple(paths)
            if progress is not None:
                progress(.76, "Fitting contours on cleaned ground")
            curves = smooth_contour_paths(raw_paths, mesh, interval, breaklines=breaklines,
                                         fixed_xyz=fixed_xyz, breakline_clearance_m=clearance,
                                         resources=resources, check_cancel=check_cancel)
            paths = curves.paths
        spaced = spaced_contour_paths(paths, vertex_spacing, breaklines=breaklines, fixed_xyz=fixed_xyz,
                                      max_turn_rad=_MAX_TURN if smooth else None, check_cancel=check_cancel)
        if smoothing_regions:
            footprint = contour_smoothing_footprint(smoothing_regions)
            if progress is not None:
                progress(.8, "Fitting contours inside the smooth strokes")
            local_fit = smooth_contour_paths(spaced, mesh, interval, breaklines=breaklines, fixed_xyz=fixed_xyz,
                                             breakline_clearance_m=0., resources=resources, check_cancel=check_cancel,
                                             footprint=footprint)
            spaced = local_fit.paths
            if curves is None:
                curves = local_fit
        if straightening_m is not None:
            if progress is not None:
                progress(.83, "Straightening final ground contours within the supported TIN")
            straightened = straighten_contour_paths(
                spaced, mesh, interval, straightening_m, breaklines=breaklines, fixed_xyz=fixed_xyz,
                resources=resources, check_cancel=check_cancel)
            spaced = straightened.paths
        return tuple(frame.from_metric(path) for path in spaced), curves


def _stage_tin_data(folder, data, progress, check_cancel):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.npz"
    if progress is not None:
        progress(.9, "Storing editable TIN geometry")
    try:
        _check(check_cancel)
        _write_asset(path, data, check_cancel)
        _check(check_cancel)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path.resolve()


def stage_empty_raster_tin(folder, model, recipe, *, check_cancel=None):
    """Store an editable terrain recipe after its base input is removed."""
    xyz = np.empty((0, 3))
    mesh = TinMesh(xyz, np.empty((0, 3), dtype=np.intp))
    data = TinData(xyz, mesh, (), (), np.empty(0, dtype=bool))
    path = _stage_tin_data(folder, data, None, check_cancel)
    return replace(model, path=path, raster_recipe=recipe, project_breakline_ids=None,
                   point_count=0, vertex_count=0, contour_count=0, face_count=0, breakline_count=0,
                   building_mask_wkb="", notice="Add a base layer to rebuild this TIN.")


def create_project_tin(folder, name, frame, samples, mesh, breaklines, cell_size_m, contour_interval_m, *,
                       min_contour_vertices=DEFAULT_MIN_CONTOUR_VERTICES, min_island_area_m2=0., max_gap_m=None,
                       ground_spacing_m=None, breakline_spacing_m=None, drainage_radius_m=0.,
                       drainage_max_raise_m=DEFAULT_DRAINAGE_MAX_RAISE_M, drainage=None,
                       clean_contour_islands=False, islands=None,
                       smooth_class7_ground=False, ground_finish=None,
                       breakline_clearance_m=DEFAULT_BREAKLINE_CLEARANCE_M, preserve_measured=False,
                       filter_short_contours=True, contour_vertex_spacing_m=DEFAULT_MIN_CONTOUR_SPACING_M,
                       manual_samples=None, progress=None, check_cancel=None, resources=None,
                       cleaned_class7_path=None, support_mode="measured", final_low_cell_m=None,
                       selected_ground_spacing_m=None, interpolate_gaps=True, project_breakline_ids=None,
                       recovered_class7=None, bridge_samples=None, effective_breaklines=None, bridge_regions=(),
                       min_open_contour_length_m=0., grade_reference=None, sparse_octree_level=None,
                       edge_alignment_limit_m=None, edge_aligned_count=0, edge_alignment_actual_shift_m=0.,
                       contour_smoothing_regions=(), contour_blend_wkb="", traced_contours=None,
                       raster_recipe=None, building_mask_wkb=""):
    """Stage a measured terrain mesh and its editable inputs for manual save."""
    if not np.isfinite(cell_size_m) or cell_size_m <= 0.:
        raise ValueError("The TIN sample spacing must be positive.")
    if not np.isfinite(contour_interval_m) or contour_interval_m <= 0.:
        raise ValueError("The TIN contour interval must be positive.")
    min_contour_vertices = validate_min_contour_vertices(min_contour_vertices)
    vertex_spacing = validate_min_contour_spacing(contour_vertex_spacing_m)
    min_island_area_m2 = validate_min_island_area(min_island_area_m2)
    from terrain_products import validate_min_open_contour_length

    min_open_contour_length_m = validate_min_open_contour_length(min_open_contour_length_m)
    if not np.isfinite(breakline_clearance_m) or breakline_clearance_m < 0.:
        raise ValueError("Breakline clearance must be finite and nonnegative.")
    radius, max_raise = validate_drainage(drainage_radius_m, drainage_max_raise_m)
    if manual_samples is None:
        manual_samples = np.zeros(len(samples), dtype=bool)
    constraints = breaklines if effective_breaklines is None else effective_breaklines
    smooth = bool(smooth_class7_ground and ground_spacing_m is not None)
    pre_smoothing_z = None
    if smooth:
        if ground_finish is None:
            if progress is not None:
                progress(.02, "Smoothing the cleaned class 7 surface")
            ground_finish = smooth_clean_ground(mesh, breaklines=constraints, fixed_xyz=samples[manual_samples],
                                                breakline_clearance_m=breakline_clearance_m, resources=resources,
                                                check_cancel=check_cancel)
        if ground_finish.adjusted_vertices:
            pre_smoothing_z = mesh.vertices[:, 2] / frame.vertical_factor + frame.origin_xyz[2]
        mesh = ground_finish.mesh
    if radius > 0. and drainage is None:
        drainage = condition_tin_drainage(mesh, radius, max_raise_m=max_raise, breaklines=constraints,
                                         fixed_xyz=samples[manual_samples], check_cancel=check_cancel)
    base_z = None
    if drainage is not None:
        if drainage.raised_count:
            base_z = mesh.vertices[:, 2] / frame.vertical_factor + frame.origin_xyz[2]
        mesh = drainage.mesh
    pre_island_z = None
    if clean_contour_islands:
        if islands is None:
            if progress is not None:
                progress(.085, "Checking rejected contour islands against the terrain mesh")
            islands = clean_tin_contour_islands(mesh, contour_interval_m, frame.origin_m[2],
                                               min_vertices=min_contour_vertices, min_island_area_m2=min_island_area_m2,
                                               breaklines=constraints, fixed_xyz=samples[manual_samples],
                                               resources=resources, cache_contours=True, check_cancel=check_cancel)
        if islands.adjusted_vertices:
            pre_island_z = mesh.vertices[:, 2] / frame.vertical_factor + frame.origin_xyz[2]
        mesh = islands.mesh
    if traced_contours is None:
        traced_contours = _trace_tin_contours(
            mesh, frame, constraints, samples[manual_samples], contour_interval_m, minimum=min_contour_vertices,
            area=min_island_area_m2, vertex_spacing=vertex_spacing, filter_short=filter_short_contours,
            min_open_length=None if raster_recipe and not min_open_contour_length_m else min_open_contour_length_m,
            smooth=smooth, clearance=breakline_clearance_m, islands=islands, progress=progress,
            check_cancel=check_cancel, resources=resources, smoothing_regions=contour_smoothing_regions,
            blend_wkb=contour_blend_wkb, straightening_m=raster_contour_straightening_m(raster_recipe))
    contours, curves = traced_contours
    data = TinData(frame.from_metric(samples), TinMesh(frame.from_metric(mesh.vertices), mesh.triangles, mesh.notice),
                   tuple(frame.from_metric(path) for path in breaklines), contours, manual_samples, base_z, pre_island_z,
                   pre_smoothing_z, None if recovered_class7 is None else frame.from_metric(recovered_class7),
                   None if bridge_samples is None else frame.from_metric(bridge_samples),
                   None if effective_breaklines is None else tuple(frame.from_metric(path) for path in constraints),
                   None if grade_reference is None else frame.from_metric(_xyz(grade_reference)))
    path = _stage_tin_data(folder, data, progress, check_cancel)
    return TerrainTin(uuid4().hex, name, path, frame.project_crs.to_wkt() if frame.project_crs else "",
                      frame.horizontal_unit, frame.vertical_unit, tuple(map(float, frame.origin_xyz)),
                      float(cell_size_m), float(contour_interval_m), len(data.samples), len(mesh.vertices),
                      len(mesh.triangles), len(data.breaklines), len(contours), mesh.notice,
                      min_contour_vertices=min_contour_vertices, min_island_area_m2=min_island_area_m2,
                      max_gap_m=max_gap_m, ground_spacing_m=ground_spacing_m, breakline_spacing_m=breakline_spacing_m,
                      drainage_radius_m=radius, drainage_max_raise_m=max_raise,
                      drainage_raised_count=0 if drainage is None else drainage.raised_count,
                      drainage_conditioned_basins=0 if drainage is None else drainage.conditioned_basins,
                      drainage_preserved_basins=0 if drainage is None else drainage.preserved_basins,
                      drainage_actual_raise_m=0. if drainage is None else drainage.max_raise_m,
                      clean_contour_islands=clean_contour_islands,
                      islands_removed=0 if islands is None else islands.removed_islands,
                      islands_preserved=0 if islands is None else islands.preserved_islands,
                      island_max_adjustment_m=0. if islands is None else islands.max_adjustment_m,
                      smooth_class7_ground=smooth,
                      ground_smoothed_vertices=0 if ground_finish is None else ground_finish.adjusted_vertices,
                      ground_smoothing_adjustment_m=0. if ground_finish is None else ground_finish.max_adjustment_m,
                      contour_spline_fitted=0 if curves is None else curves.smoothed_paths,
                      contour_spline_preserved=0 if curves is None else curves.preserved_paths,
                      contour_spline_deviation_m=0. if curves is None else curves.max_deviation_m,
                      breakline_clearance_m=breakline_clearance_m, preserve_measured=preserve_measured,
                      filter_short_contours=filter_short_contours, contour_vertex_spacing_m=vertex_spacing,
                      cleaned_class7_path=cleaned_class7_path, support_mode=support_mode,
                      final_low_cell_m=final_low_cell_m, selected_ground_spacing_m=selected_ground_spacing_m,
                      interpolate_gaps=interpolate_gaps, project_breakline_ids=project_breakline_ids,
                      bridge_regions=tuple(bridge_regions),
                      min_open_contour_length_m=min_open_contour_length_m,
                      sparse_octree_level=sparse_octree_level, edge_alignment_limit_m=edge_alignment_limit_m,
                      edge_aligned_count=edge_aligned_count, edge_alignment_actual_shift_m=edge_alignment_actual_shift_m,
                      contour_smoothing_regions=tuple(contour_smoothing_regions),
                      contour_blend_wkb=contour_blend_wkb,
                      raster_recipe=raster_recipe or {}, building_mask_wkb=building_mask_wkb,
                      recovered_class7_count=0 if recovered_class7 is None else len(recovered_class7))


def stage_tin_elevations(project, model, folder, saved, frame, vertices_m, samples_m, constraints_m, *,
                         progress=None, check_cancel=None, resources=None, traced_contours=None):
    """Retrace an elevation edit on the saved XY geometry and face indexes."""
    _check(check_cancel)
    if (vertices_m.shape != saved.mesh.vertices.shape or samples_m.shape != saved.samples.shape):
        raise ValueError("An elevation edit must preserve the TIN's point and vertex indexes.")
    mesh = replace(saved.mesh, vertices=vertices_m)
    spacing = terrain_contour_spacing(model)
    active = (constraints_m if saved.effective_breaklines is None
              else tuple(frame.project_to_metric(path) for path in saved.effective_breaklines))
    if traced_contours is None and (model.contour_count and
            0 < np.count_nonzero(abs(vertices_m[:, 2] - frame.project_to_metric(saved.mesh.vertices)[:, 2]) > 1e-10)
            <= max(1, len(vertices_m) // 20)):
        from terrain_local_contours import patch_site_contours

        before = replace(saved.mesh, vertices=frame.project_to_metric(saved.mesh.vertices))
        original = tuple(frame.project_to_metric(path) for path in saved.contours)
        local = patch_site_contours(
            before, mesh, original, model.contour_interval_m, frame.origin_m[2],
            min_vertices=model.min_contour_vertices, min_island_area_m2=model.min_island_area_m2,
            filter_paths=model.filter_short_contours, min_open_contour_length_m=model.trace_open_length_m,
            vertex_spacing_m=spacing, breaklines=active, fixed_xyz=samples_m[saved.manual_samples],
            resources=resources, check_cancel=check_cancel,
            progress=None if progress is None else lambda fraction, message: progress(.1 + .75 * fraction, message))
        if local is not None:
            preserved = {id(path): project_path for path, project_path in zip(original, saved.contours, strict=True)}
            traced_contours = (tuple(preserved[id(path)] if id(path) in preserved else frame.from_metric(path)
                                     for path in local.paths), None)
    if traced_contours is None:
        traced_contours = _trace_tin_contours(
            mesh, frame, active, samples_m[saved.manual_samples], model.contour_interval_m,
            minimum=model.min_contour_vertices, area=model.min_island_area_m2, vertex_spacing=spacing,
            filter_short=model.filter_short_contours, smooth=model.smooth_class7_ground,
            min_open_length=model.trace_open_length_m,
            clearance=model.breakline_clearance_m, progress=progress, check_cancel=check_cancel, resources=resources,
            smoothing_regions=model.contour_smoothing_regions, blend_wkb=model.contour_blend_wkb,
            straightening_m=raster_contour_straightening_m(model.raster_recipe))
    contours, curves = traced_contours
    vertices = saved.mesh.vertices.copy()
    vertices[:, 2] = vertices_m[:, 2] / frame.vertical_factor + frame.origin_xyz[2]
    samples = saved.samples.copy()
    samples[:, 2] = samples_m[:, 2] / frame.vertical_factor + frame.origin_xyz[2]
    delta = vertices[:, 2] - saved.mesh.vertices[:, 2]
    data = replace(saved, mesh=replace(saved.mesh, vertices=vertices), samples=samples, contours=contours,
                   breaklines=tuple(frame.from_metric(path) for path in constraints_m),
                   **{name: values + delta for name in ("unconditioned_z", "pre_island_z", "pre_smoothing_z")
                      if (values := getattr(saved, name)) is not None})
    path = _stage_tin_data(folder, data, progress, check_cancel)
    return replace(model, path=path, contour_count=len(contours), contour_vertex_spacing_m=spacing,
                   contour_spline_fitted=0 if curves is None else curves.smoothed_paths,
                   contour_spline_preserved=0 if curves is None else curves.preserved_paths,
                   contour_spline_deviation_m=0. if curves is None else curves.max_deviation_m)


def _stage_traced_tin(model, folder, saved, frame, *, progress=None, check_cancel=None, resources=None):
    mesh = replace(saved.mesh, vertices=frame.project_to_metric(saved.mesh.vertices))
    active = saved.breaklines if saved.effective_breaklines is None else saved.effective_breaklines
    paths = tuple(frame.project_to_metric(path) for path in active)
    spacing = terrain_contour_spacing(model)
    contours, curves = _trace_tin_contours(
        mesh, frame, paths, frame.project_to_metric(saved.samples[saved.manual_samples]), model.contour_interval_m,
        minimum=model.min_contour_vertices, area=model.min_island_area_m2, vertex_spacing=spacing,
        filter_short=model.filter_short_contours, min_open_length=model.trace_open_length_m,
        smooth=model.smooth_class7_ground, clearance=model.breakline_clearance_m, progress=progress,
        check_cancel=check_cancel, resources=resources, smoothing_regions=model.contour_smoothing_regions,
        blend_wkb=model.contour_blend_wkb, straightening_m=raster_contour_straightening_m(model.raster_recipe))
    path = _stage_tin_data(folder, replace(saved, contours=contours), progress, check_cancel)
    return replace(model, path=path, contour_count=len(contours), contour_vertex_spacing_m=spacing,
                   contour_spline_fitted=0 if curves is None else curves.smoothed_paths,
                   contour_spline_preserved=0 if curves is None else curves.preserved_paths,
                   contour_spline_deviation_m=0. if curves is None else curves.max_deviation_m)


def retrace_project_tin(project, model, folder, *, progress=None, check_cancel=None, resources=None):
    """Regenerate contours from the current saved or staged faces."""
    _check(check_cancel)
    revised = _stage_traced_tin(model, folder, load_project_tin(model), project_tin_frame(project, model),
                               progress=progress, check_cancel=check_cancel, resources=resources)
    return record_tin_version(model, revised, "Retrace contours")


def preview_project_tin_edge_alignment(project, model, folder, max_shift_m, *, bounds=None, progress=None,
                                       check_cancel=None, resources=None):
    """Stage a topology-only comparison without editing the active TIN."""
    from terrain_edge_alignment import align_terrain_edges
    from terrain_ground_sampling import sparse_ground_indices

    _check(check_cancel)
    saved = load_project_tin(model)
    frame = project_tin_frame(project, model)
    step = model.final_low_cell_m or model.cell_size_m
    mesh = replace(saved.mesh, vertices=frame.project_to_metric(saved.mesh.vertices))
    active = saved.breaklines if saved.effective_breaklines is None else saved.effective_breaklines
    paths = tuple(frame.project_to_metric(path) for path in active)
    if saved.grade_reference is None:
        source = model.cleaned_class7_path
        if source is None or not source.is_file() or not (size := source.stat().st_size) or size % 24:
            raise ValueError("Build a TIN with a saved measured ground reference to align its edges.")
        if resources is not None and 160 * (size // 24) > resources.memory_bytes:
            raise ValueError("The measured ground reference exceeds the terrain RAM limit.")
        if progress is not None:
            progress(.02, "Reading last-low terrain from the saved ground")
        ground = np.memmap(source, mode="r", dtype="<f8", shape=(size // 24, 3))
        with ground.base:
            reference = ground[sparse_ground_indices(ground, step, lowest_xy=True, check_cancel=check_cancel)]
    else:
        reference = frame.project_to_metric(saved.grade_reference)
    controls = alignment_control_points(project, frame, frame.project_to_metric(saved.samples[saved.manual_samples]))
    aligned = align_terrain_edges(
        mesh, reference + [0., 0., model.ground_offset_m], step, breaklines=paths, fixed_xyz=controls,
        bounds=bounds, max_shift_m=max_shift_m, check_cancel=check_cancel, resources=resources,
        progress=None if progress is None else lambda fraction, text: progress(.08 + .49 * fraction, text))
    if not aligned.flipped_count:
        return None, aligned.skipped_reason or "The measured ground does not support any improving edge swaps."
    provisional = replace(model, edge_alignment_limit_m=max_shift_m, edge_aligned_count=aligned.flipped_count,
                          edge_alignment_actual_shift_m=aligned.max_shift_m)
    data = replace(saved, mesh=replace(saved.mesh, triangles=aligned.mesh.triangles),
                   grade_reference=saved.grade_reference if saved.grade_reference is not None else frame.from_metric(reference))
    preview = _stage_traced_tin(
        provisional, folder, data, frame, check_cancel=check_cancel, resources=resources,
        progress=None if progress is None else lambda fraction, text: progress(.57 + .42 * fraction, text))
    return preview, ""


def rebuild_project_tin(project, model, folder, *, added_xyz=(), removed_rows=(), breaklines=None,
                        contour_interval_m=None, min_contour_vertices=None, min_island_area_m2=None,
                        contour_vertex_spacing_m=None, breakline_spacing_m=None,
                        drainage_radius_m=None, drainage_max_raise_m=None,
                        clean_contour_islands=None, smooth_class7_ground=None,
                        filter_short_contours=None, min_open_contour_length_m=None, breakline_links=None,
                        revision_label="Edit TIN inputs",
                        record_revision=True,
                        progress=None, check_cancel=None, resources=None):
    """Prepare a new surface revision from the saved inputs and survey edits."""
    _check(check_cancel)
    saved = load_project_tin(model)
    frame = project_tin_frame(project, model)
    raster_settings = model.raster_recipe.get("settings", {})
    radius, max_raise = validate_drainage(
        model.drainage_radius_m if drainage_radius_m is None else drainage_radius_m,
        model.drainage_max_raise_m if drainage_max_raise_m is None else drainage_max_raise_m,
    )
    removed = np.asarray(tuple(removed_rows))
    if len(removed) and (not np.issubdtype(removed.dtype, np.integer)
                         or removed.min() < 0 or removed.max() >= len(saved.samples)):
        raise ValueError("A selected TIN ground sample does not exist in this revision.")
    kept = np.ones(len(saved.samples), dtype=bool)
    if len(removed):
        kept[removed] = False
    samples = frame.project_to_metric(saved.samples[kept])
    manual = saved.manual_samples[kept]
    added = np.asarray(added_xyz, dtype=np.float64)
    if added.size:
        measured = frame.project_to_metric(_xyz(added))
        cells = np.rint(np.vstack((samples[:, :2], measured[:, :2])) / _XY_EPSILON).astype(np.int64)
        _, point_cells = np.unique(cells, axis=0, return_inverse=True)
        old_cells, new_cells = point_cells[:len(samples)], point_cells[len(samples):]
        # Survey edits replace only the elevations at their own XY locations.
        keep_old = ~np.isin(old_cells, new_cells)
        _, from_end = np.unique(new_cells[::-1], return_index=True)
        last_added = np.sort(len(new_cells) - 1 - from_end)
        samples = np.vstack((samples[keep_old], measured[last_added]))
        manual = np.r_[manual[keep_old], np.ones(len(last_added), dtype=bool)]
    project_lines = saved.breaklines if breaklines is None else breaklines
    survey_constraints = tuple(frame.project_to_metric(_xyz(path)) for path in project_lines)
    constraints = survey_constraints
    effective_paths = (None if saved.effective_breaklines is None
                       else tuple(frame.project_to_metric(path) for path in saved.effective_breaklines))
    bridge_samples = None if saved.bridge_samples is None else frame.project_to_metric(saved.bridge_samples)
    recovered_class7 = None if saved.recovered_class7 is None else frame.project_to_metric(saved.recovered_class7)
    reference = None if saved.grade_reference is None else frame.project_to_metric(saved.grade_reference)
    reference_at_elevation = reference
    if reference is not None and model.ground_offset_m:
        reference_at_elevation = reference + [0., 0., model.ground_offset_m]
    aligned_count, alignment_shift = model.edge_aligned_count, model.edge_alignment_actual_shift_m
    shown = TinMesh(frame.project_to_metric(saved.mesh.vertices), saved.mesh.triangles, saved.mesh.notice)
    before_islands = _restore_surface_heights(shown, saved.pre_island_z, frame)
    before_drainage = _restore_surface_heights(before_islands, saved.unconditioned_z, frame)
    mesh = _restore_surface_heights(before_drainage, saved.pre_smoothing_z, frame)
    breakline_spacing = model.breakline_spacing_m if breakline_spacing_m is None else breakline_spacing_m
    spacing_changed = breakline_spacing != model.breakline_spacing_m
    refresh_bridges = bool(model.bridge_regions and (breaklines is not None or spacing_changed))
    if breaklines is not None or spacing_changed:
        effective_paths = None
    if effective_paths is not None:
        constraints = effective_paths
    local_options = None
    if breaklines is not None and (reference is not None or
                                   (model.cleaned_class7_path and model.cleaned_class7_path.is_file())):
        from terrain_tin_edits import update_constraint_support

        if progress is not None:
            progress(.03, "Refreshing cleaned Class 7 near changed breaklines")
        old_paths = tuple(frame.project_to_metric(path) for path in saved.breaklines)
        samples, manual, affected, recovered = update_constraint_support(
            model, samples, manual, old_paths, constraints, reference=reference,
            check_cancel=check_cancel, resources=resources)
        local_options = affected, recovered
    interval = model.contour_interval_m if contour_interval_m is None else contour_interval_m
    minimum = model.min_contour_vertices if min_contour_vertices is None else min_contour_vertices
    area = model.min_island_area_m2 if min_island_area_m2 is None else min_island_area_m2
    filter_short = model.filter_short_contours if filter_short_contours is None else filter_short_contours
    vertex_spacing = terrain_contour_spacing(model) if contour_vertex_spacing_m is None else contour_vertex_spacing_m
    points_only = (record_revision and (len(removed) or added.size) and breaklines is None and not spacing_changed
                   and interval == model.contour_interval_m and minimum == model.min_contour_vertices
                   and area == model.min_island_area_m2 and vertex_spacing == terrain_contour_spacing(model)
                   and (radius, max_raise) == (model.drainage_radius_m, model.drainage_max_raise_m)
                   and filter_short == model.filter_short_contours
                   and clean_contour_islands in (None, model.clean_contour_islands)
                   and smooth_class7_ground in (None, model.smooth_class7_ground)
                   and min_open_contour_length_m in (None, model.min_open_contour_length_m))
    if points_only:
        from terrain_map_tin import try_local_input_points

        touched = frame.project_to_metric(saved.samples[removed.astype(np.intp)])
        if added.size:
            touched = np.vstack((touched, measured))
        local = try_local_input_points(
            project, model, folder, saved, frame, samples, manual, touched, label=revision_label,
            progress=progress if progress is not None else lambda *_: None,
            check_cancel=check_cancel if check_cancel is not None else lambda: None, resources=resources)
        if local is not None:
            return local
    retriangulate = bool(len(removed) or added.size or breaklines is not None or refresh_bridges
                         or (spacing_changed and survey_constraints)
                         or (radius > 0. and constraints and breakline_spacing is None))
    if retriangulate:
        if breakline_spacing is None and constraints:
            breakline_spacing = DEFAULT_BREAKLINE_SPACING_M
        changes_lines = (local_options is None and not refresh_bridges
                         and (breaklines is not None or not model.brush_versions))
        if breaklines is None and "breakline_profile_reach_m" in raster_settings:
            # This terrain already applied clearance while retaining surveyed profile support.
            changes_lines = False
        effective = (manual | outside_breakline_clearance(samples, constraints, model.breakline_clearance_m,
                                                           check_cancel=check_cancel)
                     if constraints and changes_lines else slice(None))
        affected, recovered = local_options if local_options is not None else (None, None)
        revised = None
        if (affected is not None and saved.effective_breaklines is None and not refresh_bridges
                and not raster_settings.get("enforce_wall_faces", False)
                and not (len(removed) or added.size or model.smooth_class7_ground
                                          or model.drainage_radius_m or model.clean_contour_islands)):
            from terrain_local_retin import retriangulate_survey_patch

            if progress is not None:
                progress(.08, "Rebuilding the affected breakline patch")
            revised = retriangulate_survey_patch(
                mesh, samples, constraints, affected, model, check_cancel=check_cancel, resources=resources,
                progress=None if progress is None else lambda fraction, text: progress(.08 + .30 * fraction, text))
        if revised is None:
            if progress is not None:
                progress(.39, "Rebuilding supported TIN faces")
            coverage = _edited_tin_coverage(mesh, model, added, frame, recovered, affected, constraints,
                                            check_cancel, resources)
            if refresh_bridges:
                samples, manual, coverage, effective_paths, bridge_samples = _refresh_bridge_regions(
                    replace(model, breakline_spacing_m=breakline_spacing), samples, manual, mesh, survey_constraints,
                    bridge_samples, coverage, check_cancel, resources)
            coverage = model.mesh_through_buildings(coverage)
            with ExitStack() as stack:
                observations = reference_at_elevation if model.support_mode == "sparse" or model.raster_recipe else None
                cleaned_path = model.cleaned_class7_path
                if (observations is None and effective_paths is None and survey_constraints and not model.ground_offset_m
                        and cleaned_path is not None and cleaned_path.is_file()):
                    size = cleaned_path.stat().st_size
                    if size and size % 24 == 0:
                        observations = np.memmap(cleaned_path, mode="r", dtype="<f8", shape=(size // 24, 3))
                        stack.enter_context(observations.base)
                fitted = build_site_tin(samples[effective], survey_constraints if effective_paths is None else (),
                                         model.cell_size_m, smooth=False,
                                         check_cancel=check_cancel, max_gap_m=model.meshing_gap(coverage.bounds)
                                         if coverage is not None else model.max_gap_m, coverage=coverage,
                                         breakline_spacing_m=breakline_spacing,
                                         prepared_breaklines=() if effective_paths is None else effective_paths,
                                         resolve_crossings=effective_paths is None,
                                         crossing_support_xyz=observations,
                                         wall_profile_spacing_m=model.final_low_cell_m if model.raster_recipe else None,
                                         wall_profile_reach_m=raster_settings.get("breakline_profile_reach_m")
                                         if raster_settings.get("enforce_wall_faces", False) else None,
                                         breakline_clearance_m=model.breakline_clearance_m, resources=resources,
                                         progress=None if progress is None else
                                         lambda fraction, text: progress(.40 + .20 * fraction, text))
            revised = model.cut_building_faces(fitted.mesh, check_cancel=check_cancel, resources=resources)
            if fitted.effective_breaklines is not None:
                effective_paths = fitted.effective_breaklines
            constraints = survey_constraints if effective_paths is None else effective_paths
        mesh = revised
        aligned_count, alignment_shift = 0, 0.
        if model.edge_alignment_limit_m is not None and reference is not None:
            from terrain_edge_alignment import align_terrain_edges

            aligned = align_terrain_edges(
                mesh, reference_at_elevation, model.final_low_cell_m or model.cell_size_m,
                breaklines=constraints, max_shift_m=model.edge_alignment_limit_m,
                fixed_xyz=alignment_control_points(project, frame, samples[manual]),
                resources=resources, check_cancel=check_cancel,
                progress=None if progress is None else lambda fraction, text: progress(.60 + .02 * fraction, text))
            mesh = aligned.mesh
            aligned_count, alignment_shift = aligned.flipped_count, aligned.max_shift_m
        if raster_settings.get("repair_spikes", False):
            from terrain_spike_repair import repair_isolated_spikes

            if progress is not None:
                progress(.62, "Checking for isolated TIN spikes")
            mesh = repair_isolated_spikes(
                mesh, model.final_low_cell_m or model.cell_size_m, breaklines=constraints,
                fixed_xyz=alignment_control_points(project, frame, samples[manual]),
                resources=resources, check_cancel=check_cancel,
            ).mesh
        contour_sor = raster_settings.get("contour_sor", False)
        contour_deflection = raster_settings.get("contour_deflection", False)
        if contour_sor or contour_deflection:
            from terrain_contour_sor import rebuild_tin_from_filtered_contours
            from terrain_raster_tin import _building_contour_barriers, _contour_paths

            min_length = model.trace_open_length_m if min_open_contour_length_m is None else min_open_contour_length_m
            fixed = alignment_control_points(project, frame, samples[manual])
            if progress is not None:
                progress(.62, "Checking provisional contour samples")
            raw = contours_from_site_tin(mesh, interval, frame.origin_m[2], min_vertices=minimum,
                                         min_island_area_m2=area, filter_paths=filter_short,
                                         min_open_contour_length_m=min_length, resources=resources,
                                         check_cancel=check_cancel)
            rings = _building_contour_barriers(shapely.get_parts(model.building_footprint)) if model.building_mask_wkb else ()
            provisional = _contour_paths(raw, vertex_spacing, (*constraints, *rings), fixed, check_cancel, resources)
            deflection = raster_settings.get("contour_deflection_m") or raster_settings.get("resolution_m")
            mesh = rebuild_tin_from_filtered_contours(
                mesh, provisional, breaklines=constraints,
                breakline_spacing_m=breakline_spacing if effective_paths is None else None,
                sample_spacing_m=max(model.cell_size_m, vertex_spacing), cell_size_m=model.cell_size_m,
                fixed_xyz=fixed, resources=resources, check_cancel=check_cancel,
                statistical=contour_sor, max_deflection_m=deflection if contour_deflection else None,
                deflection_neighbors=raster_settings.get("deflection_samples", 2),
                contour_barriers=rings,
                measured_xyz=() if reference_at_elevation is None else reference_at_elevation,
            ).mesh
    if model.map_rules and retriangulate and (breaklines is not None or spacing_changed):
        from terrain_map_tin import replay_tin_map_rules

        mesh, constraints = replay_tin_map_rules(
            mesh, model, constraints, alignment_control_points(project, frame, samples[manual]),
            resources=resources, check_cancel=check_cancel)
        effective_paths = constraints
    requested_smoothing = model.smooth_class7_ground if smooth_class7_ground is None else smooth_class7_ground
    smooth = bool(requested_smoothing and model.ground_spacing_m is not None)
    smoothing_changed = smooth != model.smooth_class7_ground
    ground_finish = None
    if smooth:
        if retriangulate or smoothing_changed:
            if progress is not None:
                progress(.62, "Smoothing the cleaned class 7 surface")
            ground_finish = smooth_clean_ground(mesh, breaklines=constraints, fixed_xyz=samples[manual],
                                                breakline_clearance_m=model.breakline_clearance_m, resources=resources,
                                                check_cancel=check_cancel)
        else:
            ground_finish = GroundSmoothingResult(before_drainage, model.ground_smoothed_vertices,
                                                  model.ground_smoothing_adjustment_m)
    drainage = None
    if radius > 0.:
        if retriangulate or smoothing_changed or (radius, max_raise) != (model.drainage_radius_m, model.drainage_max_raise_m):
            if progress is not None:
                progress(.65, "Checking TIN depressions for connected downhill routes")
            drainage = condition_tin_drainage(mesh if ground_finish is None else ground_finish.mesh,
                                             radius, max_raise_m=max_raise, breaklines=constraints,
                                             fixed_xyz=samples[manual], check_cancel=check_cancel)
        else:
            drainage = DrainageResult(before_islands, model.drainage_raised_count, model.drainage_conditioned_basins,
                                      model.drainage_preserved_basins, model.drainage_actual_raise_m)
    clean = model.clean_contour_islands if clean_contour_islands is None else clean_contour_islands
    if bridge_samples is not None:
        from terrain_brush import _keys

        bridge_samples = bridge_samples[np.isin(_keys(bridge_samples[:, :2]), _keys(samples[~manual, :2]))]
    revision = create_project_tin(folder, model.name, frame, samples, mesh, survey_constraints, model.cell_size_m,
                                  interval, min_contour_vertices=minimum, min_island_area_m2=area,
                                  max_gap_m=model.max_gap_m, ground_spacing_m=model.ground_spacing_m,
                                  breakline_spacing_m=breakline_spacing, drainage_radius_m=radius,
                                  drainage_max_raise_m=max_raise, drainage=drainage, clean_contour_islands=clean,
                                  smooth_class7_ground=smooth, ground_finish=ground_finish,
                                  breakline_clearance_m=model.breakline_clearance_m,
                                  preserve_measured=model.preserve_measured,
                                  filter_short_contours=filter_short, contour_vertex_spacing_m=vertex_spacing,
                                  min_open_contour_length_m=(model.min_open_contour_length_m
                                                             if min_open_contour_length_m is None
                                                             else min_open_contour_length_m),
                                  manual_samples=manual,
                                  recovered_class7=recovered_class7, bridge_samples=bridge_samples,
                                  effective_breaklines=effective_paths, bridge_regions=model.bridge_regions,
                                  grade_reference=reference, sparse_octree_level=model.sparse_octree_level,
                                  edge_alignment_limit_m=model.edge_alignment_limit_m,
                                  edge_aligned_count=aligned_count, edge_alignment_actual_shift_m=alignment_shift,
                                  contour_smoothing_regions=model.contour_smoothing_regions,
                                  contour_blend_wkb=model.contour_blend_wkb,
                                  raster_recipe=model.raster_recipe, building_mask_wkb=model.building_mask_wkb,
                                  progress=None if progress is None else lambda fraction, text: progress(.68 + .31 * fraction, text),
                                  check_cancel=check_cancel, resources=resources)
    revision = carry_tin_context(revision, model)
    if breaklines is not None and model.project_breakline_ids is not None:
        if breakline_links is None:
            from terrain_tin_edits import breakline_editor_links

            breakline_links = breakline_editor_links(project, model, saved, project_lines)
        revision = replace(revision, **breakline_links)
    if record_revision and (model.brush_versions or breakline_links is not None):
        revision = record_tin_version(model, revision, revision_label)
    return revision


def _refresh_bridge_regions(model, samples, manual, mesh, survey_constraints, old_support, coverage,
                            check_cancel, resources):
    from terrain_brush import _keys
    from terrain_brush_workspace import _sample_coverage, bridge_terrain
    from terrain_site_tin import tin_coverage

    if old_support is not None and len(old_support):
        keep = manual | ~np.isin(_keys(samples[:, :2]), _keys(old_support[:, :2]))
        samples, manual = samples[keep], manual[keep]
    measured = samples
    if coverage is None:
        coverage = tin_coverage(mesh, check_cancel=check_cancel)
    effective, parts = None, []
    for region in model.bridge_regions:
        active = survey_constraints if effective is None else effective
        # Discard the previous bridge mesh as voting evidence after its surveyed rails move.
        selected, bridge = bridge_terrain(measured, None, active, model, region,
                                          prepared=effective is not None, check_cancel=check_cancel,
                                          resources=resources)
        coverage = coverage.difference(selected).union(
            _sample_coverage(measured, selected, model, check_cancel, resources, breaklines=active))
        additions = bridge.samples[~np.isin(_keys(bridge.samples[:, :2]), _keys(samples[:, :2]))]
        if len(additions):
            samples = np.vstack((samples, additions))
            manual = np.r_[manual, np.zeros(len(additions), dtype=bool)]
            parts.append(additions)
        if bridge.band_count:
            coverage = coverage.union(bridge.coverage)
        if bridge.band_count or bridge.resolved_crossings or bridge.ambiguous_crossings:
            effective = bridge.constraints
    return samples, manual, coverage, effective, np.vstack(parts) if parts else None


def _edited_tin_coverage(mesh, model, added, frame, recovered, affected, constraints, check_cancel, resources):
    import shapely
    from terrain_site_tin import sample_final_ground, tin_coverage

    if model.max_gap_m is None:
        return tin_coverage(mesh, check_cancel=check_cancel) if model.raster_recipe else None
    coverage = tin_coverage(mesh, check_cancel=check_cancel)
    if added.size:
        points = frame.project_to_metric(added)[:, :2]
        coverage = coverage.union(shapely.union_all(shapely.buffer(shapely.points(points), model.max_gap_m / 2.)))
    if recovered is not None and len(recovered) >= 3:
        measured = sample_final_ground(recovered, recovered, model.ground_spacing_m or model.cell_size_m,
                                       model.max_gap_m, breaklines=constraints, preserve_measured=True,
                                       interpolate_gaps=False, breakline_clearance_m=model.breakline_clearance_m,
                                       resources=resources, check_cancel=check_cancel)
        coverage = coverage.union(measured.coverage.intersection(affected))
    return coverage


def carry_tin_context(revision, model):
    return replace(revision, id=model.id, name=model.name, show_contours=model.show_contours,
                   show_triangles=model.show_triangles, show_points=model.show_points,
                   show_surface=model.show_surface, class7_path=model.class7_path,
                   cleaned_class7_path=model.cleaned_class7_path, support_mode=model.support_mode,
                   ground_source_record=model.ground_source_record,
                   final_low_cell_m=model.final_low_cell_m, selected_ground_spacing_m=model.selected_ground_spacing_m,
                   interpolate_gaps=model.interpolate_gaps, ground_offset_m=model.ground_offset_m,
                   project_breakline_ids=model.project_breakline_ids,
                   excluded_project_breakline_ids=model.excluded_project_breakline_ids,
                   breakline_z_offsets_m=model.breakline_z_offsets_m,
                   raster_recipe=model.raster_recipe, building_mask_wkb=model.building_mask_wkb, map_rules=model.map_rules)


def terrain_contour_spacing(model):
    value = model.contour_vertex_spacing_m
    return DEFAULT_MIN_CONTOUR_SPACING_M if value is None else value


def _version_entry(model, label, steps=()):
    state = asdict(replace(model, brush_versions=(), brush_index=-1, class7_path=None, cleaned_class7_path=None))
    state["path"] = str(model.path)
    return dict(label=label, state=state, steps=list(steps))


def record_tin_version(previous, revision, label, steps=()):
    versions = previous.brush_versions[:previous.brush_index + 1] if previous.brush_versions else (
        _version_entry(previous, "Starting surface"),)
    versions = (*versions, _version_entry(revision, label, steps))
    return replace(revision, brush_versions=versions, brush_index=len(versions) - 1)


def select_tin_version(model, index):
    if not 0 <= index < len(model.brush_versions):
        raise ValueError("Choose an available terrain revision.")
    entry = model.brush_versions[index]["state"]
    saved = TerrainTin(**(entry | {"path": Path(entry["path"]), "origin_xyz": tuple(entry["origin_xyz"])}))
    if saved.missing:
        raise OSError("This terrain revision file is missing.")
    return replace(saved, id=model.id, name=model.name, show_contours=model.show_contours,
                   show_triangles=model.show_triangles, show_points=model.show_points, show_surface=model.show_surface,
                   class7_path=model.class7_path, cleaned_class7_path=model.cleaned_class7_path,
                   brush_versions=model.brush_versions, brush_index=index)


def export_project_tin_landxml(path, project, model, *, check_cancel=None):
    """Export the stored faces without rebuilding or smoothing the surface."""
    from terrain_landxml import write_terrain_landxml

    _check(check_cancel)
    frame = project_tin_frame(project, model)
    saved = load_project_tin(model)
    mesh = TinMesh(frame.project_to_metric(saved.mesh.vertices), saved.mesh.triangles, saved.mesh.notice)
    target = Path(path).resolve()
    with TemporaryDirectory(prefix=".wylas-tin-export-", dir=target.parent) as folder:
        staged = Path(folder) / target.name
        report = write_terrain_landxml(staged, mesh, frame, model.name, check_cancel=check_cancel)
        _check(check_cancel)
        staged.replace(target)
    return report


def export_recovered_class7(path, project, model, *, progress, cancelled):
    """Publish the revision's measured recoveries as a new Class 7 LAS."""
    from site_profile_export import _BATCH, _cancel, _write_las

    target = Path(path).resolve()
    if target.suffix.lower() != ".las":
        raise ValueError("Choose a .las file for the recovered Class 7 points.")
    for item in project.datasets:
        if item.kind not in {"LAS", "LAZ"}:
            continue
        sources = [item.path] + ([Path(item.original_path)] if item.original_path else [])
        if any(target == source.resolve() or (target.exists() and source.exists() and target.samefile(source))
               for source in sources):
            raise ValueError("Choose a new LAS path outside the project's point-cloud sources.")
    _cancel(cancelled)
    frame = project_tin_frame(project, model)
    with np.load(model.path, allow_pickle=False) as asset:
        if "recovered_class7" not in asset:
            raise ValueError("Recover measured ground with the magenta brush first.")
        points = _xyz(asset["recovered_class7"])
    if not len(points):
        raise ValueError("This terrain revision has no recovered Class 7 points.")
    blocks = (frame.to_output(points[first:first + _BATCH]) for first in range(0, len(points), _BATCH))
    with TemporaryDirectory(prefix=".wylas-class7-export-", dir=target.parent) as directory:
        folder = Path(directory)
        staged = folder / target.name
        _write_las(staged, blocks, frame, folder, progress, cancelled, classification=7)
        _cancel(cancelled)
        staged.replace(target)
    return {"point_count": len(points)}


def export_project_tin_dxf(path, project, model, *, contours_only=False, check_cancel=None):
    """Write persisted contours or the complete TIN drawing in the export frame."""
    from site_profile_export import _BATCH, _write_dxf

    target = Path(path).resolve()
    if target.suffix.lower() != ".dxf":
        raise ValueError("Choose a .dxf file for the terrain drawing.")
    _check(check_cancel)
    frame = project_tin_frame(project, model)
    saved = load_project_tin(model)

    def output(xyz):
        _check(check_cancel)
        transformed = frame.to_output(xyz)
        if not np.isfinite(transformed).all():
            raise ValueError("The selected DXF export frame produced nonfinite terrain geometry.")
        return transformed

    contours = tuple(output(path) for path in saved.contours)
    if contours_only and not contours:
        raise ValueError("No TIN contours meet the current interval and filter settings.")
    vertices = np.empty((0, 3)) if contours_only else output(saved.mesh.vertices)
    breaklines = () if contours_only else tuple(output(path) for path in saved.breaklines)
    faces = () if contours_only else saved.mesh.triangles

    def batches(rows):
        for start in range(0, len(rows), _BATCH):
            _check(check_cancel)
            yield rows[start:start + _BATCH]

    with TemporaryDirectory(prefix=".wylas-tin-export-", dir=target.parent) as folder:
        staged = Path(folder) / target.name
        _write_dxf(staged, batches(vertices), frame, len(vertices), layer="WYLAS_TERRAIN_TIN_POINTS",
                   breaklines=breaklines, contours=contours, faces=(vertices[batch] for batch in batches(faces)),
                   face_count=len(faces))
        _check(check_cancel)
        staged.replace(target)
    return dict(vertex_count=len(vertices), face_count=len(faces), contour_count=len(contours))


def persist_project_tins(models, target):
    """Copy staged inputs beside the project without modifying older revisions."""
    directory = target.with_name(f"{target.stem}_data") / "tins"
    saved, copied = [], []
    destinations = {}

    def publish(asset):
        source = Path(asset).resolve()
        destination = directory / source.name
        if source == destination or not source.is_file():
            return source
        if source in destinations:
            return destinations[source]
        directory.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination = directory / f"{uuid4().hex}{source.suffix}"
        with TemporaryDirectory(prefix=".wylas-tin-copy-", dir=directory) as folder:
            staged = Path(folder) / destination.name
            copyfile(source, staged)
            staged.replace(destination)
        destinations[source] = destination
        copied.append(destination)
        return destination

    try:
        for model in models:
            versions = tuple(entry | {"state": entry["state"] | {"path": str(publish(entry["state"]["path"]))}}
                             for entry in model.brush_versions)
            saved.append(replace(model, path=publish(model.path), brush_versions=versions,
                                 class7_path=publish(model.class7_path) if model.class7_path else None,
                                 cleaned_class7_path=publish(model.cleaned_class7_path) if model.cleaned_class7_path else None))
    except BaseException:
        for path in copied:
            path.unlink(missing_ok=True)
        raise
    return saved, copied
