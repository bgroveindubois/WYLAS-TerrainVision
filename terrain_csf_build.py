"""Build a raster terrain model from unchanged source point records."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import shapely

from geo_io import CoordinateFrame, _laspy
from project_data import Dataset
from project_tin import (TerrainTin, create_project_tin, project_tin_frame, raster_contour_straightening_m,
                         record_tin_version, stage_empty_raster_tin)
from source_lineage import raster_stage_dependencies
from terrain_engine import ExtractionCancelled
from terrain_gradebreak_fill import terrain_gradebreak_support
from terrain_ground_cleanup import cleanup_ground
from terrain_ground_sampling import DEFAULT_TERRAIN_OCTREE_LEVEL, terrain_octree_cell_size
from terrain_raster_workflow import BREAKLINE_FILL_STAGE, DEFAULT_BREAKLINE_PROFILE_REACH_M


FOOT = .3048
_BATCH = 262_144
_MEASURED_9X = "WYLAS_Class2_Min_3XAve_9XMin"
_GRID_FACTORS = {"WYLAS_Class2_Min": 1, "WYLAS_Class2_Min_3XAve": 3, "WYLAS_Class2_Min_3XAve-SOR": 3,
                 _MEASURED_9X: 9, "27X": 27, "81X": 81, "243X": 243, "FillPnts": 9,
                 BREAKLINE_FILL_STAGE: 9, "FillPnts_Extracted": 9, "Combined": 9, "C_BreakFiltered": 9,
                 "Ready4Breaks": 9}
OPERATIONS = (("base_layer_id", "Added ground points"), ("add_breaklines", "Added breaklines"),
              ("building_exclusions", "Removed buildings"), ("orient_faces", "Oriented faces"))


@dataclass(frozen=True)
class CsfRasterSettings:
    resolution_m: float = .25 * FOOT
    cloth_size_m: float = 5. * FOOT
    cloth_threshold_m: float | None = None
    cloth_slope: bool = True
    cloth_iterations: int = 500
    max_interpolation_m: float = 200. * FOOT
    min_contour_vertices: int = 25
    octree_level: int = DEFAULT_TERRAIN_OCTREE_LEVEL
    octree_cell_m: float | None = None
    breakline_profile_reach_m: float = DEFAULT_BREAKLINE_PROFILE_REACH_M
    repair_spikes: bool = True
    contour_sor: bool = False
    enforce_wall_faces: bool = True
    contour_deflection: bool = True
    contour_deflection_m: float | None = None
    deflection_samples: int = 2
    ground_input: str = "csf"
    wall_flank_csf: bool | None = None
    contour_straightening: bool = False

    @property
    def csf_threshold_m(self):
        return self.resolution_m if self.cloth_threshold_m is None else self.cloth_threshold_m

    @property
    def max_contour_deflection_m(self):
        if self.contour_deflection:
            return self.resolution_m if self.contour_deflection_m is None else self.contour_deflection_m
        return None

    @property
    def wall_profile_reach_m(self):
        return self.breakline_profile_reach_m if self.enforce_wall_faces else None

    @property
    def filter_wall_flanks(self):
        local_csf = self.ground_input == "csf" if self.wall_flank_csf is None else self.wall_flank_csf
        return self.enforce_wall_faces and local_csf

    @property
    def contour_straighten_m(self):
        return 3. * self.resolution_m if self.contour_straightening else None

    def validate(self):
        if self.ground_input not in ("csf", "class2", "all"):
            raise ValueError("Choose cloth simulation, LAS class 2, or all returns from a ground-only cloud.")
        distance = [self.resolution_m, self.max_interpolation_m]
        if not np.isfinite(distance).all() or min(distance) <= 0.:
            raise ValueError("Cell size and interpolation distance must be positive.")
        if self.ground_input == "csf" or self.filter_wall_flanks:
            cloth = [self.cloth_size_m, self.csf_threshold_m]
            if not np.isfinite(cloth).all() or min(cloth) <= 0.:
                raise ValueError("Cloth size and classification distance must be positive.")
            if not 1 <= self.cloth_iterations <= 10_000:
                raise ValueError("Set a valid cloth iteration limit.")
        if not np.isfinite(self.breakline_profile_reach_m) or self.breakline_profile_reach_m <= 0.:
            raise ValueError("Breakline profile reach must be finite and positive.")
        if self.contour_deflection_m is not None and (not np.isfinite(self.contour_deflection_m)
                                                     or self.contour_deflection_m <= 0.):
            raise ValueError("Maximum contour deflection must be a positive horizontal distance.")
        if (not isinstance(self.deflection_samples, (int, np.integer))
                or not 2 <= self.deflection_samples <= 16):
            raise ValueError("Choose two to sixteen contour samples per side.")
        if self.min_contour_vertices < 3:
            raise ValueError("Set at least three contour vertices.")
        linked_cell = terrain_octree_cell_size(self.resolution_m, self.octree_level)
        octree_cell = linked_cell if self.octree_cell_m is None else self.octree_cell_m
        if not np.isfinite(octree_cell) or octree_cell <= 0.:
            raise ValueError("The octree sampling cell size must be finite and positive.")


@dataclass(frozen=True)
class RasterBuildResult:
    model: TerrainTin
    layers: tuple[Dataset, ...]
    report: dict


def original_terrain_sources(project):
    return tuple(item for item in project.datasets if item.kind in {"LAS", "LAZ"} and not item.missing
                 and not item.metadata.get("double_grid_model") and not item.metadata.get("terrain_stage"))


def _stamps(sources):
    stamps = []
    for item in sources:
        stat = item.path.stat()
        stamps.append((item.path.resolve(), stat.st_size, stat.st_mtime_ns))
    return tuple(stamps)


def _check(cancelled):
    if cancelled():
        raise ExtractionCancelled("Terrain build cancelled.")


def _source_spool(sources, frame, scratch, progress, cancelled, *, ground_class_only=False):
    """Spool metric observations and original row identities in source file order."""
    xyz_path, rows_path = scratch / "observations.f64", scratch / "original-rows.u64"
    total = max(1, sum(int(item.metadata.get("point_count") or 0) for item in sources))
    laspy = _laspy()
    ranges = []
    written = observed = 0
    with xyz_path.open("xb") as out, rows_path.open("xb") as indices:
        for source in sources:
            low, offset = written, 0
            with laspy.open(source.path, read_evlrs=False) as reader:
                for records in reader.chunk_iterator(_BATCH):
                    _check(cancelled)
                    selection = np.flatnonzero(np.asarray(records.classification) == 2) if ground_class_only else None
                    if selection is None or len(selection):
                        selected = records if selection is None else records[selection]
                        metric = frame.to_metric(np.column_stack((selected.x, selected.y, selected.z)), source)
                        finite = np.isfinite(metric).all(axis=1)
                        source_rows = np.flatnonzero(finite) if selection is None else selection[finite]
                        np.asarray(metric[finite], dtype="<f8").tofile(out)
                        np.asarray(offset + source_rows, dtype="<u8").tofile(indices)
                        written += len(source_rows)
                    offset += len(records)
                    observed += len(records)
                    progress(.13 * min(1., observed / total), f"Reading original returns · {observed:,}")
                if offset != reader.header.point_count:
                    raise ValueError(f"{source.name} ended before its declared point count.")
            ranges.append((low, written))
    if written < 3:
        if ground_class_only:
            raise ValueError("The selected cloud has fewer than three finite LAS class 2 ground returns.")
        raise ValueError("The selected cloud has fewer than three finite project-coordinate returns.")
    return xyz_path, rows_path, ranges, written


def _building_mask(geometry):
    if isinstance(geometry, shapely.Geometry):
        return geometry
    return shapely.union_all(geometry) if geometry else shapely.Polygon()


def _stage_model(frame, folder, name, settings, samples, reference, fitted, recipe, cancelled,
                 progress=None, resources=None, previous=None):
    check = lambda: _check(cancelled)
    building_mask = _building_mask(fitted.building_polygons)
    building_wkb = "" if building_mask.is_empty else shapely.to_wkb(building_mask, hex=True)
    report = fitted.report
    mesh, effective = fitted.mesh, fitted.effective_breaklines
    contours = (tuple(frame.from_metric(path) for path in fitted.contours), None)
    if previous is not None and previous.map_rules and recipe["add_breaklines"]:
        from project_tin import alignment_control_points
        from terrain_map_tin import replay_tin_map_rules

        mesh, effective = replay_tin_map_rules(
            mesh, previous, fitted.breaklines if effective is None else effective,
            alignment_control_points(frame.project, frame), check_cancel=check, resources=resources)
        contours = None
    model = create_project_tin(
        folder, name, frame, samples, mesh, fitted.breaklines, 3. * settings.resolution_m,
        report["contour_interval_m"], ground_spacing_m=report["octree_cell_m"],
        breakline_spacing_m=report["breakline_spacing_m"], breakline_clearance_m=9. * settings.resolution_m,
        min_contour_vertices=settings.min_contour_vertices, contour_vertex_spacing_m=report["contour_spacing_m"],
        final_low_cell_m=9. * settings.resolution_m, preserve_measured=True,
        effective_breaklines=effective, project_breakline_ids=tuple(fitted.breakline_ids)
        if recipe["add_breaklines"] and settings.ground_input == "csf" else None, grade_reference=reference,
        edge_alignment_limit_m=.10 * FOOT if recipe["orient_faces"] else None,
        edge_aligned_count=report["aligned_edge_count"], edge_alignment_actual_shift_m=report["edge_alignment_shift_m"],
        sparse_octree_level=report["octree_level"],
        traced_contours=contours,
        raster_recipe=recipe, building_mask_wkb=building_wkb,
        progress=progress, resources=resources, check_cancel=check)
    return model if previous is None else replace(model, map_rules=previous.map_rules)


def build_csf_raster_terrain(project, source_ids, name, folder, settings, progress, cancelled, resources=None):
    """Stage a complete run, then let the caller commit the sources and TIN together."""
    from terrain_raster_tin import build_raster_tin, raster_terrain_features
    from terrain_raster_workflow import build_raster_ground_stages
    from terrain_source_layers import stage_ground_layer, stage_terrain_layer

    settings.validate()
    source_ids = tuple(source_ids)
    selected = set(source_ids)
    sources = tuple(item for item in original_terrain_sources(project) if item.id in selected)
    if not sources or {item.id for item in sources} != selected:
        raise ValueError("Choose an original LAS or LAZ source or group.")
    frame = CoordinateFrame(project, sources[0])
    stamps = _stamps(sources)
    check = lambda: _check(cancelled)
    entries, buildings = raster_terrain_features(project, frame)
    paths = tuple(path for _, path in entries)

    def breakline_support(measured, spacing, radius):
        return terrain_gradebreak_support(measured, paths, spacing_m=spacing, max_distance_m=radius,
                                          buildings=buildings, enforce_wall_faces=settings.enforce_wall_faces,
                                          resources=resources, check_cancel=check)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stage_folder = folder / f"terrain-{uuid4().hex}"
    layers = []

    def retain_cleanup(stack, layer):
        metadata = layer.metadata["terrain_stage"]
        if metadata["kind"] == "ground":
            asset = Path(metadata["mask_path"])
        else:
            asset = layer.path
        stack.callback(asset.unlink, missing_ok=True)
        layers.append(layer)

    with ExitStack() as staged, TemporaryDirectory(prefix="csf-raster-", dir=folder) as temp:
        scratch = Path(temp)
        wall_filter = None
        if paths and settings.filter_wall_flanks:
            from terrain_wall_flanks import filter_wall_flank_returns

            def wall_filter(averaged, spacing, radius):
                return filter_wall_flank_returns(
                    averaged, paths, spacing_m=spacing, max_distance_m=radius, buildings=buildings,
                    cloth_resolution=settings.cloth_size_m, cloth_threshold=settings.csf_threshold_m,
                    cloth_iterations=settings.cloth_iterations, cloth_slope=settings.cloth_slope,
                    csf_meters_per_unit=frame.horizontal_factor, resources=resources, check_cancel=check,
                    scratch=scratch)

        xyz_path, raw_path, ranges, count = _source_spool(
            sources, frame, scratch, progress, cancelled, ground_class_only=settings.ground_input == "class2")
        cloud_path, ground_count, ground_indices = xyz_path, count, None
        if settings.ground_input == "csf":
            xyz = np.memmap(xyz_path, dtype="<f8", mode="r", shape=(count, 3))
            with xyz.base:
                csf = cleanup_ground(
                    xyz, cloth_resolution=settings.cloth_size_m, cloth_iterations=settings.cloth_iterations,
                    cloth_threshold=settings.csf_threshold_m, cloth_slope=settings.cloth_slope,
                    csf_meters_per_unit=frame.horizontal_factor, remove_statistical_outliers=False,
                    resources=resources, scratch=scratch, check_cancel=check,
                    notify=lambda message: progress(.15, message))
                if csf.output_count < 3:
                    raise ValueError("CSF found fewer than three ground returns. Review the cloth size and distance threshold.")
                cloud_path, ground_count, ground_indices = scratch / "ground.f64", csf.output_count, csf.indices
                with cloud_path.open("xb") as out:
                    for offset in range(0, ground_count, _BATCH):
                        check()
                        xyz[ground_indices[offset:offset + _BATCH]].tofile(out)
        else:
            progress(.15, f"Using {ground_count:,} supplied ground returns")
        if _stamps(sources) != stamps:
            raise ValueError("A source changed while selecting ground returns. Build the terrain again from the updated source.")

        row_ids = np.memmap(raw_path, dtype="<u8", mode="r", shape=(count,))
        with row_ids.base:
            mask_name = f"{name}_WYLAS_Class2"
            for source, (start, end) in zip(sources, ranges, strict=True):
                check()
                if ground_indices is None:
                    source_rows = row_ids[start:end]
                else:
                    a, b = np.searchsorted(ground_indices, (start, end))
                    source_rows = row_ids[ground_indices[a:b]]
                if not len(source_rows):
                    continue
                label = mask_name if len(sources) == 1 else f"{mask_name} · {source.name}"
                layer = stage_ground_layer(stage_folder, source, label, source_rows,
                                           group=mask_name if len(sources) > 1 else "", cancelled=cancelled)
                layer.metadata["terrain_stage"]["ground_input"] = settings.ground_input
                retain_cleanup(staged, layer)
        ground = np.memmap(cloud_path, dtype="<f8", mode="r", shape=(ground_count, 3))
        with ground.base:
            products = build_raster_ground_stages(
                ground, settings.resolution_m, vertical_cell_m=settings.resolution_m,
                max_interpolation_m=settings.max_interpolation_m, datum_m=frame.origin_m[2], resources=resources,
                breakline_support=breakline_support if paths else None, breakline_paths=paths,
                constrain_breakline_gaps=True, enforce_wall_faces=settings.enforce_wall_faces,
                breakline_profile_reach_m=settings.breakline_profile_reach_m, building_exclusions=buildings,
                wall_flank_filter=wall_filter,
                progress=lambda fraction, message: progress(.27 + .45 * fraction, message), check_cancel=check)
        combined, reference = products.points["Combined"], products.points[_MEASURED_9X]
        fitted = build_raster_tin(project, frame, combined, reference, settings.resolution_m,
                                  min_contour_vertices=settings.min_contour_vertices, resources=resources,
                                  breakline_profile_points=products.points[BREAKLINE_FILL_STAGE],
                                  repair_spikes=settings.repair_spikes,
                                  contour_sor=settings.contour_sor,
                                  wall_profile_reach_m=settings.wall_profile_reach_m,
                                  max_contour_deflection_m=settings.max_contour_deflection_m,
                                  deflection_samples=settings.deflection_samples,
                                  contour_straighten_m=settings.contour_straighten_m,
                                  octree_level=settings.octree_level, octree_cell_m=settings.octree_cell_m,
                                  progress=lambda fraction, message: progress(.72 + .19 * fraction, message),
                                  check_cancel=check)
        stage_ids = {}
        groups = [(key, value, "points") for key, value in products.points.items()]
        groups.append(("9x-GapPolys", products.gap_polygons, "polygons"))
        groups.extend((key.lstrip("_"), value, "paths" if key in {"_PreCont", "_Contours"} else "points")
                      for key, value in fitted.products.items())
        for index, (suffix, values, kind) in enumerate(groups, 1):
            check()
            progress(.91 + .05 * index / len(groups), f"Storing {name}_{suffix}")
            grid = None
            if suffix in _GRID_FACTORS:
                grid = {"cell_m": _GRID_FACTORS[suffix] * settings.resolution_m,
                        "origin_m": products.report["grid_origin_m"]}
            layer = stage_terrain_layer(stage_folder, f"{name}_{suffix}", values, frame, kind=kind, grid=grid,
                                        cancelled=cancelled)
            retain_cleanup(staged, layer)
            stage_ids[suffix] = layer.id
        ground_ids = [layer.id for layer in layers if layer.metadata["terrain_stage"]["kind"] == "ground"]
        recipe = {"settings": asdict(settings), "source_ids": list(source_ids), "ground_layer_ids": ground_ids,
                  "stage_ids": stage_ids, "base_layer_id": stage_ids["GroundPnts"],
                  "add_breaklines": True, "building_exclusions": True, "orient_faces": True}
        model = _stage_model(frame, stage_folder, name, settings, fitted.products["_GroundPnts"], reference,
                             fitted, recipe, cancelled, resources=resources)
        staged.callback(model.path.unlink, missing_ok=True)
        check()
        if _stamps(sources) != stamps:
            raise ValueError("A source changed during the terrain build. Rebuild using the updated source.")
        report = {**products.report, **fitted.report, "ground_input": settings.ground_input,
                  "ground_input_count": count, "ground_count": ground_count,
                  "settings": asdict(settings), "sources": list(source_ids)}
        if settings.ground_input == "csf":
            report.update(csf_input_count=count, csf_ground_count=ground_count)
        progress(1., "Terrain stages and TIN ready")
        parents = raster_stage_dependencies(recipe)
        for index, layer in enumerate(layers):
            if layer.id not in parents:
                continue
            entry = {**layer.metadata["terrain_stage"], "parent_source_ids": list(parents[layer.id])}
            if layer.id == stage_ids["Contours"]:
                entry["tin_id"] = model.id
            layers[index] = replace(layer, metadata={**layer.metadata, "terrain_stage": entry})
        staged.pop_all()
        return RasterBuildResult(model, tuple(layers), report)


def update_raster_tin_operations(project, model, folder, changes, progress, cancelled, resources=None):
    from terrain_raster_tin import build_raster_tin
    from terrain_source_layers import read_terrain_stage_points

    recipe = model.raster_recipe | changes
    if not recipe["base_layer_id"]:
        revised = stage_empty_raster_tin(folder, model, recipe, check_cancel=lambda: _check(cancelled))
        return RasterBuildResult(record_tin_version(model, revised, "Removed base points"), (), {})
    stored_settings = {"enforce_wall_faces": False, "contour_deflection": False,
                       "contour_straightening": raster_contour_straightening_m(recipe) is not None,
                       **recipe["settings"]}
    settings = replace(CsfRasterSettings(**stored_settings), min_contour_vertices=model.min_contour_vertices)
    settings.validate()
    frame = project_tin_frame(project, model)
    available = {layer.id: layer for layer in project.datasets if not layer.missing}
    base = available.get(recipe["base_layer_id"])
    measured = available.get(recipe["stage_ids"][_MEASURED_9X])
    profile_stage = (available.get(recipe["stage_ids"].get(BREAKLINE_FILL_STAGE))
                     if "breakline_profile_reach_m" in recipe["settings"] else None)
    if base is None or measured is None:
        raise ValueError("Locate the selected base points and its 9X terrain reference before rebuilding the TIN.")
    profile_count = 0 if profile_stage is None else int(profile_stage.metadata.get("point_count", 0))
    if resources is not None and (160 * int(base.metadata.get("point_count", 0)) + 80 * int(profile_count)
                                  + 80 * int(measured.metadata.get("point_count", 0))) > resources.memory_bytes:
        raise ValueError("The selected TIN base exceeds the terrain RAM allowance. Use a coarser generated point stage.")
    check = lambda: _check(cancelled)
    samples = read_terrain_stage_points(base, frame)
    reference = read_terrain_stage_points(measured, frame)
    profile_points = None if profile_stage is None else read_terrain_stage_points(profile_stage, frame)
    fitted = build_raster_tin(project, frame, samples, reference, settings.resolution_m,
                              min_contour_vertices=settings.min_contour_vertices, base_points=samples,
                              breakline_profile_points=profile_points,
                              breakline_spacing_m=model.breakline_spacing_m,
                              repair_spikes=settings.repair_spikes,
                              contour_sor=settings.contour_sor,
                              wall_profile_reach_m=settings.wall_profile_reach_m,
                              max_contour_deflection_m=settings.max_contour_deflection_m,
                              deflection_samples=settings.deflection_samples,
                              contour_straighten_m=settings.contour_straighten_m,
                              octree_level=settings.octree_level, octree_cell_m=settings.octree_cell_m,
                              building_exclusions=recipe["building_exclusions"], add_breaklines=recipe["add_breaklines"],
                              orient_faces=recipe["orient_faces"], resources=resources, check_cancel=check,
                              contour_interval_m=model.contour_interval_m,
                              contour_vertex_spacing_m=model.contour_vertex_spacing_m,
                              min_open_contour_length_m=model.trace_open_length_m,
                              min_island_area_m2=model.min_island_area_m2, filter_short_contours=model.filter_short_contours,
                              progress=lambda fraction, message: progress(.94 * fraction, message))
    with ExitStack() as staged:
        revised = _stage_model(frame, folder, model.name, settings, fitted.products["_GroundPnts"], reference, fitted,
                                recipe, cancelled, resources=resources, previous=model)
        staged.callback(revised.path.unlink, missing_ok=True)
        check()
        revised = replace(revised, id=model.id, show_points=model.show_points, show_triangles=model.show_triangles,
                          show_surface=model.show_surface, show_contours=model.show_contours,
                          min_open_contour_length_m=model.min_open_contour_length_m,
                          min_island_area_m2=model.min_island_area_m2, filter_short_contours=model.filter_short_contours)
        check()
        staged.pop_all()
    label = "Added base points" if "base_layer_id" in changes else "Edited terrain construction"
    return RasterBuildResult(record_tin_version(model, revised, label), (), fitted.report)
