"""Publish cleaned, sparse Civil 3D points from class 7 terrain returns."""

from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import shapely

from geo_io import CoordinateFrame, _laspy
from processing import TileStore
from project_data import GRID_GROUND, write_json
from site_profile_export import (_BATCH, _TIN_CLASS, _cancel, _classify_cloth_first_ground, _classify_sources,
                                 _source_stamps, _write_dxf, selected_profile_sources)
from terrain_breakline_clearance import (DEFAULT_BREAKLINE_CLEARANCE_M, DEFAULT_BREAKLINE_SPACING_M,
                                         outside_breakline_clearance, terrain_breakline_entries)
from terrain_contour_spacing import DEFAULT_MIN_CONTOUR_SPACING_M, spaced_contour_paths, validate_min_contour_spacing
from terrain_contour_spline import _MAX_TURN, smooth_contour_paths
from terrain_drainage import DEFAULT_DRAINAGE_MAX_RAISE_M, condition_tin_drainage, validate_drainage
from terrain_ground_finish import smooth_clean_ground
from terrain_ground_sampling import sparse_ground_cell_size, sparse_ground_indices
from terrain_island_cleanup import clean_tin_contour_islands, contours_after_island_cleanup
from terrain_products import (DEFAULT_CONTOUR_ISLAND_AREA_M2, keep_contour, validate_min_contour_vertices,
                              validate_min_island_area, validate_min_open_contour_length)
from tool_settings import EXTRACTION_FIELDS, project_setting


@dataclass(frozen=True)
class SiteGroundSettings:
    final_low_cell_m: float = EXTRACTION_FIELDS["coarse_resolution"].default
    octree_level: int | None = None
    cloth_resolution_m: float = 5. * .3048
    cloth_iterations: int = 500
    cloth_threshold_m: float = .25 * .3048
    cloth_slope: bool = True
    sor_neighbors: int = 15
    sor_sigma: float = .25
    contour_interval_m: float | None = None
    thin_contour_points: bool = False
    min_contour_vertices: int = 25
    contour_vertex_spacing_m: float = DEFAULT_MIN_CONTOUR_SPACING_M
    final_spacing_m: float | None = None
    max_gap_m: float | None = None
    min_island_area_m2: float = DEFAULT_CONTOUR_ISLAND_AREA_M2
    drainage_radius_m: float = 0.
    drainage_max_raise_m: float = DEFAULT_DRAINAGE_MAX_RAISE_M
    clean_contour_islands: bool = False
    filter_short_contours: bool = True
    smooth_class7_ground: bool = False
    breakline_clearance_m: float = DEFAULT_BREAKLINE_CLEARANCE_M
    preserve_measured: bool = True
    interpolate_gaps: bool = False
    support_mode: str = "last_low"
    breakline_spacing_m: float = DEFAULT_BREAKLINE_SPACING_M
    cloth_before_profiles: bool = False
    remove_statistical_outliers: bool = True
    min_open_contour_length_m: float = 0.
    align_edges: bool = False
    edge_alignment_max_shift_m: float = .03048

    @property
    def ground_spacing_m(self):
        if self.support_mode == "sparse":
            return sparse_ground_cell_size(self.final_low_cell_m, self.octree_level)
        if self.preserve_measured and self.support_mode == "last_low":
            return self.final_low_cell_m
        return self.final_low_cell_m if self.final_spacing_m is None else self.final_spacing_m

    @property
    def ground_gap_m(self):
        return 3. * self.final_low_cell_m if self.max_gap_m is None else self.max_gap_m

    @property
    def sample_cell_m(self):
        if self.contour_interval_m is None:
            return sparse_ground_cell_size(self.final_low_cell_m, self.octree_level)
        if self.preserve_measured or not self.thin_contour_points:
            return self.ground_spacing_m
        return sparse_ground_cell_size(self.ground_spacing_m, self.octree_level)

    def validate(self):
        sample_cell_m = self.sample_cell_m
        if (not np.isfinite([sample_cell_m, self.cloth_resolution_m, self.cloth_threshold_m, self.sor_sigma]).all()
                or sample_cell_m <= 0. or self.cloth_resolution_m <= 0. or self.cloth_threshold_m <= 0. or self.sor_sigma < 0.):
            raise ValueError("Cloth sizes must be positive and the outlier multiplier must be nonnegative.")
        if self.cloth_iterations < 1 or self.sor_neighbors < 2:
            raise ValueError("Use at least one cloth iteration and two outlier neighbors.")
        if not np.isfinite(self.breakline_clearance_m) or self.breakline_clearance_m < 0.:
            raise ValueError("Breakline clearance must be finite and nonnegative.")
        if self.contour_interval_m is not None:
            if self.support_mode not in {"last_low", "measured", "sparse"}:
                raise ValueError("Choose last-low, measured, or sparse ground support.")
            if self.support_mode == "sparse" and not self.preserve_measured:
                raise ValueError("Sparse ground support uses measured elevations.")
            if not np.isfinite(self.edge_alignment_max_shift_m) or self.edge_alignment_max_shift_m <= 0.:
                raise ValueError("The edge alignment elevation limit must be positive and finite.")
            if not np.isfinite(self.breakline_spacing_m) or self.breakline_spacing_m <= 0.:
                raise ValueError("Surveyed breakline vertex spacing must be a positive horizontal distance.")
            if not np.isfinite(self.contour_interval_m) or self.contour_interval_m <= 0.:
                raise ValueError("Contour interval must be a positive vertical distance.")
            validate_min_contour_vertices(self.min_contour_vertices)
            validate_min_contour_spacing(self.contour_vertex_spacing_m)
            validate_min_island_area(self.min_island_area_m2)
            validate_min_open_contour_length(self.min_open_contour_length_m)
            if not np.isfinite(self.ground_gap_m) or self.ground_gap_m <= 0.:
                raise ValueError("Maximum interpolation gap must be a positive distance.")
            validate_drainage(self.drainage_radius_m, self.drainage_max_raise_m)
        return sample_cell_m


def _read_class7(sources, output, frame, progress, cancelled):
    laspy = _laspy()
    total = sum(item.metadata.get("point_count") or 0 for item in sources)
    done = 0
    for dataset in sources:
        _cancel(cancelled)
        with laspy.open(dataset.path, read_evlrs=False) as reader:
            first = done
            for records in reader.chunk_iterator(_BATCH):
                _cancel(cancelled)
                selected = records[np.asarray(records.classification) == _TIN_CLASS]
                if len(selected):
                    xyz = frame.to_metric(np.column_stack((selected.x, selected.y, selected.z)), dataset)
                    xyz[np.isfinite(xyz).all(axis=1)].astype("<f8", copy=False).tofile(output)
                done += len(records)
                progress(.55 * min(done / max(1, total), 1.), f"Reading class 7 returns · {dataset.name} · {done:,} scanned")
            if done - first != reader.header.point_count:
                raise ValueError(f"Read an incomplete point record stream from {dataset.name}.")
    return done


def _export_xyz(xyz, frame):
    block = frame.to_output(frame.from_metric(xyz))
    if not np.isfinite(block).all():
        raise ValueError("The selected export frame produced nonfinite terrain geometry.")
    return block


def _output_points(xyz, frame, progress, cancelled):
    for start in range(0, len(xyz), _BATCH):
        _cancel(cancelled)
        block = _export_xyz(xyz[start:start + _BATCH], frame)
        progress(.970 + .011 * (start + len(block)) / len(xyz), "Writing terrain points")
        yield block


def _output_faces(mesh, frame, progress, cancelled):
    vertices = _export_xyz(mesh.vertices, frame)
    for start in range(0, len(mesh.triangles), _BATCH):
        _cancel(cancelled)
        batch = mesh.triangles[start:start + _BATCH]
        progress(.981 + .015 * (start + len(batch)) / len(mesh.triangles), "Writing terrain TIN faces")
        yield vertices[batch]


def _stage_cleaned_ground(xyz, folder, cancelled):
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = Path(folder) / f"{uuid4().hex}-cleaned.class7"
    try:
        with path.open("xb") as output:
            for first in range(0, len(xyz), _BATCH):
                _cancel(cancelled)
                xyz[first:first + _BATCH].astype("<f8", copy=False).tofile(output)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _ground_input_key(frame, sources, stamps, fit, distance, ground, cloth, tile_limit):
    """Identify all inputs to the saved classifications and cleaned observations."""
    source_inputs = []
    for dataset, stamp in zip(sources, stamps, strict=True):
        values = {key: getattr(dataset, key) for key in (
            "crs", "embedded_crs", "horizontal_unit", "vertical_unit", "coordinate_mode",
            "horizontal_scale", "vertical_scale", "space", "geoid", "registrations")}
        grid = dataset.geoid.get("grid")
        if grid:
            path = Path(grid)
            stat = path.stat()
            values["geoid_stamp"] = (stat.st_size, stat.st_mtime_ns)
        values["detected_units"] = [dataset.metadata.get(key) for key in ("horizontal_unit", "vertical_unit")]
        source_inputs.append((str(dataset.path), stamp, values))
    grid_ground = {key: float(frame.settings.get("grid_ground", {}).get(key, default))
                   for key, default in GRID_GROUND.items()}
    payload = (1, source_inputs, frame.project_crs.to_wkt() if frame.project_crs else "",
               frame.horizontal_unit, frame.vertical_unit, frame.origin_xyz.tolist(),
               grid_ground, asdict(fit) if fit else None,
               distance if fit else None, tile_limit if fit else None, ground.cloth_before_profiles,
               cloth if ground.cloth_before_profiles else None)

    def digest(values):
        return sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    raw_key = digest(payload)
    dense_sor = ground.remove_statistical_outliers and (
        ground.contour_interval_m is None or ground.support_mode != "sparse"
    )
    clean_key = digest((raw_key, cloth if not ground.cloth_before_profiles else None,
                        (ground.sor_neighbors, ground.sor_sigma) if dense_sor else None))
    return raw_key, clean_key


def _cached_ground_inputs(project, folder, raw_key, clean_key):
    def validated(record, raw, cleaned):
        required = {"returns", "meshed_tiles", "class7_count", "fit_coverage", "upstream_cloth"}
        if (not isinstance(record, dict) or record.get("raw_key") != raw_key or raw is None
                or not required <= record.keys()):
            return None
        try:
            if not (record["class7_count"] > 0 and raw.stat().st_size == 24 * record["class7_count"]):
                return None
        except (OSError, KeyError, TypeError):
            return None
        try:
            if (record.get("key") == clean_key and cleaned is not None
                    and {"csf_input_count", "csf_ground_count", "cleaned_count"} <= record.keys()
                    and record["cleaned_count"] > 0
                    and cleaned.stat().st_size == 24 * record["cleaned_count"]):
                return record, raw, cleaned
        except (OSError, KeyError, TypeError):
            pass
        return record, raw, None

    partial = None
    if folder is not None:
        for name in ("ground-input.json", "ground-classified.json"):
            try:
                checkpoint = json.loads((Path(folder) / name).read_text(encoding="utf-8"))
                raw = Path(folder) / Path(checkpoint["raw"]).name
                cleaned = Path(folder) / Path(checkpoint["cleaned"]).name if "cleaned" in checkpoint else None
                if hit := validated(checkpoint["record"], raw, cleaned):
                    if hit[2] is not None:
                        return hit
                    partial = hit
            except (OSError, KeyError, TypeError, ValueError):
                continue
    for model in reversed(project.tins):
        if hit := validated(model.ground_source_record, model.class7_path, model.cleaned_class7_path):
            if hit[2] is not None:
                return hit
            partial = partial or hit
    return partial


def _write_ground_checkpoint(project, folder, name, record, raw, cleaned=None):
    """Retain the latest checkpoints and source snapshots still shared by active TINs."""
    folder = Path(folder).resolve()

    def references():
        used = set()
        for filename in ("ground-classified.json", "ground-input.json"):
            try:
                document = json.loads((folder / filename).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(document, dict):
                continue
            for key in ("raw", "cleaned"):
                if isinstance(value := document.get(key), str):
                    path = folder / Path(value).name
                    if path.suffix == ".class7":
                        used.add(path)
        return used

    previous = references()
    data = dict(record=record, raw=raw.name)
    if cleaned is not None:
        data["cleaned"] = cleaned.name
    write_json(folder / name, data)
    active = {path.resolve() for tin in project.tins for path in (tin.class7_path, tin.cleaned_class7_path)
              if path is not None}
    for orphan in previous - references() - active:
        try:
            orphan.unlink(missing_ok=True)
        except OSError:
            continue


def _sparse_ground_reference(dense, settings, progress, check_cancel, resources):
    """Remove outliers from the measured last-low cells before gap fill and thinning."""
    from terrain_ground_cleanup import _terrain_statistical_ground_mask

    progress(.80, "Selecting measured last-low terrain cells")
    reference = dense[sparse_ground_indices(dense, settings.final_low_cell_m, lowest_xy=True,
                                           check_cancel=check_cancel)]
    if resources is not None and len(reference) * 192 > resources.memory_bytes:
        raise ValueError("The fine ground reference exceeds the terrain RAM limit. Increase the limit or the cell size.")
    initial_count = len(reference)
    if settings.remove_statistical_outliers and len(reference) > settings.sor_neighbors:
        progress(.845, f"Checking {len(reference):,} last-low ground points for isolated elevations")
        keep = _terrain_statistical_ground_mask(
            reference, settings.sor_neighbors, settings.sor_sigma, check_cancel, resources,
            spacing_m=settings.final_low_cell_m, threshold_m=settings.cloth_threshold_m,
            max_gap_m=settings.ground_gap_m)
        reference = reference[keep]
    return reference, initial_count


def _sparse_boundary_support(reference, coverage, coarse, settings, check_cancel):
    """Keep measured stations at coverage margins and in narrow covered strips."""
    if coverage.is_empty:
        return np.empty(0, dtype=np.intp)
    # Tie this strip to the measured reference resolution. Widening it for a
    # coarser octree would reintroduce more fine points than coarse sampling saves.
    band = min(1.5 * settings.final_low_cell_m, settings.ground_gap_m)
    inner = shapely.buffer(coverage, -band)
    shapely.prepare(coverage)
    shapely.prepare(inner)
    keep = np.zeros(len(reference), dtype=bool)
    for start in range(0, len(reference), _BATCH):
        check_cancel()
        x, y = reference[start:start + _BATCH, :2].T
        keep[start:start + len(x)] = (shapely.intersects_xy(coverage, x, y)
                                      & ~shapely.intersects_xy(inner, x, y))
    keep[coarse] = False
    return np.flatnonzero(keep)


def _sparse_sample_rows(ground, settings, check_cancel):
    spacing, level = settings.ground_spacing_m, settings.octree_level
    if level is None or not ground.interpolated_count:
        return sparse_ground_indices(ground.samples, spacing, octree_level=level, check_cancel=check_cancel)
    split = ground.measured_count
    measured, filled = ground.samples[:split], ground.samples[split:]
    # Keep bounded gap support even when a cubic cell already has a measured
    # representative. Both passes use the measured cloud's octree grid.
    bounds = (measured.min(axis=0), measured.max(axis=0))
    kept = sparse_ground_indices(measured, spacing, octree_level=level, octree_bounds=bounds,
                                 check_cancel=check_cancel)
    added = sparse_ground_indices(filled, spacing, octree_level=level, octree_bounds=bounds,
                                  check_cancel=check_cancel)
    return np.concatenate((kept, split + added))


def _rebuild_surface(dense, eligible, breaklines, settings, sample_cell_m, progress, cancelled, *, resources=None,
                     fixed_xyz=()):
    from terrain_site_tin import build_site_tin, sample_final_ground

    def check_cancel():
        _cancel(cancelled)

    if not len(eligible):
        raise ValueError("No cleaned class 7 points outside breakline clearance remain to build a terrain TIN.")
    sparse = settings.support_mode == "sparse"
    reference = None
    report = {}
    support_spacing = settings.ground_spacing_m
    if sparse:
        sampling_started = perf_counter()
        reference, initial_count = _sparse_ground_reference(dense, settings, progress, check_cancel, resources)
        source = selected = reference
        support_spacing = settings.final_low_cell_m
    elif settings.preserve_measured:
        selected = eligible
        source = dense
    else:
        progress(.88, "Finding measured low-return locations outside breakline clearance")
        rows = sparse_ground_indices(eligible, settings.final_low_cell_m, lowest_xy=True, check_cancel=check_cancel)
        selected = eligible[rows]
        source = dense
    progress(.88, "Building reference coverage from measured ground" if settings.preserve_measured else
             "Smoothing the initial class 7 TIN and interpolating supported ground cells")
    support_started = perf_counter()
    ground = sample_final_ground(source, selected, support_spacing, settings.ground_gap_m,
                                 breaklines=breaklines, breakline_clearance_m=settings.breakline_clearance_m,
                                 preserve_measured=settings.preserve_measured, interpolate_gaps=settings.interpolate_gaps,
                                 protect_breakline_interpolation=sparse,
                                 check_cancel=check_cancel,
                                 progress=lambda fraction, text: progress(.88 + (.016 if sparse else .026) * fraction, text),
                                 resources=resources)
    support_seconds = perf_counter() - support_started
    samples = ground.samples
    measured_count = ground.measured_count
    interpolated_count = ground.interpolated_count
    if sparse:
        progress(.897, "Sampling measured ground and supported gap fill")
        coarse = _sparse_sample_rows(ground, settings, check_cancel)
        candidates = samples[coarse]
        keep = outside_breakline_clearance(candidates, breaklines, settings.breakline_clearance_m,
                                           check_cancel=check_cancel)
        selected = candidates[keep]
        measured_coarse = coarse[coarse < ground.measured_count]
        interpolated_count = int(np.count_nonzero(coarse[keep] >= ground.measured_count))
        border = reference[_sparse_boundary_support(reference, ground.coverage, measured_coarse, settings, check_cancel)]
        boundary = border[outside_breakline_clearance(border, breaklines, settings.breakline_clearance_m,
                                                      check_cancel=check_cancel)]
        samples = np.vstack((selected, boundary))
        measured_count = len(samples) - interpolated_count
        report.update(last_low_input_count=initial_count, last_low_sor_removed_count=initial_count - len(reference),
                      last_low_interpolated_count=ground.interpolated_count, reference_point_count=len(reference),
                      sparse_candidate_count=len(coarse), sparse_clearance_count=int((~keep).sum()),
                      eligible_sparse_count=len(selected), boundary_support_count=len(boundary),
                      boundary_clearance_count=len(border) - len(boundary),
                      sparse_sampling_seconds=perf_counter() - sampling_started - support_seconds)
    if settings.thin_contour_points and not settings.preserve_measured:
        sample = sparse_ground_indices(samples, sample_cell_m, octree_level=settings.octree_level,
                                       check_cancel=check_cancel)
        samples = samples[sample]
    mesh_started = perf_counter()
    progress(.906, "Building the final ground TIN with surveyed breaklines")
    mesh_end = .941 if settings.align_edges else .951
    surface = build_site_tin(samples, breaklines, sample_cell_m, smooth=False, check_cancel=check_cancel,
                             max_gap_m=settings.ground_gap_m, coverage=ground.coverage,
                             breakline_spacing_m=settings.breakline_spacing_m,
                             breakline_clearance_m=settings.breakline_clearance_m, resources=resources,
                             crossing_support_xyz=reference if sparse else dense,
                             progress=lambda fraction, text: progress(.906 + (mesh_end - .906) * fraction, text))
    mesh = surface.mesh
    meshing_seconds = perf_counter() - mesh_started
    if settings.align_edges:
        from terrain_edge_alignment import align_terrain_edges

        align_started = perf_counter()
        if reference is None:
            reference = dense[sparse_ground_indices(dense, settings.final_low_cell_m, lowest_xy=True,
                                                   check_cancel=check_cancel)]
        hard_edges = breaklines if surface.effective_breaklines is None else surface.effective_breaklines
        aligned = align_terrain_edges(mesh, reference, settings.final_low_cell_m, breaklines=hard_edges,
                                     max_shift_m=settings.edge_alignment_max_shift_m, fixed_xyz=fixed_xyz, resources=resources,
                                     check_cancel=check_cancel,
                                     progress=lambda fraction, text: progress(mesh_end + (.951 - mesh_end) * fraction, text))
        mesh = aligned.mesh
        report.update(edge_aligned_count=aligned.flipped_count, edge_alignment_max_shift_m=aligned.max_shift_m,
                      edge_alignment_seconds=perf_counter() - align_started)
        if aligned.skipped_reason:
            report["edge_alignment_skipped_reason"] = aligned.skipped_reason
    report.update(triangle_count=len(mesh.triangles),
                  smoothed_count=ground.smoothed_count, raised_count=ground.raised_count,
                  lowered_count=ground.lowered_count, low_return_count=report.get("last_low_input_count", len(selected)),
                  measured_count=measured_count,
                  interpolated_count=0 if settings.preserve_measured else ground.measured_count,
                  gap_filled_count=interpolated_count,
                  interpolation_skipped_count=0 if sparse else len(selected) - ground.measured_count,
                  ground_spacing_m=settings.ground_spacing_m, max_gap_m=settings.ground_gap_m,
                  breakline_spacing_m=settings.breakline_spacing_m,
                  source_support_seconds=support_seconds, final_meshing_seconds=meshing_seconds,
                  resolved_breakline_crossings=surface.resolved_crossings,
                  ambiguous_breakline_crossings=surface.ambiguous_crossings,
                  tin_notice=mesh.notice, _grade_reference=reference)
    return samples, mesh, surface.effective_breaklines, report


def _write_terrain_dxf(path, samples, mesh, breaklines, settings, frame, progress, cancelled, *,
                       islands=None, resources=None, effective_breaklines=None):
    export_lines = []
    for vertices in breaklines:
        _cancel(cancelled)
        export_lines.append(_export_xyz(vertices, frame))
    contours, faces, face_count = (), (), 0
    fit_report = {}
    constraints = breaklines if effective_breaklines is None else effective_breaklines
    if mesh is not None:
        from terrain_site_contours import contours_from_site_tin

        progress(.968, "Tracing contours from the final TIN")
        report_trace = lambda fraction, text: progress(.968 + .001 * fraction, text)
        check_cancel = lambda: _cancel(cancelled)
        if islands is not None:
            traced = contours_after_island_cleanup(islands, settings.contour_interval_m, frame.origin_m[2],
                                                   resources=resources, progress=report_trace, check_cancel=check_cancel)
        else:
            traced = contours_from_site_tin(mesh, settings.contour_interval_m, frame.origin_m[2],
                                            min_vertices=settings.min_contour_vertices,
                                            min_island_area_m2=settings.min_island_area_m2,
                                            filter_paths=settings.filter_short_contours,
                                            min_open_contour_length_m=settings.min_open_contour_length_m,
                                            resources=resources, progress=report_trace, check_cancel=check_cancel)
        with closing(traced) as stream:
            paths = ((path for path in stream if keep_contour(
                path, settings.min_contour_vertices, settings.min_island_area_m2,
                min_open_contour_length_m=settings.min_open_contour_length_m))
                     if islands is not None and settings.filter_short_contours else stream)
            if settings.smooth_class7_ground:
                raw_paths = tuple(paths)
                progress(.969, "Fitting contours on cleaned ground")
                curves = smooth_contour_paths(raw_paths, mesh, settings.contour_interval_m, breaklines=constraints,
                                             breakline_clearance_m=settings.breakline_clearance_m,
                                             resources=resources, check_cancel=check_cancel)
                paths = curves.paths
                fit_report.update(contour_spline_fitted=curves.smoothed_paths,
                                  contour_spline_preserved=curves.preserved_paths,
                                  contour_spline_deviation_m=curves.max_deviation_m)
            spaced = spaced_contour_paths(paths, settings.contour_vertex_spacing_m, breaklines=constraints,
                                          max_turn_rad=_MAX_TURN if settings.smooth_class7_ground else None,
                                          check_cancel=check_cancel)
            contours = [_export_xyz(vertices, frame) for vertices in spaced]
        face_count = len(mesh.triangles)
        faces = _output_faces(mesh, frame, progress, cancelled)
    _write_dxf(path, _output_points(samples, frame, progress, cancelled), frame, len(samples),
               layer="WYLAS_CLEAN_GROUND", breaklines=export_lines, contours=contours, faces=faces, face_count=face_count)
    return dict(contour_count=len(contours), **fit_report) if mesh is not None else {}


def export_site_ground(project, source_ids, target, ground, progress, cancelled, cache_dir=None, *,
                       fit_settings=None, classify_distance_m=None, tin_folder=None, resources=None):
    """Build ground from class 7 and publish the requested export or project model."""
    from terrain_ground_cleanup import cleanup_ground, require_csf
    from terrain_site_tin import select_ground_support

    started = perf_counter()
    timings = {}
    sample_cell_m = ground.validate()
    sparse_surface = ground.contour_interval_m is not None and ground.support_mode == "sparse"
    project_tin = target is None
    if project_tin and (tin_folder is None or ground.contour_interval_m is None):
        raise ValueError("Choose a project TIN workspace and a contour interval.")
    path = None if project_tin else Path(target)
    landxml = path is not None and path.suffix.lower() == ".xml" and ground.contour_interval_m is not None
    if path is not None and path.suffix.lower() != ".dxf" and not landxml:
        raise ValueError("Choose a DXF for ground points or a DXF or LandXML for the terrain TIN.")
    sources = selected_profile_sources(project, source_ids)
    originals = {Path(value).resolve() for item in project.datasets for value in (item.path, item.original_path) if value}
    if path is not None and path.resolve() in originals:
        raise ValueError("Choose a separate export file to preserve the imported sources.")
    if ground.cloth_before_profiles and fit_settings is None:
        raise ValueError("Cloth before Double Grid requires a Double Grid fit on the original cloud.")
    if fit_settings is not None:
        fit_settings.validate()
        if classify_distance_m is None or not np.isfinite(classify_distance_m) or classify_distance_m <= 0.:
            raise ValueError("Enter a positive vertical distance to the TIN.")
        if any(item.metadata.get("double_grid_model") for item in sources):
            raise ValueError("Choose the original cloud or read class 7 directly from the selected double-grid model.")

    _cancel(cancelled)
    frame = CoordinateFrame(project, project.primary or sources[0])
    cloth = dict(cloth_resolution=ground.cloth_resolution_m, cloth_iterations=ground.cloth_iterations,
                 cloth_threshold=ground.cloth_threshold_m, cloth_slope=ground.cloth_slope,
                 csf_meters_per_unit=frame.horizontal_factor)
    if landxml:
        from terrain_landxml import terrain_landxml_units, write_terrain_landxml

        terrain_landxml_units(frame)
    line_entries = terrain_breakline_entries(project, frame)
    breaklines = tuple(path for _, path in line_entries)
    stamps = _source_stamps(sources)
    tile_limit = project_setting(project.settings, "tile_point_limit")
    raw_key, key = _ground_input_key(frame, sources, stamps, fit_settings, classify_distance_m, ground, cloth, tile_limit)
    cached = _cached_ground_inputs(project, tin_folder, raw_key, key)
    if cached is None or cached[2] is None:
        require_csf()
    export_stage = nullcontext() if project_tin else TemporaryDirectory(prefix=".wylas-terrain-export-", dir=path.parent)
    with TemporaryDirectory(prefix="wylas-sparse-ground-", dir=cache_dir) as scratch, \
            export_stage as pending, ExitStack() as project_assets:
        folder = Path(scratch)
        spool = folder / "class7-xyz64" if cached is None else cached[1]
        cached_cleaned = None if cached is None else cached[2]
        upstream_cloth = None
        fit_report = {}
        if cached is None:
            with spool.open("wb") as output:
                if fit_settings is None:
                    returns = _read_class7(sources, output, frame, progress, cancelled)
                    mesh_tiles = None
                else:
                    store = TileStore(folder, fit_settings.tile_size_m, max_points=tile_limit)
                    stage = lambda fraction, message: progress(.55 * fraction, message)
                    if ground.cloth_before_profiles:
                        classified = _classify_cloth_first_ground(sources, folder, store, frame, fit_settings,
                                                                  classify_distance_m, cloth, output, stage,
                                                                  cancelled, resources=resources)
                        upstream_cloth = classified["csf_input_count"], classified["csf_ground_count"]
                    else:
                        store.load([replace(item, classification="all") for item in sources], frame, stage, cancelled)
                        classified = _classify_sources(sources, None, folder, store, frame, fit_settings, classify_distance_m,
                                                       stage, cancelled, class7_spool=output, resources=resources)
                    returns, mesh_tiles = classified["point_count"], classified["meshed_tiles"]
                    fit_report = {name: int(value) for name, value in classified.items() if name.startswith("fit_")}
        else:
            record = cached[0]
            returns, mesh_tiles = record["returns"], record["meshed_tiles"]
            fit_report = record["fit_coverage"]
            upstream_cloth = record["upstream_cloth"]
            progress(.55, "Reusing Class 7 from the previous terrain build")
        timings["Class 7 source"] = perf_counter() - started

        _cancel(cancelled)
        if _source_stamps(sources) != stamps:
            raise ValueError("A source cloud changed while reading the terrain returns. Run the export again.")
        count = spool.stat().st_size // (3 * np.dtype("<f8").itemsize)
        if not count:
            raise ValueError("No class 7 terrain returns were found. Select the classified cloud or fit and classify first.")
        source_record = dict(raw_key=raw_key, returns=returns, meshed_tiles=mesh_tiles, fit_coverage=fit_report,
                             class7_count=count, upstream_cloth=upstream_cloth)
        class7_path = spool if cached is not None else None
        if project_tin and class7_path is None:
            from terrain_brush_workspace import stage_class7_points

            progress(.55, "Staging Class 7 so the next terrain build can reuse it")
            class7_path = stage_class7_points(spool, tin_folder, cancelled)
            try:
                _write_ground_checkpoint(project, tin_folder, "ground-classified.json", source_record, class7_path)
            except BaseException:
                class7_path.unlink(missing_ok=True)
                raise
            spool = class7_path
        mapped = spool if cached_cleaned is None else cached_cleaned
        xyz = np.memmap(mapped, mode="r", dtype="<f8", shape=(mapped.stat().st_size // 24, 3))
        staged = None if project_tin else Path(pending) / path.name
        surface_report = {}
        # Close the backing mapping before deleting the scratch folder on Windows,
        # including when cancellation leaves the array in an exception traceback.
        with xyz.base:
            stage_started = perf_counter()
            if cached_cleaned is None:
                progress(.56, f"Cleaning {count:,} class 7 returns")
                result = cleanup_ground(xyz, **cloth, apply_cloth=upstream_cloth is None,
                                        remove_statistical_outliers=ground.remove_statistical_outliers and not sparse_surface,
                                        sor_neighbors=ground.sor_neighbors, sor_sigma=ground.sor_sigma,
                                        check_cancel=lambda: _cancel(cancelled),
                                        notify=lambda message: progress(.7, message), scratch=folder, resources=resources)
                if not result.output_count:
                    raise ValueError("No ground points remain after cleanup. Review the settings and class 7 coverage.")
                dense = xyz if result.output_count == len(xyz) else xyz[result.indices]
                cloth_input, cloth_ground = upstream_cloth or (result.input_count, result.cloth_count)
                record = dict(source_record, key=key, cleaned_count=result.output_count,
                              csf_input_count=cloth_input, csf_ground_count=cloth_ground)
            else:
                dense = xyz
                progress(.75, "Reusing cleaned ground from the previous terrain build")
            timings["Ground cleanup"] = perf_counter() - stage_started

            cleaned_class7_path = None
            if project_tin and ground.preserve_measured:
                stage_started = perf_counter()
                if cached_cleaned is not None:
                    cleaned_class7_path = cached_cleaned
                else:
                    progress(.75, "Staging cleaned ground for this terrain session")
                    try:
                        if record["cleaned_count"] == record["class7_count"]:
                            cleaned_class7_path = class7_path
                        else:
                            cleaned_class7_path = _stage_cleaned_ground(dense, tin_folder, cancelled)
                        if class7_path.parent.resolve() == Path(tin_folder).resolve():
                            _write_ground_checkpoint(project, tin_folder, "ground-input.json", record, class7_path,
                                                     cleaned_class7_path)
                    except BaseException:
                        if cleaned_class7_path is not None and cleaned_class7_path != class7_path:
                            cleaned_class7_path.unlink(missing_ok=True)
                        raise
                timings["Terrain ground snapshot"] = perf_counter() - stage_started
            stage_started = perf_counter()
            candidates = dense
            cleared = 0
            if not sparse_surface and ground.contour_interval_m is not None and ground.preserve_measured:
                candidates, cleared = select_ground_support(
                    dense, breaklines, support_mode=ground.support_mode, final_low_cell_m=ground.final_low_cell_m,
                    selected_ground_spacing_m=ground.final_spacing_m, breakline_clearance_m=ground.breakline_clearance_m,
                    check_cancel=lambda: _cancel(cancelled), notify=progress)
            elif not sparse_surface and breaklines:
                progress(.85, f"Clearing ground points near {len(breaklines):,} terrain breaklines")
                keep = outside_breakline_clearance(candidates, breaklines, ground.breakline_clearance_m,
                                                  check_cancel=lambda: _cancel(cancelled))
                candidates = candidates[keep]
                cleared = len(dense) - len(candidates)
            eligible_count = len(candidates)
            timings["Ground selection"] = perf_counter() - stage_started
            mesh = None
            effective_breaklines = None
            grade_reference = None
            if ground.contour_interval_m is None:
                stage_started = perf_counter()
                progress(.87, f"Sampling {eligible_count:,} cleaned ground returns")
                sampled = sparse_ground_indices(candidates, sample_cell_m, octree_level=ground.octree_level,
                                                 check_cancel=lambda: _cancel(cancelled))
                samples = candidates[sampled]
                timings["Sparse point sampling"] = perf_counter() - stage_started
            else:
                fixed_xyz = ()
                if ground.align_edges:
                    from project_tin import alignment_control_points

                    fixed_xyz = alignment_control_points(project, frame)
                samples, mesh, effective_breaklines, surface_report = _rebuild_surface(
                    dense, candidates, breaklines, ground, sample_cell_m, progress, cancelled, resources=resources,
                    fixed_xyz=fixed_xyz)
                grade_reference = surface_report.pop("_grade_reference")
                if sparse_surface:
                    eligible_count = surface_report["eligible_sparse_count"] + surface_report["boundary_support_count"]
                    cleared = surface_report["sparse_clearance_count"] + surface_report["boundary_clearance_count"]
                    timings["Sparse ground selection and outlier removal"] = surface_report.pop("sparse_sampling_seconds")
                if "edge_alignment_seconds" in surface_report:
                    timings["TIN edge alignment"] = surface_report.pop("edge_alignment_seconds")
                timings["Source coverage and gap fill"] = surface_report.pop("source_support_seconds")
                timings["Final TIN"] = surface_report.pop("final_meshing_seconds")
            del dense, candidates
            stage_started = perf_counter()
            finish = drainage = islands = None
            final_mesh = mesh
            hard_edges = breaklines if effective_breaklines is None else effective_breaklines
            if final_mesh is not None and ground.smooth_class7_ground:
                progress(.952, "Smoothing the cleaned class 7 surface")
                finish = smooth_clean_ground(final_mesh, breaklines=hard_edges, resources=resources,
                                             breakline_clearance_m=ground.breakline_clearance_m,
                                             check_cancel=lambda: _cancel(cancelled))
                surface_report.update(ground_smoothed_vertices=finish.adjusted_vertices,
                                      ground_smoothing_adjustment_m=finish.max_adjustment_m)
                final_mesh = finish.mesh
            if mesh is not None and ground.drainage_radius_m > 0.:
                progress(.957, "Checking TIN depressions for connected downhill routes")
                drainage = condition_tin_drainage(final_mesh, ground.drainage_radius_m, max_raise_m=ground.drainage_max_raise_m,
                                                 breaklines=hard_edges, check_cancel=lambda: _cancel(cancelled))
                surface_report.update(drainage_raised_count=drainage.raised_count,
                                      drainage_conditioned_basins=drainage.conditioned_basins,
                                      drainage_preserved_basins=drainage.preserved_basins,
                                      drainage_actual_raise_m=drainage.max_raise_m)
                final_mesh = drainage.mesh
            if final_mesh is not None and ground.clean_contour_islands:
                progress(.961, "Checking rejected contour islands against the terrain mesh")
                islands = clean_tin_contour_islands(
                    final_mesh, ground.contour_interval_m, frame.origin_m[2],
                    min_vertices=ground.min_contour_vertices, min_island_area_m2=ground.min_island_area_m2,
                    breaklines=hard_edges, resources=resources, cache_contours=not landxml,
                    progress=lambda fraction, text: progress(.961 + .004 * fraction, text),
                    check_cancel=lambda: _cancel(cancelled),
                )
                surface_report.update(islands_removed=islands.removed_islands, islands_preserved=islands.preserved_islands,
                                      island_adjusted_vertices=islands.adjusted_vertices,
                                      island_max_adjustment_m=islands.max_adjustment_m)
                final_mesh = islands.mesh
            if finish is not None or drainage is not None or islands is not None:
                timings["Optional surface conditioning"] = perf_counter() - stage_started
            stage_started = perf_counter()
            if project_tin:
                from project_tin import create_project_tin

                progress(.970, "Tracing contours and staging the project TIN")
                label = sources[0].group or (sources[0].name if len(sources) == 1 else project.name)
                base = f"{label} TIN"
                used = {model.name.casefold() for model in project.tins}
                name, number = base, 2
                while name.casefold() in used:
                    name = f"{base} ({number})"
                    number += 1
                model = create_project_tin(
                    tin_folder, name, frame, samples, mesh, breaklines, sample_cell_m, ground.contour_interval_m,
                    min_contour_vertices=ground.min_contour_vertices,
                    min_open_contour_length_m=ground.min_open_contour_length_m,
                    contour_vertex_spacing_m=ground.contour_vertex_spacing_m,
                    min_island_area_m2=ground.min_island_area_m2, max_gap_m=ground.ground_gap_m,
                    ground_spacing_m=ground.ground_spacing_m, breakline_spacing_m=ground.breakline_spacing_m,
                    drainage_radius_m=ground.drainage_radius_m, drainage_max_raise_m=ground.drainage_max_raise_m,
                    drainage=drainage, clean_contour_islands=ground.clean_contour_islands, islands=islands,
                    smooth_class7_ground=ground.smooth_class7_ground, ground_finish=finish,
                    breakline_clearance_m=ground.breakline_clearance_m, preserve_measured=ground.preserve_measured,
                    filter_short_contours=ground.filter_short_contours, support_mode=ground.support_mode,
                    final_low_cell_m=ground.final_low_cell_m,
                    selected_ground_spacing_m=(ground.ground_spacing_m if sparse_surface else ground.final_spacing_m
                                               if ground.support_mode == "measured" else None),
                    project_breakline_ids=tuple(key for key, _ in line_entries),
                    interpolate_gaps=ground.interpolate_gaps, cleaned_class7_path=cleaned_class7_path,
                    effective_breaklines=effective_breaklines,
                    grade_reference=grade_reference,
                    edge_alignment_limit_m=ground.edge_alignment_max_shift_m if ground.align_edges else None,
                    edge_aligned_count=surface_report.get("edge_aligned_count", 0),
                    edge_alignment_actual_shift_m=surface_report.get("edge_alignment_max_shift_m", 0.),
                    sparse_octree_level=ground.octree_level if sparse_surface else None,
                    progress=lambda fraction, text: progress(.970 + .026 * fraction, text),
                    check_cancel=lambda: _cancel(cancelled), resources=resources)
                project_assets.callback(model.path.unlink, missing_ok=True)
                timings["Contours and project TIN staging"] = perf_counter() - stage_started
                surface_report["project_tin"] = replace(model, class7_path=class7_path, ground_source_record=record)
            elif landxml:
                progress(.970, "Writing final TIN vertices and faces to LandXML")
                surface_report.update(write_terrain_landxml(staged, final_mesh, frame, project.name,
                                                            check_cancel=lambda: _cancel(cancelled)))
                timings["LandXML write"] = perf_counter() - stage_started
            else:
                surface_report.update(_write_terrain_dxf(staged, samples, final_mesh, breaklines, ground,
                                                         frame, progress, cancelled, islands=islands, resources=resources,
                                                         effective_breaklines=effective_breaklines))
                timings["Contours and DXF write" if final_mesh is not None else "DXF write"] = perf_counter() - stage_started
        _cancel(cancelled)
        if staged is not None:
            staged.replace(path)
        project_assets.pop_all()
    return dict(returns=returns, class7_count=record["class7_count"], csf_input_count=record["csf_input_count"],
                csf_ground_count=record["csf_ground_count"], cloth_before_profiles=ground.cloth_before_profiles,
                cleaned_count=record["cleaned_count"], point_count=len(samples), meshed_tiles=mesh_tiles,
                ground_input_reused=cached_cleaned is not None, classified_input_reused=cached is not None,
                fit_coverage=fit_report,
                final_low_cell_m=ground.final_low_cell_m, sample_cell_m=sample_cell_m,
                octree_level=ground.octree_level, units=frame.output_units, settings=asdict(ground),
                manual_breakline_count=len(breaklines), breakline_excluded_count=cleared,
                breakline_clearance_m=ground.breakline_clearance_m, pre_mesh_selection_count=eligible_count,
                timing_seconds=timings, **surface_report)
