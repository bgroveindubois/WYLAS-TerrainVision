"""Apply a batch of painted edits to a project terrain revision."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import shapely

from project_tin import (_paths, alignment_control_points, carry_tin_context, contour_smoothing_footprint,
                         create_project_tin, load_project_tin, project_tin_frame, record_tin_version,
                         stage_tin_elevations, terrain_contour_spacing)
from terrain_brush import TerrainBrushStroke, _keys, apply_terrain_brush, brush_footprint, brush_mask
from terrain_breakline_clearance import DEFAULT_BREAKLINE_SPACING_M
from terrain_contour_spline import smooth_contour_paths
from terrain_edge_alignment import align_terrain_edges
from terrain_engine import ExtractionCancelled
from terrain_local_retin import retriangulate_brush_patch
from terrain_site_tin import build_site_tin, sample_final_ground, tin_coverage


_CLASS7_DTYPE = np.dtype("<f8")
_READ_ROWS = 200_000
UNCHANGED_CONTOURS_NOTICE = "No contour paths changed at the current interval and filters."
_BLEND_SHORT_CONTOUR_M = 15. * .3048
BRUSH_LABELS = {
    "delete": "Delete ground",
    "smooth": "Smooth ground",
    "restore": "Restore ground",
    "drainage": "Rolling ball",
    "thin": "Thin by octree",
    "recover": "Recover terrain support",
}


def _cancel(cancelled):
    if cancelled():
        raise ExtractionCancelled()


def stage_class7_points(source, folder, cancelled):
    """Retain genuine class 7 in the original TIN's metric working frame."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.class7"
    try:
        with Path(source).open("rb") as source_stream, path.open("xb") as output:
            while block := source_stream.read(4 * 1024**2):
                _cancel(cancelled)
                output.write(block)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _class7_blocks(path):
    with Path(path).open("rb") as stream:
        while block := stream.read(3 * _CLASS7_DTYPE.itemsize * _READ_ROWS):
            yield np.frombuffer(block, dtype=_CLASS7_DTYPE).reshape(-1, 3)


def virtual_ground_layers(project, model):
    keys = set(model.raster_recipe.get("ground_layer_ids", ()))
    return tuple(layer for layer in project.datasets if layer.id in keys and not layer.missing)


def _virtual_ground_blocks(layers, frame, cancelled):
    from geo_io import iter_points

    for layer in layers:
        for xyz in iter_points(layer, chunk_size=_READ_ROWS, cancel=cancelled):
            _cancel(cancelled)
            metric = frame.to_metric(xyz, layer)
            yield metric[np.isfinite(metric).all(axis=1)]
    _cancel(cancelled)


def _legacy_class7(project, model, frame, folder, progress, cancelled):
    """Recover the exact linked class 7 files of an older directly built TIN."""
    source_ids = ()
    for record in reversed(project.history):
        if record.get("operation") == "Build project TIN" and record.get("tin_id") == model.id:
            if record.get("meshed_tiles") is None:
                source_ids = record.get("sources", ())
            break
    if not source_ids:
        return None
    available = {dataset.id: dataset for dataset in project.datasets if not dataset.missing}
    if any(key not in available for key in source_ids):
        return None
    from site_ground_export import _read_class7

    path = Path(folder) / f"{uuid4().hex}.class7"
    try:
        with path.open("xb") as output:
            _read_class7([available[key] for key in source_ids], output, frame, progress, cancelled)
        if path.stat().st_size:
            return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    path.unlink(missing_ok=True)
    return None


def brush_display_points(model, frame, budget, *, original=False, samples=None, project=None, cancelled=lambda: False,
                         resources=None):
    """Take a bounded preview to the GUI while leaving full-resolution edits in the worker."""
    budget = max(1, int(budget))
    if resources is not None:
        budget = min(budget, max(1, resources.memory_bytes // 96))
    sources = virtual_ground_layers(project, model) if original and project is not None else ()
    if original and (sources or (model.class7_path and model.class7_path.is_file())):
        if sources:
            count = sum(int(layer.metadata.get("point_count") or 0) for layer in sources)
            blocks = _virtual_ground_blocks(sources, frame, cancelled)
        else:
            count = model.class7_path.stat().st_size // (3 * _CLASS7_DTYPE.itemsize)
            blocks = _class7_blocks(model.class7_path)
        if not count:
            return np.empty((0, 3))
        step = max(1, (count + budget - 1) // budget)
        chunks, offset = [], 0
        for block in blocks:
            _cancel(cancelled)
            chunks.append(block[-offset % step::step].copy())
            offset += len(block)
        return frame.from_metric(np.concatenate(chunks)) if chunks else np.empty((0, 3))
    if samples is None:
        if resources is not None and model.point_count * 24 > resources.memory_bytes:
            raise ValueError("The editable points exceed the terrain RAM allowance. Increase the RAM budget.")
        with np.load(model.path, allow_pickle=False) as asset:
            samples = asset["samples"]
    _cancel(cancelled)
    step = max(1, (len(samples) + budget - 1) // budget)
    return samples[::step].copy()


def _restore_candidates(blocks, footprint, resources, check_cancel):
    parts, count = [], 0
    for block in blocks:
        check_cancel()
        kept = block[brush_mask(block[:, :2], footprint, check_cancel=check_cancel)]
        if not len(kept):
            continue
        count += len(kept)
        if resources is not None and count * 192 > resources.memory_bytes:
            raise ValueError("The painted class 7 area exceeds the terrain RAM allowance. Use a smaller stroke.")
        parts.append(kept)
    return np.concatenate(parts) if parts else np.empty((0, 3))


def _recovery_sources(project, model):
    from processing import terrain_sources

    clouds = {item.id: item for item in project.datasets if item.kind in {"LAS", "LAZ"}}
    linked = next((entry.get("sources", ()) for entry in reversed(project.history)
                   if entry.get("operation") == "Build project TIN" and entry.get("tin_id") == model.id), ())
    if not linked:
        originals = [item for item in terrain_sources(project) if not item.metadata.get("double_grid_model")]
        if len(originals) != 1:
            raise ValueError("Link the TIN to its original LAS or LAZ before recovering painted ground.")
        linked = [originals[0].id]
    selected = {}
    for key in linked:
        seen = set()
        while key in clouds and key not in seen:
            seen.add(key)
            dataset = clouds[key]
            parent = dataset.metadata.get("double_grid_model", {}).get("source_id")
            if not parent:
                if not dataset.missing and not dataset.metadata.get("double_grid_model"):
                    selected[key] = dataset
                    break
                raise ValueError("Locate the original LAS or LAZ associated with this terrain model.")
            key = parent
        else:
            raise ValueError("Locate the original LAS or LAZ associated with this terrain model.")
    return tuple(selected.values())


def _union_points(existing, additions):
    if not len(additions):
        return existing
    if existing is None or not len(existing):
        return additions.copy()
    return np.vstack((existing, additions[~np.isin(_keys(additions), _keys(existing))]))


def _sample_coverage(samples, selected, model, check_cancel, resources, *, breaklines=()):
    """Extend the surface using triangles supported by nearby ground returns."""
    spacing = model.ground_spacing_m or model.cell_size_m
    gap = model.max_gap_m or 3. * spacing
    local = samples[brush_mask(samples, selected.buffer(gap), check_cancel=check_cancel)]
    if len(local) < 3:
        return shapely.Polygon()
    support = sample_final_ground(local, local, spacing, gap, breaklines=breaklines, preserve_measured=True,
                                  interpolate_gaps=False, resources=resources, check_cancel=check_cancel)
    return support.coverage.intersection(selected)


def bridge_terrain(samples, mesh, lines, model, region, *, prepared=False, check_cancel, resources, progress=None):
    """Build supported loft bands around the recorded paint stroke."""
    from terrain_breakline_loft import build_breakline_loft

    stroke = TerrainBrushStroke("recover", np.asarray(region["centers"]), region["radius"])
    selected = brush_footprint(stroke)
    bridging = build_breakline_loft(samples, mesh, lines, selected,
                                    station_spacing_m=model.breakline_spacing_m or DEFAULT_BREAKLINE_SPACING_M,
                                    max_span_m=region["span"], sample_spacing_m=region["spacing"],
                                    prepared=prepared,
                                    check_cancel=check_cancel, resources=resources, progress=progress)
    # A crossing decision is local even when no compatible loft band spans the brush.
    return selected, bridging


def _local_brush_contours(model, data, frame, before, mesh, fixed, breaklines, regions, mesh_patches, height_edits,
                          progress, check_cancel, resources):
    from terrain_local_contours import patch_site_contours, rows_touching_contour_patch

    saved = tuple(frame.project_to_metric(path) for path in data.contours)
    original = {id(metric): path for metric, path in zip(saved, data.contours, strict=True)}
    paths, curves, result = saved, None, None
    painted = contour_smoothing_footprint(regions)
    added = contour_smoothing_footprint(regions[len(model.contour_smoothing_regions):])
    if mesh_patches or height_edits:
        old_rows = new_rows = None
        area = shapely.union_all((*mesh_patches, *height_edits, added))
        if mesh_patches:
            old_rows = rows_touching_contour_patch(before, area, check_cancel=check_cancel)
            new_rows = rows_touching_contour_patch(mesh, area, check_cancel=check_cancel)
        result = patch_site_contours(
            before, mesh, saved, model.contour_interval_m, frame.origin_m[2], footprint=area,
            old_face_rows=old_rows, new_face_rows=new_rows, min_vertices=model.min_contour_vertices,
            min_island_area_m2=model.min_island_area_m2, filter_paths=model.filter_short_contours,
            min_open_contour_length_m=model.trace_open_length_m, vertex_spacing_m=terrain_contour_spacing(model),
            min_isolated_length_m=_BLEND_SHORT_CONTOUR_M, breaklines=breaklines, fixed_xyz=fixed,
            resources=resources, check_cancel=check_cancel, progress=progress)
        if result is None:
            return None, None
        paths = result.paths
        painted = painted.intersection(result.footprint)
    else:
        painted = added
    if not painted.is_empty:
        curves = smooth_contour_paths(paths, mesh, model.contour_interval_m, breaklines=breaklines, fixed_xyz=fixed,
                                     breakline_clearance_m=0., footprint=painted, check_cancel=check_cancel,
                                     resources=resources)
        paths = curves.paths
    project_paths = tuple(original[id(path)] if id(path) in original else frame.from_metric(path) for path in paths)
    return (project_paths, curves), result


def apply_project_terrain_brush(project, model, folder, strokes, progress, cancelled, resources):
    """Commit the result only after its points, faces and contours have all staged."""
    def check_cancel():
        _cancel(cancelled)

    progress(.01, "Reading terrain brush inputs")
    check_cancel()
    estimated_inputs = (64 * model.point_count + 72 * model.vertex_count + 32 * model.face_count
                        + 48 * model.recovered_class7_count)
    if resources is not None and estimated_inputs > resources.memory_bytes:
        raise ValueError("The editable terrain exceeds the RAM allowance. Increase the terrain RAM limit.")
    frame = project_tin_frame(project, model)
    data = load_project_tin(model)
    samples = frame.project_to_metric(data.samples)
    manual = data.manual_samples
    mesh = replace(data.mesh, vertices=frame.project_to_metric(data.mesh.vertices))
    original_mesh = mesh
    lines = tuple(frame.project_to_metric(path) for path in data.breaklines)
    effective = (None if data.effective_breaklines is None
                 else tuple(frame.project_to_metric(path) for path in data.effective_breaklines))
    recovered = None if data.recovered_class7 is None else frame.project_to_metric(data.recovered_class7)
    bridge_samples = None if data.bridge_samples is None else frame.project_to_metric(data.bridge_samples)
    reference = None if data.grade_reference is None else frame.project_to_metric(data.grade_reference)
    reference_at_elevation = reference
    if reference is not None and model.ground_offset_m:
        reference_at_elevation = reference + [0., 0., model.ground_offset_m]
    bridge_regions = list(model.bridge_regions)
    smoothing_regions = list(model.contour_smoothing_regions)
    class7_path = model.class7_path if model.class7_path and model.class7_path.is_file() else None
    virtual_sources = virtual_ground_layers(project, model)
    if class7_path is None and not model.raster_recipe and any(stroke.operation == "restore" for stroke in strokes):
        class7_path = _legacy_class7(project, model, frame, folder, lambda _, text: progress(.02, text), cancelled)
    mesh_dirty = False
    steps, notices = [], []
    rebuilt_topology = False
    full_rebuild = False
    mesh_patches, height_edits, pending_areas, pending_coverage = [], [], [], []
    aligned_count, alignment_shift = model.edge_aligned_count, model.edge_alignment_actual_shift_m

    def rebuild(start, span):
        nonlocal effective, rebuilt_topology, full_rebuild, aligned_count, alignment_shift
        rebuilt_topology = True
        affected = shapely.union_all(pending_areas)
        added_coverage = shapely.union_all(pending_coverage) if pending_coverage else None
        pending_areas.clear()
        pending_coverage.clear()
        if not (full_rebuild or model.smooth_class7_ground or model.drainage_radius_m or model.clean_contour_islands):
            local = retriangulate_brush_patch(
                mesh, samples, lines if effective is None else effective, affected, model,
                added_coverage=added_coverage, prepared_constraints=effective is not None,
                crossing_support_xyz=reference_at_elevation if model.support_mode == "sparse" or model.raster_recipe else None,
                check_cancel=check_cancel, resources=resources,
                progress=lambda fraction, text: progress(start + .6 * span * fraction, text))
            if local is not None:
                mesh_patches.append(local.footprint)
                return local.mesh
        full_rebuild = True
        coverage = tin_coverage(mesh, check_cancel=check_cancel)
        if added_coverage is not None:
            coverage = coverage.union(added_coverage)
        coverage = model.mesh_through_buildings(coverage)
        fitted = build_site_tin(samples, lines if effective is None else (), model.cell_size_m, smooth=False,
                              max_gap_m=model.meshing_gap(coverage.bounds), coverage=coverage,
                              breakline_spacing_m=model.breakline_spacing_m,
                              breakline_clearance_m=model.breakline_clearance_m,
                              prepared_breaklines=() if effective is None else effective,
                              resolve_crossings=effective is None,
                              crossing_support_xyz=reference_at_elevation if model.support_mode == "sparse" or model.raster_recipe else None,
                              check_cancel=check_cancel, resources=resources,
                              progress=lambda fraction, text: progress(start + span * (.60 + .34 * fraction), text))
        if fitted.effective_breaklines is not None:
            effective = fitted.effective_breaklines
        cut_mesh = model.cut_building_faces(fitted.mesh, check_cancel=check_cancel, resources=resources)
        if model.edge_alignment_limit_m is None or reference is None:
            return cut_mesh
        alignment = align_terrain_edges(
            cut_mesh, reference_at_elevation, model.final_low_cell_m or model.cell_size_m,
            breaklines=lines if effective is None else effective, max_shift_m=model.edge_alignment_limit_m,
            fixed_xyz=alignment_control_points(project, frame, samples[manual]), resources=resources,
            check_cancel=check_cancel, progress=lambda fraction, text: progress(start + span * (.94 + .06 * fraction), text))
        aligned_count, alignment_shift = alignment.flipped_count, alignment.max_shift_m
        if alignment.skipped_reason:
            notices.append(alignment.skipped_reason)
        return alignment.mesh

    stroke_progress = .37 / max(1, len(strokes))
    for index, stroke in enumerate(strokes):
        check_cancel()
        start = .04 + stroke_progress * index
        label = BRUSH_LABELS[stroke.operation]
        options = stroke.recovery
        is_bridge = stroke.operation == "recover" and options is not None and options.mode == "bridge"
        ready_at = start
        if mesh_dirty and (stroke.operation in {"smooth", "drainage"} or is_bridge):
            progress(start, "Updating terrain around the next elevation stroke")
            mesh = rebuild(start, .35 * stroke_progress)
            ready_at = start + .35 * stroke_progress
            mesh_dirty = False
        progress(ready_at, f"{label} · stroke {index + 1} of {len(strokes)}")
        selected = brush_footprint(stroke)
        roughness = stroke.operation == "smooth" and stroke.roughness_threshold_m is not None
        if stroke.operation == "smooth" and not roughness:
            region = dict(centers=np.asarray(stroke.centers_xy).tolist(), radius=stroke.radius_m)
            if region not in smoothing_regions:
                smoothing_regions.append(region)
        active = lines if effective is None else effective
        class7 = np.empty((0, 3))
        if stroke.operation == "restore" and (class7_path is not None or virtual_sources):
            blocks = (_virtual_ground_blocks(virtual_sources, frame, cancelled) if virtual_sources
                      else _class7_blocks(class7_path))
            class7 = _restore_candidates(blocks, selected, resources, check_cancel)
        if stroke.operation == "restore" and recovered is not None:
            class7 = _union_points(class7, recovered[brush_mask(recovered, selected, check_cancel=check_cancel)])
        bridge = None
        measured = None
        if stroke.operation == "recover":
            if options is None:
                raise ValueError("Choose local recovery settings before applying a magenta stroke.")
            notify = lambda fraction, text: progress(ready_at + (start + .88 * stroke_progress - ready_at)
                                                      * min(1., fraction), text)
            if is_bridge:
                region = dict(centers=np.asarray(stroke.centers_xy).tolist(), radius=stroke.radius_m,
                              span=options.loft_max_span_m, spacing=options.loft_spacing_m)
                selected, bridge = bridge_terrain(samples, mesh, active, model, region,
                                                  prepared=effective is not None, check_cancel=check_cancel,
                                                  resources=resources, progress=notify)
                class7 = bridge.samples
                if bridge.ambiguous_crossings:
                    notices.append(f"{bridge.ambiguous_crossings:,} crossing(s) lacked a clear ground majority.")
            else:
                from terrain_recovery_source import recover_source_ground

                local = recover_source_ground(_recovery_sources(project, model), frame, selected, options, folder,
                                              progress=notify, cancelled=cancelled, resources=resources)
                measured = local.xyz
                class7 = measured.copy()
                if not len(measured):
                    notices.append("This recovery found no measured ground inside the stroke.")
        if model.ground_offset_m and len(class7) and not is_bridge:
            class7[:, 2] += model.ground_offset_m
        result = apply_terrain_brush(samples, manual, mesh, stroke, breaklines=active, class7_xyz=class7,
                                     spacing_m=model.ground_spacing_m or model.cell_size_m,
                                     max_gap_m=model.max_gap_m,
                                     resources=resources, check_cancel=check_cancel)
        decided = bridge is not None and bool(bridge.resolved_crossings or bridge.ambiguous_crossings)
        new_class7 = (measured is not None and len(measured) and
                      (recovered is None or not np.isin(_keys(measured), _keys(recovered)).all()))
        if not (result.changed or decided or new_class7):
            if result.notice:
                notices.append(result.notice)
            elif is_bridge:
                notices.append("The stroke found no supported area between surveyed breaklines.")
            continue
        samples, manual = result.samples, result.manual_samples
        if result.mesh is not None:
            mesh = result.mesh
            height_edits.append(selected if result.affected_footprint is None else result.affected_footprint)
        if bridge_samples is not None:
            if result.restored_count:
                restored = samples[-result.restored_count:, :2]
                bridge_samples = bridge_samples[~np.isin(_keys(bridge_samples[:, :2]), _keys(restored))]
            if result.removed_count:
                bridge_samples = bridge_samples[np.isin(_keys(bridge_samples[:, :2]), _keys(samples[:, :2]))]
        if result.removed_count or result.restored_count or result.interpolated_count or decided:
            mesh_dirty = True
            pending_areas.append(selected)
        if stroke.operation == "restore" and (result.restored_count or result.interpolated_count):
            pending_coverage.append(selected)
        if measured is not None and len(measured):
            recovered = _union_points(recovered, measured)
            if result.changed:
                extension = _sample_coverage(samples, selected, model, check_cancel, resources, breaklines=active)
                pending_coverage.append(extension)
        if bridge is not None:
            if decided or result.interpolated_count:
                effective = bridge.constraints
            if result.interpolated_count:
                bridge_samples = _union_points(bridge_samples, samples[-result.interpolated_count:])
                pending_coverage.append(bridge.coverage)
            bridge_regions.append(region)
        detail = [f"{count:,} {action}" for count, action in (
            (result.removed_count, "removed"), (result.adjusted_count, "adjusted"),
            (result.restored_count, "restored"), (result.interpolated_count, "interpolated")) if count]
        if measured is not None and len(measured):
            detail.append(f"{len(measured):,} measured Class 7 returns")
        if decided:
            detail.append(f"{bridge.resolved_crossings:,} ground-majority crossings · {bridge.ambiguous_crossings:,} unresolved")
        if roughness:
            unit = frame.vertical_unit.replace("_", " ")
            detail.append(f"roughness above {stroke.roughness_threshold_m / frame.vertical_factor:.5g} {unit} "
                          f"from {stroke.roughness_neighbors} connected neighbors")
        steps.append(f"{label} · " + " · ".join(detail))
    added_areas = len(smoothing_regions) > len(model.contour_smoothing_regions)
    if not steps and (not added_areas or not data.contours):
        return model, (), tuple(dict.fromkeys(notices))

    if mesh_dirty:
        progress(.42, "Rebuilding TIN faces around the painted ground")
        mesh = rebuild(.42, .29)
    traced, patch = None, None
    if not full_rebuild:
        progress(.71, "Updating contours around the painted ground")
        traced, patch = _local_brush_contours(
            model, data, frame, original_mesh, mesh, samples[manual], lines if effective is None else effective,
            smoothing_regions, mesh_patches, height_edits,
            lambda fraction, text: progress(.71 + .14 * fraction, text), check_cancel, resources)
    blend_wkb = model.contour_blend_wkb
    if patch is not None and not patch.footprint.is_empty:
        prior = shapely.from_wkb(blend_wkb) if blend_wkb else shapely.Polygon()
        blend_wkb = shapely.to_wkb(prior.union(patch.footprint), hex=True)
    notify = lambda fraction, text: progress(.85 + .14 * fraction, text)
    if rebuilt_topology:
        revision = create_project_tin(
            folder, model.name, frame, samples, mesh, lines, model.cell_size_m, model.contour_interval_m,
            min_contour_vertices=model.min_contour_vertices, min_island_area_m2=model.min_island_area_m2,
            max_gap_m=model.max_gap_m, ground_spacing_m=model.ground_spacing_m, breakline_spacing_m=model.breakline_spacing_m,
            drainage_radius_m=model.drainage_radius_m, drainage_max_raise_m=model.drainage_max_raise_m,
            clean_contour_islands=model.clean_contour_islands, smooth_class7_ground=model.smooth_class7_ground,
            breakline_clearance_m=model.breakline_clearance_m, preserve_measured=model.preserve_measured,
            filter_short_contours=model.filter_short_contours, contour_vertex_spacing_m=terrain_contour_spacing(model),
            min_open_contour_length_m=model.min_open_contour_length_m, manual_samples=manual,
            recovered_class7=recovered, bridge_samples=bridge_samples, effective_breaklines=effective,
            bridge_regions=bridge_regions, grade_reference=reference, sparse_octree_level=model.sparse_octree_level,
            edge_alignment_limit_m=model.edge_alignment_limit_m, edge_aligned_count=aligned_count,
            edge_alignment_actual_shift_m=alignment_shift, contour_smoothing_regions=smoothing_regions,
            contour_blend_wkb=blend_wkb, traced_contours=traced,
            raster_recipe=model.raster_recipe, building_mask_wkb=model.building_mask_wkb,
            resources=resources, progress=notify, check_cancel=check_cancel)
    else:
        working = replace(model, contour_smoothing_regions=tuple(smoothing_regions),
                          contour_blend_wkb=blend_wkb,
                          recovered_class7_count=0 if recovered is None else len(recovered))
        saved = replace(data, recovered_class7=None if recovered is None else frame.from_metric(recovered))
        revision = stage_tin_elevations(project, working, folder, saved, frame, mesh.vertices, samples, lines,
                                        traced_contours=traced, resources=resources, progress=notify,
                                        check_cancel=check_cancel)
    try:
        check_cancel()
        if any(stroke.operation == "smooth" for stroke in strokes):
            changed = revision.contour_count != len(data.contours)
            if not changed:
                with np.load(revision.path, allow_pickle=False) as archive:
                    revised_paths = _paths(archive["contours"], archive["contour_offsets"])
                tolerance = 1e-7 / min(frame.horizontal_factor, frame.vertical_factor)
                changed = any(old.shape != new.shape or not np.allclose(old, new, rtol=0., atol=tolerance)
                              for old, new in zip(data.contours, revised_paths, strict=True))
            if not changed:
                notices.append(UNCHANGED_CONTOURS_NOTICE)
                if not steps:
                    revision.path.unlink(missing_ok=True)
                    return model, (), tuple(dict.fromkeys(notices))
            elif not steps:
                steps.append("Smooth contours inside the painted area")
        if patch is not None and patch.face_count:
            mode = "Affected contour levels retraced" if patch.used_level_retrace else "Contours joined around the edit"
            steps[-1] += f" · {mode} ({patch.face_count:,} faces)"
            if patch.removed_isolated:
                steps[-1] += f" · {patch.removed_isolated:,} short isolated contours cleared"
    except BaseException:
        revision.path.unlink(missing_ok=True)
        raise
    revision = replace(carry_tin_context(revision, model), class7_path=class7_path)
    label = f"Paint terrain · {len(strokes)} {'stroke' if len(strokes) == 1 else 'strokes'}"
    return record_tin_version(model, revision, label, steps), tuple(steps), tuple(dict.fromkeys(notices))
