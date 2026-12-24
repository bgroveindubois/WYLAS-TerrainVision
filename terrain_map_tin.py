"""Stage precise TIN map edits and repair contours around their replaced faces."""

from dataclasses import dataclass, replace

import numpy as np
import shapely

from project_tin import (TerrainTin, TinData, _stage_tin_data, _trace_tin_contours, alignment_control_points, load_project_tin,
                         project_tin_frame, record_tin_version, terrain_contour_spacing)
from terrain_local_contours import patch_site_contours, rows_touching_contour_patch
from terrain_local_retin import LocalTinPatch, retriangulate_brush_patch
from topo_tin import _XY_EPSILON


_HEIGHT_ASSETS = ("unconditioned_z", "pre_island_z", "pre_smoothing_z")


@dataclass(frozen=True)
class MapTinRevision:
    model: TerrainTin
    data: TinData
    step: dict


def _metric_mesh(data, frame):
    return replace(data.mesh, vertices=frame.project_to_metric(data.mesh.vertices))


def _metric_paths(data, frame):
    paths = data.breaklines if data.effective_breaklines is None else data.effective_breaklines
    return tuple(frame.project_to_metric(path) for path in paths)


def _xy_rows(vertices, xy):
    return np.flatnonzero((abs(vertices[:, :2] - xy) <= _XY_EPSILON).all(axis=1))


def _preserved_heights(saved, vertices, frame):
    """Carry auxiliary z snapshots through a local vertex reindex."""
    names = [name for name in _HEIGHT_ASSETS if getattr(saved, name) is not None]
    if not names:
        return {}
    old = saved.mesh.vertices
    if old.shape == vertices.shape and np.array_equal(old[:, :2], vertices[:, :2]):
        shift = vertices[:, 2] - old[:, 2]
        return {name: getattr(saved, name) + shift for name in names}
    factors = np.array((frame.horizontal_factor, frame.horizontal_factor))
    dtype = np.dtype([("x", np.int64), ("y", np.int64)])

    def keys(points):
        cells = np.rint(((points[:, :2] - frame.origin_xyz[:2]) * factors) / _XY_EPSILON).astype(np.int64)
        return cells.view(dtype).ravel()

    old_keys = keys(old)
    order = np.argsort(old_keys)
    new_keys = keys(vertices)
    indices = np.minimum(np.searchsorted(old_keys[order], new_keys), len(old) - 1)
    old_rows = order[indices]
    found = old_keys[old_rows] == new_keys
    shift = vertices[found, 2] - old[old_rows[found], 2]
    result = {}
    for name in names:
        heights = vertices[:, 2].copy()
        heights[found] = getattr(saved, name)[old_rows[found]] + shift
        result[name] = heights
    return result


def _stage_local_edit(project, model, folder, saved, frame, before, patch, samples, manual, constraints, *,
                      effective, step, label, rules=None, progress, check_cancel, resources):
    mesh = patch.mesh
    fixed = alignment_control_points(project, frame, samples[manual])
    originals = tuple(frame.project_to_metric(path) for path in saved.contours)
    preserved = {id(metric): original for metric, original in zip(originals, saved.contours, strict=True)}
    progress(.42, "Repairing contours across the affected TIN faces")
    contours = patch_site_contours(
        before, mesh, originals, model.contour_interval_m, frame.origin_m[2],
        footprint=patch.footprint, old_face_rows=patch.old_face_rows, new_face_rows=patch.new_face_rows,
        min_vertices=model.min_contour_vertices, min_island_area_m2=model.min_island_area_m2,
        filter_paths=model.filter_short_contours, min_open_contour_length_m=model.trace_open_length_m,
        vertex_spacing_m=terrain_contour_spacing(model), breaklines=constraints, fixed_xyz=fixed,
        resources=resources, check_cancel=check_cancel,
        progress=lambda fraction, text: progress(.42 + .44 * fraction, text))
    step = {**step, "replaced_faces": len(patch.old_face_rows), "new_faces": len(patch.new_face_rows)}
    if contours is None:
        # A rare unverified contour seam can use the current mesh. The
        # surveyed and unaffected faces have already been kept in the patch.
        paths, _ = _trace_tin_contours(
            mesh, frame, constraints, fixed, model.contour_interval_m, minimum=model.min_contour_vertices,
            area=model.min_island_area_m2, vertex_spacing=terrain_contour_spacing(model),
            filter_short=model.filter_short_contours, min_open_length=model.trace_open_length_m,
            smooth=False, clearance=model.breakline_clearance_m, resources=resources, check_cancel=check_cancel,
            progress=lambda fraction, text: progress(.42 + .44 * fraction, text))
        step["contours"] = "surface retrace"
    else:
        paths = tuple(preserved[id(path)] if id(path) in preserved else frame.from_metric(path)
                      for path in contours.paths)
        step.update(contours="affected levels" if contours.used_level_retrace else "local patch",
                    contour_faces=contours.face_count)
    vertices = frame.from_metric(mesh.vertices)
    project_mesh = replace(mesh, vertices=vertices)
    data = replace(saved, mesh=project_mesh, samples=frame.from_metric(samples), manual_samples=manual,
                   effective_breaklines=(tuple(frame.from_metric(path) for path in constraints)
                                         if effective else saved.effective_breaklines),
                   contours=paths, **_preserved_heights(saved, vertices, frame))
    path = _stage_tin_data(folder, data, progress, check_cancel)
    updated = replace(model, path=path, point_count=len(samples), vertex_count=len(vertices),
                      face_count=len(mesh.triangles), contour_count=len(paths),
                      map_rules=model.map_rules if rules is None else tuple(rules))
    version = record_tin_version(model, updated, label, (step,))
    return MapTinRevision(version, data, step)


def apply_tin_map_edit(project, model, folder, operation, *, vertex_row=None, source=None, source_point=None,
                       info=None, progress, check_cancel, resources=None):
    """Apply an action from the displayed version and store its repair record."""
    progress(.02, "Reading the current TIN revision")
    check_cancel()
    if resources is not None and (72 * model.point_count + 156 * model.vertex_count
                                  + 100 * model.face_count > resources.memory_bytes):
        raise ValueError("The editable TIN exceeds the terrain RAM allowance.")
    saved = load_project_tin(model)
    frame = project_tin_frame(project, model)
    before = _metric_mesh(saved, frame)
    constraints = _metric_paths(saved, frame)
    fixed = alignment_control_points(project, frame)
    samples = frame.project_to_metric(saved.samples)
    manual = saved.manual_samples
    step = {"operation": operation, **(info or {})}
    rules = None
    label = {"delete": "Delete TIN point", "line_z": "TIN elevation from breakline",
             "surface_z": "TIN elevation from surface", "interpolate": "Tie TIN point to breakline",
             "vertical": "Set wall crest and toe", "horizontal": "Set level across breaklines"}[operation]
    progress(.1, label)
    if operation in {"vertical", "horizontal"}:
        from terrain_map_tin_edges import apply_map_tin_edge_rules, make_map_tin_edge_rule
        reference, target = (frame.project_to_metric(part) for part in source)
        rule = make_map_tin_edge_rule(reference, target, operation)
        patch = apply_map_tin_edge_rules(before, (rule,), model, hard_breaklines=constraints,
                                         fixed_xyz=np.vstack((fixed, samples[manual])),
                                         resources=resources, check_cancel=check_cancel)
        constraints = patch.constraints
        rules = (*model.map_rules, {"operation": "edge", "rule": rule, **(info or {})})
    else:
        from terrain_map_tin_points import (direct_tin_interpolation, edit_tin_point, tin_path_elevation,
                                             tin_surface_elevation)
        if vertex_row is None or not 0 <= vertex_row < len(before.vertices):
            raise ValueError("Select a vertex in this TIN revision.")
        point = before.vertices[vertex_row]
        step["point_xyz"] = saved.mesh.vertices[vertex_row].tolist()
        if operation == "interpolate":
            path = frame.project_to_metric(source)
            former = [entry for entry in model.map_rules if entry["operation"] == "interpolate"
                      and (abs(np.asarray(entry["point"])[:2] - point[:2]) <= _XY_EPSILON).all()]
            if any(np.allclose(entry["source"], path, rtol=0., atol=_XY_EPSILON)
                   or np.allclose(entry["source"], path[::-1], rtol=0., atol=_XY_EPSILON)
                   for entry in former):
                return None
            remaining = tuple(entry for entry in model.map_rules if all(entry is not item for item in former))
            seed, seed_row, prior = before, vertex_row, None
            links = tuple(np.asarray(entry["connection"]) for entry in former if "connection" in entry)
            if links:
                constraints = tuple(part for part in constraints if not any(
                    part.shape == link.shape and np.allclose(part, link, rtol=0., atol=_XY_EPSILON) for link in links))
                area = shapely.buffer(shapely.MultiLineString([link[:, :2] for link in links]),
                                      model.cell_size_m, quad_segs=2)
                eligible = samples if len(_xy_rows(samples, point[:2])) else np.vstack((samples, point))
                prior = retriangulate_brush_patch(
                    before, eligible, constraints, area, model, prepared_constraints=True,
                    check_cancel=check_cancel, resources=resources)
                if prior is None or not len(rows := _xy_rows(prior.mesh.vertices, point[:2])):
                    raise ValueError("The old interpolation corridor could not be reconnected at its boundary.")
                seed, seed_row = prior.mesh, rows[0]
            result = direct_tin_interpolation(seed, seed_row, path, hard_paths=constraints,
                                              fixed_xyz=fixed, check_cancel=check_cancel)
            patch, constraints = result.patch, result.constraints
            if prior is not None:
                area = prior.footprint.union(patch.footprint)
                patch = LocalTinPatch(patch.mesh, rows_touching_contour_patch(before, area, check_cancel=check_cancel),
                                      rows_touching_contour_patch(patch.mesh, area, check_cancel=check_cancel), area)
            step["connection_xyz"] = frame.from_metric(result.connection).tolist()
            rules = (*remaining, {"operation": "interpolate", "point": point.tolist(),
                                  "source": path.tolist(), "connection": result.connection.tolist(), **(info or {})})
        else:
            elevation = None
            if operation == "line_z":
                elevation = tin_path_elevation(frame.project_to_metric(source), point[:2])
            elif operation == "surface_z":
                if source is not None and (source.crs, source.horizontal_unit, source.vertical_unit) != (
                        model.crs, model.horizontal_unit, model.vertical_unit):
                    raise ValueError("Choose a source TIN in the same project CRS and units.")
                surface = before if source is None else _metric_mesh(load_project_tin(source), frame)
                xy = point[:2] if source_point is None else (
                    np.asarray(source_point, dtype=float)[:2] - frame.origin_xyz[:2]) * frame.horizontal_factor
                elevation = tin_surface_elevation(surface, xy, check_cancel=check_cancel)
            if elevation is not None and abs(elevation - point[2]) <= 1e-10:
                return None
            patch = edit_tin_point(before, vertex_row, operation="delete" if operation == "delete" else "set_elevation",
                                   elevation=elevation, hard_paths=constraints, fixed_xyz=fixed, check_cancel=check_cancel)
            keep = np.ones(len(samples), dtype=bool)
            keep[_xy_rows(samples, point[:2])] = False
            samples, manual = samples[keep], manual[keep]
            if elevation is not None:
                replacement = np.array([*point[:2], elevation])
                samples, manual = np.vstack((samples, replacement)), np.r_[manual, True]
                step["elevation"] = frame.from_metric(replacement)[2]
    return _stage_local_edit(project, model, folder, saved, frame, before, patch, samples, manual, constraints,
                             effective=rules is not None, step=step, label=label, rules=rules, progress=progress,
                             check_cancel=check_cancel, resources=resources)


def try_local_input_points(project, model, folder, saved, frame, samples, manual, changed, *,
                           label, progress, check_cancel, resources):
    """Apply a small table-only sample edit without rebuilding the survey surface."""
    if len(changed) > 64 or not len(changed):
        return None
    before = _metric_mesh(saved, frame)
    constraints = _metric_paths(saved, frame)
    margin = max(model.cell_size_m, model.ground_spacing_m or 0.)
    area = shapely.buffer(shapely.MultiPoint(changed[:, :2]), margin, quad_segs=2)
    # Local patches retain the old footprint. New ground outside it needs
    # the input editor's ordinary coverage extension.
    from site_profile_classification import TinElevationSampler
    rows = rows_touching_contour_patch(before, area, check_cancel=check_cancel)
    near = replace(before, triangles=before.triangles[rows])
    if not np.isfinite(TinElevationSampler(near).elevations(changed[:, :2])).all():
        return None
    patch = retriangulate_brush_patch(
        before, samples, constraints, area, model, prepared_constraints=saved.effective_breaklines is not None,
        crossing_support_xyz=None if saved.grade_reference is None else frame.project_to_metric(saved.grade_reference),
        check_cancel=check_cancel, resources=resources,
        progress=lambda fraction, text: progress(.08 + .30 * fraction, text))
    if patch is None:
        return None
    result = _stage_local_edit(
        project, model, folder, saved, frame, before, patch, samples, manual, constraints,
        effective=False, step={"operation": "edit_inputs", "edited_locations": len(changed)}, label=label,
        progress=progress, check_cancel=check_cancel, resources=resources)
    return result.model


def replay_tin_map_rules(mesh, model, constraints, fixed, *, check_cancel=None, resources=None):
    """Reapply recorded TIN-only constraints after reconstructing survey geometry."""
    from terrain_map_tin_edges import apply_map_tin_edge_rules
    from terrain_map_tin_points import direct_tin_interpolation

    for entry in model.map_rules:
        try:
            if entry["operation"] == "edge":
                patch = apply_map_tin_edge_rules(mesh, (entry["rule"],), model, hard_breaklines=constraints,
                                                 fixed_xyz=fixed, resources=resources, check_cancel=check_cancel)
                mesh, constraints = patch.mesh, patch.constraints
            elif entry["operation"] == "interpolate":
                rows = _xy_rows(mesh.vertices, np.asarray(entry["point"])[:2])
                if not len(rows):
                    raise ValueError("A recorded interpolation point is outside the rebuilt TIN.")
                patch = direct_tin_interpolation(mesh, rows[0], entry["source"], hard_paths=constraints,
                                                  fixed_xyz=fixed, check_cancel=check_cancel)
                mesh, constraints = patch.patch.mesh, patch.constraints
        except ValueError as error:
            raise ValueError(f"Could not reapply a recorded TIN map instruction. {error}") from error
    return mesh, constraints
