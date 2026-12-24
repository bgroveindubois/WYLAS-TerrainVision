"""Elevation and local surveyed-constraint edits for a saved terrain surface."""

from dataclasses import replace

import numpy as np
import shapely
from scipy.spatial import cKDTree

from project_tin import (load_project_tin, project_tin_frame, rebuild_project_tin, record_tin_version,
                         stage_tin_elevations)
from terrain_breakline_clearance import DEFAULT_BREAKLINE_SPACING_M, outside_breakline_clearance, terrain_breakline_entries
from topo_tin import _XY_EPSILON


_NEAR = 2. * _XY_EPSILON


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _protection_mask(points, paths, fixed, check_cancel):
    keep = ~outside_breakline_clearance(points, paths, _NEAR, check_cancel=check_cancel)
    if len(fixed):
        _, rows = cKDTree(fixed[:, :2]).query(points[:, :2], distance_upper_bound=_NEAR)
        keep |= rows < len(fixed)
    return keep


def _breakline_deltas(points, before, after, check_cancel=None):
    """At each hard vertex use the first surveyed segment at that XY."""
    if not before:
        return np.zeros(len(points))
    sources = np.concatenate([np.stack((path[:-1], path[1:]), axis=1) for path in before])
    adjusted_z = np.concatenate([np.stack((path[:-1, 2], path[1:, 2]), axis=1) for path in after])
    shifts = adjusted_z - sources[:, :, 2]
    result = np.zeros(len(points))
    if not np.any(shifts):
        return result
    xy = sources[:, :, :2]
    nonzero = np.any(xy[:, 0] != xy[:, 1], axis=1)
    geometry = np.empty(len(xy), dtype=object)
    geometry[nonzero] = shapely.linestrings(xy[nonzero])
    geometry[~nonzero] = shapely.points(xy[~nonzero, 0])
    tree = shapely.STRtree(geometry)
    lower = xy.min(axis=(0, 1)) - _NEAR
    upper = xy.max(axis=(0, 1)) + _NEAR
    for start in range(0, len(points), 32768):
        _check(check_cancel)
        block = points[start:start + 32768, :2]
        considered = np.flatnonzero(((block >= lower) & (block <= upper)).all(axis=1))
        matches, edges = tree.query(shapely.points(block[considered]), predicate="dwithin", distance=_NEAR)
        first = np.full(len(considered), len(xy), dtype=np.intp)
        np.minimum.at(first, matches, edges)
        valid = first < len(xy)
        rows, edges = considered[valid], first[valid]
        ab = xy[edges, 1] - xy[edges, 0]
        length = np.einsum("ij,ij->i", ab, ab)
        offset = block[rows] - xy[edges, 0]
        t = np.divide(np.einsum("ij,ij->i", ab, offset), length, out=np.zeros(len(rows)), where=length > 0.)
        t = np.clip(t, 0., 1.)
        result[start + rows] = (1. - t) * shifts[edges, 0] + t * shifts[edges, 1]
    return result


def shift_tin_elevation(project, model, folder, offset, breakline_index, *, progress, check_cancel, resources):
    """Shift the modeled ground or one hard line vertically in project units."""
    if not np.isfinite(offset) or not offset:
        raise ValueError("Enter a finite elevation adjustment different from zero.")
    _check(check_cancel)
    if resources is not None and (128 * model.vertex_count + 96 * model.point_count + 24 * model.face_count
                                  > resources.memory_bytes):
        raise ValueError("The elevation edit exceeds the terrain RAM allowance.")
    progress(.02, "Reading terrain elevations")
    frame = project_tin_frame(project, model)
    saved = load_project_tin(model)
    vertices = frame.project_to_metric(saved.mesh.vertices)
    samples = frame.project_to_metric(saved.samples)
    lines = tuple(frame.project_to_metric(path) for path in saved.breaklines)
    constraints = (lines if saved.effective_breaklines is None
                   else tuple(frame.project_to_metric(path) for path in saved.effective_breaklines))
    offset_m = offset * frame.vertical_factor
    if breakline_index is None:
        progress(.05, "Identifying ground and surveyed constraints")
        vertices[~_protection_mask(vertices, constraints, samples[saved.manual_samples], check_cancel), 2] += offset_m
        samples[~_protection_mask(samples, constraints, samples[saved.manual_samples], check_cancel), 2] += offset_m
        updated_lines = lines
        metadata = {"ground_offset_m": model.ground_offset_m + offset_m}
        label = "Adjust Class 7 ground elevation"
    else:
        if not 0 <= breakline_index < len(lines):
            raise ValueError("Select a surveyed breakline in the TIN.")
        progress(.05, "Updating hard breakline elevations")
        updated_lines = list(lines)
        updated_lines[breakline_index] = lines[breakline_index].copy()
        updated_lines[breakline_index][:, 2] += offset_m
        vertices[:, 2] += _breakline_deltas(vertices, lines, updated_lines, check_cancel)
        offsets = list(model.breakline_z_offsets_m or (0.,) * len(lines))
        offsets[breakline_index] += offset_m
        metadata = {"breakline_z_offsets_m": tuple(offsets)}
        label = f"Adjust breakline {breakline_index + 1} elevation"
        if _crossing_may_change(model, saved, updated_lines, check_cancel, resources):
            revision = rebuild_project_tin(
                project, model, folder, breaklines=tuple(frame.from_metric(path) for path in updated_lines),
                breakline_links=dict(project_breakline_ids=model.project_breakline_ids,
                                     excluded_project_breakline_ids=model.excluded_project_breakline_ids, **metadata),
                record_revision=False, progress=progress, check_cancel=check_cancel, resources=resources)
            return record_tin_version(model, replace(revision, **metadata), label)
    revision = stage_tin_elevations(project, model, folder, saved, frame, vertices, samples, updated_lines,
                                    progress=progress, check_cancel=check_cancel, resources=resources)
    return record_tin_version(model, replace(revision, **metadata), label)


def apply_survey_z_edits(project, model, folder, frame, saved, lines, *, progress, check_cancel, resources):
    """Apply a linked survey change in place when every hard-line XY is identical."""
    original = tuple(frame.project_to_metric(path) for path in saved.breaklines)
    metric = tuple(frame.project_to_metric(path) for path in lines)
    if len(original) != len(metric) or any(not np.array_equal(a[:, :2], b[:, :2])
                                           for a, b in zip(original, metric, strict=True)):
        return None
    if _crossing_may_change(model, saved, metric, check_cancel, resources):
        return None
    vertices = frame.project_to_metric(saved.mesh.vertices)
    vertices[:, 2] += _breakline_deltas(vertices, original, metric, check_cancel)
    return stage_tin_elevations(project, model, folder, saved, frame, vertices,
                                frame.project_to_metric(saved.samples), metric, progress=progress,
                                check_cancel=check_cancel, resources=resources)


def _crossing_may_change(model, saved, metric, check_cancel, resources):
    if saved.effective_breaklines is not None or model.bridge_regions:
        return True
    from terrain_breakline_loft import resolve_tin_breakline_crossings

    # Empty observations suffice to detect whether any stacked XY contact
    # appeared. Only re-triangulate Z edits if the constraint graph can change.
    result = resolve_tin_breakline_crossings((), metric,
                                            station_spacing_m=model.breakline_spacing_m or DEFAULT_BREAKLINE_SPACING_M,
                                            resources=resources, check_cancel=check_cancel)
    return bool(result.ambiguous_crossings)


def _xy_keys(points):
    rounded = np.rint(points[:, :2] / _XY_EPSILON).astype(np.int64)
    return np.ascontiguousarray(rounded).view("V16").ravel()


def update_constraint_support(model, samples, manual, previous, constraints, *, reference=None, check_cancel, resources):
    """Refresh selection near changed hard lines from the saved cleaned Class 7."""
    from terrain_brush_workspace import _class7_blocks
    from terrain_site_tin import select_ground_support

    old = {path.tobytes(): path for path in previous}
    new = {path.tobytes(): path for path in constraints}
    changed = [path for key, path in (old | new).items() if (key in old) != (key in new)]
    if not changed:
        return samples, manual, None, None
    cell = model.final_low_cell_m or model.cell_size_m
    sparse = model.support_mode == "sparse"
    sampling = model.selected_ground_spacing_m or (model.cell_size_m if sparse else cell)
    gap = model.max_gap_m or 3. * cell
    influence = shapely.union_all([shapely.LineString(path[:, :2]) for path in changed])
    affected = influence.buffer(model.breakline_clearance_m + gap + max(cell, sampling))
    low, high = np.asarray(affected.bounds).reshape(2, 2)
    lower = np.floor(low / sampling) * sampling - sampling
    upper = np.ceil(high / sampling) * sampling + sampling
    part, rows = [], 0
    blocks = (reference[start:start + 200_000] for start in range(0, len(reference), 200_000)) if reference is not None else (
        _class7_blocks(model.cleaned_class7_path))
    for block in blocks:
        _check(check_cancel)
        keep = ((block[:, :2] >= lower) & (block[:, :2] <= upper)).all(axis=1)
        if keep.any():
            rows += int(keep.sum())
            if resources is not None and rows * 192 > resources.memory_bytes:
                raise ValueError("The breakline edit exceeds the terrain RAM allowance.")
            part.append(block[keep])
    cleaned = np.concatenate(part) if part else np.empty((0, 3))
    options = dict(support_mode="measured" if sparse else model.support_mode, final_low_cell_m=cell,
                   selected_ground_spacing_m=sampling if sparse else model.selected_ground_spacing_m,
                   breakline_clearance_m=model.breakline_clearance_m, check_cancel=check_cancel)
    before, _ = select_ground_support(cleaned, previous, **options)
    after, _ = select_ground_support(cleaned, constraints, **options)
    keys_before, keys_after = _xy_keys(before), _xy_keys(after)
    keys_saved = _xy_keys(samples)
    lost = keys_before[~np.isin(keys_before, keys_after)]
    nearby = shapely.intersects_xy(affected, samples[:, 0], samples[:, 1])
    removed = np.isin(keys_saved, lost)
    changed_clearance = outside_breakline_clearance(samples[nearby], previous, model.breakline_clearance_m,
                                                    check_cancel=check_cancel)
    changed_clearance &= ~outside_breakline_clearance(samples[nearby], constraints, model.breakline_clearance_m,
                                                      check_cancel=check_cancel)
    removed[nearby] |= changed_clearance
    retained = manual | ~removed
    added_rows = (~np.isin(keys_after, keys_before) & ~np.isin(keys_after, keys_saved[retained])
                  & shapely.intersects_xy(affected, after[:, 0], after[:, 1]))
    added = after[added_rows].copy()
    added[:, 2] += model.ground_offset_m
    return (np.vstack((samples[retained], added)), np.r_[manual[retained], np.zeros(len(added), dtype=bool)],
            affected, cleaned if len(added) else None)


def breakline_editor_links(project, model, saved, selected):
    """Retain tracked sources, including explicit exclusions from this TIN."""
    ids = model.project_breakline_ids
    if ids is None:
        return {}
    offsets = model.breakline_z_offsets_m or (0.,) * len(ids)
    existing = {np.asarray(path).tobytes(): (key, offset)
                for path, key, offset in zip(saved.breaklines, ids, offsets, strict=True)}
    candidates = {path.tobytes(): key for key, path in terrain_breakline_entries(project)}
    links = [existing.get(np.asarray(path, dtype=float).tobytes(), (candidates.get(np.asarray(path, dtype=float).tobytes()), 0.))
             for path in selected]
    selected_ids = tuple(key for key, _ in links)
    exclude = set(model.excluded_project_breakline_ids) | (set(ids) - {None})
    exclude.difference_update(selected_ids)
    return dict(project_breakline_ids=selected_ids, excluded_project_breakline_ids=tuple(sorted(exclude)),
                breakline_z_offsets_m=tuple(offset for _, offset in links))


def sync_project_tin_breaklines(project, model, folder, entries, *, progress, check_cancel, resources):
    """Follow edited project survey features without restoring detached TIN lines."""
    if model.project_breakline_ids is None:
        return model
    saved = load_project_tin(model)
    frame = project_tin_frame(project, model)
    remaining = dict(entries)
    for key in model.excluded_project_breakline_ids:
        remaining.pop(key, None)
    lines, ids, offsets = [], [], []
    prior_offsets = model.breakline_z_offsets_m or (0.,) * len(saved.breaklines)
    for key, offset, original in zip(model.project_breakline_ids, prior_offsets, saved.breaklines, strict=True):
        if key is None:
            path = original
        else:
            path = remaining.pop(key, None)
            if path is None:
                continue
            path = path.copy()
            path[:, 2] += offset / frame.vertical_factor
        lines.append(path)
        ids.append(key)
        offsets.append(offset)
    for key, path in remaining.items():
        lines.append(path)
        ids.append(key)
        offsets.append(0.)
    if (tuple(ids) == tuple(model.project_breakline_ids) and len(lines) == len(saved.breaklines)
            and all(np.array_equal(a, b) for a, b in zip(lines, saved.breaklines, strict=True))):
        return model
    revision = apply_survey_z_edits(project, model, folder, frame, saved, lines, progress=progress,
                                    check_cancel=check_cancel, resources=resources)
    overrides = dict(project_breakline_ids=tuple(ids), breakline_z_offsets_m=tuple(offsets),
                     excluded_project_breakline_ids=model.excluded_project_breakline_ids)
    if revision is None:
        return rebuild_project_tin(project, model, folder, breaklines=lines, breakline_links=overrides,
                                   revision_label="Update linked breaklines", progress=progress,
                                   check_cancel=check_cancel, resources=resources)
    return record_tin_version(model, replace(revision, **overrides), "Update linked breakline elevations")
