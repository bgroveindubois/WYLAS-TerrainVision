"""Plan CAD line edits against survey geometry without mutating the project."""

from dataclasses import dataclass, replace

import numpy as np

from cad_feature_edits import (FeatureEdit, _assignment, _flags, _rewrite, _shot_anchors, _with_controls,
                               plan_feature_edit, snap_spans)
from geo_io import CoordinateFrame
from project_data import DraftAssignment, DraftShot
from survey_numbering import allocate_point_numbers
from topo_standards import linework_from_shots, standards_for


_EPS = 1e-7  # Distances in the metric working frame.
_RESUME_CONTROLS = {"begin": "B", "continue": "C", "end": "E", "begin_curve": "PC",
                    "point_on_curve": "OC", "end_curve": "PT"}


@dataclass(frozen=True)
class SegmentDimensions:
    grade_percent: float | None
    length: float


def _path(feature):
    path = np.asarray(feature.xyz, dtype=float)
    if path.ndim != 2 or path.shape[1:] != (3,) or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Select linework with at least two finite XYZ vertices.")
    return path


def resumable_feature(feature):
    """Return a finite open path or explain why its endpoints cannot be continued."""
    path = _path(feature)
    if feature.source == "TOPO shots" and feature.id.startswith("topo-connect-"):
        raise ValueError("Edit the originating coded shot for this survey connect-point instruction.")
    if np.array_equal(path[0], path[-1]):
        raise ValueError("This edit requires an open line.")
    return path


def _open_path(project, feature):
    path = resumable_feature(feature)
    if feature.draft_shot_ids:
        anchors = _shot_anchors(feature, project.draft_shots, path)
        if not anchors or anchors[0][0] != 0 or anchors[-1][0] != len(path) - 1:
            raise ValueError("The line's endpoints do not match its recorded survey points.")
        if "CLS" in _flags(anchors[-1][1], standards_for(project), feature.draft_code):
            raise ValueError("This edit requires an open line.")
    return path


def _curves(project, feature):
    return [(start, end) for start, end in snap_spans(project, feature) if end > start + 1]


def _cross(left, right):
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _intersections(origin, direction, boundary, *, extend=False):
    """Return fractions along a segment or ray where it crosses a boundary in plan."""
    run = np.linalg.norm(direction)
    if run <= _EPS:
        return np.empty(0)
    starts, steps = boundary[:-1], np.diff(boundary, axis=0)
    offsets = starts - origin
    lengths = np.linalg.norm(steps, axis=1)
    denominator = _cross(direction, steps)
    parallel = np.abs(denominator) <= 1e-12 * run * lengths
    collinear = parallel & (lengths > _EPS) & (np.abs(_cross(offsets, direction)) <= _EPS * run)
    limit = np.inf if extend else 1.
    epsilon = _EPS / run
    if collinear.any():
        a = offsets[collinear] @ direction / (run * run)
        b = (offsets[collinear] + steps[collinear]) @ direction / (run * run)
        if np.any(np.minimum(np.maximum(a, b), limit) - np.maximum(np.minimum(a, b), 0.) > epsilon):
            raise ValueError("The selected line overlaps the boundary in plan. Choose a crossing boundary.")
    step = np.flatnonzero(~parallel & (lengths > _EPS))
    along = _cross(offsets[step], steps[step]) / denominator[step]
    across = _cross(offsets[step], direction) / denominator[step]
    tolerance = _EPS / lengths[step]
    valid = ((along >= -epsilon) & (along <= limit + epsilon)
             & (across >= -tolerance) & (across <= 1. + tolerance))
    return np.clip(along[valid], 0., limit)


def _geometry_edit(project, feature, path, curves, ids, shots, numbers=(), *, joined=(), bearings=None):
    """Replace related features and validate that coded geometry survives regeneration."""
    replaced_ids = {feature.id, *(item.id for item in joined)}
    selected_id = feature.id
    if ids and feature.source == "TOPO shots":
        first = next(shot for shot in shots if shot.id == ids[0])
        suffix = f"-{feature.draft_code}" if first.assignments else ""
        selected_id = f"topo-{first.id}{suffix}"
        frame = CoordinateFrame(project)
        generated = {item.id: item for item in linework_from_shots(shots, standards_for(project), frame)}
        actual = generated.get(selected_id)
        if actual is None or actual.draft_shot_ids != list(ids) or np.asarray(actual.xyz).shape != path.shape:
            raise ValueError("This edit conflicts with the recorded figure order or curve controls.")
        if not np.allclose(actual.xyz, path, rtol=0., atol=_EPS):
            raise ValueError("This edit conflicts with the recorded figure geometry.")
        if any(generated.get(item.id) is None or generated[item.id].draft_shot_ids != item.draft_shot_ids
               for item in project.features if item.id not in replaced_ids and item.source == "TOPO shots"
               and item.draft_code == feature.draft_code):
            raise ValueError("This edit would also change a separate figure with the same code.")
    bearings = feature.cad_bearings if bearings is None else bearings
    updated = replace(feature, id=selected_id, xyz=path.tolist(), draft_shot_ids=list(ids),
                      cad_arcs=[list(span) for span in curves], cad_bearings=[list(span) for span in bearings])
    features = [updated if item.id == feature.id else item for item in project.features
                if item.id not in replaced_ids or item.id == feature.id]
    linked = set(ids)
    extra_links = {key: item.id for item in features if item is not updated for key in item.draft_shot_ids}
    output = []
    for shot in shots:
        if shot.feature_id in replaced_ids:
            link = selected_id if shot.id in linked else extra_links.get(shot.id, "")
            shot = replace(shot, feature_id=link) if shot.feature_id != link else shot
        output.append(shot)
    return FeatureEdit(output, features, tuple(numbers), selected_id)


def plan_trim(project, feature, boundary, *, edge, xyz):
    """Cut one end of an open line at a single unambiguous plan crossing."""
    path = _open_path(project, feature)
    if boundary.id == feature.id:
        raise ValueError("Choose a separate cutting boundary.")
    if not isinstance(edge, (int, np.integer)) or not 0 <= edge < len(path) - 1:
        raise ValueError("Pick the portion of the line to trim away.")
    frame = CoordinateFrame(project)
    metric = frame.project_to_metric(path)
    border = frame.project_to_metric(_path(boundary))[:, :2]
    crossings = []
    for index, direction in enumerate(np.diff(metric[:, :2], axis=0)):
        for t in _intersections(metric[index, :2], direction, border):
            value = index + t
            if 1e-9 < value < len(path) - 1 - 1e-9 and not any(abs(value - prior) <= 1e-9 for prior in crossings):
                crossings.append(value)
    if len(crossings) != 1:
        raise ValueError("Trim needs one interior plan crossing. Choose a boundary that crosses the line once.")
    cut = crossings[0]
    curves = _curves(project, feature)
    bearings = list(feature.cad_bearings)
    if any(lo + 1e-9 < cut < hi - 1e-9 for lo, hi in curves):
        raise ValueError("The cut falls inside an arc. Use a straight portion of the line for Trim.")
    point = np.asarray(xyz, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Pick the portion of the line to trim away.")
    direction = metric[edge + 1, :2] - metric[edge, :2]
    square = np.dot(direction, direction)
    if square <= _EPS**2:
        raise ValueError("Pick a visible portion with horizontal length.")
    fraction = np.clip(np.dot(frame.project_to_metric(point)[:2] - metric[edge, :2], direction) / square, 0., 1.)
    removal = edge + float(fraction)
    if abs(removal - cut) <= 1e-9:
        raise ValueError("Pick to one side of the boundary crossing.")
    keep_start = removal > cut

    shots, numbers = list(project.draft_shots), ()
    cut_index = round(cut)
    if abs(cut - cut_index) > 1e-9:
        source_edge = int(cut)
        point = path[source_edge] + (cut - source_edge) * (path[source_edge + 1] - path[source_edge])
        insertion = plan_feature_edit(project, feature, "insert", source_edge, point,
                                      provenance={"method": "CAD trim intersection", "boundary": boundary.id})
        shots, numbers = insertion.shots, insertion.new_numbers
        feature = next(item for item in insertion.features if item.id == insertion.selected_id)
        cut_index = source_edge + 1
        path, curves = _path(feature), [tuple(span) for span in feature.cad_arcs]
        shifted = []
        for lo, hi in bearings:
            if hi <= source_edge:
                shifted.append((lo, hi))
            elif lo > source_edge:
                shifted.append((lo + 1, hi + 1))
            else:
                shifted.extend(((lo, cut_index), (cut_index, hi + 1)))
        bearings = shifted

    retained = path[:cut_index + 1] if keep_start else path[cut_index:]
    if keep_start:
        curves = [(lo, hi) for lo, hi in curves if hi <= cut_index]
        bearings = [(lo, hi) for lo, hi in bearings if hi <= cut_index]
    else:
        curves = [(lo - cut_index, hi - cut_index) for lo, hi in curves if lo >= cut_index]
        bearings = [(lo - cut_index, hi - cut_index) for lo, hi in bearings if lo >= cut_index]
    ids = list(feature.draft_shot_ids)
    if ids:
        anchors = _shot_anchors(feature, shots, path)
        cut_shot = dict(anchors).get(cut_index)
        if cut_shot is None:
            raise ValueError("The trim crossing does not match a recorded survey vertex.")
        pivot = ids.index(cut_shot.id)
        retained_ids = ids[:pivot + 1] if keep_start else ids[pivot:]
        removed_ids = set(ids) - set(retained_ids)
        standards = standards_for(project)
        code = feature.draft_code
        ended = "E" in _flags(anchors[-1][1], standards, code)
        if keep_start:
            cap = _rewrite(cut_shot, code, standards, {"PC", "OC", "C", "E"}, suffix=("E",) if ended else ())
        else:
            cap = _rewrite(cut_shot, code, standards, {"B", "PT", "OC"}, prefix=("B",))
        shots = [cap if shot.id == cap.id else _with_controls(shot, code, (), remove=True)
                 if shot.id in removed_ids else shot for shot in shots]
        ids = retained_ids
    return _geometry_edit(project, feature, retained, curves, ids, shots, numbers, bearings=bearings)


def plan_extend(project, feature, boundary, *, endpoint):
    """Extend a straight endpoint along its existing grade to the first plan crossing."""
    path = _open_path(project, feature)
    if boundary.id == feature.id:
        raise ValueError("Choose a separate extension boundary.")
    if endpoint not in {"start", "end"}:
        raise ValueError("Choose the start or end of the line to extend.")
    at_start = endpoint == "start"
    corner, inside = (0, 1) if at_start else (-1, -2)
    curves = _curves(project, feature)
    if any(lo == 0 if at_start else hi == len(path) - 1 for lo, hi in curves):
        raise ValueError("Choose a straight endpoint to extend along its grade.")
    frame = CoordinateFrame(project)
    edge = frame.project_to_metric(path[[inside, corner]])
    direction = edge[1, :2] - edge[0, :2]
    run = np.linalg.norm(direction)
    if run <= _EPS:
        raise ValueError("The endpoint has no horizontal run to extend.")
    boundary_xy = frame.project_to_metric(_path(boundary))[:, :2]
    hits = _intersections(edge[1, :2], direction, boundary_xy, extend=True)
    ahead = hits[hits * run > _EPS]
    if not len(ahead):
        raise ValueError("The extension does not cross the boundary beyond that endpoint.")
    fraction = ahead.min()
    try:
        crossed = _intersections(edge[1, :2], fraction * direction, frame.project_to_metric(path)[:, :2])
    except ValueError as error:
        raise ValueError("The extension would overlap the selected line.") from error
    if np.any(crossed * run * fraction > _EPS):
        raise ValueError("The extension would cross the selected line.")
    point = path[corner] + fraction * (path[corner] - path[inside])
    result = plan_feature_edit(project, feature, "prepend" if at_start else "append", None, point,
                               provenance={"method": "CAD extend intersection", "boundary": boundary.id})
    if at_start and feature.cad_bearings:
        bearing_spans = [[lo + 1, hi + 1] for lo, hi in feature.cad_bearings]
        features = [replace(item, cad_bearings=bearing_spans) if item.id == result.selected_id else item
                    for item in result.features]
        result = replace(result, features=features)
    return result


def _join_order(paths, tolerance):
    links = {}
    for i, path in enumerate(paths):
        for end_i, point in enumerate(path[[0, -1]]):
            peers = [(j, end_j) for j, other in enumerate(paths) if j != i
                     for end_j, target in enumerate(other[[0, -1]]) if np.linalg.norm(point - target) <= tolerance]
            if len(peers) > 1:
                raise ValueError("More than one selected endpoint fits the tolerance. Reduce it or select fewer lines.")
            if peers:
                links[i, end_i] = peers[0]
    ends = [(i, end) for i in range(len(paths)) for end in (0, 1) if (i, end) not in links]
    if len(ends) != 2:
        raise ValueError("The selected endpoints must form one open chain within the join tolerance.")
    order, seen = [], set()
    entry = ends[0]
    while entry is not None:
        i, end = entry
        if i in seen:
            raise ValueError("The selected lines form a loop or ambiguous join.")
        order.append((i, bool(end)))
        seen.add(i)
        entry = links.get((i, 1 - end))
    if len(order) != len(paths):
        raise ValueError("The selected endpoints must form one connected open chain.")
    return order


def _check_join_bridge(gap, paths):
    direction = gap[1] - gap[0]
    length = np.linalg.norm(direction)
    for path in paths:
        try:
            hits = _intersections(gap[0], direction, path[:, :2])
        except ValueError as error:
            raise ValueError("The join would overlap selected linework in plan.") from error
        if np.any((hits * length > _EPS) & ((1. - hits) * length > _EPS)):
            raise ValueError("The join would cross selected linework in plan.")


def plan_join(project, features, *, tolerance):
    """Join an unambiguous endpoint chain with an optional, explicit short bridge."""
    features = tuple(features)
    if len(features) < 2 or len({feature.id for feature in features}) != len(features):
        raise ValueError("Select at least two distinct lines to join.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Enter a finite nonnegative join tolerance in project units.")
    first = features[0]
    if any((item.kind, item.draft_code, item.draft_planar, bool(item.draft_shot_ids)) !=
           (first.kind, first.draft_code, first.draft_planar, bool(first.draft_shot_ids)) for item in features[1:]):
        raise ValueError("Join lines of the same feature type, code, and drafting plane.")
    linked = bool(first.draft_shot_ids)
    if linked and any(item.source != first.source for item in features):
        raise ValueError("Join coded figures from the same drafting workflow.")
    frame = CoordinateFrame(project)
    paths = [_open_path(project, item) for item in features]
    working = [frame.project_to_metric(path) for path in paths]
    order = _join_order(working, max(_EPS, tolerance * frame.horizontal_factor))
    if linked and all(reverse for _, reverse in order):
        order = [(i, False) for i, _ in reversed(order)]
    if linked and any(reverse for _, reverse in order):
        raise ValueError("These coded lines would need to reverse their survey shot order to join.")

    vertices, curves, bearings, ids = [], [], [], []
    bridges = []
    shots = list(project.draft_shots)
    standards = standards_for(project)
    source = {shot.id: shot for shot in shots}
    replacements = {}
    for position, (index, reverse) in enumerate(order):
        item, path = features[index], paths[index]
        spans = _curves(project, item)
        labels = item.cad_bearings
        if reverse:
            path = path[::-1]
            spans = [(len(path) - 1 - hi, len(path) - 1 - lo) for lo, hi in reversed(spans)]
            labels = [(len(path) - 1 - hi, len(path) - 1 - lo) for lo, hi in reversed(labels)]
        same_knot = bool(vertices and np.array_equal(vertices[-1], path[0]))
        if vertices and not same_knot:
            gap = frame.project_to_metric(np.stack((vertices[-1], path[0])))[:, :2]
            _check_join_bridge(gap, [*working, *bridges])
            bridges.append(gap)
        offset = len(vertices) - int(same_knot)
        vertices.extend(path[int(same_knot):])
        curves.extend((lo + offset, hi + offset) for lo, hi in spans)
        bearings.extend((lo + offset, hi + offset) for lo, hi in labels)
        if linked:
            current = item.draft_shot_ids
            if set(current) & set(ids):
                raise ValueError("The selected coded lines share survey memberships at the join.")
            ids.extend(current)
            code = item.draft_code
            start, end = source[current[0]], source[current[-1]]
            if position:
                replacements[start.id] = _rewrite(start, code, standards, {"B"})
            if position < len(order) - 1:
                replacements[end.id] = _rewrite(end, code, standards, {"E"})
    if linked:
        wanted = set(ids)
        if [shot.id for shot in shots if shot.id in wanted] != ids:
            raise ValueError("The coded lines cannot join in their current survey shot order.")
        shots = [replacements.get(shot.id, shot) for shot in shots]
    if len(vertices) < 2 or np.array_equal(vertices[0], vertices[-1]):
        raise ValueError("The selected endpoints must form an open line.")
    first = features[order[0][0]]
    return _geometry_edit(project, first, np.asarray(vertices), curves, ids, shots,
                          joined=tuple(item for item in features if item.id != first.id), bearings=bearings)


def _isolated_segment(project, feature, edge, fixed):
    path = _path(feature)
    if feature.source == "TOPO shots" and feature.id.startswith("topo-connect-"):
        raise ValueError("Edit the originating coded shot for this survey connect-point instruction.")
    if edge is None and len(path) == 2:
        edge = 0
    if not isinstance(edge, (int, np.integer)) or not 0 <= edge < len(path) - 1:
        raise ValueError("Pick a straight segment of the polyline.")
    if fixed not in {"start", "end"}:
        raise ValueError("Choose the start or end as the fixed endpoint.")
    curves = _curves(project, feature)
    if any(lo <= edge < hi for lo, hi in curves):
        raise ValueError("Pick a straight segment to edit its grade or length.")
    index, movable = (edge, edge + 1) if fixed == "start" else (edge + 1, edge)
    frame = CoordinateFrame(project)
    metric = frame.project_to_metric(path)
    return frame, path, metric, index, movable, curves


def segment_dimensions(project, feature, edge, *, fixed="start"):
    """Report signed grade from the fixed end and true 3D length in project linear units."""
    frame, _, metric, index, movable, _ = _isolated_segment(project, feature, edge, fixed)
    delta = metric[movable] - metric[index]
    run = np.linalg.norm(delta[:2])
    return SegmentDimensions(None if run <= _EPS else float(delta[2] / run * 100.),
                             float(np.linalg.norm(delta) / frame.horizontal_factor))


def plan_segment_dimensions(project, feature, edge, *, fixed, grade_percent=None, length=None):
    """Change one endpoint, preserving XY for grade or bearing and dip for 3D length."""
    if (grade_percent is None) == (length is None):
        raise ValueError("Enter either a grade or a 3D length.")
    frame, path, metric, index, movable, curves = _isolated_segment(project, feature, edge, fixed)
    closed = np.array_equal(path[0], path[-1])
    delta = metric[movable] - metric[index]
    path = path.copy()
    if grade_percent is not None:
        grade = float(grade_percent)
        run = np.linalg.norm(delta[:2])
        if not np.isfinite(grade) or run <= _EPS:
            raise ValueError("A grade needs a finite value and a nonzero horizontal run.")
        if feature.draft_planar:
            raise ValueError("Use a 3D line when changing grade.")
        path[movable, 2] = path[index, 2] + run * grade / 100. / frame.vertical_factor
        method = "CAD grade edit"
    else:
        length_m = float(length) * frame.horizontal_factor
        existing = np.linalg.norm(delta)
        if not np.isfinite(length_m) or min(length_m, existing) <= _EPS:
            raise ValueError("Enter a positive finite length for a line with an existing direction.")
        path[movable] = frame.from_metric(metric[index] + delta * (length_m / existing))
        method = "CAD length edit"
    neighbors = path[max(0, movable - 1):movable + 2]
    if not np.isfinite(path[movable]).all() or np.any(np.all(np.diff(neighbors, axis=0) == 0., axis=1)):
        raise ValueError("The calculated value would produce an invalid line endpoint.")
    shots, numbers = list(project.draft_shots), ()
    ids = list(feature.draft_shot_ids)
    moved = not np.allclose(path[movable], feature.xyz[movable], rtol=0., atol=1e-10)
    if moved and closed and movable in {0, len(path) - 1}:
        raise ValueError("Hold the closing vertex fixed so the polyline stays closed.")
    if moved and any(lo <= movable <= hi for lo, hi in curves):
        raise ValueError("Hold the adjoining arc endpoint fixed to preserve the curve.")
    if moved and ids:
        anchors = _shot_anchors(feature, shots, np.asarray(feature.xyz))
        old = dict(anchors).get(movable)
        if old is None:
            raise ValueError("The endpoint being moved must match a recorded survey point.")
        by_id = {shot.id: shot for shot in shots}
        first = last = ids.index(old.id)
        while first > 0 and np.array_equal(by_id[ids[first - 1]].xyz, old.xyz):
            first -= 1
        while last + 1 < len(ids) and np.array_equal(by_id[ids[last + 1]].xyz, old.xyz):
            last += 1
        members = ids[first:last + 1]
        numbers = allocate_point_numbers(project, len(members))
        replacements = {}
        for key, number in zip(members, numbers, strict=True):
            member = by_id[key]
            assignment = _assignment(member, feature.draft_code)
            evidence = {"method": method, "source_point": member.point_number, "original_xyz": list(member.xyz)}
            if feature.source == "Polyline":
                evidence["tool"] = "Polyline"
            kwargs = (dict(assignments=[assignment]) if member.assignments else
                      dict(code=assignment.code, controls=assignment.controls))
            adjusted = DraftShot(point_number=number, xyz=path[movable].tolist(), feature_id=feature.id,
                                 provenance=evidence, **kwargs)
            replacements[key] = adjusted
        changed = []
        for shot in shots:
            if shot.id in replacements:
                changed.extend((_with_controls(shot, feature.draft_code, (), remove=True), replacements[shot.id]))
            else:
                changed.append(shot)
        shots = changed
        ids[first:last + 1] = [replacements[key].id for key in members]
    return _geometry_edit(project, feature, path, curves, ids, shots, numbers)


def resume_feature(project, feature, *, prepend, path_xyz, control_points, close=False, bearing_spans=()):
    """Add a PL command's measured and computed spans beyond an existing endpoint."""
    existing = _open_path(project, feature)
    extension = np.asarray(path_xyz, dtype=float)
    if extension.ndim != 2 or extension.shape[1:] != (3,) or len(extension) < 2 or not np.isfinite(extension).all():
        raise ValueError("Complete a new segment before continuing the existing line.")
    seed = existing[0 if prepend else -1]
    if not np.allclose(extension[0], seed, rtol=0., atol=_EPS):
        raise ValueError("The continuation must start at the chosen endpoint.")
    extension = extension.copy()
    extension[0] = seed
    if feature.draft_planar:
        extension[:, 2] = seed[2]
    frame = CoordinateFrame(project)
    distances = np.linalg.norm(np.diff(frame.project_to_metric(extension), axis=0), axis=1)
    if np.any(distances <= 1e-8) or (not close and np.array_equal(extension[-1], existing[-1 if prepend else 0])):
        raise ValueError("Continue the line with distinct vertices and keep its ends open.")

    position, records, extension_curves = 0, [], []
    curve_start = None
    for xyz, roles, measured in control_points:
        if any(role not in _RESUME_CONTROLS for role in roles):
            raise ValueError("Continuing a line requires an open PL command.")
        controls = [_RESUME_CONTROLS[role] for role in roles]
        xyz = np.array(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("The continuation contains an invalid XYZ vertex.")
        if feature.draft_planar:
            xyz[2] = seed[2]
        candidates = np.flatnonzero(np.isclose(extension[position:], xyz, rtol=0., atol=_EPS).all(axis=1))
        if not len(candidates):
            raise ValueError("A recorded continuation point does not match the new line.")
        index = position + int(candidates[0])
        extension[index] = xyz
        records.append((index, xyz, controls, measured))
        if "PT" in controls and curve_start is not None:
            extension_curves.append((curve_start, index))
            curve_start = None
        if "PC" in controls:
            curve_start = index
        position = index + 1
    if len(records) < 2 or records[0][0] != 0 or position != len(extension) or curve_start is not None:
        raise ValueError("The continuation's recorded vertices do not cover its complete line.")

    curves = _curves(project, feature)
    if prepend:
        shift = len(extension) - 1
        path = np.vstack((extension[:0:-1], existing))
        curves = [(shift - hi, shift - lo) for lo, hi in reversed(extension_curves)] + [
            (lo + shift, hi + shift) for lo, hi in curves]
        bearings = [(shift - hi, shift - lo) for lo, hi in reversed(bearing_spans)] + [
            (lo + shift, hi + shift) for lo, hi in feature.cad_bearings]
    else:
        shift = len(existing) - 1
        path = np.vstack((existing, extension[1:]))
        curves.extend((lo + shift, hi + shift) for lo, hi in extension_curves)
        bearings = [*feature.cad_bearings, *((lo + shift, hi + shift) for lo, hi in bearing_spans)]
    if close:
        if len(np.unique(path, axis=0)) < 3:
            raise ValueError("A closed line needs at least three distinct vertices.")
        if not np.array_equal(path[0], path[-1]):
            path = np.vstack((path, path[0]))

    shots, numbers = list(project.draft_shots), ()
    ids = list(feature.draft_shot_ids)
    if ids:
        code, standards = feature.draft_code, standards_for(project)
        old_id = ids[0 if prepend else -1]
        at = next(i for i, shot in enumerate(shots) if shot.id == old_id)
        old = shots[at]
        terminal = "E" in _flags(old, standards, code)
        seed_curve = ("PT",) if "PC" in records[0][2] and prepend else ()
        append_curve = ("PC",) if "PC" in records[0][2] and not prepend else ()
        shots[at] = _rewrite(old, code, standards, {"B"} if prepend else {"E"}, prefix=seed_curve, suffix=append_curve)
        if prepend and close:
            last_index = next(i for i, shot in enumerate(shots) if shot.id == ids[-1])
            shots[last_index] = _rewrite(shots[last_index], code, standards, {"E", "C"}, suffix=("CLS",))
        new = []
        next_vertices = records[:0:-1] if prepend else records[1:]
        numbers = allocate_point_numbers(project, len(next_vertices))
        for j, (number, (_, xyz, controls, measured)) in enumerate(zip(numbers, next_vertices, strict=True)):
            controls = set(controls) - {"B", "E"}
            if prepend:
                controls = {{"PT": "PC", "PC": "PT"}.get(key, key) for key in controls}
                if j == 0:
                    controls.add("B")
            elif j == len(next_vertices) - 1:
                if close:
                    controls.add("CLS")
                elif terminal:
                    controls.add("E")
            tokens = [standards.controls[key] for key in ("B", "C", "PT", "PC", "OC", "E", "CLS") if key in controls]
            method = "CAD polyline continuation" if measured else "Computed arc midpoint"
            provenance = {"method": method}
            if feature.source == "Polyline":
                provenance["tool"] = "Polyline"
            kwargs = dict(assignments=[DraftAssignment(code, tokens)]) if old.assignments else dict(code=code, controls=tokens)
            new.append(DraftShot(point_number=number, xyz=xyz.tolist(), feature_id=feature.id, provenance=provenance, **kwargs))
        insert = at if prepend else at + 1
        shots[insert:insert] = new
        new_ids = [shot.id for shot in new]
        ids = new_ids + ids if prepend else ids + new_ids
    return _geometry_edit(project, feature, path, curves, ids, shots, numbers, bearings=bearings)
