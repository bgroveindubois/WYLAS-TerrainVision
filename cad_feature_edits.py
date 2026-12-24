"""Edit authored line spans and keep survey controls in recording order."""

from dataclasses import dataclass, replace

import numpy as np

from cad_drafting import arc_through
from geo_io import CoordinateFrame
from project_data import DraftAssignment, DraftShot
from survey_numbering import allocate_point_numbers
from topo_standards import _figure_curve_runs, standards_for


@dataclass(frozen=True)
class FeatureEdit:
    shots: list
    features: list
    new_numbers: tuple
    selected_id: str


def _assignment(shot, code):
    return next((entry for entry in shot.feature_assignments if entry.code == code), None)


def _with_controls(shot, code, controls, *, remove=False):
    updated = DraftAssignment(code, controls)
    if not shot.assignments:
        return replace(shot, code="" if remove else code, controls=[] if remove else list(updated.controls))
    assignments = [item if item.code != code else updated for item in shot.assignments if not remove or item.code != code]
    return replace(shot, code="" if not assignments else shot.code, controls=[], assignments=assignments)


def _flags(shot, standards, code):
    entry = _assignment(shot, code)
    return standards.semantic_controls(entry.controls) if entry is not None else set()


def _rewrite(shot, code, standards, drop, prefix=(), suffix=()):
    assignment = _assignment(shot, code)
    if assignment is None:
        return shot
    controls = [token for token in assignment.controls if not standards.semantic_controls([token]) & set(drop)]
    return _with_controls(shot, code, [*(standards.controls[key] for key in prefix), *controls,
                                       *(standards.controls[key] for key in suffix)])


def _shot_anchors(feature, shots, path, *, by_id=None):
    source = by_id if by_id is not None else {shot.id: shot for shot in shots}
    anchors = []
    after = 0
    for key in feature.draft_shot_ids:
        shot = source.get(key)
        if shot is None or _assignment(shot, feature.draft_code) is None:
            continue
        matches = np.flatnonzero(np.isclose(path[after:], shot.xyz, rtol=0, atol=1e-7).all(axis=1))
        if len(matches):
            index = after + int(matches[0])
            anchors.append((index, shot))
            after = index + 1
    return anchors


def _arc_spans(feature, path, anchors, standards):
    spans = {tuple(pair) for pair in feature.cad_arcs if len(pair) == 2 and 0 <= pair[0] < pair[1] < len(path)}
    flags = [_flags(shot, standards, feature.draft_code) for _, shot in anchors]
    spans.update((anchors[start][0], anchors[stop][0]) for start, stop, _ in _figure_curve_runs(flags))
    return sorted(spans)


def snap_spans(project, feature, *, shot_index=None, standards=None):
    """Return logical CAD segments and curve spans, including legacy coded arcs."""
    if not feature.cad_arcs and (not feature.draft_shot_ids or len(feature.xyz) == len(feature.draft_shot_ids)):
        return ()
    path = np.asarray(feature.xyz)
    anchors = _shot_anchors(feature, project.draft_shots, path, by_id=shot_index)
    curves = dict(_arc_spans(feature, path, anchors, standards or standards_for(project)))
    start = 0
    spans = []
    while start < len(path) - 1:
        stop = curves.get(start, start + 1)
        spans.append((start, stop))
        start = stop
    return spans


def plan_feature_edit(project, feature, operation, edge, xyz, *, provenance=None):
    """Prepare a line edit, its point updates, and the new point numbers to commit."""
    if operation not in {"arc", "line", "insert", "append", "prepend"}:
        raise ValueError("Choose a supported CAD geometry edit.")
    if feature.source == "TOPO shots" and feature.id.startswith("topo-connect-"):
        raise ValueError("This line is a survey connect-point instruction. Edit the originating coded shot instead.")
    path = np.asarray(feature.xyz, dtype=float).reshape(-1, 3)
    if len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("The selected line needs two finite XYZ vertices.")
    if operation != "line":
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Place a finite XYZ point.")
        point = point.copy()
        if feature.draft_planar:
            point[2] = path[0, 2]
    frame = CoordinateFrame(project)
    standards = standards_for(project)
    anchors = _shot_anchors(feature, project.draft_shots, path)
    spans = _arc_spans(feature, path, anchors, standards)
    bearings = feature.cad_bearings
    closed = np.array_equal(path[0], path[-1])
    if operation in {"append", "prepend"}:
        if closed or (anchors and "CLS" in _flags(anchors[-1][1], standards, feature.draft_code)):
            raise ValueError("Insert a vertex on a closed line. Extend is available at the ends of an open line.")
        start = end = len(path) - 1 if operation == "append" else 0
        if np.linalg.norm(frame.project_to_metric([point, path[start]])[1] - frame.project_to_metric([point, path[start]])[0]) <= 1e-8:
            raise ValueError("Place the new vertex away from the existing endpoint.")
        if operation == "prepend":
            edited = np.vstack((point, path))
            new_spans = [(lo + 1, hi + 1) for lo, hi in spans]
            bearings = [[lo + 1, hi + 1] for lo, hi in bearings]
        else:
            edited = np.vstack((path, point))
            new_spans = spans
    else:
        if not isinstance(edge, (int, np.integer)) or not 0 <= edge < len(path) - 1:
            raise ValueError("Pick a visible segment of the selected line.")
        span = next(((lo, hi) for lo, hi in spans if lo <= edge < hi), None)
        start, end = span or (edge, edge + 1)
        first, last = path[start], path[end]
        if operation == "line":
            if span is None:
                raise ValueError("The selected segment is already straight.")
            section = np.stack((first, last))
        elif operation == "arc":
            section = frame.from_metric(arc_through(*frame.project_to_metric([first, point, last])))
            # The exactly picked point is also the arc control sent to Civil 3D.
            midpoint = np.argmin(np.linalg.norm(section - point, axis=1))
            section[[0, midpoint, -1]] = first, point, last
        else:
            if np.allclose(point, first, rtol=0, atol=1e-8) or np.allclose(point, last, rtol=0, atol=1e-8):
                raise ValueError("Place a new vertex between the endpoints of the selected segment.")
            section = np.stack((first, point, last))
        edited = np.vstack((path[:start], section, path[end + 1:]))
        change = len(section) - (end - start + 1)
        new_spans = [(lo, hi) if hi <= start else (lo + change, hi + change)
                     for lo, hi in spans if hi <= start or lo >= end]
        retained_bearings = [[lo, hi] if hi <= start else [lo + change, hi + change]
                             for lo, hi in bearings if hi <= start or lo >= end]
        if operation == "insert" and [start, end] in bearings:
            retained_bearings.extend(([start, start + 1], [start + 1, start + 2]))
        bearings = retained_bearings
        if operation == "arc":
            new_spans.append((start, start + len(section) - 1))

    shots = list(project.draft_shots)
    numbers = ()
    shot_ids = list(feature.draft_shot_ids)
    selected_id = feature.id
    if feature.draft_shot_ids and feature.draft_code:
        shots, shot_ids, numbers = _edit_coded(project, feature, operation, start, end,
                                              None if operation == "line" else point, anchors, standards, shots,
                                              provenance=provenance)
        if operation == "prepend" and feature.source == "TOPO shots" and feature.id.startswith("topo-"):
            first = next(shot for shot in shots if shot.id == shot_ids[0])
            suffix = f"-{feature.draft_code}" if first.assignments else ""
            selected_id = f"topo-{first.id}{suffix}"
            # A shared survey shot has one primary feature link. Leave links
            # to other figures intact when changing this generated figure ID.
            shots = [replace(shot, feature_id=selected_id) if shot.feature_id == feature.id else shot for shot in shots]
    updated = replace(feature, id=selected_id, xyz=edited.tolist(), draft_shot_ids=shot_ids,
                      cad_arcs=[list(pair) for pair in sorted(new_spans)], cad_bearings=sorted(bearings))
    features = [updated if item.id == feature.id else item for item in project.features]
    return FeatureEdit(shots, features, numbers, selected_id)


def _edit_coded(project, feature, operation, start, end, point, anchors, standards, shots, *, provenance):
    by_vertex = dict(anchors)
    code = feature.draft_code
    first, last = by_vertex.get(start), by_vertex.get(end)
    closing_insert = (operation == "insert" and first is not None and last is None
                      and end == len(feature.xyz) - 1 and np.array_equal(feature.xyz[0], feature.xyz[-1])
                      and "CLS" in _flags(first, standards, code))
    if first is None or (last is None and not closing_insert):
        raise ValueError("Choose a segment bounded by recorded survey vertices to edit its figure controls.")
    by_id = {shot.id: shot for shot in shots}
    replacements = {}
    discarded = set()
    new_controls = ()
    if closing_insert:
        replacements[first.id] = _rewrite(first, code, standards, {"CLS"})
        new_controls = ("CLS",)
    elif operation in {"append", "prepend"}:
        if operation == "append":
            terminal = _flags(last, standards, code) & {"E"}
            replacements[last.id] = _rewrite(last, code, standards, terminal)
            new_controls = ("E",) if "E" in terminal else ()
        else:
            replacements[first.id] = _rewrite(first, code, standards, {"B"})
            new_controls = ("B",)
    else:
        if operation == "arc":
            replacements[first.id] = _rewrite(first, code, standards, {"PC"}, suffix=("PC",))
            replacements[last.id] = _rewrite(last, code, standards, {"PT"}, prefix=("PT",))
            new_controls = ("OC",)
        else:
            replacements[first.id] = _rewrite(first, code, standards, {"PC"})
            replacements[last.id] = _rewrite(last, code, standards, {"PT"})
        for index, old in anchors:
            if start < index < end:
                discarded.add(old.id)
                replacements[old.id] = _with_controls(old, code, (), remove=True)

    if operation == "line":
        return ([replacements.get(shot.id, shot) for shot in shots],
                [key for key in feature.draft_shot_ids if key not in discarded], ())
    numbers = allocate_point_numbers(project)
    tokens = [standards.controls[key] for key in new_controls]
    method = {"arc": "Recorded point on arc", "insert": "Inserted CAD vertex", "append": "Extended CAD line",
              "prepend": "Extended CAD line"}[operation]
    provenance = dict(provenance or {})
    provenance.setdefault("method", method)
    if feature.source == "Polyline":
        provenance["tool"] = "Polyline"
    modern = any(by_id[key].assignments for key in feature.draft_shot_ids if key in by_id)
    extra = dict(assignments=[DraftAssignment(code, tokens)]) if modern else dict(code=code, controls=tokens)
    inserted = DraftShot(point_number=numbers[0], xyz=point.tolist(), feature_id=feature.id,
                         provenance=provenance, **extra)
    anchor_id = first.id if operation != "append" else last.id
    index = next(i for i, shot in enumerate(shots) if shot.id == anchor_id) + (operation != "prepend")
    result = [replacements.get(shot.id, shot) for shot in shots]
    result.insert(index, inserted)
    ordered_ids = [key for key in feature.draft_shot_ids if key not in discarded]
    after = ordered_ids.index(anchor_id) + (operation != "prepend")
    ordered_ids.insert(after, inserted.id)
    return result, ordered_ids, numbers
