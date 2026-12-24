"""Plan recorded point edits and rebuild the affected coded figures."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from geo_io import CoordinateFrame
from project_data import DraftAssignment, Feature
from survey_numbering import MAX_POINT_NUMBER
from topo_standards import (CONTROL_KEYS, _figure_curve_runs, _figure_positions, _figure_state,
                            linework_from_shots, standards_for)


@dataclass(frozen=True)
class PointCodeChange:
    original_code: str
    replacement_code: str
    scope: str


@dataclass(frozen=True)
class PointNumberChange:
    shot_id: str
    before: int
    after: int


@dataclass(frozen=True)
class _CodeFigure:
    code: str
    members: tuple[str, ...]
    closed: bool
    active: bool
    polyline: Feature | None = None


def _assignment_for(shot, code):
    return next((entry for entry in shot.feature_assignments if entry.code == code), None)


def _coded_figures(shots, standards, codes):
    completed, active, _ = _figure_state(shots, standards)
    return [_CodeFigure(code, tuple(shot.id for shot, _ in members), closed, False)
            for code, members, closed, _ in completed if code in codes] + [
        _CodeFigure(code, tuple(shot.id for shot, _ in members), False, True)
        for code, members in active.items() if code in codes]


def _connected_figure(project, shot_id, code, standards, figures):
    if (figure := next((item for item in figures if item.code == code and shot_id in item.members), None)) is not None:
        return figure
    polyline = next((item for item in project.features if item.source == "Polyline" and item.draft_code == code
                     and shot_id in item.draft_shot_ids), None)
    if polyline is None:
        return None
    recorded = {shot.id: shot for shot in project.draft_shots}
    members = tuple(key for key in dict.fromkeys(polyline.draft_shot_ids) if key in recorded
                    and (entry := _assignment_for(recorded[key], code)) is not None and not entry.point_only)
    if shot_id not in members:
        return None
    ending = _assignment_for(recorded[members[-1]], code)
    closed = ("CLS" in standards.semantic_controls(ending.controls)
              or (len(polyline.xyz) > 2 and polyline.xyz[0] == polyline.xyz[-1]))
    return _CodeFigure(code, members, closed, False, polyline)


def connected_figure_point_count(project, shot_id, code):
    """Find the number of recorded points in the selected named line instance."""
    standards = standards_for(project)
    code = standards.code_for(code).code
    figure = _connected_figure(project, shot_id, code, standards, _coded_figures(project.draft_shots, standards, {code}))
    return len(figure.members) if figure is not None else 0


def _with_assignment(shot, updated):
    if not shot.assignments:
        return replace(shot, code=updated.code, controls=list(updated.controls))
    return replace(shot, assignments=[updated if item.code == updated.code else item for item in shot.assignments])


def _recode_assignment(shot, old_code, updated):
    if not shot.assignments and not updated.point_only:
        return replace(shot, code=updated.code, controls=list(updated.controls))
    return replace(shot, assignments=[updated if item.code == old_code else item for item in shot.feature_assignments])


def _reference_number(key, operands):
    return int(operands[0]) if key in {"CPN", "RPN"} and operands and operands[0].isdecimal() else None


def _update_point_references(shot, standards, changes, *, connections=None):
    connections = connections or {}
    for assignment in shot.feature_assignments:
        commands = standards.control_commands(assignment.controls)
        references = []
        for key, operands in commands:
            before = _reference_number(key, operands)
            after = changes.get(before, before)
            if key == "CPN":
                after = connections.get((assignment.code, before), after)
            references.append((before, after))
        if all(before == after for before, after in references):
            continue
        tokens = []
        connected = False
        for (key, numbers), (before, after) in zip(commands, references, strict=True):
            if before is not None:
                if after is None:
                    continue
                numbers = [str(after), *numbers[1:]]
            connected |= key == "CPN"
            command = standards.controls.get(key, key)
            tokens.extend([command + numbers[0], *numbers[1:]] if numbers else [command])
        flags = {key for key, _ in commands}
        if not connected and "CPN" in flags and not flags.intersection(CONTROL_KEYS):
            # A deleted connection target must not turn a standalone CPN into a line vertex.
            assignments = [item for item in shot.feature_assignments if item.code != assignment.code]
            shot = replace(shot, assignments=assignments, code="", controls=[])
        else:
            shot = _with_assignment(shot, replace(assignment, controls=tokens))
    return shot


def point_number_changes(before, after):
    """Map original numbers to current numbers by stable point identity."""
    numbers = {shot.id: shot.point_number for shot in after}
    return {shot.point_number: numbers.get(shot.id) for shot in before
            if numbers.get(shot.id) != shot.point_number}


def _renumber_connections(shots, features):
    """Keep generated connect-point feature IDs aligned with their target numbers."""
    numbers = {shot.id: shot.point_number for shot in shots}
    aliases = {}
    updated = []
    for feature in features:
        if feature.id.startswith("topo-connect-") and len(feature.draft_shot_ids) == 2:
            origin, target = feature.draft_shot_ids
            if target in numbers:
                key = f"topo-connect-{origin}-{feature.draft_code}-{numbers[target]}"
                if key != feature.id:
                    aliases[feature.id] = key
                    feature = replace(feature, id=key)
        updated.append(feature)
    if aliases:
        shots = [replace(shot, feature_id=aliases[shot.feature_id]) if shot.feature_id in aliases else shot for shot in shots]
    return shots, updated


def plan_numbered_feature_edit(project, result):
    """Apply number ordering and reference updates to a planned CAD edit."""
    from survey_figure_numbering import plan_figure_numbers

    existing = {shot.id for shot in project.draft_shots}
    inserted = {shot.id for shot in result.shots if shot.id not in existing}
    if not inserted:
        return result
    standards = standards_for(project)
    shots = plan_figure_numbers(result.shots, result.features, standards, edited_ids=inserted)
    changes = point_number_changes(project.draft_shots, shots)
    if changes:
        shots = [_update_point_references(shot, standards, changes) for shot in shots]
    shots, features = _renumber_connections(shots, result.features)
    numbers = tuple(sorted(shot.point_number for shot in shots if shot.id in inserted))
    return replace(result, shots=shots, features=features, new_numbers=numbers)


def audit_project_figure_numbers(project):
    """Prepare the default repair and its first replacement number for review."""
    from survey_figure_numbering import audit_figure_numbers

    standards = standards_for(project)
    references, reserved = _number_references(project.draft_shots, standards)
    shots, suggested = audit_figure_numbers(project.draft_shots, project.features, standards, reserved=reserved)
    return _complete_figure_number_plan(project, shots, standards, references), suggested


def plan_project_figure_numbers(project, *, repair_start=None):
    """Repair legacy number order for an explicit project edit or a PNEZD export."""
    from survey_figure_numbering import plan_figure_numbers

    standards = standards_for(project)
    references, reserved = _number_references(project.draft_shots, standards)
    shots = plan_figure_numbers(project.draft_shots, project.features, standards, repair_start=repair_start, reserved=reserved)
    return _complete_figure_number_plan(project, shots, standards, references)


def _number_references(shots, standards):
    references = []
    for shot in shots:
        for assignment in shot.feature_assignments:
            for key, operands in standards.control_commands(assignment.controls):
                number = _reference_number(key, operands)
                if number is not None:
                    references.append((shot, assignment.code, key, number))
    reserved = {number for _, _, _, number in references} - {shot.point_number for shot in shots}
    return references, reserved


def _duplicate_connection_targets(project, new_numbers, counts, references, standards):
    """Resolve a repeated numeric target only through recorded connection membership."""
    disputed = [entry for entry in references if counts[entry[3]] > 1]
    if not disputed:
        return {}
    old_numbers = {shot.id: shot.point_number for shot in project.draft_shots}
    evidence = defaultdict(set)
    for feature in project.features:
        if not feature.id.startswith("topo-connect-") or len(feature.draft_shot_ids) != 2:
            continue
        origin, target = feature.draft_shot_ids
        number = old_numbers.get(target)
        if counts[number] > 1 and origin != target and feature.id == f"topo-connect-{origin}-{feature.draft_code}-{number}":
            evidence[(origin, feature.draft_code, number)].add(target)

    connections = defaultdict(dict)
    for shot, code, key, number in disputed:
        targets = evidence.get((shot.id, code, number), ()) if key == "CPN" else ()
        if len(targets) != 1:
            token = standards.controls.get(key, key)
            raise ValueError(f"Point {shot.point_number:,} has an ambiguous {token} reference to duplicate point "
                             f"number {number:,}. Resolve which point it refers to before repairing the numbers.")
        connections[shot.id][(code, number)] = new_numbers[next(iter(targets))]
    return connections


def _complete_figure_number_plan(project, shots, standards, references):
    before = project.draft_shots
    numbers = {shot.id: shot.point_number for shot in shots}
    changes = tuple(PointNumberChange(shot.id, shot.point_number, numbers[shot.id])
                    for shot in before if numbers[shot.id] != shot.point_number)
    if not changes:
        return shots, project.features, changes
    counts = Counter(shot.point_number for shot in before)
    unique_changes = {change.before: change.after for change in changes if counts[change.before] == 1}
    connections = _duplicate_connection_targets(project, numbers, counts, references, standards)
    if unique_changes or connections:
        shots = [_update_point_references(shot, standards, unique_changes, connections=connections.get(shot.id)) for shot in shots]
    shots, features = _renumber_connections(shots, project.features)
    return shots, features, changes


def _set_boundary(shot, code, standards, role):
    assignment = next((item for item in shot.feature_assignments if item.code == code and not item.point_only), None)
    if assignment is None:
        return shot
    group = {"B", "C"} if role == "B" else {"E", "CLS"}
    rest = tuple(value for value in assignment.controls if not standards.semantic_controls([value]) & group)
    token = standards.controls[role]
    controls = (token, *rest) if role == "B" else (*rest, token)
    return _with_assignment(shot, replace(assignment, controls=controls))


def _repair_detached_curves(remaining, standards, code, records, detached):
    controls = [standards.semantic_controls(assignment.controls) for _, assignment in records]
    for start, end, implicit in _figure_curve_runs(controls):
        run = records[start:end + 1]
        survivors = [index for index, (shot, _) in enumerate(run) if shot.id not in detached]
        if len(survivors) == len(run) or not survivors:
            continue
        enough = len({tuple(remaining[run[index][0].id].xyz) for index in survivors}) >= 3
        first, last = survivors[0], survivors[-1]
        for index in survivors:
            shot = remaining[run[index][0].id]
            entry = _assignment_for(shot, code)
            drop, add = set(), []
            if not enough:
                drop = {"PC"} if index == 0 else {"PT"} if index == len(run) - 1 else {"OC"}
            elif index == first and first != 0:
                drop = {"OC"}
                if not implicit:
                    add.append(standards.controls["PC"])
            elif index == last and last != len(run) - 1:
                drop = {"OC"}
                if not implicit and "PT" in controls[end]:
                    add.append(standards.controls["PT"])
            if not (drop or add):
                continue
            controls_to_keep = tuple(token for token in entry.controls if not standards.semantic_controls([token]) & drop)
            controls_to_keep = (*controls_to_keep, *(token for token in add if token not in controls_to_keep))
            remaining[shot.id] = _with_assignment(shot, replace(entry, controls=controls_to_keep))


def _transfer_deleted_boundaries(before, remaining, standards, removed, *, detached=()):
    completed, active, _ = _figure_state(before, standards)
    groups = completed + [(code, records, False, None) for code, records in active.items()]
    removed_by_code = {}
    for key, code in detached:
        removed_by_code.setdefault(code, set()).add(key)
    restart = set()
    for code, records, closed, separator in groups:
        removed_membership = removed | removed_by_code[code] if code in removed_by_code else removed
        separator_removed = separator in removed_membership
        needs_begin = code in restart or records[0][0].id in removed_membership
        if not (separator_removed or needs_begin or any(shot.id in removed_membership for shot, _ in records)):
            continue
        surviving = [remaining[shot.id] for shot, _ in records if shot.id in remaining and any(
            item.code == code and not item.point_only for item in remaining[shot.id].feature_assignments
        )]
        if not surviving:
            continue
        restart.discard(code)
        first, last = surviving[0].id, surviving[-1].id
        if needs_begin:
            remaining[first] = _set_boundary(remaining[first], code, standards, "B")
        terminal = standards.semantic_controls(records[-1][1].controls)
        can_close = closed and len({tuple(shot.xyz) for shot in surviving}) >= 3
        if (separator_removed or (closed and not can_close)
                or (records[-1][0].id in removed_membership and terminal & {"E", "CLS"})):
            remaining[last] = _set_boundary(remaining[last], code, standards, "CLS" if can_close else "E")
        if detached:
            _repair_detached_curves(remaining, standards, code, records, removed_membership)
        if separator_removed:
            restart.add(code)


def validate_point_controls(standards, assignment, prior_controls):
    if assignment.controls == prior_controls:
        return
    inherited = set(prior_controls or ())
    # Inherited raw commands may have come from a prior client control dictionary.
    checked = tuple(token for key, operands in standards.control_commands(assignment.controls)
                    if standards.controls.get(key) or key not in inherited for token in (key, *operands))
    standards.validate_assignment(replace(assignment, controls=checked))


def _check_polyline_code_overlap(project, before, figure, destination, figures):
    # Authored polylines own their CAD geometry, but their controls also share
    # the shot order with TOPO figures when exported to Civil 3D.
    other_spans = [(item.draft_shot_ids, False) for item in project.features
                   if item.source == "Polyline" and item.draft_code == destination]
    if figure.polyline is not None:
        other_spans.extend((item.members, item.active) for item in figures if item.code == destination)
    if not other_spans:
        return
    order = {key: index for index, key in enumerate(before)}
    positions = [order[key] for key in figure.members]
    start, end = min(positions), len(order) if figure.active else max(positions)
    for ids, active in other_spans:
        positions = [order[key] for key in ids if key in order]
        if positions and min(positions) <= end and (len(order) if active else max(positions)) >= start:
            raise ValueError(f"Changing the line to {destination} would overlap another line in the recorded shot order. "
                             "Choose a different line code or number suffix.")


def _apply_code_change(project, standards, before, updates, change):
    if len(updates) != 1 or change.scope not in {"point", "figure"}:
        raise ValueError("Choose one point and a valid scope for changing its code.")
    point = next(iter(updates.values()))
    original_code = standards.code_for(change.original_code).code
    definition = standards.code_for(change.replacement_code)
    replacement_code = definition.code
    original = _assignment_for(before[point.id], original_code)
    if original is None or _assignment_for(point, original_code) is None:
        raise ValueError("The selected assignment no longer exists on this point.")
    if original_code == replacement_code:
        return (), None, None, ()

    figure_codes = {original_code, replacement_code}
    figures = _coded_figures(before.values(), standards, figure_codes)
    figure = _connected_figure(project, point.id, original_code, standards, figures)
    if change.scope == "figure":
        if original.point_only or figure is None or len(figure.members) < 2:
            raise ValueError("The selected assignment has no connected line to recode.")
        if definition.geometry == "point":
            raise ValueError(f"Choose a line or area code to recode the entire line. {replacement_code} is a point code.")
        _check_polyline_code_overlap(project, before, figure, replacement_code, figures)
        members = figure.members
    else:
        if standards.point_code_for(replacement_code) is None:
            raise ValueError(f"Choose a code with a standalone point definition for only this point. {replacement_code} is a line code.")
        members = (point.id,)

    for key in members:
        shot = updates.get(key, before[key])
        if _assignment_for(shot, replacement_code) is not None:
            raise ValueError(f"Point {shot.point_number} already has a {replacement_code} assignment. Choose a different code.")
        old = _assignment_for(shot, original_code)
        if old is None or (change.scope == "figure" and old.point_only):
            raise ValueError(f"Point {shot.point_number} no longer has the selected line assignment.")
        standalone = change.scope == "point" and definition.geometry != "point"
        controls = old.controls if change.scope == "figure" else ()
        updated = DraftAssignment(replacement_code, controls, point_only=standalone)
        standards.validate_assignment(replace(updated, controls=()))
        updates[key] = _recode_assignment(shot, original_code, updated)

    if change.scope == "figure" and figure.polyline is None:
        first, last = members[0], members[-1]
        if "B" not in standards.semantic_controls(_assignment_for(updates[first], replacement_code).controls):
            updates[first] = _set_boundary(updates[first], replacement_code, standards, "B")
        # An old separator from a different code won't end the renamed figure.
        if not figure.active and not ({"E", "CLS"} & standards.semantic_controls(_assignment_for(updates[last], replacement_code).controls)):
            updates[last] = _set_boundary(updates[last], replacement_code, standards, "CLS" if figure.closed else "E")

    expected = None
    if change.scope == "figure" and figure.polyline is None:
        expected = [(item.code, item.members, item.closed, item.active) for item in figures if item != figure]
        expected.append((replacement_code, members, figure.closed, figure.active))
    return members, figure, expected, (original_code, replacement_code)


def _recode_polyline(figure, scope, new_code, selected_id, before, records, standards, frame):
    feature = figure.polyline
    old_code = figure.code
    if scope == "figure":
        changed_geometry = any(records[key].xyz != before[key].xyz or _assignment_for(records[key], new_code).controls
                               != _assignment_for(before[key], old_code).controls for key in figure.members)
        if not changed_geometry:
            return replace(feature, draft_code=new_code)
        ids = figure.members
        closed = figure.closed
    else:
        ids = tuple(key for key in figure.members if key != selected_id)
        if records[selected_id].feature_id == feature.id:
            records[selected_id] = replace(records[selected_id], feature_id="")
        if not ids:
            return None
        closed = figure.closed and len({tuple(records[key].xyz) for key in ids}) >= 3
        if selected_id == figure.members[0] or len(ids) == 1:
            records[ids[0]] = _set_boundary(records[ids[0]], old_code, standards, "B")
        if selected_id == figure.members[-1] or (figure.closed and not closed) or len(ids) == 1:
            records[ids[-1]] = _set_boundary(records[ids[-1]], old_code, standards, "CLS" if closed else "E")
        _repair_detached_curves(records, standards, old_code, [(before[key], _assignment_for(before[key], old_code))
                                                            for key in figure.members], {selected_id})
        if len(ids) == 1:
            records[ids[0]] = replace(records[ids[0]], feature_id="")
            return None
        new_code = old_code
    shots = [records[key] for key in ids]
    xyz = _figure_positions(shots, standards, frame, assignments=[_assignment_for(shot, new_code) for shot in shots])
    if closed and xyz[-1] != xyz[0]:
        xyz.append(xyz[0].copy())
    return replace(feature, xyz=xyz, draft_code=new_code, draft_shot_ids=list(ids), cad_arcs=[], cad_bearings=[], cad_circle={})


def plan_point_edits(project, *, replacements=(), deleted=(), code_change=None):
    """Validate a point edit and calculate its linework before publishing changes."""
    standards = standards_for(project)
    frame = CoordinateFrame(project)
    before = {point.id: point for point in project.draft_shots}
    updates = {point.id: point for point in replacements}
    removed = set(deleted)
    if ((updates.keys() | removed) - before.keys()) or (updates.keys() & removed):
        raise ValueError("A selected point no longer exists in the project.")
    recoded, connected, expected, names = (), None, None, ()
    selected_id = next(iter(updates), None)
    if code_change is not None:
        if removed:
            raise ValueError("Complete the code change separately from deleting points.")
        recoded, connected, expected, names = _apply_code_change(project, standards, before, updates, code_change)
    for point in updates.values():
        if (not isinstance(point.point_number, Integral) or isinstance(point.point_number, bool)
                or not 1 <= point.point_number <= MAX_POINT_NUMBER or len(point.xyz) != 3 or not np.isfinite(point.xyz).all()):
            raise ValueError("Enter a positive point number and finite easting, northing and elevation.")
        prior = {entry.code: entry.controls for entry in before[point.id].feature_assignments}
        if point.id in recoded and code_change.scope == "figure":
            prior[names[1]] = prior[names[0]]
        for assignment in point.feature_assignments:
            validate_point_controls(standards, assignment, prior.get(assignment.code))
    records = {key: updates.get(key, shot) for key, shot in before.items() if key not in removed}
    if len({point.point_number for point in records.values()}) != len(records):
        raise ValueError("Each recorded point must have a unique point number.")
    if removed or recoded:
        _transfer_deleted_boundaries(list(before.values()), records, standards, removed,
                                     detached={(key, names[0]) for key in recoded})
    if expected is not None:
        actual = [(item.code, item.members, item.closed, item.active)
                  for item in _coded_figures(records.values(), standards, set(names))]
        if sorted(actual) != sorted(expected):
            raise ValueError(f"Changing the line to {names[1]} would change another line's connections or boundaries. "
                             "Choose a different line code or number suffix.")
    renamed = {key for key in updates if updates[key].point_number != before[key].point_number}
    shots = list(records.values())
    if renamed:
        from survey_figure_numbering import plan_figure_numbers

        shots = plan_figure_numbers(shots, project.features, standards, edited_ids=renamed, fixed_ids=renamed)
    changed_numbers = point_number_changes(before.values(), shots)
    if changed_numbers:
        shots = [_update_point_references(shot, standards, changed_numbers) for shot in shots]
        shots, source_features = _renumber_connections(shots, project.features)
        records = {shot.id: shot for shot in shots}
    else:
        source_features = project.features

    retained = []
    for feature in source_features:
        touched = set(feature.draft_shot_ids) & (updates.keys() | removed)
        if feature.source != "Polyline" or not touched:
            retained.append(feature)
            continue
        if recoded and connected is not None and connected.polyline is feature:
            edited = _recode_polyline(connected, code_change.scope, names[1], selected_id, before, records, standards, frame)
            if edited is not None:
                retained.append(edited)
            continue
        ids = [key for key in feature.draft_shot_ids if key in records]
        if recoded:
            code = feature.draft_code
            changed_controls = any(_assignment_for(before[key], code) != _assignment_for(records[key], code) for key in touched)
        else:
            changed_controls = any(key in updates and before[key].feature_assignments != updates[key].feature_assignments for key in touched)
        if changed_controls:
            for key in ids:
                shot = records[key]
                provenance = dict(shot.provenance) if isinstance(shot.provenance, dict) else {"method": shot.provenance}
                records[key] = replace(shot, provenance={**provenance, "tool": "Edited coded point"})
            continue
        if not removed.intersection(touched) and not any(updates[key].xyz != before[key].xyz for key in touched):
            retained.append(feature)
            continue
        if len(ids) < 2:
            for key in ids:
                shot = _set_boundary(records[key], feature.draft_code, standards, "B")
                shot = _set_boundary(shot, feature.draft_code, standards, "E")
                records[key] = replace(shot, feature_id="")
            continue
        shots = [records[key] for key in ids]
        closed = feature.xyz[0] == feature.xyz[-1] and len(ids) >= 3
        if any(key in removed for key in feature.draft_shot_ids):
            for shot, role in ((shots[0], "B"), (shots[-1], "CLS" if closed else "E")):
                records[shot.id] = _set_boundary(shot, feature.draft_code, standards, role)
            shots = [records[key] for key in ids]
        xyz = _figure_positions(shots, standards, frame)
        if closed and xyz[-1] != xyz[0]:
            xyz.append(xyz[0].copy())
        retained.append(replace(feature, xyz=xyz, draft_shot_ids=ids))
    shots = list(records.values())
    rebuilt = linework_from_shots(shots, standards, frame)
    previous = {}
    for feature in project.features:
        if feature.source != "TOPO shots":
            continue
        ids = tuple(feature.draft_shot_ids)
        if feature.id.startswith("topo-connect-"):
            if recoded and code_change.scope == "figure" and feature.draft_code == names[0] and ids[0] in recoded:
                previous[(names[1], ids, True)] = feature
        elif removed.intersection(ids):
            previous[(feature.draft_code, tuple(key for key in ids if key in records), False)] = feature
        elif recoded and feature.draft_code == names[0] and connected is not None and ids == connected.members:
            key = ((names[1], ids, False) if code_change.scope == "figure"
                   else (names[0], tuple(key for key in ids if key != selected_id), False))
            previous[key] = feature
    for feature in rebuilt:
        key = (feature.draft_code, tuple(feature.draft_shot_ids), feature.id.startswith("topo-connect-"))
        if (prior := previous.get(key)) is not None:
            feature.status, feature.locked = prior.status, prior.locked
    return shots, retained, rebuilt
