"""Prepare coded survey observations for an atomic import into the drafting project."""

from dataclasses import dataclass, replace
from math import isfinite
import re

from geo_io import CoordinateFrame
from project_data import DraftAssignment, DraftShot, Feature
from survey_numbering import MAX_POINT_NUMBER, allocate_point_numbers
from topo_standards import DraftStandards, active_figure_codes, linework_from_shots, standards_for


_FIGURE_CONTROLS = {"B", "C", "E", "CLS", "PC", "OC", "PT", "CPN"}


@dataclass(frozen=True)
class PreparedSurveyShots:
    shots: list[DraftShot]
    figures: list[Feature]
    standards: DraftStandards
    added: int
    skipped: int
    zero_elevations: int
    assigned_numbers: tuple[int, ...] = ()


def _read_code(description, standards, *, named_code=False):
    """Take the field code and leading Civil controls, leaving the remaining text as notes."""
    field, explicit_note = description, ""
    if standards.comment_escape and standards.comment_escape in field:
        field, _, explicit_note = field.partition(standards.comment_escape)
        if standards.start_in_comment_mode and not named_code:
            field, explicit_note = explicit_note, field
    field = field.strip()
    if not field:
        return DraftAssignment(""), description

    first, *rest = field.split(maxsplit=1)
    remainder = rest[0] if rest else ""
    if standards.delimiter not in {" ", "\t"}:
        leading, _, suffix = first.partition(standards.delimiter)
        if suffix and all(standards.controls.get(key) for key, _ in standards.control_commands(suffix.upper().split(standards.delimiter))):
            first = leading
            remainder = f"{suffix.replace(standards.delimiter, ' ')} {remainder}".strip()
    try:
        code = standards.code_for(first).code
        if code in standards.controls.values() and not _known_point_code(code, standards):
            return DraftAssignment(""), description
    except ValueError:
        return DraftAssignment(""), description

    controls, note = _read_control_prefix(code, remainder, standards)
    note = " ".join(part for part in (note, explicit_note.strip()) if part)
    return DraftAssignment(code, controls), note


def _known_point_code(code, standards):
    return standards.code_for(code).geometry == "point" and (
        code in standards.codes or re.sub(r"\d+$", "", code) in standards.codes
        or standards.description_key_for(code) is not None
    )


def _read_control_prefix(code, text, standards):
    if _known_point_code(code, standards):
        return (), text.strip()
    tokens = []
    controls = ()
    end = 0
    for token in re.finditer(r"\S+", text):
        tokens.append(token.group().upper())
        commands = standards.control_commands(tokens)
        if not standards.controls.get(commands[-1][0]):
            break
        trial = DraftAssignment(code, tokens)
        try:
            standards.validate_assignment(trial)
        except ValueError:
            # A command may need a following operand before it can be consumed.
            continue
        controls = trial.controls
        end = token.end()

    return controls, text[end:].strip()


def _read_named_code(feature_code, description, standards):
    assignment, feature_note = _read_code(feature_code, standards, named_code=True)
    if not description or description.casefold() == feature_code.casefold():
        return assignment, feature_note
    if not assignment.code:
        return assignment, description

    repeated, note = _read_code(description, standards, named_code=True)
    if repeated.code == assignment.code:
        controls = repeated.controls
    elif assignment.code == "GCP":
        controls, note = (), description
    else:
        controls, note = _read_control_prefix(assignment.code, description, standards)

    if controls and not assignment.controls:
        assignment = DraftAssignment(assignment.code, controls)
    elif controls and standards.control_commands(controls) != standards.control_commands(assignment.controls):
        # Keep the explicit code's commands when the separate text conflicts.
        note = description
    notes = " ".join(dict.fromkeys(part for part in (feature_note, note) if part))
    return assignment, notes


def _prepare_shot(point, standards, active_figures):
    label = str(point.get("label", "")).strip()
    if not label:
        raise ValueError("Each survey point requires a name or number.")
    number = int(label) if label.isdecimal() else 0
    if number > MAX_POINT_NUMBER:
        number = 0
    try:
        xyz = list(map(float, point["xyz"]))
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Survey point {label} requires finite easting, northing and elevation.") from error
    if len(xyz) != 3 or not all(map(isfinite, xyz)):
        raise ValueError(f"Survey point {label} requires finite easting, northing and elevation.")

    description = point.get("description") or ""
    feature_code = (point.get("feature_code") or "").strip()
    if feature_code:
        assignment, note = _read_named_code(feature_code, description, standards)
    else:
        assignment, note = _read_code(description, standards)
    if (assignment.code in standards.codes and standards.codes[assignment.code].also_point and not assignment.controls
            and assignment.code not in active_figures):
        assignment = replace(assignment, point_only=True)
    provenance = {
        "method": "PNEZD import",
        "source": point.get("source", ""),
        "source_point_id": label,
        "raw_description": point.get("raw_description", description),
    }
    if not number:
        provenance.update(assigned_point_number=True, source_xyz=xyz.copy())
    for field in ("source_row", "source_xyz", "import_coordinates", "feature_code", "height_reference", "height_column", "use"):
        if field in point:
            provenance[field] = point[field]
    return DraftShot(point_number=number, xyz=xyz, code=assignment.code, controls=list(assignment.controls),
                     description=note, provenance=provenance, assignments=[assignment] if assignment.point_only else [])


def _named_shot_identity(shot):
    source = shot.provenance
    return source.get("source", ""), shot.source_point_name, tuple(source.get("source_xyz", shot.xyz))


def prepare_survey_shots(project, points):
    """Validate a PNEZD batch and build its figures without changing the current project."""
    standards = standards_for(project)
    shots = list(project.draft_shots)
    existing = {shot.point_number: shot for shot in shots}
    named = {_named_shot_identity(shot): shot for shot in shots if shot.source_point_name}
    added = []
    skipped = 0
    inferred = {}
    dual_codes = {code for code, definition in standards.codes.items() if definition.also_point}
    active = set(active_figure_codes(shots, standards)) & dual_codes if dual_codes else set()
    for point in points:
        shot = _prepare_shot(point, standards, active)
        if shot.source_point_name:
            index, key = named, _named_shot_identity(shot)
            label = repr(shot.source_point_name)
        else:
            index, key = existing, shot.point_number
            label = f"{shot.point_number:,}"
        prior = index.get(key)
        if prior is not None:
            assignments = shot.feature_assignments
            recorded = prior.feature_assignments
            same_assignment = recorded == assignments
            if not same_assignment and len(assignments) == len(recorded) == 1 and shot.code in dual_codes:
                # A repeated bare code can have a different inferred role after the original batch.
                same_assignment = recorded[0] == replace(assignments[0], point_only=recorded[0].point_only)
            if prior.xyz != shot.xyz or not same_assignment or prior.description != shot.description:
                raise ValueError(f"Point {label} already exists with a different position or description.")
            skipped += 1
            continue
        index[key] = shot
        added.append(shot)
        if shot.code in dual_codes and not shot.feature_assignments[0].point_only:
            flags = standards.semantic_controls(shot.controls)
            if flags & {"E", "CLS", "CIR"}:
                active.discard(shot.code)
            elif "B" in flags or (standards.auto_begin and ("CPN" not in flags or flags & (_FIGURE_CONTROLS - {"CPN"}))):
                active.add(shot.code)
        if shot.code and shot.code != "GCP" and standards.semantic_controls(shot.controls) & _FIGURE_CONTROLS:
            definition = standards.code_for(shot.code)
            if definition.geometry == "point":
                inferred[shot.code] = replace(definition, geometry="line")

    if not added:
        figures = [feature for feature in project.features if feature.source == "TOPO shots"]
        return PreparedSurveyShots(shots, figures, standards, 0, skipped, 0)
    named_shots = [shot for shot in added if not shot.point_number]
    numbers = allocate_point_numbers(project, len(named_shots), reserved=existing)
    for shot, number in zip(named_shots, numbers, strict=True):
        shot.point_number = number
    if inferred:
        standards = replace(standards, codes={**standards.codes, **inferred})
    shots.extend(added)
    figures = linework_from_shots(shots, standards, CoordinateFrame(project))
    return PreparedSurveyShots(shots, figures, standards, len(added), skipped, sum(shot.xyz[2] == 0 for shot in added), numbers)
