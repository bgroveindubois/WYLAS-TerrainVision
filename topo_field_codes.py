"""Parse typed TOPO LAS assignments using the project's survey definitions."""

from dataclasses import replace
from fnmatch import fnmatchcase
import re

from project_data import DraftAssignment
from topo_standards import _NUMBER


_BEGIN_OVERRIDES = {"B", "C", "E", "CLS", "CIR", "CPN"}


def auto_begin_for(standards, assignment, active_figures=(), *, allowed=True, suppressed=False):
    """Add an explicit Begin only to the first observation of a defined line."""
    return (allowed and not suppressed and not assignment.point_only and assignment.code not in active_figures
            and standards.code_for(assignment.code).geometry == "line"
            and _BEGIN_OVERRIDES.isdisjoint(standards.semantic_controls(assignment.controls)))


def _defined_code(standards, token):
    try:
        definition = standards.code_for(token)
    except ValueError:
        return False
    return (definition.geometry != "point" or token in standards.codes
            or re.sub(r"\d+$", "", token) in standards.codes or standards.description_key_for(token) is not None)


def _field_tokens(field, standards):
    delimiter = standards.delimiter

    def whole_token(token):
        if (token in standards.codes or re.sub(r"\d+$", "", token) in standards.codes or _NUMBER.fullmatch(token)
                or standards.controls.get(standards.control_commands((token,))[0][0])):
            return True
        # A wildcard may cover the figure name's suffix. It must not consume the
        # extra delimiters separating that name from its following commands.
        separators = token.count(delimiter)
        return separators and any(pattern.count(delimiter) == separators and fnmatchcase(token, pattern)
                                  for pattern in (*standards.prefixes, *standards.description_keys))

    for word in field.split():
        # Accept spaces at the command prompt as well as the client's field delimiter.
        # Keep whole control operands and named codes containing that delimiter intact.
        while delimiter in word and not whole_token(word):
            chunks = word.split(delimiter)
            for end in range(len(chunks) - 1, 0, -1):
                head = delimiter.join(chunks[:end])
                if whole_token(head) or (end == 1 and _defined_code(standards, head)):
                    break
            else:
                head, end = chunks[0], 1
            yield head
            word = delimiter.join(chunks[end:])
        yield word


def parse_field_codes(text, standards, *, active_figures=(), allow_multiple=True, add_begin=True,
                      preferred_assignment=None):
    """Split command input into feature codes and ordered controls, with an optional field note.

    A semicolon starts a new assignment explicitly when a feature name is also a control token.
    """
    field, note = text, ""
    if standards.comment_escape:
        field, escape, note = text.partition(standards.comment_escape)
        if escape and standards.start_in_comment_mode:
            field, note = note, field
    if not field.strip():
        raise ValueError("Enter a survey code for this point.")

    active_figures = set(active_figures)
    assignments = {}

    def submit(code, controls):
        feature = standards.code_for(code)
        if controls and feature.geometry == "point":
            raise ValueError(f"{feature.code} is a point feature. Use a line or area code for linework controls.")
        point_only = False
        if feature.also_point and not controls:
            if preferred_assignment is not None and preferred_assignment.code == feature.code:
                point_only = preferred_assignment.point_only
            else:
                point_only = feature.code in standards.codes and feature.code not in active_figures
        assignment = DraftAssignment(feature.code, controls, point_only=point_only)
        standards.validate_assignment(assignment)
        if auto_begin_for(standards, assignment, active_figures, allowed=add_begin and allow_multiple):
            assignment = replace(assignment, controls=(standards.controls["B"], *assignment.controls))
        if assignment.code in assignments:
            raise ValueError(f"Enter the {assignment.code} feature only once for this point.")
        if assignments and not allow_multiple:
            raise ValueError("Select one code for the active CAD polyline.")
        assignments[assignment.code] = assignment

    for group in field.upper().split(";"):
        tokens = iter(_field_tokens(group, standards))
        code = next(tokens, "")
        if not code:
            raise ValueError("Enter a survey code for every assignment.")
        controls = []
        for token in tokens:
            key, _ = standards.control_commands((*controls, token))[-1]
            if standards.controls.get(key):
                controls.append(token)
            elif _defined_code(standards, token):
                submit(code, controls)
                code, controls = token, []
            else:
                raise ValueError(f"Unknown survey code or linework control: {token!r}.")
        submit(code, controls)
    return tuple(assignments.values()), note.strip()
