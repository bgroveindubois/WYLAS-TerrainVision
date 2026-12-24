"""Prepare TIN-ground samples for recording as standalone survey shots."""

from dataclasses import replace
from itertools import count
import re

import numpy as np

from project_data import DraftAssignment, DraftShot
from survey_keymaps import KeymapProfile
from survey_numbering import allocate_point_numbers
from topo_standards import default_standards
from training_capture import point_context


GROUND_FEATURE = "site.ground_shot"
GROUND_POINT_METHOD = "TOPO fitted TIN ground point"


def ground_point_codes(project, standards, layout):
    """Return project codes in recording preference order, with a default available."""
    catalog = set(standards.catalog_codes())
    mapped = tuple(key.removesuffix(":point").upper() for key, feature in layout.bindings.items()
                   if feature == GROUND_FEATURE and key.endswith(":point"))
    registered = tuple(code for code, definition in standards.codes.items()
                       if re.fullmatch(r"WYLASG\d+", code) and definition.name == "Ground")
    codes = []
    for code in dict.fromkeys((*mapped, "GND", "G", *registered)):
        definition = standards.point_code_for(code) if code in catalog else None
        if definition is not None and (code in mapped or layout.feature_id(definition, code) in {"", GROUND_FEATURE}):
            codes.append(code)
    if codes:
        return tuple(codes)

    used = {*catalog, *standards.controls.values(),
            *(item.draft_code for item in project.features if item.draft_code),
            *(assignment.code for shot in project.draft_shots for assignment in shot.feature_assignments)}
    code = "G" if "G" not in used else next(key for key in (f"WYLASG{number}" for number in count(1)) if key not in used)
    return (code,)


def ground_sample_positions(samples):
    xyz = np.asarray(samples, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Select at least one ground sample with finite project XYZ coordinates.")
    return xyz


def prepare_ground_shots(project, standards, positions, *, first, source_ids=()):
    """Allocate numbers and prepare the complete batch without modifying the project."""
    positions = ground_sample_positions(positions)
    layout = KeymapProfile.from_project(project, standards).layout
    code = ground_point_codes(project, standards, layout)[0]
    if code not in standards.catalog_codes():
        definition = replace(default_standards().codes["G"], code=code)
        standards = replace(standards, codes={**standards.codes, code: definition})
    assignment = DraftAssignment(code, point_only=True)
    standards.validate_assignment(assignment)
    numbers = allocate_point_numbers(project, len(positions), first=first)
    shots = [DraftShot(point_number=number, xyz=xyz.tolist(), assignments=[assignment],
                       provenance={"method": GROUND_POINT_METHOD, "source_ids": list(source_ids)})
             for number, xyz in zip(numbers, positions, strict=True)]
    return shots, numbers, standards


def ground_batch_training_context(template, xyz, placement):
    """Carry shared capture settings and defer this point's descriptor until Save."""
    keys = ("version", "library_id", "sensor", "labels", "source_ids", "source_signature", "coordinate_units",
            "initial_pick", "main_view", "topo")
    shared = {key: template[key] for key in keys if key in template}
    return dict(shared, xyz=list(xyz), final_pick=point_context(xyz, placement), descriptor=None,
                descriptor_status="needs_local_read")
