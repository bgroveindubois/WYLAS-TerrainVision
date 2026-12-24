"""Prepare fitted TOPO profile vertices for the survey point and linework registry."""

from dataclasses import replace
from itertools import count
import re

import numpy as np

from project_data import DraftAssignment, DraftShot
from survey_keymaps import KeymapProfile
from survey_numbering import allocate_point_numbers
from topo_standards import default_standards


_SURFACE_FEATURES = frozenset({
    "back of curb", "curb flowline", "ditch flowline", "ditch top", "edge of asphalt", "edge of concrete",
    "edge of gravel", "edge of pavement", "embankment crest", "embankment toe", "face of curb",
    "generic breakline", "grade break", "gutter", "retaining wall bottom", "retaining wall top", "ridge",
    "sidewalk edge", "terrain discontinuity", "toe of slope", "top of curb", "top of slope", "valley",
})
_SURFACE_MAP_FEATURES = {"site.grade_break", "site.edge_pavement", "site.curb"}
_OVERHEAD_BINDINGS = {"electric.transmission.conductor"}
_OVERHEAD_CODES = re.compile(r"(?:UOP|OHE|OHL|OHP|OHW|OHWIRE|OHPOWER|OHPOW|OHPWR|OHELEC|OHCOM|OHCOMM|OHTEL)[-_]?\d*",
                             re.IGNORECASE)
_OVERHEAD_CONTEXT = {"power", "powr", "pwr", "wire", "cable", "conductor", "electric", "elec", "utility",
                     "communication", "communications", "comm", "transmission", "distribution", "telephone", "telecom"}


def _grade_break_codes(project, standards):
    layout = KeymapProfile.from_project(project, standards).layout
    mapped = tuple(key.rsplit(":", 1)[0] for key, target in layout.bindings.items()
                   if target == "site.grade_break" and key.endswith(":figure"))
    described = tuple(code for code, definition in standards.codes.items()
                      if re.sub(r"[^a-z]", "", definition.name.lower()) in {"gradebreak", "breakline"})
    return tuple(dict.fromkeys((*mapped, "GB", *described)))


def _standalone_code(project, standards, used, new_codes):
    layout = KeymapProfile.from_project(project, standards).layout
    mapped_grade = tuple(key.rsplit(":", 1)[0] for key, target in layout.bindings.items()
                         if target == "site.grade_break" and key.endswith(":point"))
    mapped_ground = tuple(key.rsplit(":", 1)[0] for key, target in layout.bindings.items()
                          if target == "site.ground_shot" and key.endswith(":point"))
    catalog = standards.catalog_codes()
    possibilities = (*mapped_grade, *_grade_break_codes(project, standards), *mapped_ground, "G")
    for code in possibilities:
        if code in catalog and standards.point_code_for(code) is not None:
            return code
    code = "G"
    if code in used:
        code = next(code for code in (f"WYLASG{number}" for number in count(1)) if code not in used)
    new_codes[code] = replace(default_standards().codes["G"], code=code)
    used.add(code)
    return code


def accepted_profile_features(project, standards, *, manual_only=False):
    """Collect accepted 3D surface figures, including surveyed pavement and curb edges."""
    from automated_training import is_automated

    layout = KeymapProfile.from_project(project, standards).layout
    codes = set(_grade_break_codes(project, standards))
    defined = {}
    promoted = {shot.id for shot in project.draft_shots
                if isinstance(shot.provenance, dict) and shot.provenance.get("method") == "TOPO fitted ground profile"}
    features = []
    for item in project.features:
        if item.status != "Accepted" or item.draft_planar or len(item.xyz) < 2:
            continue
        if manual_only and is_automated(project, item):
            continue
        code = (item.draft_code or "").strip().upper()
        if code and code not in defined:
            try:
                figure = standards.code_for(code)
            except ValueError:
                defined[code] = (None, False)
            else:
                binding = layout.feature_id(figure, code)
                named = figure.geometry == "line" and figure.name.strip().casefold() in _SURFACE_FEATURES
                inferred = (binding in _SURFACE_MAP_FEATURES if binding else
                            named or code in codes or re.sub(r"\d+$", "", code) in codes)
                defined[code] = (figure.include_in_surface if figure.geometry == "line" else None, inferred)
        explicit, inferred = defined.get(code, (None, False))
        if explicit is False:
            continue
        if (explicit is True or inferred or item.kind.strip().casefold() in _SURFACE_FEATURES
                or promoted.intersection(item.draft_shot_ids)):
            features.append(item)
    return tuple(features)


def accepted_profile_constraints(project, standards, *, manual_only=False):
    return tuple(item.xyz for item in accepted_profile_features(project, standards, manual_only=manual_only))


def _overhead_label(text):
    words = set(re.findall(r"[a-z]+", text.casefold()))
    if words & {"underground", "buried", "ug"} or re.search(r"\bunder[\s_/-]+ground\b", text, re.IGNORECASE):
        return False
    return (any(word.startswith("overhead") or _OVERHEAD_CODES.fullmatch(word) for word in words)
            or bool(re.search(r"\bover[\s_/-]+head\b", text, re.IGNORECASE))
            or bool(words & _OVERHEAD_CONTEXT and
                    ("oh" in words or re.search(r"\bo[/.-]h\b", text, re.IGNORECASE))))


def _overhead_shot_label(shot):
    # A comment on a mixed-code shot cannot describe every figure on it.
    label = shot.description.strip()
    first = re.split(r"[\s:;]+", label.casefold(), maxsplit=1)[0]
    return (len(shot.feature_assignments) == 1 and
            (first.startswith("overhead") or first in {"oh", "o/h"} or _OVERHEAD_CODES.fullmatch(first))
            and _overhead_label(label))


def accepted_site_tin_features(project, standards):
    """Return accepted, elevation-bearing paths that can act as site TIN constraints."""
    layout = KeymapProfile.from_project(project, standards).layout
    overhead_shots = {shot.id for shot in project.draft_shots if shot.description and _overhead_shot_label(shot)}
    figure_overhead = {}
    features = []
    for item in project.features:
        if item.status != "Accepted" or item.draft_planar or len(item.xyz) < 2:
            continue
        try:
            xyz = np.asarray(item.xyz, dtype=float)
        except (TypeError, ValueError):
            continue
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
                or not xyz[:, 2].any() or not np.any(xyz[:, :2] != xyz[0, :2])):
            continue
        code = (item.draft_code or "").strip().upper()
        if code not in figure_overhead:
            if _OVERHEAD_CODES.fullmatch(code):
                figure_overhead[code] = True
            else:
                try:
                    figure = standards.code_for(code)
                except ValueError:
                    figure_overhead[code] = _overhead_label(code)
                else:
                    binding = layout.feature_id(figure, code)
                    figure_overhead[code] = (binding in _OVERHEAD_BINDINGS or _overhead_label(binding)
                                             or _overhead_label(" ".join((figure.name, figure.layer,
                                                                          figure.description_format))))
        layer = project.rule_for(item.kind).layer
        all_shots_labeled = item.draft_shot_ids and all(key in overhead_shots for key in item.draft_shot_ids)
        if not (figure_overhead[code] or all_shots_labeled or _overhead_label(" ".join((item.kind, layer)))):
            features.append(item)
    return tuple(features)


def profile_runs(paths):
    """Validate whole selections and retain order across adjacent fitted segments."""
    runs = []
    for path in paths:
        xyz = np.asarray(path, dtype=float)
        if not xyz.size:
            continue
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Select profile vertices with finite project XYZ coordinates.")
        keep = np.r_[True, np.any(np.diff(xyz, axis=0) != 0., axis=1)]
        runs.append(xyz[keep])
    if not runs:
        raise ValueError("Select at least one fitted profile vertex.")
    return runs


def prepare_profile_shots(project, standards, runs, *, first, source_ids=()):
    """Return proposed shots and any required code definitions without changing the project."""
    definitions = (standards.code_for(code) for code in _grade_break_codes(project, standards))
    definition = next((item for item in definitions if item.geometry == "line"), None)
    definition = definition or default_standards().codes["GB"]
    used = {*standards.catalog_codes(), *standards.controls.values(),
            *(item.draft_code for item in project.features if item.draft_code),
            *(assignment.code for shot in project.draft_shots for assignment in shot.feature_assignments)}
    numbers = allocate_point_numbers(project, sum(map(len, runs)), first=first)
    next_number, suffix = iter(numbers), count(1)
    new_codes, shots = {}, []
    point_code = _standalone_code(project, standards, used, new_codes) if any(len(run) == 1 for run in runs) else None
    for positions in runs:
        if len(positions) == 1:
            shots.append(DraftShot(point_number=next(next_number), xyz=positions[0].tolist(),
                                   assignments=[DraftAssignment(point_code, point_only=True)],
                                   provenance={"method": "TOPO fitted ground profile", "source_ids": list(source_ids)}))
            continue
        while True:
            number = str(next(suffix))
            code = definition.code[:40 - len(number)] + number
            if code not in used:
                break
        used.add(code)
        resolved = standards.code_for(code)
        if resolved.geometry != "line" or resolved.layer != definition.layer:
            new_codes[code] = replace(definition, code=code)
        for index, xyz in enumerate(positions):
            control = "B" if index == 0 else "E" if index == len(positions) - 1 else None
            assignment = DraftAssignment(code, (standards.controls[control],) if control else ())
            shots.append(DraftShot(point_number=next(next_number), xyz=xyz.tolist(), assignments=[assignment],
                                   provenance={"method": "TOPO fitted ground profile", "source_ids": list(source_ids)}))
    if new_codes:
        standards = replace(standards, codes={**standards.codes, **new_codes})
    for shot in shots:
        standards.validate_assignment(shot.assignments[0])
    return shots, numbers, standards
