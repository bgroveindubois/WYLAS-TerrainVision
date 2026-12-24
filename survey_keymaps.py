"""Firm-specific field codes and their mappings to the survey feature reference."""

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from uuid import uuid4
import json
import re

from PySide6.QtCore import QSettings, QStandardPaths

from project_data import write_json
from topo_standards import DescriptionKey, DraftStandards, default_standards, read_standards, read_survey_code_table


PROJECT_KEY = "survey_keymap_ui"
FAVORITES_KEY = "survey_code_favorites"
_VERSION = 1


def role_key(code, geometry):
    return f"{code.upper()}:{'point' if geometry == 'point' else 'figure'}"


def _role_code(key):
    return key.rsplit(":", 1)[0]


def feature_roles(standards):
    for code in standards.catalog_codes():
        definition = standards.code_for(code)
        point = standards.point_code_for(code)
        if point:
            yield role_key(code, "point"), point
        if definition.geometry != "point":
            yield role_key(code, "figure"), definition


def default_code_group(definition):
    identity = f"{definition.layer} {definition.point_layer} {definition.name}".upper()
    if "CONTROL" in identity or definition.code in {"BM", "CP", "TBM"}:
        return "Survey"
    if any(term in identity for term in ("BLDG", "BUILDING", "FNC", "FENCE", "WALL")):
        return "Structures"
    if any(term in identity for term in ("CURB", "PVMT", "PAVEMENT", "ASPHALT", "GRAVEL", "RAIL", "SIDEWALK")):
        return "Pavement"
    if definition.layer.upper().startswith("VU-") or definition.point_layer.upper().startswith("VU-") or any(
            term in identity for term in ("HYDRANT", "POWER POLE", "POWERPOLE", "UTILITY POLE", "MANHOLE", "VALVE")):
        return "Utilities"
    if any(term in identity for term in ("GRND", "GROUND", "VEGE", "WTLD", "FIGR-GB", "SPOT", "SLOPE")):
        return "Terrain"
    return "Other"


@dataclass(frozen=True)
class KeymapLayout:
    bindings: dict[str, str] = field(default_factory=dict)
    groups: dict[str, str] = field(default_factory=dict)
    group_names: dict[str, str] = field(default_factory=dict)
    remarks: dict[str, str] = field(default_factory=dict)
    native: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value):
        return cls(**{key: dict(value.get(key, {})) for key in cls.__dataclass_fields__})

    def binding_key(self, definition, code=None):
        code = code or definition.code
        key = role_key(code, definition.geometry)
        return key if key in self.bindings else role_key(re.sub(r"\d+$", "", code), definition.geometry)

    def feature_id(self, definition, code=None):
        return self.bindings.get(self.binding_key(definition, code), "")

    def group_for(self, key, definition, library):
        item = library.get(self.bindings.get(key, ""))
        return self.groups.get(key) or (item.category if item else definition.category or default_code_group(definition))


@dataclass(frozen=True)
class KeymapProfile:
    standards: DraftStandards
    layout: KeymapLayout = field(default_factory=KeymapLayout)
    name: str = ""
    id: str = ""

    @classmethod
    def from_project(cls, project, standards):
        saved = project.settings.get(PROJECT_KEY) or {}
        return cls(standards, KeymapLayout.from_dict(saved.get("layout", {})), saved.get("name", ""), saved.get("id", ""))

    def project_data(self):
        return dict(id=self.id, name=self.name, layout=asdict(self.layout))

    def write(self, path):
        write_json(Path(path), dict(format="WYLAS survey keymap", version=_VERSION, **self.project_data(),
                                    standards=self.standards.to_dict()))

    @classmethod
    def read(cls, path):
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict) or value.get("format") != "WYLAS survey keymap" or value.get("version") != _VERSION:
            raise ValueError("Choose a supported WYLAS survey keymap (.wylaskey).")
        return cls(DraftStandards.from_dict(value["standards"]), KeymapLayout.from_dict(value["layout"]),
                   str(value.get("name", "")), str(value.get("id", "")))


class KeymapStore:
    """Keep independent copies of explicitly saved profiles in application settings storage."""

    def __init__(self, prefs):
        if prefs.format() == QSettings.Format.IniFormat:
            base = Path(prefs.fileName()).parent
        else:
            base = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
        self.folder = base / "survey-keymaps"

    def profiles(self):
        profiles = []
        for path in self.folder.glob("*.wylaskey"):
            try:
                profiles.append(replace(KeymapProfile.read(path), id=path.stem))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return sorted(profiles, key=lambda item: item.name.casefold())

    def save(self, profile, export=None):
        identity = profile.id if re.fullmatch(r"[a-f0-9]{32}", profile.id) else uuid4().hex
        saved = replace(profile, id=identity)
        if export:
            saved.write(export)
        self.folder.mkdir(parents=True, exist_ok=True)
        saved.write(self.folder / f"{identity}.wylaskey")
        return saved

    def remove(self, identity):
        if re.fullmatch(r"[a-f0-9]{32}", identity):
            (self.folder / f"{identity}.wylaskey").unlink(missing_ok=True)


def _phrase(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


def suggest_feature(definition, library, hints=()):
    """Rank conservative geometry-compatible matches. A rank is not a probability."""
    code = _phrase(definition.code)
    description = _phrase(definition.name)
    evidence = set(_phrase(" ".join((definition.name, definition.layer, definition.category, *hints))).split())
    ranked = []
    for item in library.values():
        if (definition.geometry == "point") != (item.geometry == "point"):
            continue
        name = _phrase(item.name)
        aliases = {_phrase(alias) for alias in item.aliases}
        terms = set(name.split()) - {"and", "the", "of", "or"}
        evidence_terms = terms & evidence
        tags = {*_phrase(" ".join(item.tags)).split(), *_phrase(item.category).split()}
        if description and description in {name, *(alias for alias in aliases if len(alias) >= 5)}:
            score, reason = 12, "Feature name"
        elif code in aliases and code:
            score, reason = 9, "Code alias"
        elif terms and len(evidence_terms) >= 2 and terms <= evidence:
            score, reason = 7, "Name, layer, or attributes"
        else:
            score, reason = 2 * len(evidence_terms), "Shared description terms"
        if score:
            ranked.append((score + min(len(evidence & tags), 3), item.id, reason))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    if not ranked or ranked[0][0] < 7 or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 2):
        return "", "Review manually"
    _, identity, reason = ranked[0]
    return identity, reason


def read_import_files(paths):
    """Read native code inputs once, keeping styling and raw interoperability metadata."""
    from civil_keymap import read_civil_keymap
    from geo_io import read_cad_standard

    options, tables, civil = {}, [], []
    sources = {".fxl": "fxl", ".fdb_xdef": "fdb", ".f2f_xdef": "f2f", ".dxf": "dxf"}
    picked = [Path(path) for path in paths]
    if len(picked) == 1 and picked[0].suffix.casefold() == ".wylaskey":
        return KeymapProfile.read(picked[0]), ()
    profile = KeymapProfile(DraftStandards(codes={}, palette=()))
    for path in picked:
        suffix = path.suffix.casefold()
        if suffix in sources:
            key = sources[suffix]
            if key in options:
                raise ValueError(f"Select one {suffix} file for each import.")
            options[key] = path
        elif suffix in {".csv", ".tsv", ".txt"}:
            tables.append(path)
        elif suffix == ".keymap":
            civil.append(path)
        elif suffix == ".json":
            profile = replace(profile, standards=DraftStandards.from_dict(json.loads(path.read_text(encoding="utf-8-sig"))))
        else:
            raise ValueError(f"Select a standalone .wylaskey or import supported firm files. {path.name}")
    standards, native, diagnostics = profile.standards, {}, []
    for path in tables:
        standards = read_survey_code_table(path, base=standards)
    if options:
        standards = read_standards(base=standards, **options)
    for path in civil:
        item = read_civil_keymap(path, base=standards)
        standards = item.standards
        native.setdefault("civil", []).append(item.metadata)
        diagnostics.extend(item.diagnostics)
    if path := options.get("dxf"):
        layers, linetypes = read_cad_standard(path)
        native.update(layers=layers, linetypes=linetypes)
    if path := options.get("fxl"):
        from civil_keymap import read_fxl_mapping_metadata

        trimble = native["trimble"] = read_fxl_mapping_metadata(path)
        native["field_attributes"] = trimble["attribute_hints"]
        if unsupported := trimble["unsupported_controls"]:
            diagnostics.append(f"Trimble control actions kept for reference: {', '.join(unsupported)}.")
    if not standards.catalog_codes():
        raise ValueError("No field codes were found. Pair a DXF layer table with FXL or Civil survey definitions.")
    return replace(profile, standards=standards, layout=replace(profile.layout, native=native)), tuple(diagnostics)


def merge_profiles(current, incoming, library, keep_groups=(), *, keep_all=False):
    """Retain selected existing definitions, including styles, point keys, and layout."""
    if not keep_all and not keep_groups:
        return incoming
    previous, loaded = current.standards, incoming.standards
    retained = set(previous.catalog_codes()) if keep_all else {
        _role_code(key) for key, definition in feature_roles(previous)
        if current.layout.group_for(key, definition, library) in keep_groups
    }
    preserve = [(key, item) for key, item in feature_roles(previous) if _role_code(key) in retained]
    previous_roles = {key for key, _ in preserve}
    protected_layers = {layer.casefold() for _, item in preserve for layer in (item.layer, item.point_layer) if layer}
    codes = {key: item for key, item in loaded.codes.items() if key not in retained}
    prefixes = {key: layer for key, layer in loaded.prefixes.items() if key.rstrip("*") not in retained}
    prefixes.update({key: layer for key, layer in previous.prefixes.items() if key.rstrip("*") in retained})
    for code in retained:
        if previous.code_for(code).geometry != "point":
            prefixes.setdefault(f"{code}*", previous.code_for(f"{code}1").layer)
    keys = {key: item for key, item in loaded.description_keys.items() if key.rstrip("*") not in retained}
    for code in retained:
        old = previous.code_for(code)
        if loaded.description_key_for(code) is not None:
            keys[code] = DescriptionKey(old.point_style_for_export()[0], old.point_style, old.point_label_style,
                                        old.description_format)
    palette = tuple(dict.fromkeys((*(code for code in previous.palette if code in retained), *loaded.palette)))[:9]
    colors = {key: val for key, val in loaded.colors.items() if key not in protected_layers}
    colors.update({key: val for key, val in previous.colors.items() if key in protected_layers})
    standards = replace(loaded, codes={**codes, **{key: previous.code_for(key) for key in retained}},
                        prefixes=prefixes,
                        description_keys={**keys, **{key: val for key, val in previous.description_keys.items() if key.rstrip("*") in retained}},
                        colors=colors,
                        controls=previous.controls, delimiter=previous.delimiter, auto_begin=previous.auto_begin,
                        comment_escape=previous.comment_escape, start_in_comment_mode=previous.start_in_comment_mode,
                        palette=palette, sources={**previous.sources, **loaded.sources})

    def retained_layout(field):
        return {**{key: val for key, val in getattr(incoming.layout, field).items() if key not in previous_roles},
                **{key: val for key, val in getattr(current.layout, field).items() if key in previous_roles}}

    native = {**current.layout.native, **incoming.layout.native}
    prior_layers = current.layout.native.get("layers", {})
    protected_styles = {value.get("linetype", "").casefold() for key, value in prior_layers.items()
                        if key.casefold() in protected_layers}
    for catalog in ("layers", "linetypes", "field_attributes"):
        before = current.layout.native.get(catalog, {})
        after = incoming.layout.native.get(catalog, {})
        if catalog == "layers":
            after = {key: val for key, val in after.items() if key.casefold() not in protected_layers}
        elif catalog == "linetypes":
            after = {key: val for key, val in after.items() if key.casefold() not in protected_styles}
        else:
            after = {key: val for key, val in after.items() if key not in retained}
        native[catalog] = {**before, **after}
    layout = KeymapLayout(retained_layout("bindings"), retained_layout("groups"),
                          {**incoming.layout.group_names, **current.layout.group_names}, retained_layout("remarks"), native)
    return replace(incoming, standards=standards, layout=layout)


def default_profile():
    return KeymapProfile(default_standards())


def preserve_used_codes(previous, incoming, project):
    """Keep the definitions required to reopen existing observations and figures."""
    old, new = previous.standards, incoming.standards
    catalog = set(new.catalog_codes())
    codes = dict(new.codes)
    groups = dict(incoming.layout.groups)
    bindings = dict(incoming.layout.bindings)
    assignments = [assignment for shot in project.draft_shots for assignment in shot.feature_assignments]
    standalone = {assignment.code for assignment in assignments if assignment.point_only
                  or old.code_for(assignment.code).geometry == "point"}
    for code in sorted({assignment.code for assignment in assignments}
                       | {feature.draft_code for feature in project.features if feature.draft_code}):
        base = code if code in old.codes else re.sub(r"\d+$", "", code)
        if base not in old.codes:
            base = code
        definition = old.code_for(base)
        effective = new.code_for(code)
        if code in catalog or base in catalog:
            if definition.geometry != "point" and effective.geometry == "point":
                raise ValueError(f"{code} is used by recorded linework. Keep its figure role when applying a client profile.")
            if code in standalone and new.point_code_for(code) is None:
                raise ValueError(f"{code} is used by recorded points. Keep its point role when applying a client profile.")
            continue
        codes[base] = definition
        roles = (definition.geometry, "point") if definition.also_point else (definition.geometry,)
        for geometry in roles:
            key = role_key(base, geometry)
            groups[key] = "Recorded codes"
            if identity := previous.layout.bindings.get(key):
                bindings[key] = identity
    return replace(incoming, standards=replace(new, codes=codes),
                   layout=replace(incoming.layout, groups=groups, bindings=bindings))
