"""Project-local survey code definitions, figure controls, and PNEZD export."""

from __future__ import annotations

from codecs import BOM_UTF16_BE, BOM_UTF16_LE
import csv
from dataclasses import asdict, dataclass, field, replace
from fnmatch import fnmatchcase
from io import StringIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from ezdxf.colors import DXF_DEFAULT_COLORS, int2rgb
from ezdxf.lldxf.validator import is_valid_layer_name

from project_data import DraftAssignment, DraftShot, Feature, Project


CONTROL_KEYS = ("B", "C", "E", "CLS", "PC", "OC", "PT")
EXTRA_CONTROL_KEYS = ("H", "V", "SO", "RPN", "CPN", "RECT", "RT", "X", "CIR")
CIVIL_ONLY_CONTROLS = frozenset(EXTRA_CONTROL_KEYS) - {"CPN"}
CONTROL_ARGUMENTS = {"H": "Signed horizontal offset", "V": "Signed vertical offset",
                     "RPN": "Point number, or leave blank for the previous point", "CPN": "Point number",
                     "RECT": "Optional rectangle offset", "RT": "Signed turn offsets in order",
                     "X": "Signed extension distance", "CIR": "Circle operands, if required"}
_REQUIRED_OPERANDS = {"H", "V", "CPN", "RT", "X"}
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
DEFAULT_PALETTE = ("G", "GB", "BOC", "FL", "EA", "EC", "EG", "BLD", "RW")
_FXL_CONTROLS = {"Start": "B", "Continue": "C", "End": "E", "Close": "CLS",
                 "StartArc": "PC", "PointOnArc": "OC", "PointOnCurve": "OC", "EndArc": "PT"}
_F2F_CONTROLS = {"kBegin": "B", "kContinue": "C", "kEnd": "E", "kClose": "CLS",
                 "kBeginCurve": "PC", "kPointOnCurve": "OC", "kEndCurve": "PT",
                 "kHOffset": "H", "kVOffset": "V", "kStopOffset": "SO", "kRecallPoint": "RPN",
                 "kConnectPoint": "CPN", "kRectangle": "RECT", "kRightTurn": "RT", "kExtend": "X", "kCircle": "CIR"}


def _code(value: str) -> str:
    value = str(value).strip().upper()
    if not value or len(value) > 40 or any(c.isspace() for c in value) or any(c in value for c in '\r\n,;'):
        raise ValueError("A survey code or control must be one token of at most 40 characters.")
    return value


@dataclass(frozen=True)
class DraftCode:
    code: str
    name: str
    layer: str
    color: int = 7
    geometry: str = "line"
    true_color: int | None = None
    point_layer: str = ""
    point_color: int | None = None
    point_true_color: int | None = None
    source_style: str = ""
    point_style: str = ""
    include_in_surface: bool | None = None
    point_label_style: str = ""
    description_format: str = ""
    also_point: bool = False
    point_name: str = ""
    point_include_in_surface: bool | None = None
    category: str = ""
    point_category: str = ""

    def __post_init__(self):
        object.__setattr__(self, "code", _code(self.code))
        if self.geometry not in {"point", "line", "area"}:
            raise ValueError("Feature geometry must be point, line or area.")
        for value in (self.layer, *(filter(None, [self.point_layer]))):
            if not value.strip() or not is_valid_layer_name(value):
                raise ValueError(f"Invalid survey CAD layer: {value!r}")
        if not 1 <= self.color <= 255 or (self.point_color is not None and not 1 <= self.point_color <= 255):
            raise ValueError("Survey layer color must be an AutoCAD Color Index from 1 to 255.")
        if any(value is not None and not 0 <= value <= 0xFFFFFF for value in (self.true_color, self.point_true_color)):
            raise ValueError("Survey true color must contain 24 bits of RGB.")

    def point_style_for_export(self) -> tuple[str, int, int | None]:
        return (self.point_layer or self.layer, self.point_color if self.point_color is not None else self.color,
                self.point_true_color if self.point_layer else self.true_color)


@dataclass(frozen=True)
class DescriptionKey:
    """Civil 3D display metadata for points matched by a description key."""

    layer: str = ""
    point_style: str = ""
    point_label_style: str = ""
    format: str = ""

    def __post_init__(self):
        if self.layer and not is_valid_layer_name(self.layer):
            raise ValueError(f"Invalid description key point layer: {self.layer!r}")


@dataclass(frozen=True)
class DraftStandards:
    codes: dict[str, DraftCode]
    controls: dict[str, str] = field(default_factory=lambda: dict(zip(CONTROL_KEYS, CONTROL_KEYS, strict=True)))
    palette: tuple[str, ...] = DEFAULT_PALETTE
    prefixes: dict[str, str] = field(default_factory=dict)
    colors: dict[str, dict] = field(default_factory=dict)
    auto_begin: bool = True
    delimiter: str = " "
    sources: dict[str, str] = field(default_factory=dict)
    comment_escape: str = "/"
    start_in_comment_mode: bool = False
    description_keys: dict[str, DescriptionKey] = field(default_factory=dict)

    def __post_init__(self):
        normalized = {key: _code(self.controls.get(key, key)) for key in CONTROL_KEYS}
        for key in EXTRA_CONTROL_KEYS:
            token = self.controls.get(key, key if key not in normalized.values() else "")
            if token:
                normalized[key] = _code(token)
            elif key in self.controls:
                normalized[key] = ""
        enabled = tuple(filter(None, normalized.values()))
        if len(set(enabled)) != len(enabled):
            raise ValueError("Each linework control must have a different token.")
        object.__setattr__(self, "controls", normalized)
        object.__setattr__(self, "palette", tuple(dict.fromkeys(_code(code) for code in self.palette))[:9])
        if self.delimiter not in {" ", "\t", "-", "/", ":", "_", "|", "."}:
            raise ValueError("Choose a supported linework code delimiter.")
        if len(self.comment_escape) > 1:
            raise ValueError("Choose one field comment escape character.")
        if self.comment_escape == self.delimiter:
            object.__setattr__(self, "comment_escape", "")

    def to_dict(self) -> dict:
        output = asdict(self)
        output["palette"] = list(self.palette)
        return output

    @classmethod
    def from_dict(cls, data: dict) -> DraftStandards:
        values = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        values["codes"] = {_code(key): DraftCode(**item) for key, item in data.get("codes", {}).items()}
        values["description_keys"] = {_code(key): DescriptionKey(**item) for key, item in data.get("description_keys", {}).items()}
        return cls(**values)

    def catalog_codes(self) -> tuple[str, ...]:
        """Include literal description keys and stems of simple prefix patterns in the code chooser."""
        stems = (pattern.rstrip("*") for pattern in self.description_keys if re.fullmatch(r"[^*?\[\]]+\*?", pattern))
        return tuple(dict.fromkeys((*self.codes, *stems)))

    def description_key_for(self, code: str) -> DescriptionKey | None:
        token = _code(code)
        if token in self.description_keys:
            return self.description_keys[token]
        matches = (pattern for pattern in self.description_keys if fnmatchcase(token, pattern))
        pattern = max(matches, key=lambda value: sum(char not in "*?[]" for char in value), default="")
        return self.description_keys.get(pattern)

    def code_for(self, code: str) -> DraftCode:
        token = _code(code)
        item = self.codes.get(token)
        if item is None:
            numbered = self.codes.get(re.sub(r"\d+$", "", token))
            numbered_point = numbered is not None and numbered.geometry == "point" and token not in self.prefixes
            pattern = "" if numbered_point else _matching_prefix(token, self.prefixes)
            base = self.codes.get(pattern.rstrip("*")) if pattern else numbered
            layer = self.prefixes[pattern] if pattern else (base.layer if base else f"WYLAS-TOPO-{re.sub(r'[^A-Z0-9_-]', '_', token)}")
            if base is not None and layer == base.layer:
                item = replace(base, code=token)
            else:
                aci, rgb = _layer_color(layer, self.colors, base.color if base else 7)
                geometry = "line" if pattern else (base.geometry if base else "point")
                if base is None:
                    item = DraftCode(token, token, layer, aci, geometry, true_color=rgb)
                else:
                    item = replace(base, code=token, layer=layer, color=aci, geometry=geometry, true_color=rgb)

        key = self.description_key_for(token) if self.description_keys else None
        if key is None:
            return item
        values = dict(point_style=key.point_style or item.point_style,
                      point_label_style=key.point_label_style or item.point_label_style,
                      description_format=key.format or item.description_format)
        if key.layer:
            layer, aci, rgb = item.point_style_for_export()
            if key.layer.casefold() in self.colors or key.layer.casefold() != layer.casefold():
                aci, rgb = _layer_color(key.layer, self.colors, aci)
            values.update(point_layer=key.layer, point_color=aci, point_true_color=rgb)
        return replace(item, **values)

    def point_code_for(self, code: str) -> DraftCode | None:
        """Resolve a standalone point definition for a code with a point role."""
        item = self.code_for(code)
        if item.geometry == "point":
            return item
        if not item.also_point:
            return None
        layer, aci, rgb = item.point_style_for_export()
        return replace(item, name=item.point_name or item.name, layer=layer, color=aci, true_color=rgb,
                       geometry="point", category=item.point_category or item.category,
                       include_in_surface=item.point_include_in_surface)

    def control_commands(self, controls) -> list[tuple[str, list[str]]]:
        """Read configured control tokens and their adjacent or attached operands."""
        lookup = {**{key: key for key, token in self.controls.items() if token},
                  **{token: key for key, token in self.controls.items() if token}}
        heads = sorted((name for name, key in lookup.items() if key in CONTROL_ARGUMENTS), key=len, reverse=True)
        commands = []
        for token in controls:
            if token in lookup:
                commands.append((lookup[token], []))
            elif commands and commands[-1][0] in CONTROL_ARGUMENTS and _NUMBER.fullmatch(token):
                commands[-1][1].append(token)
            elif head := next((name for name in heads if token.startswith(name) and _NUMBER.fullmatch(token[len(name):])), ""):
                commands.append((lookup[head], [token[len(head):]]))
            else:
                commands.append((token, []))
        return commands

    def semantic_controls(self, controls) -> set[str]:
        return {key for key, _ in self.control_commands(controls)}

    def validate_assignment(self, assignment: DraftAssignment) -> None:
        definition = self.code_for(assignment.code)
        token = definition.code
        if token in self.controls.values():
            standalone = definition.geometry == "point" or (definition.also_point and assignment.point_only)
            if token not in self.catalog_codes() or not standalone or assignment.controls:
                raise ValueError(f"{token} is reserved for a linework control. Choose a distinct feature name.")
        if assignment.point_only:
            if self.point_code_for(token) is None:
                raise ValueError(f"{token} has no standalone point definition.")
            if assignment.controls:
                raise ValueError(f"{token} is recorded as a point and cannot carry linework controls.")
        commands = self.control_commands(assignment.controls)
        for index, (key, values) in enumerate(commands):
            if not self.controls.get(key):
                raise ValueError(f"Unknown linework control or unexpected operand: {key}.")
            if key == "RT" and not values and (index + 1 >= len(commands) or commands[index + 1][0] not in {"X", "RECT"}):
                raise ValueError(f"{self.controls[key]} requires a signed offset or a following extension or rectangle command.")
            if key in _REQUIRED_OPERANDS and not values and key != "RT":
                raise ValueError(f"{self.controls[key]} requires {CONTROL_ARGUMENTS[key].lower()}.")
            if key in {"H", "V", "CPN", "RPN", "RECT", "X"} and len(values) > 1:
                raise ValueError(f"{self.controls[key]} takes one value per command.")
            if key in {"CPN", "RPN"} and values and any(not value.isdecimal() or int(value) < 1 for value in values):
                raise ValueError(f"{self.controls[key]} requires a positive point number.")

    def assignment_tokens(self, assignment: DraftAssignment) -> list[str]:
        parts = [self.code_for(assignment.code).code]
        for key, operands in self.control_commands(assignment.controls):
            token = self.controls.get(key, key)
            parts.extend([token + operands[0], *operands[1:]] if operands else [token])
        return parts

    def field_description(self, shot: DraftShot, *, assignments=None) -> str:
        entries = shot.feature_assignments if assignments is None else assignments
        parts = [token for assignment in entries for token in self.assignment_tokens(assignment)]
        coded, note = self.delimiter.join(parts), shot.description.strip()
        if self.start_in_comment_mode and self.comment_escape:
            note = note.replace(self.comment_escape, " ")
            return f"{note}{self.comment_escape}{coded}"
        if (shot.assignments or not coded) and note and self.comment_escape:
            note = note.replace(self.comment_escape, " ")
            return f"{coded}{self.comment_escape}{note}"
        return f"{coded} {note}".strip()


def default_standards() -> DraftStandards:
    rows = (
        ("G", "Ground", "VS-NODE-GRND", 7, "point"),
        ("GND", "Ground", "VS-NODE-GRND", 7, "point"),
        ("GCP", "Ground control", "WYLAS-TOPO-GCP", 2, "point"),
        ("GB", "Grade break", "VS-FIGR-GB", 31, "line"),
        ("BOC", "Back of curb", "VS-FIGR-CURB", 7, "line"),
        ("FL", "Curb flowline", "VS-FIGR-CURB-FLOW-LINE", 155, "line"),
        ("EA", "Edge of asphalt", "VS-FIGR-PVMT-ASPH", 8, "line"),
        ("EC", "Edge of concrete", "VS-FIGR-PVMT-CONC", 8, "line"),
        ("EG", "Edge of gravel", "VS-FIGR-PVMT-GRVL", 44, "line"),
        ("BLD", "Building", "VS-FIGR-BLDG", 244, "line"),
        ("RW", "Retaining wall", "VU-FIGR-MISC", 31, "line"),
        ("FH", "Fire hydrant", "WYLAS-TOPO-HYDRANT", 1, "point"),
        ("PP", "Power pole", "WYLAS-TOPO-POWER-POLE", 2, "point"),
        ("LP", "Light pole", "WYLAS-TOPO-LIGHT-POLE", 2, "point"),
        ("LPA", "Light pole with arm", "WYLAS-TOPO-LIGHT-POLE", 2, "point"),
        ("VW", "Water valve", "WYLAS-TOPO-WATER-VALVE", 4, "point"),
        ("MW", "Water meter", "WYLAS-TOPO-WATER-METER", 4, "point"),
        ("MHSD", "Storm drain manhole", "WYLAS-TOPO-STORM-MANHOLE", 4, "point"),
        ("MHSS", "Sanitary sewer manhole", "WYLAS-TOPO-SEWER-MANHOLE", 3, "point"),
        ("SGN", "Sign", "WYLAS-TOPO-SIGN", 6, "point"),
        ("SPOT", "Spot elevation", "WYLAS-TOPO-SPOT-ELEVATION", 7, "point"),
    )
    return DraftStandards(codes={row[0]: DraftCode(*row) for row in rows})


def standards_for(project: Project) -> DraftStandards:
    saved = project.settings.get("draft_standards")
    defaults = default_standards()
    if saved is None:
        return defaults
    standards = DraftStandards.from_dict(saved)
    if "GCP" not in standards.codes:
        return replace(standards, codes={**standards.codes, "GCP": defaults.codes["GCP"]})
    if standards.codes["GCP"].geometry != "point":
        return replace(standards, codes={**standards.codes, "GCP": replace(standards.codes["GCP"], geometry="point")})
    return standards


def _matching_prefix(code: str, prefixes: dict[str, str]) -> str:
    matches = (pattern for pattern in prefixes if fnmatchcase(code, pattern))
    return max(matches, key=lambda pattern: (len(pattern.rstrip("*")), "*" not in pattern), default="")


def _layer_color(layer: str, colors: dict[str, dict], fallback: int = 7) -> tuple[int, int | None]:
    data = colors.get(layer.casefold(), {})
    return int(data.get("color", fallback)), data.get("true_color")


def _fxl_color(text) -> tuple[int, int | None] | None:
    text = str(text or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}|[0-9a-fA-F]{8}", text) or text.upper() == "FE000000":
        return None
    rgb = int(text, 16) & 0xFFFFFF
    if rgb == 0xFFFFFF:
        return 7, None
    target = int2rgb(rgb)
    aci = min(range(1, 256), key=lambda index: sum((a - b) ** 2 for a, b in zip(int2rgb(DXF_DEFAULT_COLORS[index]), target)))
    return aci, rgb


def _xml(path: Path | str, expected: str) -> ET.Element:
    result = ET.parse(path).getroot()
    if expected not in (result.tag.split("}")[-1], result.get("className")):
        raise ValueError(f"Unexpected survey standards file type: {Path(path).name}")
    return result


def _fxl_definitions(root, codes: dict[str, DraftCode], controls: dict[str, str], colors: dict[str, dict]):
    definitions = root.find("{*}FeatureDefinitions")
    if definitions is None:
        raise ValueError("The FXL contains no feature definitions.")
    for node in root.findall(".//{*}LayerDefinition"):
        layer = node.findtext("{*}Name", "").strip()
        color = _fxl_color(node.findtext("{*}Color"))
        if layer and color:
            colors.setdefault(layer.casefold(), dict(color=color[0], true_color=color[1]))
    for node in root.findall(".//{*}ControlCodeDefinition"):
        key, token = _FXL_CONTROLS.get(node.get("Type")), node.get("Code", "")
        if key and token:
            controls[key] = _code(token)
    records = {}
    for node in definitions:
        geometry = {"PointFeatureDefinition": "point", "LineFeatureDefinition": "line",
                    "PolygonFeatureDefinition": "area"}.get(node.tag.split("}")[-1])
        if geometry and node.get("Code") and node.get("Layer"):
            records.setdefault(_code(node.get("Code")), {})[geometry] = node
    for token, record in records.items():
        geometry = next(key for key in ("line", "area", "point") if key in record)
        node, point = record[geometry], record.get("point")
        layer = node.get("Layer")
        point_layer = point.get("Layer") if geometry != "point" and point is not None else node.get("PointLayer", "")
        color, rgb = _fxl_color(node.get("Color")) or _layer_color(layer, colors, codes[token].color if token in codes else 7)
        point_style = _fxl_color(point.get("Color")) if point is not None and geometry != "point" else None
        point_color, point_rgb = point_style or (_layer_color(point_layer, colors, color) if point_layer else (None, None))
        dual = geometry != "point" and point is not None
        codes[token] = DraftCode(token, node.get("Name", token), layer, color, geometry, rgb, point_layer,
                                 point_color, point_rgb, node.get("LineStyleName", node.get("FieldLineStyle", "")),
                                 node.get("PointLabelStyle", ""), _surface_flag(node.get("IncludeInSurface")),
                                 point_label_style=(point if point is not None else node).get("PointLabelStyle", ""),
                                 also_point=dual, point_name=point.get("Name", "") if dual else "",
                                 point_include_in_surface=_surface_flag(point.get("IncludeInSurface")) if dual else None,
                                 category=node.get("Category", ""), point_category=point.get("Category", "") if dual else "")


def _surface_flag(text):
    value = str(text or "").strip().casefold()
    return {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}.get(value)


_TBC_CONTROL_NAMES = {
    "beginline": "B", "startline": "B", "continueline": "C", "endline": "E", "closeline": "CLS", "closefigure": "CLS",
    "beginarc": "PC", "startarc": "PC", "pointonarc": "OC", "pointoncurve": "OC", "endarc": "PT",
    "connecttopointnumber": "CPN",
}
_TBC_CONTROL_ACTIONS = (("starts a new line joining", "B"), ("continues a line joining", "C"),
                        ("ends the line joining", "E"), ("closes the line joining", "CLS"))


def _column_key(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _tbc_color(value):
    if re.fullmatch(r"-?[0-9]{7,10}", value):
        number = int(value)
        if -(1 << 31) <= number < 1 << 32:
            value = f"{number & 0xFFFFFFFF:08X}"
    return _fxl_color(value)


def _tbc_layer(layer, token, existing):
    # The generic TBC export commonly uses the code as a placeholder layer.
    if layer.casefold() == token.casefold() and existing and existing != "0":
        return existing
    return layer or existing or "0"


def _read_code_table_text(path: Path, *, allow_windows_encoding=False) -> str:
    data = path.read_bytes()
    utf16 = data.startswith((BOM_UTF16_LE, BOM_UTF16_BE))
    try:
        return data.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeError as error:
        if allow_windows_encoding and not utf16:
            try:
                return data.decode("cp1252")
            except UnicodeError:
                pass
        raise ValueError(f"Save {path.name} as UTF-8 or UTF-16 text and import it again.") from error


def _tbc_definitions(path, codes, controls, colors):
    text = _read_code_table_text(Path(path), allow_windows_encoding=True)
    rows = csv.reader(StringIO(text), strict=True)
    records = {}
    columns = ()
    geometry = None
    try:
        for row in rows:
            cells = [value.strip() for value in row]
            if not any(cells):
                continue
            if tuple(map(_column_key, cells[:2])) == ("name", "code"):
                columns = tuple(map(_column_key, cells))
                if "action" in columns:
                    geometry = "control"
                elif "featurelayer" not in columns:
                    geometry = None
                elif "fillcolor" in columns:
                    geometry = "area"
                elif "linestyle" in columns and "blockname" not in columns:
                    geometry = "line"
                else:
                    geometry = "point"
                continue
            if not geometry:
                continue
            values = dict(zip(columns, cells))
            value = values.get("code", "")
            if not value:
                continue
            if geometry == "control":
                action = values.get("action", "").casefold()
                key = _TBC_CONTROL_NAMES.get(_column_key(values.get("name", "")))
                key = key or next((meaning for prefix, meaning in _TBC_CONTROL_ACTIONS if action.startswith(prefix)), None)
                if key:
                    controls[key] = _code(value)
            else:
                records.setdefault(_code(value), {})[geometry] = values
    except (csv.Error, ValueError) as error:
        raise ValueError(f"Could not read TBC feature code row {rows.line_num}. {error}") from error
    if not records:
        raise ValueError("The table contains no TBC feature definitions. Export the Name, Code and Feature Layer columns.")

    for token, record in records.items():
        geometry = next(kind for kind in ("line", "area", "point") if kind in record)
        node, point = record[geometry], record.get("point")
        old = codes.get(token)
        layer = _tbc_layer(node.get("featurelayer", ""), token, old.layer if old else "")
        dual = geometry != "point" and point is not None
        previous_point_layer = old.point_layer if old else ""
        point_layer = ""
        point_color, point_rgb = None, None
        if geometry != "point" and (dual or node.get("pointlayer") or previous_point_layer):
            point_node_layer = point.get("featurelayer", "") if dual else node.get("pointlayer", "")
            point_layer = _tbc_layer(point_node_layer, token, previous_point_layer or layer)
            point_style = _tbc_color(point.get("color", "")) if dual else None
            point_fallback = old.point_color if old and old.point_color is not None else (old.color if old else 7)
            point_color, point_rgb = point_style or _layer_color(point_layer, colors, point_fallback)
        color_key = {"point": "color", "line": "linecolor", "area": "bordercolor"}[geometry]
        color, rgb = _tbc_color(node.get(color_key, "")) or _layer_color(layer, colors, old.color if old else 7)
        point_label = (point or node).get("labelstyle", "") or node.get("pointlabelstyle", "")
        codes[token] = DraftCode(token, node.get("name") or token, layer, color, geometry, rgb, point_layer,
                                 point_color, point_rgb, node.get("blockname") or node.get("linestyle", ""),
                                 old.point_style if old else "", _surface_flag(node.get("includeinsurface")),
                                 point_label_style=point_label or (old.point_label_style if old else ""),
                                 description_format=old.description_format if old else "", also_point=dual,
                                 point_name=point.get("name", "") if dual else "",
                                 point_include_in_surface=_surface_flag(point.get("includeinsurface")) if dual else None,
                                 category=node.get("category", ""), point_category=point.get("category", "") if dual else "")


def read_feature_code_table(path, *, base=None) -> DraftStandards:
    """Read a Trimble Business Center feature-definition CSV with repeated sections."""
    return read_standards(tbc=path, base=base)


_DESCRIPTION_KEY_HEADERS = {
    "code": ("code", "descriptionkeycode", "desckeycode"),
    "point_style": ("pointstyle", "style"),
    "point_label_style": ("pointlabelstyle", "labelstyle", "pointlabel"),
    "format": ("format", "descriptionformat", "fulldescriptionformat"),
    "layer": ("layer", "pointlayer"),
}
_CHECKED_CELL = re.compile(r"^(?:[☑☒✓✔]|\[[xX]\])\s*")
_UNCHECKED_CELL = re.compile(r"^(?:☐|\[ \])\s*")


def read_description_keys(text, *, base, source="Civil 3D clipboard") -> DraftStandards:
    """Read a Civil 3D DescKey Editor clipboard table or its saved CSV/TSV form."""
    text = text.lstrip("\ufeff")
    header_line = next((line for line in text.splitlines() if line.strip()), "")
    rows = csv.reader(StringIO(text), delimiter="\t" if "\t" in header_line else ",", strict=True)
    keys = {}
    try:
        header = next((row for row in rows if any(value.strip() for value in row)), ())
        headings = {re.sub(r"[^a-z0-9]", "", value.casefold()): index for index, value in enumerate(header)}
        columns = {field: next((headings[alias] for alias in aliases if alias in headings), None)
                   for field, aliases in _DESCRIPTION_KEY_HEADERS.items()}
        if columns["code"] is None or all(columns[field] is None for field in columns if field != "code"):
            raise ValueError("Include the Code column and a Style, Point Label Style, Format, or Layer column in the description key table.")

        for row in rows:
            if not any(value.strip() for value in row):
                continue
            code_column = columns["code"]
            try:
                pattern = _code(row[code_column] if code_column < len(row) else "")
                values = {}
                for field, index in columns.items():
                    if field == "code" or index is None or index >= len(row):
                        continue
                    value = row[index].strip()
                    if field != "format":
                        value = "" if _UNCHECKED_CELL.match(value) else _CHECKED_CELL.sub("", value, count=1)
                        if value.casefold() in {"<none>", "(none)"}:
                            value = ""
                    values[field] = value
                keys[pattern] = DescriptionKey(**values)
            except ValueError as error:
                raise ValueError(f"Description key row {rows.line_num}. {error}") from error
    except csv.Error as error:
        raise ValueError(f"Could not read description key row {rows.line_num}. {error}") from error
    if not keys:
        raise ValueError("The table contains no description keys.")
    return replace(base, description_keys={**base.description_keys, **keys}, sources={**base.sources, "description_keys": source})


def read_description_key_file(path, *, base) -> DraftStandards:
    """Read a saved Civil 3D clipboard table in UTF-8 or BOM-tagged UTF-16."""
    path = Path(path)
    return read_description_keys(_read_code_table_text(path), base=base, source=path.name)


def read_survey_code_table(path, *, base=None) -> DraftStandards:
    """Read a Trimble feature table or a Civil 3D description-key table."""
    path = Path(path)
    text = _read_code_table_text(path, allow_windows_encoding=True)
    header_line = next((line for line in text.splitlines() if line.strip()), "")
    rows = csv.reader(StringIO(text), delimiter="\t" if "\t" in header_line else ",", strict=True)
    try:
        headings = next((tuple(map(_column_key, row)) for row in rows if any(value.strip() for value in row)), ())
    except csv.Error as error:
        raise ValueError(f"Could not read survey code table header at row {rows.line_num}. {error}") from error
    if headings[:2] == ("name", "code") and ("featurelayer" in headings or "action" in headings):
        return read_feature_code_table(path, base=base)
    return read_description_keys(text, base=base or default_standards(), source=path.name)


def read_standards(*, fxl=None, tbc=None, fdb=None, f2f=None, dxf=None, base: DraftStandards | None = None) -> DraftStandards:
    """Import optional Trimble/Civil files into a portable code/color configuration."""
    base = base or default_standards()
    codes, controls, prefixes, colors, sources = map(dict, (base.codes, base.controls, base.prefixes, base.colors, base.sources))
    delimiter, auto_begin = base.delimiter, base.auto_begin
    comment_escape, start_in_comment_mode = base.comment_escape, base.start_in_comment_mode
    if tbc:
        _tbc_definitions(tbc, codes, controls, colors)
        sources["tbc"] = Path(tbc).name
    if fxl:
        _fxl_definitions(_xml(fxl, "FeatureCodingDefinitions"), codes, controls, colors)
        sources["fxl"] = Path(fxl).name
    if fdb:
        root = _xml(fdb, "AeccSvFigurePrefixMemDb")
        for node in root.findall(".//{*}Record"):
            pattern = node.findtext("{*}kName", "").strip().upper()
            layer = node.findtext("{*}kLayer", "").strip()
            if pattern and layer:
                if not is_valid_layer_name(layer):
                    raise ValueError(f"Invalid Civil figure layer: {layer!r}")
                prefixes[pattern] = layer
        for pattern in prefixes:
            code = pattern.rstrip("*")
            if not set(code).intersection("*?[]") and code not in codes:
                codes[code] = DraftCode(code, code, prefixes[pattern])
        sources["fdb"] = Path(fdb).name
    if f2f:
        root = _xml(f2f, "AeccSvLwCodeDefinitionF2F_XDef")
        record = root.find(".//{*}Record")
        if record is None:
            raise ValueError("The Civil linework code file contains no definition.")
        for tag, key in _F2F_CONTROLS.items():
            token = record.findtext(f"{{*}}{tag}")
            if token and token.strip():
                controls[key] = _code(token)
            elif token is not None and key in EXTRA_CONTROL_KEYS:
                controls[key] = ""
        delimiter = record.findtext("{*}kDelimiter", delimiter)
        # Older WYLASKeys exports could replace a space with XML indentation.
        if delimiter != "\t" and not delimiter.strip():
            delimiter = " "
        comment_escape = record.findtext("{*}kFieldCodeEsc", comment_escape)
        start_in_comment_mode = (record.findtext("{*}kStartInCommentMode", str(int(start_in_comment_mode)))
                                 .strip().lower() in {"1", "true"})
        auto_begin = record.findtext("{*}kAllowAutoBegin", str(int(auto_begin))).strip().lower() in {"1", "true"}
        sources["f2f"] = Path(f2f).name
    if dxf:
        from geo_io import read_cad_standard

        layers, _ = read_cad_standard(dxf)
        for layer, data in layers.items():
            colors[layer.casefold()] = {"color": data["color"], "true_color": data.get("true_color"), "cad": True}
        sources["dxf"] = Path(dxf).name
    for code, item in codes.items():
        pattern = _matching_prefix(code, prefixes) if item.geometry != "point" else ""
        layer = prefixes.get(pattern, item.layer)
        preferred = colors.get(layer.casefold(), {})
        aci, rgb = ((item.color, item.true_color) if layer == item.layer and not preferred.get("cad")
                    else _layer_color(layer, colors, item.color))
        if item.point_layer and item.point_color is not None and not colors.get(item.point_layer.casefold(), {}).get("cad"):
            point_aci, point_rgb = item.point_color, item.point_true_color
        else:
            point_aci, point_rgb = (_layer_color(item.point_layer, colors, aci) if item.point_layer else (None, None))
        codes[code] = replace(item, layer=layer, color=aci, true_color=rgb,
                              point_color=point_aci, point_true_color=point_rgb)
    return replace(base, codes=codes, controls=controls, prefixes=prefixes, colors=colors, auto_begin=auto_begin,
                   delimiter=delimiter, sources=sources, comment_escape=comment_escape, start_in_comment_mode=start_in_comment_mode)


def _shot_xyz(shot: DraftShot) -> np.ndarray:
    point = np.asarray(shot.xyz, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"Draft shot {shot.point_number} is missing a finite XYZ coordinate.")
    return point


def draft_shot_rows(project: Project, frame):
    """Return validated, transformed survey shots in recording order."""
    if not project.draft_shots:
        return []
    numbers = [shot.point_number for shot in project.draft_shots]
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("Draft point numbers must be unique positive integers.")
    points = frame.to_output([_shot_xyz(shot) for shot in project.draft_shots])
    return list(zip(project.draft_shots, points, strict=True))


def _manual_shot(shot: DraftShot) -> bool:
    source = shot.provenance
    if isinstance(source, dict):
        source = next((source[key] for key in ("tool", "type", "method") if source.get(key)), "")
    return str(source).casefold() in {"polyline", "pl"}


def _curve_positions(observed, frame):
    work = frame.project_to_metric(observed) if frame is not None else observed
    if len(work) == 3:
        from cad_drafting import arc_through

        try:
            curved = np.asarray(arc_through(*work), dtype=float)
        except ValueError:
            return observed
        if frame is not None:
            curved = frame.from_metric(curved)
        if not np.isfinite(curved).all():
            return observed
        middle = 1 + np.argmin(np.linalg.norm(curved[1:-1] - observed[1], axis=1))
        curved[[0, middle, -1]] = observed
        return curved

    # A longer PC–PT run retains each measured vertex with a chord-length fitted preview.
    from scipy.interpolate import CubicSpline

    distances = np.linalg.norm(np.diff(work, axis=0), axis=1)
    if np.any(distances <= 1e-8):
        return observed
    knots = np.r_[0., np.cumsum(distances)]
    fit = CubicSpline(knots, work, axis=0, bc_type="natural")
    count = np.clip(np.ceil(distances / .15), 4, 64).astype(int)
    samples = np.concatenate([np.linspace(knots[i], knots[i + 1], n, endpoint=False) for i, n in enumerate(count)])
    curved = fit(np.r_[samples, knots[-1]])
    if frame is not None:
        curved = frame.from_metric(curved)
    curved[np.r_[0, np.cumsum(count)]] = observed
    return curved if np.isfinite(curved).all() else observed


def _figure_curve_runs(controls):
    """Find explicit PC/PT spans and arcs bounded by the neighbors of an OC run."""
    index = 0
    while index + 2 < len(controls):
        if "PC" in controls[index]:
            end = next((i for i in range(index + 1, len(controls)) if {"PC", "PT"} & controls[i]), None)
            endpoint = end if end is not None and "PT" in controls[end] else index + 2
            if index + 2 <= endpoint < len(controls) and (end is None or endpoint <= end):
                yield index, endpoint, False
                index = endpoint
                continue
        elif ("OC" not in controls[index] and "OC" in controls[index + 1]
              and not {"PC", "PT"} & controls[index + 1]):
            endpoint = index + 2
            while endpoint < len(controls) and "OC" in controls[endpoint] and not {"PC", "PT"} & controls[endpoint]:
                endpoint += 1
            if endpoint < len(controls):
                yield index, endpoint, True
                index = endpoint
                continue
        index += 1


def _figure_positions(shots: list[DraftShot], standards: DraftStandards, frame=None, *, assignments=None) -> list[list[float]]:
    values = np.asarray([_shot_xyz(shot) for shot in shots])
    entries = [shot.controls for shot in shots] if assignments is None else [item.controls for item in assignments]
    controls = [standards.semantic_controls(tokens) for tokens in entries]
    points = []
    index = 0
    for begin, end, _ in _figure_curve_runs(controls):
        points.extend(values[index:begin].tolist())
        points.extend(_curve_positions(values[begin:end + 1], frame)[:-1].tolist())
        index = end
    points.extend(values[index:].tolist())
    return points


def _figure_state(ordered_shots, standards):
    active = {}
    completed = []
    connections = []
    lookup = {shot.point_number: shot for shot in ordered_shots}

    def finish(key, closed=False, *, separator=None):
        records = active.pop(key, ())
        if records:
            completed.append((key, records, closed, separator))

    for shot in ordered_shots:
        if _manual_shot(shot):
            continue
        for assignment in shot.feature_assignments:
            code = assignment.code
            if assignment.point_only or standards.code_for(code).geometry == "point":
                continue
            commands = standards.control_commands(assignment.controls)
            flags = {key for key, _ in commands}
            if "CIR" in flags:
                # A Civil circle closes the previous line at its last observed point.
                finish(code, separator=shot.id)
                continue
            for key, values in commands:
                if key == "CPN" and values and values[0].isdecimal():
                    target = lookup.get(int(values[0]))
                    if target is not None and target.id != shot.id:
                        connections.append((code, shot, target))
            if "CPN" in flags and not flags.intersection(CONTROL_KEYS):
                continue  # A connection by itself is a separate figure.
            if "B" in flags:
                finish(code, separator=shot.id)
                active[code] = []
            if code not in active and standards.auto_begin:
                active[code] = []
            if code in active:
                active[code].append((shot, assignment))
            if flags.intersection({"E", "CLS"}):
                finish(code, "CLS" in flags)
    return completed, active, connections


def active_figure_codes(shots, standards: DraftStandards) -> tuple[str, ...]:
    """Return active names, including a figure with only its first shot."""
    return tuple(_figure_state(shots, standards)[1])


def end_active_figure(shots, standards: DraftStandards, code: str) -> tuple[list[DraftShot], int]:
    """End a figure at its last recorded vertex and return the shots and edited point number."""
    recorded = list(shots)
    code = _code(code)
    members = _figure_state(recorded, standards)[1].get(code)
    if not members:
        raise ValueError(f"{code} has no active figure to end.")

    shot, assignment = members[-1]
    controls = (*assignment.controls, standards.controls["E"])
    index = next(index for index in reversed(range(len(recorded))) if recorded[index] is shot)
    if shot.assignments:
        ended = replace(assignment, controls=controls)
        recorded[index] = replace(shot, assignments=[ended if item is assignment else item for item in shot.assignments])
    else:
        recorded[index] = replace(shot, controls=list(controls))
    return recorded, shot.point_number


def linework_from_shots(ordered_shots, standards: DraftStandards, frame=None) -> list[Feature]:
    """Build independent named figures and explicit connections in shot order."""
    completed, active, connections = _figure_state(tuple(ordered_shots), standards)
    completed.extend((name, members, False, None) for name, members in active.items())
    features = []
    for code, members, closed, _ in completed:
        if len(members) < 2:
            continue
        shots, assignments = zip(*members, strict=True)
        points = _figure_positions(shots, standards, frame, assignments=assignments)
        points = [point for i, point in enumerate(points) if i == 0 or point != points[i - 1]]
        if len(points) < 2:
            continue
        if closed and len(points) >= 3 and points[0] != points[-1]:
            points.append(points[0].copy())
        ident = f"topo-{shots[0].id}"
        if shots[0].assignments:
            ident = f"{ident}-{code}"
        features.append(Feature(kind="Draft linework", xyz=points, source="TOPO shots", status="Accepted", locked=True,
                                id=ident, draft_code=code, draft_shot_ids=[shot.id for shot in shots]))
    for code, shot, target in connections:
        # CPN references known point numbers. Preserve outside references in PNEZD for Civil.
        points = [_shot_xyz(shot).tolist(), _shot_xyz(target).tolist()]
        if points[0] == points[1]:
            continue
        features.append(Feature(kind="Draft linework", xyz=points, source="TOPO shots", status="Accepted", locked=True,
                                id=f"topo-connect-{shot.id}-{code}-{target.point_number}", draft_code=code,
                                draft_shot_ids=[shot.id, target.id]))
    return list({item.id: item for item in features}.values())


def remove_figure_assignments(shots, selected, standards: DraftStandards) -> list[DraftShot]:
    """Delete selected figure memberships without deleting other codes on a shared shot."""
    removed = set()
    legacy = {}
    connections = {}
    manual = set()
    for feature in selected:
        if feature.id.startswith("topo-connect-") and feature.draft_shot_ids:
            key = feature.draft_shot_ids[0], feature.draft_code
            connections.setdefault(key, set()).add(feature.id.rsplit("-", 1)[-1])
        elif feature.source == "TOPO shots":
            removed.update((point, feature.draft_code) for point in feature.draft_shot_ids)
            legacy[feature.id] = feature.draft_code
        else:
            manual.add(feature.id)

    kept = []
    for shot in shots:
        if shot.feature_id in manual:
            continue
        previous = shot.feature_assignments
        assignments = []
        for assignment in previous:
            key = shot.id, assignment.code
            if assignment.point_only:
                assignments.append(assignment)
                continue
            if key in removed or legacy.get(shot.feature_id) == assignment.code:
                continue
            if key not in connections:
                assignments.append(assignment)
                continue
            kept_controls = []
            for semantic, operands in standards.control_commands(assignment.controls):
                if semantic == "CPN" and operands and operands[0].isdecimal() and str(int(operands[0])) in connections[key]:
                    continue
                kept_controls.extend([standards.controls.get(semantic, semantic), *operands])
            if kept_controls:
                assignments.append(replace(assignment, controls=kept_controls))
        if tuple(assignments) == previous:
            kept.append(shot)
        elif assignments:
            kept.append(replace(shot, assignments=assignments, feature_id=""))
    return kept


def _inferred_curve_controls(shots, standards, frame):
    completed, active, _ = _figure_state(shots, standards)
    figures = completed + [(code, members, False, None) for code, members in active.items()]
    inferred = {}
    for code, members, _, _ in figures:
        controls = [standards.semantic_controls(assignment.controls) for _, assignment in members]
        for start, end, implicit in _figure_curve_runs(controls):
            if implicit:
                points = np.asarray([_shot_xyz(shot) for shot, _ in members[start:end + 1]])
                if len(_curve_positions(points, frame)) > len(points):
                    inferred.setdefault((members[start][0].id, code), set()).add("PC")
                    inferred.setdefault((members[end][0].id, code), set()).add("PT")
    return inferred


def write_pnezd(path: Path | str, project: Project, *, header: bool = False, figure_numbers=None) -> dict:
    """Write Civil 3D-ready Point, Northing, Easting, Elevation, Description CSV."""
    from geo_io import CoordinateFrame
    from survey_numbering import MAX_POINT_NUMBER, _positive_integer
    from survey_point_edits import plan_project_figure_numbers

    if not project.draft_shots:
        raise ValueError("Accept at least one TOPO shot before exporting PNEZD.")
    shots, _, changes = plan_project_figure_numbers(project) if figure_numbers is None else figure_numbers
    point_numbers = [shot.point_number for shot in shots]
    if any(not _positive_integer(number) or number > MAX_POINT_NUMBER for number in point_numbers):
        raise ValueError(f"PNEZD requires whole point numbers from 1 to {MAX_POINT_NUMBER:,}.")
    if len(set(point_numbers)) != len(point_numbers):
        raise ValueError("Repair duplicate point numbers before exporting PNEZD.")
    frame, standards = CoordinateFrame(project), standards_for(project)
    rows = draft_shot_rows(replace(project, draft_shots=shots), frame)
    curve_controls = _inferred_curve_controls(shots, standards, frame)
    path = Path(path)
    with TemporaryDirectory(prefix=".wylas-pnezd-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            if header:
                writer.writerow(("Point", "Northing", "Easting", "Elevation", "Description"))
            for shot, (easting, northing, z) in rows:
                entries = []
                for assignment in shot.feature_assignments:
                    roles = curve_controls.get((shot.id, assignment.code))
                    if not roles:
                        entries.append(assignment)
                        continue
                    roles = roles - standards.semantic_controls(assignment.controls)
                    before = (standards.controls["PT"],) if "PT" in roles else ()
                    after = (standards.controls["PC"],) if "PC" in roles else ()
                    entries.append(replace(assignment, controls=(*before, *assignment.controls, *after)))
                writer.writerow((shot.point_number, float(northing), float(easting), float(z),
                                 standards.field_description(shot, assignments=entries)))
        temporary.replace(path)
    return {"point_count": len(rows), "entity_count": len(rows),
            "point_number_changes": [{"from": change.before, "to": change.after} for change in changes]}
