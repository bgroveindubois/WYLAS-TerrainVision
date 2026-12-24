"""Read portable WYLASKEYS exports and collect client feature mapping hints."""

import csv
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path, PureWindowsPath
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from ezdxf.lldxf.validator import is_valid_layer_name

from topo_standards import (
    DescriptionKey, DraftCode, DraftStandards, _FXL_CONTROLS, _code, _layer_color, _read_code_table_text,
    default_standards, read_description_keys, read_standards,
)


_ATTACHMENTS = {
    "figure_prefixes": (".fdb_xdef", "AeccSvFigurePrefixMemDb"),
    "linework_controls": (".f2f_xdef", "AeccSvLwCodeDefinitionF2F_XDef"),
    "description_table": (".csv", ""),
}
_DESCRIPTION_FIELDS = ("set", "pattern", "layer", "point_style", "point_label_style", "format",
                       "apply_layer", "apply_point_style", "apply_point_label_style",
                       "scale_parameter", "fixed_scale", "scale_xy", "scale_z", "drawing_scale",
                       "rotation_parameter", "fixed_rotation", "clockwise",
                       "label_rotation_parameter", "fixed_label_rotation",
                       "use_scale_parameter", "use_fixed_scale", "use_rotation_parameter",
                       "use_fixed_rotation", "use_label_rotation_parameter", "use_fixed_label_rotation")
_FIGURE_FIELDS = ("database", "pattern", "layer", "style", "site", "breakline", "lot_line")


@dataclass(frozen=True)
class CivilKeymap:
    standards: DraftStandards
    diagnostics: tuple[str, ...]
    metadata: dict


def export_wylaskeys_lisp(destination: Path | str) -> Path:
    """Export the packaged reader command for APPLOAD in Civil 3D."""
    target = Path(destination).with_suffix(".lsp")
    copyfile(Path(__file__).resolve().parent / "resources" / "WYLASKeys.lsp", target)
    return target


def _fields(values, labels):
    if len(values) > len(labels) or len(values) < 2:
        raise ValueError("Unexpected fields")
    return dict(zip(labels, values))


def _enabled(value):
    return str(value).strip().casefold() not in {"", "0", "false", ":vlax-false", "nil"}


def _numeric(value, default):
    return int(value) if value else default


def _layer(record):
    if len(record) != 7 or not is_valid_layer_name(record[0]) or not record[0].strip():
        raise ValueError("Invalid layer record")
    name, color, rgb, weight, linetype, flags, plot = record
    aci, layer_flags, true_color = _numeric(color, 7), _numeric(flags, 0), _numeric(rgb, None)
    if not 1 <= abs(aci) <= 255 or (true_color is not None and not 0 <= true_color <= 0xffffff):
        raise ValueError("Invalid layer color")
    return name, dict(color=abs(aci), true_color=true_color, linetype=linetype or "Continuous",
                      lineweight=_numeric(weight, -3), flags=layer_flags, off=aci < 0,
                      frozen=bool(layer_flags & 1), locked=bool(layer_flags & 4), plot=plot != "0")


def _read_keymap_rows(path):
    reader = csv.reader(StringIO(_read_code_table_text(path, allow_windows_encoding=True)), strict=True)
    try:
        rows = [(reader.line_num, row) for row in reader if any(row)]
    except csv.Error as error:
        raise ValueError(f"{path.name}, line {reader.line_num}. {error}") from error
    if not rows or rows[0][1] != ["WYLAS-KEYMAP", "1"]:
        raise ValueError(f"{path.name} requires a WYLASKEYS export in format 1.")
    if rows[-1][1] != ["END"]:
        raise ValueError(f"{path.name} is incomplete. Export the drawing again.")
    return rows[1:-1]


def _attachment_root(name, text, expected):
    if re.search(r"<!DOCTYPE", text, re.IGNORECASE):
        raise ValueError(f"{name} contains an XML doctype.")
    try:
        root = ET.fromstring(text.lstrip("\ufeff"))
    except ET.ParseError as error:
        raise ValueError(f"Could not read the embedded {name}. {error}") from error
    if root.get("className") != expected:
        raise ValueError(f"{name} is not a supported {expected} export.")
    return root


def _with_attachments(standards, attachments):
    native = {}
    filenames = {}
    figure_records, control_records = [], []
    with TemporaryDirectory(prefix="wylas-civil-") as directory:
        for role, (name, text) in attachments.items():
            suffix, expected = _ATTACHMENTS[role]
            if role == "description_table":
                standards = read_description_keys(text, base=standards, source=name)
                continue
            root = _attachment_root(name, text, expected)
            path = Path(directory) / f"native{suffix}"
            path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
            nodes = [{field.tag.rsplit("}", 1)[-1]: field.text or "" for field in node} for node in root.findall(".//{*}Record")]
            if role == "figure_prefixes":
                native["fdb"] = path
                filenames["fdb"] = name
                figure_records = [
                    dict(database=name, pattern=row.get("kName", ""), layer=row.get("kLayer", ""),
                         style=row.get("kStyle", ""), site=row.get("kSite", ""),
                         breakline=_enabled(row.get("kBreakline", "")), lot_line=_enabled(row.get("kLotLine", "")))
                    for row in nodes
                ]
            else:
                native["f2f"] = path
                filenames["f2f"] = name
                control_records = nodes
        if native:
            standards = read_standards(base=standards, **native)
            standards = replace(standards, sources={**standards.sources, **filenames})
    return standards, figure_records, control_records


def _simple_stem(pattern):
    return pattern.rstrip("*") if re.fullmatch(r"[^*?[\]]+\*?", pattern) else ""


def _with_description_codes(standards):
    codes = dict(standards.codes)
    for pattern, key in standards.description_keys.items():
        if not (code := _simple_stem(pattern)):
            continue
        existing = codes.get(code)
        layer = key.layer or (existing.point_layer or existing.layer if existing else "WYLAS-TOPO-POINTS")
        aci, rgb = _layer_color(layer, standards.colors, existing.color if existing else 7)
        if existing is None:
            codes[code] = DraftCode(code, code, layer, aci, "point", rgb, point_style=key.point_style,
                                    point_label_style=key.point_label_style, description_format=key.format)
        elif existing.geometry != "point" and key.layer:
            codes[code] = replace(existing, point_layer=layer, point_color=aci, point_true_color=rgb)
    return replace(standards, codes=codes)


def read_civil_keymap(path: Path | str, *, base: DraftStandards | None = None) -> CivilKeymap:
    """Merge drawing keys and survey metadata from one self-contained WYLASKEYS file."""
    path = Path(path)
    base = base or default_standards()
    keys, prefix_layers, layers, attachments = {}, {}, {}, {}
    diagnostics = []
    metadata = dict(drawing="", acad_version="", description_keys=[], figure_prefixes=[], linework_controls=[],
                    drawing_layers=layers, attachments={})
    for line, (kind, *values) in _read_keymap_rows(path):
        try:
            if kind == "DRAWING" and len(values) == 2:
                metadata["drawing"], metadata["acad_version"] = values
            elif kind == "DIAGNOSTIC" and len(values) == 1:
                diagnostics.append(values[0])
            elif kind == "LAYER":
                name, data = _layer(values)
                layers[name] = data
            elif kind == "DESCRIPTION":
                entry = _fields(values, _DESCRIPTION_FIELDS)
                pattern = _code(entry["pattern"])
                metadata["description_keys"].append(entry)

                def applied(field, flag):
                    return entry.get(field, "") if flag not in entry or _enabled(entry[flag]) else ""

                key = DescriptionKey(applied("layer", "apply_layer"), applied("point_style", "apply_point_style"),
                                     applied("point_label_style", "apply_point_label_style"), entry.get("format", ""))
                if pattern not in keys:
                    keys[pattern] = key
                elif key != keys[pattern]:
                    diagnostics.append(f"Description key {pattern} differs between sets. Review the first exported rule.")
            elif kind == "FIGURE":
                entry = _fields(values, _FIGURE_FIELDS)
                pattern, layer = _code(entry["pattern"]), entry.get("layer", "")
                if layer and not is_valid_layer_name(layer):
                    raise ValueError(f"Invalid figure layer {layer!r}")
                if layer:
                    prefix_layers[pattern] = layer
                metadata["figure_prefixes"].append({**entry, "breakline": _enabled(entry.get("breakline", "")),
                                                     "lot_line": _enabled(entry.get("lot_line", ""))})
            elif kind == "ATTACHMENT" and len(values) == 3 and values[0] in _ATTACHMENTS:
                role, name, payload = values
                name = PureWindowsPath(name).name
                if (not name or name in {".", ".."} or role in attachments or
                        (role != "description_table" and Path(name).suffix.lower() != _ATTACHMENTS[role][0])):
                    raise ValueError("Invalid or repeated attachment")
                attachments[role] = name, payload
                metadata["attachments"][role] = name
            else:
                raise ValueError(f"Unexpected {kind!r} record")
        except ValueError as error:
            raise ValueError(f"{path.name}, line {line}. {error}") from error

    colors = dict(base.colors)
    for name, data in layers.items():
        # A DXF chosen explicitly in WYLAS has the final say for presentation.
        colors.setdefault(name.casefold(), dict(color=data["color"], true_color=data["true_color"], cad=True))
    codes = dict(base.codes)
    for pattern, layer in prefix_layers.items():
        code = _simple_stem(pattern)
        if code and code not in codes:
            codes[code] = DraftCode(code, code, layer)

    standards = replace(base, codes=codes, colors=colors, description_keys={**base.description_keys, **keys},
                        prefixes={**base.prefixes, **prefix_layers}, sources={**base.sources, "keymap": path.name})
    if attachments:
        standards, figures, controls = _with_attachments(standards, attachments)
        metadata["figure_prefixes"].extend(figures)
        metadata["linework_controls"] = controls
        if any(_enabled(record.get("kUseLwDesignator", "")) for record in controls):
            diagnostics.append("The Civil 3D linework designator is retained for reference. WYLAS reads the individual command tokens.")
    else:
        standards = read_standards(base=standards)
    if not keys and "description_table" not in attachments:
        diagnostics.append("No drawing description keys were supplied.")
    if not metadata["figure_prefixes"]:
        diagnostics.append("No survey figure prefix definitions were supplied.")
    if "linework_controls" not in attachments:
        diagnostics.append("No Civil 3D linework code-set export was supplied.")
    if not (keys or metadata["figure_prefixes"] or attachments):
        diagnostics.append("This file contains drawing layers only. Load a feature-code source to map field codes.")
    return CivilKeymap(_with_description_codes(standards), tuple(dict.fromkeys(diagnostics)), metadata)


def _fxl_root(path):
    root = ET.parse(path).getroot()
    if root.tag.rsplit("}", 1)[-1] != "FeatureCodingDefinitions":
        raise ValueError("Choose a Trimble Feature Coding Definitions file.")
    return root


def _local_tag(node):
    return node.tag.rsplit("}", 1)[-1].casefold()


def _fxl_attribute_hints(root):

    def labels(node):
        for field in ("Name", "Label", "Prompt", "Description", "FieldName", "AttributeName"):
            value = node.attrib.get(field, "").strip()
            if value:
                yield value
        for child in node:
            if _local_tag(child) in {"name", "label", "prompt", "description", "fieldname", "attributename"} and child.text:
                if value := child.text.strip():
                    yield value

    definitions = {}
    for group in root:
        if _local_tag(group) not in {"attributedefinitions", "attributes", "featureattributedefinitions"}:
            continue
        for node in group:
            cues = tuple(labels(node))
            for key in ("Id", "ID", "Name", "Code"):
                if node.attrib.get(key) and cues:
                    definitions[node.attrib[key].casefold()] = cues

    features = {}
    for group in root:
        if _local_tag(group) != "featuredefinitions":
            continue
        for feature in group:
            code = feature.get("Code", "").strip().upper()
            if not code:
                continue
            hints = features.setdefault(code, [])
            for node in feature.iter():
                if not _local_tag(node).endswith(("attribute", "attributeref", "attributereference", "attributedefinition")):
                    continue
                hints.extend(labels(node))
                for key in ("Ref", "AttributeRef", "DefinitionRef", "Id", "Name", "AttributeName"):
                    if reference := node.get(key):
                        hints.extend(definitions.get(reference.casefold(), ()))
    return {code: tuple(dict.fromkeys(hints)) for code, hints in features.items() if hints}


def read_fxl_attribute_hints(path: Path | str) -> dict[str, tuple[str, ...]]:
    """Collect labels of attributes referenced by FXL features for mapping suggestions."""
    return _fxl_attribute_hints(_fxl_root(path))


def read_fxl_mapping_metadata(path: Path | str) -> dict:
    """Preserve imported Trimble action metadata independently of WYLAS line controls."""
    root = _fxl_root(path)
    controls, unsupported = [], []
    for group in root:
        if _local_tag(group) != "controlcodedefinitions":
            continue
        for node in group:
            if _local_tag(node) != "controlcodedefinition":
                continue
            action = node.get("Type", "")
            operation = _FXL_CONTROLS.get(action, "")
            controls.append(dict(action=action, code=node.get("Code", ""), description=node.get("Description", ""),
                                 operation=operation, properties=dict(node.attrib)))
            if action and not operation:
                unsupported.append(action)
    return dict(schema_version=root.get("SchemaVersion", ""), description=root.get("Description", ""),
                attribute_hints={code: list(labels) for code, labels in _fxl_attribute_hints(root).items()},
                controls=controls, unsupported_controls=list(dict.fromkeys(unsupported)))
