"""Portable project, feature, and client layer mapping records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from difflib import SequenceMatcher
import json
from math import isfinite
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from project_tin import TerrainTin


SCHEMA_VERSION = 1
SURVEY_PROJECT_SCHEMA = 2
PROJECT_SUFFIX = ".wylas"
LEGACY_PROJECT_SUFFIX = ".wylasterrain"
PROJECT_SUFFIXES = (PROJECT_SUFFIX, LEGACY_PROJECT_SUFFIX)
UNITS = {"meter": 1.0, "foot": 0.3048, "us_survey_foot": 1200 / 3937}
UNIT_LABELS = {"auto": "Automatic", "meter": "Meters", "foot": "International feet",
               "us_survey_foot": "US survey feet"}
GRID_GROUND = dict(base_e=0.0, base_n=0.0, base_z=0.0, scale=1.0, rotation=0.0,
                   shift_e=0.0, shift_n=0.0, shift_z=0.0)
SURFACE_DATASETS = {"LAS", "LAZ", "GeoTIFF", "CSV", "PLY"}

FEATURE_CLASSES = (
    "Road centerline", "Road crown", "Left edge of pavement", "Right edge of pavement",
    "Edge of traveled way", "Left edge of traveled way", "Right edge of traveled way",
    "Edge of gravel", "Shoulder", "Back of shoulder", "Top of curb",
    "Face of curb", "Gutter", "Back of curb", "Sidewalk edge", "Top of slope", "Toe of slope",
    "Ditch flowline", "Ditch top", "Drainage channel", "Ridge", "Valley", "Embankment crest",
    "Embankment toe", "Retaining wall top", "Retaining wall bottom", "Building edge",
    "Terrain discontinuity", "Generic breakline", "Unclassified geometric edge", "Contour", "User-defined feature",
)
_CANONICAL_CLASS = {name.casefold(): name for name in FEATURE_CLASSES}
_CANONICAL_CLASS.update({"breakline": "Generic breakline", "terrain breakline": "Generic breakline"})


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    """Publish a complete JSON document atomically, leaving the previous file on failure."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _portable_path(path: Path, directory: Path) -> str:
    try:
        return Path(os.path.relpath(path, directory)).as_posix()
    except ValueError:
        return path.as_posix()


def _record(cls, data):
    accepted = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in data.items() if key in accepted})


def default_settings() -> dict:
    return dict(project_crs="", output_crs="", horizontal_unit="auto", vertical_unit="auto",
                output_horizontal_unit="auto", output_vertical_unit="auto", output_space="grid",
                grid_ground=dict(GRID_GROUND), client="", job_number="", profile="Standard")


@dataclass
class Dataset:
    path: Path
    name: str = ""
    kind: str = ""
    id: str = field(default_factory=lambda: uuid4().hex)
    crs: str = ""
    embedded_crs: str = ""
    horizontal_unit: str = "auto"
    vertical_unit: str = "auto"
    space: str = "grid"
    classification: str | list[int] = "auto"
    visible: bool = True
    role: str = "secondary"
    metadata: dict = field(default_factory=dict)
    coordinate_mode: str = "source"
    horizontal_scale: float = 1.0
    vertical_scale: float = 1.0
    storage: str = "reference"
    original_path: str = ""
    copied_files: list[str] = field(default_factory=list)
    group: str = ""
    geoid: dict = field(default_factory=dict)
    registrations: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.path = Path(self.path).resolve()
        self.name = self.name or self.path.stem

    @property
    def effective_crs(self) -> str:
        if self.crs.strip().casefold() in {"local", "native", "engineering"}:
            return ""
        return self.crs.strip() or self.embedded_crs

    @property
    def coordinate_scales(self) -> tuple[float, float]:
        try:
            factors = (float(self.horizontal_scale), float(self.vertical_scale))
        except (TypeError, ValueError) as exc:
            raise ValueError("Horizontal and vertical scale factors must be positive finite numbers.") from exc
        if not all(isfinite(value) and value > 0 for value in factors):
            raise ValueError("Horizontal and vertical scale factors must be positive finite numbers.")
        return factors

    @property
    def missing(self) -> bool:
        mask = self.metadata.get("terrain_stage", {}).get("mask_path")
        return not self.path.is_file() or bool(mask and not Path(mask).is_file())


@dataclass
class Feature:
    kind: str = "Generic breakline"
    xyz: list[list[float]] = field(default_factory=list)
    confidence: float = 0.0
    algorithms: list[str] = field(default_factory=list)
    source: str = ""
    status: str = "Candidate"
    locked: bool = False
    profile: str = ""
    id: str = field(default_factory=lambda: uuid4().hex)
    draft_code: str = ""
    draft_planar: bool = False
    draft_shot_ids: list[str] = field(default_factory=list)
    cad_arcs: list[list[int]] = field(default_factory=list)
    cad_bearings: list[list[int]] = field(default_factory=list)
    cad_circle: dict = field(default_factory=dict)
    automated_origin: dict = field(default_factory=dict)

    def __post_init__(self):
        self.kind = _CANONICAL_CLASS.get(self.kind.casefold(), self.kind)


@dataclass(frozen=True)
class DraftAssignment:
    """One feature name and its ordered field commands on a measured shot."""

    code: str
    controls: tuple[str, ...] = ()
    point_only: bool = False

    def __post_init__(self):
        object.__setattr__(self, "code", self.code.strip().upper())
        parts = self.controls.split() if isinstance(self.controls, str) else self.controls
        object.__setattr__(self, "controls", tuple(str(value).strip().upper() for value in parts if str(value).strip()))


@dataclass
class DraftShot:
    point_number: int = 0
    xyz: list[float] = field(default_factory=list)
    code: str = ""
    controls: list[str] = field(default_factory=list)
    description: str = ""
    feature_id: str = ""
    provenance: dict | str = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    assignments: list[DraftAssignment] = field(default_factory=list)
    use_as_control: bool = False

    def __post_init__(self):
        self.code = self.code.strip().upper()
        if isinstance(self.controls, str):
            self.controls = self.controls.split()
        self.controls = [str(value).strip().upper() for value in self.controls if str(value).strip()]
        self.assignments = [value if isinstance(value, DraftAssignment) else _record(DraftAssignment, value)
                            for value in self.assignments]
        names = [item.code for item in self.assignments]
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("Each feature on a shot must have a distinct nonempty code or figure name.")
        if self.assignments:
            self.code, self.controls = self.assignments[0].code, list(self.assignments[0].controls)

    @property
    def feature_assignments(self) -> tuple[DraftAssignment, ...]:
        if self.assignments:
            return tuple(self.assignments)
        return (DraftAssignment(self.code, self.controls),) if self.code else ()

    @property
    def source_point_name(self) -> str:
        """Original text identifier from a point file, when supplied."""
        if isinstance(self.provenance, dict) and self.provenance.get("assigned_point_number"):
            return self.provenance.get("source_point_id", "")
        return ""


@dataclass
class LayerRule:
    layer: str
    color: int = 256
    linetype: str = "BYLAYER"
    lineweight: int = -1
    enabled: bool = True


def _layer_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def default_layer_rules() -> dict[str, LayerRule]:
    layers = {name: LayerRule("WYLAS_" + _layer_key(name)) for name in FEATURE_CLASSES}
    layers["Generic breakline"].layer = "WYLAS_BREAKLINE"
    layers["Unclassified geometric edge"].layer = "WYLAS_EDGE"
    return layers


@dataclass
class Project:
    name: str = "Untitled"
    datasets: list[Dataset] = field(default_factory=list)
    features: list[Feature] = field(default_factory=list)
    settings: dict = field(default_factory=default_settings)
    layers: dict[str, LayerRule] = field(default_factory=default_layer_rules)
    cad_layers: dict[str, dict] = field(default_factory=dict)
    cad_linetypes: dict[str, dict] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    path: Path | None = None
    draft_shots: list[DraftShot] = field(default_factory=list)
    survey_control: list[dict] = field(default_factory=list)
    survey_adjustments: list[dict] = field(default_factory=list)
    tins: list[TerrainTin] = field(default_factory=list)

    @property
    def primary(self) -> Dataset | None:
        surfaces = [dataset for dataset in self.datasets if dataset.kind in SURFACE_DATASETS
                    and not dataset.metadata.get("terrain_stage")]
        return next((dataset for dataset in surfaces if dataset.role == "primary"),
                    next((dataset for dataset in surfaces if not dataset.missing), None))

    def set_primary(self, dataset_id: str) -> None:
        selected = next((dataset for dataset in self.datasets if dataset.id == dataset_id), None)
        if selected is None or selected.kind not in SURFACE_DATASETS or selected.metadata.get("terrain_stage"):
            raise ValueError("Select a terrain raster or point cloud as the primary dataset.")
        for dataset in self.datasets:
            if dataset.id == dataset_id:
                dataset.role = "primary"
            elif dataset.role == "primary":
                dataset.role = "secondary"

    def add_history(self, operation: str, **details) -> None:
        self.history.append({"at": timestamp(), "operation": operation, **details})

    def rule_for(self, kind: str) -> LayerRule:
        canonical = _CANONICAL_CLASS.get(kind.casefold(), kind)
        for name in (kind, canonical):
            if name in self.layers:
                return self.layers[name]
        rule = next((value for key, value in self.layers.items() if key.casefold() == canonical.casefold()), None)
        return rule if rule else LayerRule("WYLAS_" + (_layer_key(canonical) or "BREAKLINE"))

    def suggest_layer(self, kind: str) -> str | None:
        target = _layer_key(kind)
        if not target or not self.cad_layers:
            return None
        def score(layer):
            words = _layer_key(layer)
            return max(SequenceMatcher(None, target, words).ratio(),
                       0.9 if target in words else 0.0)
        best = max(self.cad_layers, key=score)
        return best if score(best) >= 0.5 else None

    def save(self, path: Path | str | None = None) -> Path:
        if not (path or self.path):
            raise ValueError("Choose a project file first.")
        target = Path(path or self.path).resolve().with_suffix(PROJECT_SUFFIX)
        survey = (self.survey_control or self.survey_adjustments or "survey_next_point_number" in self.settings or
                  self.settings.get("pix4d_photos") or
                  any(item.group or item.geoid or item.registrations
                  for item in self.datasets) or any(shot.use_as_control for shot in self.draft_shots))
        if survey:
            from survey_store import persist_geoid_grids, publish_registry

            photo = self.settings.get("pix4d_photos")
            before = [item.geoid.get("grid") for item in self.datasets]
            previous = None
            if photo and any(before):
                from pix4d_verification import rebind_relocated_grids, verification_keys

                try:
                    previous = verification_keys(self, photo)
                except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                    pass
            persist_geoid_grids(self, target)
            if previous and before != [item.geoid.get("grid") for item in self.datasets]:
                self.settings["pix4d_photos"] = rebind_relocated_grids(self, photo, previous)
        tins, copied, stage_assets = [], [], []
        sources = self.datasets
        try:
            if any(dataset.metadata.get("terrain_stage") for dataset in sources):
                from terrain_source_layers import persist_terrain_stage_assets

                sources, stage_assets = persist_terrain_stage_assets(sources, target)
            datasets = []
            for dataset in sources:
                item = asdict(dataset)
                item["path"] = _portable_path(dataset.path, target.parent)
                if dataset.geoid.get("grid"):
                    item["geoid"]["grid"] = _portable_path(Path(dataset.geoid["grid"]), target.parent)
                entry = item["metadata"].get("terrain_stage", {})
                if entry.get("mask_path"):
                    entry["mask_path"] = _portable_path(Path(entry["mask_path"]), target.parent)
                datasets.append(item)
            payload = dict(schema=SCHEMA_VERSION, name=self.name, datasets=datasets,
                           features=[asdict(feature) for feature in self.features], settings=self.settings,
                           draft_shots=[asdict(shot) for shot in self.draft_shots],
                           history=self.history, **self._layer_payload())
            if survey:
                payload["schema"] = SURVEY_PROJECT_SCHEMA
                payload["survey_registry"] = _portable_path(publish_registry(self, target, datasets), target.parent)
            if self.tins:
                from project_tin import persist_project_tins

                tins, copied = persist_project_tins(self.tins, target)
                payload["tins"] = [
                    dict(asdict(model), path=_portable_path(model.path, target.parent),
                         class7_path=_portable_path(model.class7_path, target.parent) if model.class7_path else None,
                         cleaned_class7_path=_portable_path(model.cleaned_class7_path, target.parent)
                         if model.cleaned_class7_path else None,
                         brush_versions=[entry | {"state": entry["state"] | {
                             "path": _portable_path(Path(entry["state"]["path"]), target.parent)}}
                             for entry in model.brush_versions])
                    for model in tins
                ]
            write_json(target, payload)
        except BaseException:
            for source in [*copied, *stage_assets]:
                source.unlink(missing_ok=True)
            raise
        self.tins = tins
        self.datasets = sources
        self.path = target
        return target

    @classmethod
    def load(cls, path: Path | str) -> Project:
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("schema") not in (SCHEMA_VERSION, SURVEY_PROJECT_SCHEMA) or "datasets" not in data:
            raise ValueError("This file is not a supported WYLAS Terrain Vision project.")
        project = cls(name=data.get("name", path.stem), path=path)
        project.settings.update(data.get("settings", {}))
        project.history = data.get("history", [])
        for item in data["datasets"]:
            source = Path(item["path"])
            item = {**item, "path": path.parent / source}
            geoid = item.get("geoid", {})
            if geoid.get("grid"):
                item["geoid"] = {**geoid, "grid": str((path.parent / geoid["grid"]).resolve())}
            stage = item.get("metadata", {}).get("terrain_stage", {})
            if stage.get("mask_path"):
                stage["mask_path"] = str((path.parent / stage["mask_path"]).resolve())
            project.datasets.append(_record(Dataset, item))
        project.features = [_record(Feature, feature) for feature in data.get("features", [])]
        project.draft_shots = [_record(DraftShot, shot) for shot in data.get("draft_shots", [])]
        if data.get("tins"):
            from project_tin import TerrainTin

            for item in data["tins"]:
                source = (path.parent / item["path"]).resolve()
                class7 = item.get("class7_path")
                cleaned_class7 = item.get("cleaned_class7_path")
                versions = tuple(entry | {"state": entry["state"] | {
                    "path": str((path.parent / entry["state"]["path"]).resolve())}}
                    for entry in item.get("brush_versions", ()))
                project.tins.append(_record(TerrainTin, {**item, "path": source, "origin_xyz": tuple(item["origin_xyz"]),
                                                         "class7_path": (path.parent / class7).resolve() if class7 else None,
                                                         "cleaned_class7_path": (path.parent / cleaned_class7).resolve()
                                                         if cleaned_class7 else None,
                                                         "brush_versions": versions}))
        if data.get("survey_registry"):
            from survey_store import read_registry

            read_registry(project, path.parent / data["survey_registry"])
        elif data.get("schema") == SURVEY_PROJECT_SCHEMA:
            raise ValueError("The project is missing its survey database reference.")
        project._load_layers(data)
        return project

    def _layer_payload(self) -> dict:
        return dict(layers={kind: asdict(rule) for kind, rule in self.layers.items()},
                    cad_layers=self.cad_layers, cad_linetypes=self.cad_linetypes)

    def _load_layers(self, data: dict) -> None:
        if "layers" in data:
            self.layers = {kind: _record(LayerRule, rule) for kind, rule in data["layers"].items()}
        self.cad_layers = data.get("cad_layers", {})
        self.cad_linetypes = data.get("cad_linetypes", {})

    def save_layer_profile(self, path: Path | str, name: str = "") -> None:
        write_json(Path(path), {"schema": SCHEMA_VERSION, "name": name or Path(path).stem,
                                **self._layer_payload()})

    def load_layer_profile(self, path: Path | str) -> str:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data.get("schema") != SCHEMA_VERSION or "layers" not in data or "datasets" in data:
            raise ValueError("Choose a WYLAS Terrain Vision layer mapping profile.")
        self._load_layers(data)
        return data.get("name", Path(path).stem)
