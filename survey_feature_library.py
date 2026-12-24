"""Canonical survey features and app-wide reference edits."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re

from project_data import write_json


LIBRARY_RESOURCE = Path(__file__).resolve().parent / "resources" / "survey_features.json"
LIBRARY_SETTINGS_KEY = "surveyReference/libraryEdits"


@dataclass(frozen=True)
class ReferenceSource:
    title: str
    url: str


@dataclass(frozen=True)
class SurveyFeature:
    id: str
    name: str
    category: str
    group: str
    geometry: str
    short_description: str
    description: str
    tags: tuple[str, ...]
    aliases: tuple[str, ...]
    attributes: tuple[str, ...]
    field_checks: tuple[str, ...]
    orientation: str
    sketch: str
    sources: tuple[ReferenceSource, ...]

    def matches(self, text):
        query = re.findall(r"\w+", text.casefold())
        searchable = " ".join((self.id, self.name, self.category, self.group, self.short_description,
                               self.description, *self.aliases, *self.tags)).casefold()
        return all(token in searchable for token in query)


def _clean_tags(values):
    if not isinstance(values, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(value.strip().casefold() for value in values
                               if isinstance(value, str) and value.strip()))


def _library_edits(value):
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, edit in value.items():
        if key not in _built_ins() or not isinstance(edit, dict):
            continue
        changes = {}
        for field in ("short_description", "description"):
            text = edit.get(field)
            if isinstance(text, str) and text.strip():
                changes[field] = text.strip()
        if "tags" in edit and isinstance(edit["tags"], (list, tuple)):
            changes["tags"] = _clean_tags(edit["tags"])
        if changes:
            result[key] = changes
    return result


@lru_cache(maxsize=1)
def _built_ins():
    data = json.loads(LIBRARY_RESOURCE.read_text(encoding="utf-8"))
    by_id = {key: ReferenceSource(**value) for key, value in data["sources"].items()}
    result = {}
    for item in data["features"]:
        feature = SurveyFeature(
            **{**item, "sources": tuple(by_id[key] for key in item["sources"]),
               **{field: tuple(item[field]) for field in ("tags", "aliases", "attributes", "field_checks")}},
        )
        if feature.id in result or feature.geometry not in {"point", "line", "area"}:
            raise ValueError(f"Invalid survey feature definition {feature.id}.")
        result[feature.id] = feature
    return result


def load_feature_library(overrides=None):
    """Return the public reference, applying global descriptions and tags by stable ID."""
    features = dict(_built_ins())
    for key, edit in _library_edits(overrides).items():
        features[key] = replace(features[key], **edit)
    return features


def load_library_settings(prefs):
    """Read reference edits safely from the application's preferences."""
    try:
        raw = json.loads(prefs.value(LIBRARY_SETTINGS_KEY, "{}"))
    except (TypeError, ValueError):
        return {}
    return _library_edits(raw)


def write_library_settings(prefs, edits):
    """Publish only custom reference text and tags, keeping the bundled reference intact."""
    prefs.setValue(LIBRARY_SETTINGS_KEY, json.dumps(_library_edits(edits), ensure_ascii=False))


def export_reference_edits(path, prefs):
    write_json(Path(path), {"format": "WYLAS shared survey reference edits", "version": 1,
                            "edits": load_library_settings(prefs)})


def import_reference_edits(path, prefs):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (not isinstance(value, dict) or value.get("format") != "WYLAS shared survey reference edits"
            or value.get("version") != 1 or not isinstance(value.get("edits"), dict)):
        raise ValueError("Choose an export of WYLAS shared reference edits.")
    edits = load_library_settings(prefs)
    for key, fields in _library_edits(value["edits"]).items():
        edits[key] = {**edits.get(key, {}), **fields}
    return edits
