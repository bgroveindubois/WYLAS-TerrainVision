"""Provenance and operator feedback for automated survey geometry."""

from copy import deepcopy
from uuid import UUID, uuid4

from feature_library import AUTOMATED_REVIEWS
from processing import is_point_source
from project_data import timestamp
from terrain_engine import INTERSECTION


_GUIDED = "Guided cross sections"
_GEOMETRY_SAMPLE_LIMIT = 256
_DECISIONS = {"Accepted", "Rejected"}
_RUN_DETAILS = ("effective_settings", "estimated_passes", "terrain_inputs", "area", "tile_size_m", "tile_overlap_m",
                "tile_point_limit", "points_staged", "stations", "supported_stations", "terrain_reconnaissance")


def _source_info(project, source_ids, fallback=None):
    sources = sorted((item for item in project.datasets if item.id in source_ids), key=lambda item: item.id)
    fallback = fallback or project.settings.get("sensor") or "Unspecified sensor"
    entries = [dict(id=item.id, name=item.name, kind=item.kind, classification=item.classification,
                    sensor=str(item.metadata.get("capture_sensor") or fallback).strip()) for item in sources]
    sensors = {entry["sensor"].casefold(): entry["sensor"] for entry in entries}
    sensor = ("Mixed sensors · " + " + ".join(sensors[key] for key in sorted(sensors)) if len(sensors) > 1
              else next(iter(sensors.values()), fallback))
    return entries, sensor


def _geometry(feature):
    count = len(feature.xyz)
    if count > _GEOMETRY_SAMPLE_LIMIT:
        indices = (step * (count - 1) // (_GEOMETRY_SAMPLE_LIMIT - 1) for step in range(_GEOMETRY_SAMPLE_LIMIT))
        vertices = [list(feature.xyz[index]) for index in indices]
    else:
        vertices = [list(row) for row in feature.xyz]
    return dict(xyz=vertices, vertex_count=count, sampled=count > _GEOMETRY_SAMPLE_LIMIT,
                kind=feature.kind, confidence=feature.confidence, algorithms=list(feature.algorithms),
                source=feature.source, draft_code=feature.draft_code)


def mark_run(project, features, sources, details, *, guided=False, fallback_sensor=None):
    """Associate engine results with their own extraction, independently of Review."""
    if not features:
        return {}
    run_id = uuid4().hex
    entries, sensor = _source_info(project, sources, fallback_sensor)
    workflow = "Guided roadway" if guided else "Grade-break extraction"
    run = dict(id=run_id, workflow=workflow, sensor=sensor, source_ids=sorted(sources), sources=entries,
               strategy=details.get("effective_settings", {}).get("strategy", "guided" if guided else "automatic"),
               coordinates={key: project.settings.get(key) for key in ("project_crs", "horizontal_unit", "vertical_unit")})
    for feature in features:
        feature.automated_origin = dict(run_id=run_id, feature_id=feature.id, legacy=False)
    return run


def is_automated(project, feature):
    if feature is None:
        return False
    if feature.automated_origin:
        return True
    if not any(method in {_GUIDED, INTERSECTION} for method in feature.algorithms):
        return False
    source = next((item for item in project.datasets if item.id == feature.source), None)
    if source is not None:
        return is_point_source(source)
    # Legacy runs stored the source ID instead of explicit provenance. The
    # feature can outlive its source in the project.
    try:
        UUID(feature.source)
    except (ValueError, TypeError, AttributeError):
        return False
    return not feature.draft_shot_ids and not feature.draft_code


def origin_for(project, feature):
    """Use the earliest available geometry for identifiable legacy engine output."""
    if feature.automated_origin:
        origin = feature.automated_origin
        return origin if "initial" in origin else {**origin, "initial": _geometry(feature)}
    if is_automated(project, feature):
        return dict(run_id=None, feature_id=feature.id, initial=_geometry(feature), legacy=True)
    return None


def carry_join_origin(project, selected, result):
    """Keep an automated origin when Join chooses a different feature as the survivor."""
    result_origin = None
    inputs = []
    for item in selected:
        if origin := origin_for(project, item):
            inputs.append(origin)
            if item.id == result.id:
                result_origin = origin
    if not inputs:
        return
    if result_origin is None:
        result_origin = inputs[0]
    related = [origin["feature_id"] for origin in inputs if origin["feature_id"] != result_origin["feature_id"]]
    result.automated_origin = {**result_origin, "joined_automated_inputs": related} if related else result_origin


def _run_for(project, origin):
    run_id = origin.get("run_id")
    if run_id:
        for event in reversed(project.history):
            if (run := event.get("automated_run")) and run.get("id") == run_id:
                return {**run, **{key: event[key] for key in _RUN_DETAILS if key in event}}
    feature = origin["initial"]
    source_ids = [feature["source"]] if feature["source"] else []
    sources, sensor = _source_info(project, source_ids)
    return dict(workflow="Guided roadway" if _GUIDED in feature["algorithms"] else "Grade-break extraction",
                sensor=sensor, source_ids=source_ids, sources=sources, legacy=True,
                coordinates={key: project.settings.get(key) for key in ("project_crs", "horizontal_unit", "vertical_unit")})


def reviews(project):
    return project.settings.get(AUTOMATED_REVIEWS, {})


def restore_reviews(project, snapshot):
    if snapshot:
        project.settings[AUTOMATED_REVIEWS] = dict(snapshot)
    else:
        project.settings.pop(AUTOMATED_REVIEWS, None)


def _save_review(project, feature, origin, config_for, *, status=None, corrected=False):
    run = _run_for(project, origin)
    config = config_for(run["source_ids"], fallback_sensor=run.get("sensor"))
    if not config:
        return
    library = config["library_id"]
    key = f"{library}:{feature.id}"
    journal = reviews(project)
    previous = journal.get(key, {})
    if status == "Candidate" and not previous.get("corrected"):
        journal.pop(key, None)
        return
    if status is None:
        status = previous.get("status", "Corrected")
    if status == "Candidate":
        status = "Corrected"
    layer = project.rule_for(feature.kind).layer
    record = dict(library_id=library, feature_id=feature.id, workflow=run["workflow"], sensor=config["sensor"],
                  kind=feature.kind, layer=layer, status=status, corrected=bool(corrected or previous.get("corrected")),
                  at=timestamp(), run=run, candidate=origin, reviewed=_geometry(feature))
    project.settings.setdefault(AUTOMATED_REVIEWS, {})[key] = deepcopy(record)


def record_decision(project, feature, status, config_for):
    if status not in _DECISIONS | {"Candidate"} or not (origin := origin_for(project, feature)):
        return
    feature.automated_origin = origin
    baseline, current = origin["initial"], _geometry(feature)
    corrected = any(baseline[key] != current[key] for key in ("xyz", "vertex_count", "kind", "draft_code"))
    _save_review(project, feature, origin, config_for, status=status, corrected=corrected)


def record_corrections(project, before, config_for):
    """Compare finished CAD edits with their undo snapshot and retain verified corrections."""
    candidates = {item.id: item for item in before if is_automated(project, item)}
    if not candidates:
        return
    for feature in project.features:
        original_id = feature.automated_origin.get("feature_id", feature.id)
        previous = candidates.get(feature.id) or candidates.get(original_id)
        if previous is None:
            continue
        if (previous.xyz == feature.xyz and previous.kind == feature.kind and previous.draft_code == feature.draft_code
                and previous.cad_arcs == feature.cad_arcs and previous.cad_bearings == feature.cad_bearings):
            continue
        origin = (feature.automated_origin if "initial" in feature.automated_origin else
                  {**origin_for(project, previous), **feature.automated_origin})
        feature.automated_origin = origin
        _save_review(project, feature, origin, config_for, corrected=True)
