"""Portable, local training examples from saved WYLAS survey projects."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from time import time_ns
from uuid import uuid4

from topo_standards import standards_for


SUFFIX = ".wylaslearn"
PROJECT = "feature_learning_project_id"
REVISION = "feature_learning_revision"
LIBRARIES = "feature_learning_libraries"
CONTEXT = "feature_learning"
AUTOMATED_REVIEWS = "automated_training_reviews"
_AUTOMATED_LIBRARIES = "automated_training_libraries"
_AUTOMATED_REVISION = "automated_training_revision"
_APPLICATION_ID = 0x57594C4C
_MANUAL_VERSION = 1
_VERSION = 2

_SCHEMA = """
CREATE TABLE profile (id TEXT PRIMARY KEY);
CREATE TABLE projects (id TEXT PRIMARY KEY, revision INTEGER NOT NULL);
CREATE TABLE shots (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    shot_id TEXT NOT NULL, sensor TEXT NOT NULL, sensor_key TEXT NOT NULL,
    recipe TEXT NOT NULL, context TEXT NOT NULL, descriptor TEXT,
    PRIMARY KEY(project_id, shot_id)
);
CREATE TABLE labels (
    project_id TEXT NOT NULL, shot_id TEXT NOT NULL, code TEXT NOT NULL, layer TEXT NOT NULL,
    PRIMARY KEY(project_id, shot_id, code, layer),
    FOREIGN KEY(project_id, shot_id) REFERENCES shots(project_id, shot_id) ON DELETE CASCADE
);
CREATE INDEX shots_sensor ON shots(sensor_key);
"""

_AUTOMATED_SCHEMA = (
    "CREATE TABLE automated_projects (id TEXT PRIMARY KEY, revision INTEGER NOT NULL)",
    """CREATE TABLE automated_reviews (
        project_id TEXT NOT NULL REFERENCES automated_projects(id) ON DELETE CASCADE,
        review_id TEXT NOT NULL, workflow TEXT NOT NULL, sensor TEXT NOT NULL, sensor_key TEXT NOT NULL,
        kind TEXT NOT NULL, layer TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('Accepted', 'Rejected', 'Corrected')),
        corrected INTEGER NOT NULL CHECK(corrected IN (0, 1)), context TEXT NOT NULL,
        PRIMARY KEY(project_id, review_id)
    )""",
)


def _schema_version(db):
    return db.execute("PRAGMA user_version").fetchone()[0]


def _create_automated_tables(db):
    # Call with the writer lock so a failed upgrade leaves a readable version 1 library.
    for statement in _AUTOMATED_SCHEMA:
        db.execute(statement)
    db.execute(f"PRAGMA user_version={_VERSION}")


def _database(path, *, readonly=False):
    path = Path(path).resolve()
    db = sqlite3.connect(path.as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True, timeout=5.)
    try:
        if (db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID or
                _schema_version(db) not in {_MANUAL_VERSION, _VERSION}):
            raise ValueError("Choose a WYLAS feature learning library of a supported version.")
        db.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        db.close()
        raise
    return db


def create_library(path):
    path = Path(path).resolve()
    path.open("xb").close()
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT INTO profile VALUES (?)", (uuid4().hex,))
            db.execute(f"PRAGMA application_id={_APPLICATION_ID}")
            _create_automated_tables(db)
    except (OSError, sqlite3.Error):
        path.unlink(missing_ok=True)
        raise
    return path


def library_identity(path):
    with closing(_database(path, readonly=True)) as db:
        identity, = db.execute("SELECT id FROM profile").fetchone()
    return identity


def library_summary(path):
    with closing(_database(path, readonly=True)) as db:
        result = db.execute("""
            SELECT min(shots.sensor), labels.code, labels.layer, count(*), count(shots.descriptor)
              FROM shots JOIN labels USING(project_id, shot_id)
             GROUP BY shots.sensor_key, labels.code, labels.layer ORDER BY 1, 2, 3
        """).fetchall()
    return [dict(zip(("sensor", "code", "layer", "total", "usable"), row, strict=True)) for row in result]


def automated_library_summary(path):
    with closing(_database(path, readonly=True)) as db, db:
        db.execute("BEGIN")
        if _schema_version(db) == _MANUAL_VERSION:
            return []
        rows = db.execute("""
            SELECT workflow, min(sensor), kind, layer,
                   sum(status = 'Accepted'), sum(status = 'Rejected'), sum(corrected), count(*)
              FROM automated_reviews
             GROUP BY workflow, sensor_key, kind, layer ORDER BY 1, 2, 3, 4
        """).fetchall()
    keys = ("workflow", "sensor", "kind", "layer", "accepted", "rejected", "corrected", "total")
    return [dict(zip(keys, row, strict=True)) for row in rows]


def _canonical_labels(code, layer, labels):
    candidates = []
    for value in labels:
        if not isinstance(value, dict):
            continue
        recorded = value.get("code", "")
        point = value.get("geometry") == "point"
        if recorded != code and (point or re.sub(r"\d+$", "", recorded) != code):
            continue
        recorded_layer = (value.get("point_layer") or value.get("layer")) if point else value.get("layer")
        candidates.append((recorded_layer, value.get("canonical_feature_id")))
    exact = [feature for recorded_layer, feature in candidates if recorded_layer == layer]
    return {feature for feature in (exact or [item[1] for item in candidates]) if feature}


def library_examples(path, sensor, *, canonical_targets=None):
    with closing(_database(path, readonly=True)) as db:
        rows = db.execute("""
            SELECT labels.code, labels.layer, shots.descriptor, shots.project_id, shots.shot_id,
                   json_extract(shots.context, '$.appearance'), json_extract(shots.context, '$.labels')
              FROM shots JOIN labels USING(project_id, shot_id)
             WHERE shots.sensor_key = ? AND shots.descriptor IS NOT NULL
             ORDER BY labels.code, labels.layer, shots.project_id, shots.shot_id
        """, (sensor.casefold(),)).fetchall()
    examples = {}
    for code, layer, descriptor, project, shot, appearance, labels in rows:
        role = {}
        if canonical_targets is not None and isinstance(labels, str):
            canonical = _canonical_labels(code, layer, json.loads(labels) or ())
            if canonical:
                target = canonical_targets.get(next(iter(canonical))) if len(canonical) == 1 else None
                if target is None:
                    continue
                code, layer, point_only = target
                role["point_only"] = point_only
        key = project, shot, code, layer if canonical_targets is None else layer.casefold()
        if key not in examples or role:
            examples[key] = dict(code=code, layer=layer, descriptor=json.loads(descriptor), project_id=project, shot_id=shot,
                                 appearance=json.loads(appearance) if isinstance(appearance, str) else None, **role)
    return list(examples.values())


def ground_grid_profile(path, sensor):
    """Summarize saved manual brush settings, giving each accepted grid equal weight."""
    from statistics import median

    from topo_ground_sampling import MAX_GROUND_ANGLE_DEG

    with closing(_database(path, readonly=True)) as db:
        rows = db.execute("""
            SELECT project_id, json_extract(context, '$.ground_grid.session_id') AS session_id,
                   json_extract(context, '$.ground_grid.spacing_m'),
                   json_extract(context, '$.ground_grid.max_angle_deg'),
                   json_extract(context, '$.ground_grid.brush_radius_m'), count(*)
              FROM shots
             WHERE sensor_key = ? AND json_extract(context, '$.ground_grid.sampling') = 'brush'
               AND EXISTS (
                   SELECT 1 FROM labels JOIN json_each(shots.context, '$.labels') AS label
                    WHERE labels.project_id = shots.project_id AND labels.shot_id = shots.shot_id
                      AND labels.code = json_extract(label.value, '$.code')
                      AND json_extract(label.value, '$.canonical_feature_id') = 'site.ground_shot'
               )
               AND json_type(context, '$.ground_grid.session_id') = 'text'
               AND json_type(context, '$.ground_grid.spacing_m') IN ('integer', 'real')
               AND json_type(context, '$.ground_grid.max_angle_deg') IN ('integer', 'real')
               AND json_type(context, '$.ground_grid.brush_radius_m') IN ('integer', 'real')
               AND json_extract(context, '$.ground_grid.spacing_m') BETWEEN .01 AND 1000.
               AND json_extract(context, '$.ground_grid.max_angle_deg') BETWEEN 0. AND ?
               AND json_extract(context, '$.ground_grid.brush_radius_m') BETWEEN .01 AND 5000.
             GROUP BY project_id, session_id, 3, 4, 5
             ORDER BY project_id, session_id
        """, (sensor.casefold(), MAX_GROUND_ANGLE_DEG)).fetchall()
    sessions = {}
    for project, stamp, spacing, angle, radius, count in rows:
        key = project, stamp
        if key not in sessions or sessions[key][-1] < count:
            sessions[key] = spacing, angle, radius, count
    if not sessions:
        return None
    spacing, angle, radius, counts = zip(*sessions.values(), strict=True)
    return dict(spacing_m=median(spacing), max_angle_deg=median(angle), brush_radius_m=median(radius),
                sessions=len(sessions), examples=sum(counts))


def prepare_saved_project(project, library_id):
    libraries = set(project.settings.get(LIBRARIES, ()))
    if library_id not in libraries and not any(_belongs_to(shot, library_id) for shot in project.draft_shots):
        return False
    project.settings[LIBRARIES] = sorted(libraries | {library_id})
    project.settings.setdefault(PROJECT, uuid4().hex)
    project.settings[REVISION] = max(time_ns(), project.settings.get(REVISION, 0) + 1)
    return True


def _automated_reviews(project, library_id):
    return ((review_id, context) for review_id, context in project.settings.get(AUTOMATED_REVIEWS, {}).items()
            if context.get("library_id") == library_id and context.get("status") in {"Accepted", "Rejected", "Corrected"})


def prepare_saved_automated_project(project, library_id):
    libraries = set(project.settings.get(_AUTOMATED_LIBRARIES, ()))
    if library_id not in libraries and next(_automated_reviews(project, library_id), None) is None:
        return False
    project.settings[_AUTOMATED_LIBRARIES] = sorted(libraries | {library_id})
    project.settings.setdefault(PROJECT, uuid4().hex)
    project.settings[_AUTOMATED_REVISION] = max(time_ns(), project.settings.get(_AUTOMATED_REVISION, 0) + 1)
    return True


def project_key(project, library_id):
    identity = project.settings.get(PROJECT)
    return f"{library_id}/{identity}" if identity else None


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _shot_labels(shot, standards):
    labels = set()
    for assignment in shot.feature_assignments:
        code = assignment.code
        rule = (standards.point_code_for(code) if assignment.point_only else None) or standards.code_for(code)
        base = re.sub(r"\d+$", "", code)
        if base != code and base in standards.codes and code not in standards.codes and rule.geometry != "point":
            if standards.code_for(base).layer == rule.layer:
                code = base
        labels.add((code, rule.point_style_for_export()[0] if rule.geometry == "point" else rule.layer))
    return sorted(labels)


def _context(shot):
    return shot.provenance.get(CONTEXT) if isinstance(shot.provenance, dict) else None


def _belongs_to(shot, library_id):
    context = _context(shot)
    return isinstance(context, dict) and context.get("version") == 1 and context.get("library_id") == library_id


def _training_record(shot, sensor_default):
    context = _context(shot)
    if list(shot.xyz) != context.get("xyz"):
        context = {**context, "xyz": list(shot.xyz), "descriptor": None, "descriptor_status": "point_moved"}
    descriptor = context.get("descriptor")
    payload = {key: value for key, value in context.items() if key != "descriptor"}
    serialized = _json(payload)
    # Reread jobs keep this immutable layout key even when they find the descriptor later.
    recipe = sha256(serialized.encode("utf-8")).hexdigest()
    sensor = str(context.get("sensor") or sensor_default).strip() or "Unspecified sensor"
    return sensor, recipe, serialized, _json(descriptor) if isinstance(descriptor, dict) and descriptor else None


def publish_project(project, path, library_id):
    """Atomically synchronize the saved labels and retractions for one project."""
    project_id, revision = project_key(project, library_id), project.settings.get(REVISION)
    if not project_id or not revision or library_id not in project.settings.get(LIBRARIES, ()):
        return
    standards = standards_for(project)
    sensor_default = project.settings.get("sensor", "Unspecified sensor")
    with closing(_database(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT id FROM profile").fetchone() != (library_id,):
            raise ValueError("The selected feature learning library has changed. Open it again to continue.")
        current = db.execute("SELECT revision FROM projects WHERE id=?", (project_id,)).fetchone()
        if current and current[0] > revision:
            return
        db.execute("INSERT INTO projects VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision",
                   (project_id, revision))
        db.execute("CREATE TEMP TABLE keep (id TEXT PRIMARY KEY)")
        db.execute("DELETE FROM labels WHERE project_id=?", (project_id,))
        for shot in project.draft_shots:
            if not _belongs_to(shot, library_id) or not (labels := _shot_labels(shot, standards)):
                continue
            sensor, recipe, context, descriptor = _training_record(shot, sensor_default)
            db.execute("INSERT INTO keep VALUES (?)", (shot.id,))
            db.execute("""
                INSERT INTO shots VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(project_id, shot_id) DO UPDATE SET
                  sensor=excluded.sensor, sensor_key=excluded.sensor_key, recipe=excluded.recipe, context=excluded.context,
                  descriptor=CASE WHEN shots.recipe=excluded.recipe THEN coalesce(excluded.descriptor, shots.descriptor)
                                  ELSE excluded.descriptor END
            """, (project_id, shot.id, sensor, sensor.casefold(), recipe, context, descriptor))
            db.executemany("INSERT INTO labels VALUES (?, ?, ?, ?)", ((project_id, shot.id, *label) for label in labels))
        db.execute("DELETE FROM shots WHERE project_id=? AND shot_id NOT IN (SELECT id FROM keep)", (project_id,))


def _automated_row(project_id, review_id, context):
    workflow = str(context["workflow"]).strip()
    sensor = str(context["sensor"]).strip() or "Unspecified sensor"
    status = context["status"]
    corrected = int(status == "Corrected" or bool(context.get("corrected")))
    return (project_id, review_id, workflow, sensor, sensor.casefold(), context["kind"], context["layer"], status,
            corrected, _json(context))


def publish_automated_project(project, path, library_id):
    """Synchronize reviewed outputs independently from manual survey examples."""
    project_id, revision = project_key(project, library_id), project.settings.get(_AUTOMATED_REVISION)
    if not project_id or not revision or library_id not in project.settings.get(_AUTOMATED_LIBRARIES, ()):
        return
    with closing(_database(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT id FROM profile").fetchone() != (library_id,):
            raise ValueError("The selected feature learning library has changed. Open it again to continue.")
        if _schema_version(db) == _MANUAL_VERSION:
            _create_automated_tables(db)
        current = db.execute("SELECT revision FROM automated_projects WHERE id=?", (project_id,)).fetchone()
        if current and current[0] > revision:
            return
        db.execute("INSERT INTO automated_projects VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision",
                   (project_id, revision))
        db.execute("DELETE FROM automated_reviews WHERE project_id=?", (project_id,))
        db.executemany("INSERT INTO automated_reviews VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (_automated_row(project_id, review_id, context)
                        for review_id, context in _automated_reviews(project, library_id)))


def pending_recipes(path, project_id):
    with closing(_database(path, readonly=True)) as db:
        rows = db.execute("SELECT shot_id, recipe, context FROM shots WHERE project_id=? AND descriptor IS NULL",
                          (project_id,)).fetchall()
    return [(shot, recipe, context) for shot, recipe, data in rows
            if (context := json.loads(data)).get("descriptor_status") == "needs_local_read"]


def publish_descriptors(path, project_id, records):
    with closing(_database(path)) as db, db:
        db.executemany("UPDATE shots SET descriptor=? WHERE project_id=? AND shot_id=? AND recipe=? AND descriptor IS NULL",
                       ((_json(descriptor), project_id, shot, recipe) for shot, recipe, descriptor in records))


def export_library(path, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new filename for the feature learning backup.")
    with NamedTemporaryFile(prefix="wylas-learning-", suffix=".tmp", dir=destination.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        with closing(_database(path, readonly=True)) as source, closing(sqlite3.connect(pending)) as backup:
            source.backup(backup)
        pending.rename(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination


def import_library(path, incoming):
    path, incoming = Path(path).resolve(), Path(incoming).resolve()
    if path.samefile(incoming):
        raise ValueError("Choose a different feature learning library to import.")
    projects = set()
    with closing(_database(incoming, readonly=True)) as source, closing(_database(path)) as target, target:
        source.execute("BEGIN")
        if source.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The selected feature learning backup failed its integrity check.")
        target.execute("BEGIN IMMEDIATE")
        for project_id, revision in source.execute("SELECT id, revision FROM projects"):
            current = target.execute("SELECT revision FROM projects WHERE id=?", (project_id,)).fetchone()
            if current and current[0] > revision:
                continue
            if current and current[0] == revision:
                target.executemany("UPDATE shots SET descriptor=? WHERE project_id=? AND shot_id=? AND recipe=? AND descriptor IS NULL",
                                   source.execute("SELECT descriptor, project_id, shot_id, recipe FROM shots "
                                                  "WHERE project_id=? AND descriptor IS NOT NULL", (project_id,)))
                continue
            target.execute("DELETE FROM projects WHERE id=?", (project_id,))
            target.execute("INSERT INTO projects VALUES (?, ?)", (project_id, revision))
            target.executemany("INSERT INTO shots VALUES (?, ?, ?, ?, ?, ?, ?)",
                               source.execute("SELECT * FROM shots WHERE project_id=?", (project_id,)))
            target.executemany("INSERT INTO labels VALUES (?, ?, ?, ?)",
                               source.execute("SELECT * FROM labels WHERE project_id=?", (project_id,)))
            projects.add(project_id)
        if _schema_version(source) == _VERSION:
            projects.update(_import_automated_reviews(source, target))
    return len(projects)


def _import_automated_reviews(source, target):
    snapshots = source.execute("SELECT id, revision FROM automated_projects").fetchall()
    if snapshots and _schema_version(target) == _MANUAL_VERSION:
        _create_automated_tables(target)
    for project_id, revision in snapshots:
        current = target.execute("SELECT revision FROM automated_projects WHERE id=?", (project_id,)).fetchone()
        if current and current[0] >= revision:
            continue
        target.execute("DELETE FROM automated_projects WHERE id=?", (project_id,))
        target.execute("INSERT INTO automated_projects VALUES (?, ?)", (project_id, revision))
        target.executemany("INSERT INTO automated_reviews VALUES (?,?,?,?,?,?,?,?,?,?)",
                           source.execute("SELECT * FROM automated_reviews WHERE project_id=?", (project_id,)))
        yield project_id
