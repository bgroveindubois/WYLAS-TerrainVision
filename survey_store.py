"""Control records, survey catalog snapshots, and portable adjustment reports."""

from codecs import BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from contextlib import closing, contextmanager
import csv
import hashlib
from html import escape
from io import TextIOWrapper
from itertools import chain, islice
import json
from math import isfinite
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from project_data import timestamp


_POSITIONAL_COLUMNS = dict(point=0, north=1, east=2, height=3)
_PNEZD_HEADERS = {
    "point": ("p", "point", "pointnumber", "pointno", "number", "pointid", "pointname", "name"),
    "north": ("n", "north", "northing"),
    "east": ("e", "east", "easting"),
    "height": ("z", "elev", "elevation", "height", "orthometricheight", "ellipsoidheight", "ellipsoidalheight",
               "ellipsoidheightglobal", "ellipsoidalheightglobal"),
    "description": ("d", "desc", "description", "rawdescription"),
    "feature_code": ("code", "pointcode", "featurecode"),
}
_PNEZD_HEADER_NAMES = {name: field for field, names in _PNEZD_HEADERS.items() for name in names}
_CHECK_CODE = re.compile(r"^(CK|CHK|CHECK)(?:[ _-]?(?:POINT|PT))?(?:\b|\d)", re.IGNORECASE)
_GCP_CODE = re.compile(r"^GCP(?:\b|\d)", re.IGNORECASE)


@contextmanager
def _open_point_file(path):
    with Path(path).open("rb") as binary:
        marker = binary.peek(4)[:4]
        if marker.startswith((BOM_UTF32_LE, BOM_UTF32_BE)):
            encoding = "utf-32"
        elif marker.startswith((BOM_UTF16_LE, BOM_UTF16_BE)):
            encoding = "utf-16"
        else:
            encoding = "utf-8-sig"
        with TextIOWrapper(binary, encoding=encoding, newline="") as text:
            yield text


def _point_rows(stream):
    for line_number, line in enumerate(stream, 1):
        if not line.strip() or line.lstrip().startswith(("#", ";")):
            continue
        for delimiter in ("\t", ",", ";"):
            if delimiter in line:
                fields = next(csv.reader([line], delimiter=delimiter))
                if len(fields) >= 4:
                    break
        else:
            fields = line.split(maxsplit=4)
        yield line_number, fields


def _point_header(fields):
    columns = {}
    for index, name in enumerate(fields):
        key = _PNEZD_HEADER_NAMES.get(re.sub(r"[^a-z0-9]", "", name.casefold()))
        if key is not None:
            columns.setdefault(key, index)
    return columns if _POSITIONAL_COLUMNS.keys() <= columns.keys() else None


def _point_location(fields, columns):
    label = fields[columns["point"]].strip()
    xyz = [float(fields[columns[key]]) for key in ("east", "north", "height")]
    if not label or not all(isfinite(value) for value in xyz):
        raise ValueError
    return label, xyz


def survey_point_file_kind(path):
    """Recognize survey headers and sample positional point records for names and codes."""
    try:
        with _open_point_file(path) as stream:
            rows = _point_rows(stream)
            _, fields = next(rows, (0, ()))
            if columns := _point_header(fields):
                return "ellipsoid" if "ellipsoid" in fields[columns["height"]].casefold() else "pnezd"
            for record in chain((fields,), (fields for _, fields in islice(rows, 127))):
                label, _ = _point_location(record, _POSITIONAL_COLUMNS)
                if label.isdecimal():
                    # A numeric identifier needs a name or description elsewhere to distinguish it from XYZ.
                    if len(record) < 5 or not record[4].strip():
                        continue
                    evidence = record[4]
                else:
                    evidence = label
                try:
                    float(evidence)
                except ValueError:
                    return "pnezd"
                if not label.isdecimal():
                    return None
    except (OSError, IndexError, ValueError, csv.Error):
        return None
    return None


def import_pnezd(path):
    """Read named or positional PNEZD coordinates and retain any explicit height reference."""
    path = Path(path)
    points = []
    with _open_point_file(path) as stream:
        rows = _point_rows(stream)
        first = next(rows, None)
        columns = _point_header(first[1]) if first is not None else None
        metadata = {}
        if columns:
            height_column = first[1][columns["height"]].strip()
            if "ellipsoid" in height_column.casefold():
                metadata = dict(height_reference="ellipsoid", height_column=height_column)
            elif "orthometric" in height_column.casefold():
                metadata = dict(height_reference="orthometric", height_column=height_column)
        elif first is not None:
            rows = chain((first,), rows)
        for line_number, fields in rows:
            try:
                label, xyz = _point_location(fields, columns or _POSITIONAL_COLUMNS)
            except (IndexError, ValueError) as error:
                raise ValueError(f"PNEZD record {line_number} requires a point name or number, northing, easting, and elevation.") from error
            if columns:
                optional_fields = dict(enumerate(fields))
                raw_code = optional_fields.get(columns.get("feature_code"), "")
                raw_description = optional_fields.get(columns.get("description"), "")
                if not raw_description.strip():
                    raw_description = raw_code
                code, description = raw_code.strip(), raw_description.strip()
            else:
                raw_description = ",".join(fields[4:])
                code, description = "", ", ".join(field.strip() for field in fields[4:])
            check = _CHECK_CODE.match(code or description)
            point = dict(id=uuid4().hex, label=label, xyz=xyz, description=description,
                         source=str(path), source_row=line_number, use="holdout" if check else "include", **metadata)
            if raw_description != description:
                point["raw_description"] = raw_description
            if code:
                point["feature_code"] = code
            points.append(point)
    if not points:
        raise ValueError("The PNEZD file has no control points.")
    return points


def available_controls(project):
    controls = []
    for point in project.survey_control:
        terms = (point.get("feature_code") or "").split(maxsplit=1)
        description = point.get("description", "").lstrip()
        if terms:
            code = terms[0].upper()
        elif check := _CHECK_CODE.match(description):
            code = check.group(1).upper()
        else:
            code = "GCP" if _GCP_CODE.match(description) else ""
        controls.append(dict(point, feature_code=code))
    for shot in project.draft_shots:
        codes = tuple(entry.code for entry in shot.feature_assignments)
        checkpoint = next((value for value in codes if _CHECK_CODE.match(value)), "")
        if len(shot.xyz) == 3 and (shot.use_as_control or "GCP" in codes or checkpoint):
            code = checkpoint or ("GCP" if "GCP" in codes else shot.code)
            controls.append(dict(id=shot.id, label=shot.source_point_name or str(shot.point_number), xyz=shot.xyz,
                                 description=shot.description or code,
                                 source="Drafted point", use="holdout" if checkpoint else "include", feature_code=code))
    return controls


def _as_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def persist_geoid_grids(project, target):
    """Copy each model grid once into the saved project so it travels with its LAS."""
    directory = target.parent / f"{target.stem}_data" / "Survey" / "Geoid"
    grids = {}
    for dataset in project.datasets:
        if not dataset.geoid:
            continue
        source = Path(dataset.geoid["grid"])
        if source.parent == directory and source.is_file():
            continue
        if source not in grids:
            directory.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()[:16]
            output = directory / f"{digest}-{source.name}"
            if not output.exists():
                temporary = output.with_name(f".{uuid4().hex}.tmp")
                try:
                    shutil.copy2(source, temporary)
                    temporary.replace(output)
                finally:
                    temporary.unlink(missing_ok=True)
            grids[source] = output
        dataset.geoid = {**dataset.geoid, "grid": str(grids[source])}


def publish_registry(project, target, datasets):
    """Publish an immutable SQLite snapshot before atomically writing the project manifest."""
    catalog = [(item["id"], item["kind"], item["group"], _as_json(item)) for item in datasets]
    controls = [(item["id"], _as_json(item)) for item in project.survey_control]
    adjustments = [(item["id"], item["at"], _as_json(item)) for item in project.survey_adjustments]
    photo = project.settings.get("pix4d_photos")
    content = [catalog, controls, adjustments]
    if photo:
        content.append(photo)
    identity = hashlib.sha256(_as_json(content).encode("utf-8")).hexdigest()[:24]
    directory = target.parent / f"{target.stem}_data" / "Survey"
    directory.mkdir(parents=True, exist_ok=True)
    registry = directory / f"{identity}.sqlite3"
    if not registry.exists():
        staged = directory / f".{uuid4().hex}.sqlite3"
        try:
            with closing(sqlite3.connect(staged)) as database, database:
                database.executescript("""
                    PRAGMA user_version=1;
                    CREATE TABLE dataset (id TEXT PRIMARY KEY, kind TEXT NOT NULL, group_name TEXT NOT NULL, record TEXT NOT NULL);
                    CREATE INDEX dataset_group ON dataset (kind, group_name);
                    CREATE TABLE control (id TEXT PRIMARY KEY, record TEXT NOT NULL);
                    CREATE TABLE adjustment (id TEXT PRIMARY KEY, at TEXT NOT NULL, record TEXT NOT NULL);
                """)
                database.executemany("INSERT INTO dataset VALUES (?, ?, ?, ?)", catalog)
                database.executemany("INSERT INTO control VALUES (?, ?)", controls)
                database.executemany("INSERT INTO adjustment VALUES (?, ?, ?)", adjustments)
                if photo:
                    database.execute("CREATE TABLE photo_setup (calibration_id TEXT PRIMARY KEY, record TEXT NOT NULL)")
                    database.execute("INSERT INTO photo_setup VALUES (?, ?)", (photo["calibration_id"], _as_json(photo)))
            staged.replace(registry)
        except sqlite3.Error as error:
            raise ValueError(f"Could not save the survey database: {error}") from error
        finally:
            staged.unlink(missing_ok=True)
    if project.survey_adjustments:
        reports = directory / "Reports"
        reports.mkdir(exist_ok=True)
        for adjustment in project.survey_adjustments:
            report = reports / f"Georeference-{adjustment['id']}.html"
            if not report.exists():
                report.write_text(adjustment["html"], encoding="utf-8")
    return registry


def read_registry(project, path):
    if not path.is_file():
        raise ValueError(f"Locate the survey database alongside the project before opening it: {path.name}")
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as database:
            project.survey_control = [json.loads(record) for record, in database.execute("SELECT record FROM control ORDER BY rowid")]
            project.survey_adjustments = [json.loads(record) for record, in database.execute("SELECT record FROM adjustment ORDER BY rowid")]
            if database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='photo_setup'").fetchone():
                photo = database.execute("SELECT record FROM photo_setup").fetchone()
                if photo:
                    project.settings["pix4d_photos"] = json.loads(photo[0])
    except sqlite3.Error as error:
        raise ValueError(f"Could not open the project survey database: {error}") from error


def make_adjustment(project, sources, imagery, frame, pairs, options, fit):
    names = [item.name for item in sources]
    identifier = uuid4().hex
    report = dict(id=identifier, at=timestamp(), target_ids=[item.id for item in sources],
                  imagery_ids=[item.id for item in imagery], sources=names, imagery=[item.name for item in imagery],
                  geoid=[{"source": item.name, **item.geoid} for item in sources if item.geoid],
                  project_crs=frame.project_crs.to_string() if frame.project_crs else "Local engineering",
                  units=(frame.horizontal_unit, frame.vertical_unit), pairs=pairs, options=options,
                  recipe=fit.recipe, summary=fit.summary, residuals=list(fit.residuals))
    report["html"] = _report_html(project.name, report, frame)
    return report


def _report_html(project_name, record, frame):
    e = lambda value: escape(str(value))
    summary, pairs = record["summary"], record["pairs"]
    details = [f"<tr><th>{e(key.replace('_', ' ').title())}</th><td>{e(value)}</td></tr>"
               for key, value in summary.items()]
    rows = []
    for residual in record["residuals"]:
        point = pairs[residual["index"]]
        pos = lambda xyz: ", ".join(f"{value:.5f}" for value in xyz)
        values = residual["residual_xyz_m"]
        vector = None if values is None else [values[0] / frame.horizontal_factor, values[1] / frame.horizontal_factor,
                                              values[2] / frame.vertical_factor]
        distance = residual["distance_3d_m"]
        cells = [point["label"], point.get("description", ""), residual["role"], pos(point["control_xyz"]),
                 point.get("provenance", {}).get("method", "Entered coordinate"),
                 pos(point["cloud_xyz"]), pos(vector) if vector is not None else "—",
                 f"{distance / frame.horizontal_factor:.5f}" if distance is not None else "—"]
        rows.append("<tr>" + "".join(f"<td>{e(value)}</td>" for value in cells) + "</tr>")
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Georeference report</title>'
            '<style>body{font:15px system-ui;margin:2em;color:#142733} h2{margin-top:1.5em}'
            'table{border-collapse:collapse;margin:0.7em 0} th,td{border:1px solid #9db0b9;padding:6px;text-align:left}'
            'th{background:#eef5f7} pre{white-space:pre-wrap}</style>'
            f'<h1>Georeference report</h1><p>{e(project_name)} · {e(record["at"])} · {e(record["project_crs"])}</p>'
            f'<p>Clouds {e(", ".join(record["sources"]))}. Imagery {e(", ".join(record["imagery"]) or "unchanged")}.</p>'
            f'<p>Horizontal units {e(frame.horizontal_unit)}. Elevation units {e(frame.vertical_unit)}.</p>'
            f'<p>Geoid models {e(", ".join(item["model"] for item in record["geoid"]) or "no geoid conversion") }.</p>'
            f'<h2>Fit and check statistics in meters</h2><table>{"".join(details)}</table>'
            '<h2>Control observations</h2><table><tr><th>Point</th><th>Description</th><th>Use</th><th>Control E,N,Z</th><th>Match method</th>'
            '<th>Cloud E,N,Z</th><th>Residual E,N,Z</th><th>3D residual in horizontal units</th></tr>'
            f'{"".join(rows)}</table><h2>Transform parameters</h2><pre>{e(json.dumps(record["recipe"], indent=2))}</pre>'
            '</html>')
