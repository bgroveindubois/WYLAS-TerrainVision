"""Manual-save verification and reusable placement records for a calibrated flight."""

from copy import deepcopy
from hashlib import sha256
from functools import lru_cache
from math import isfinite
from pathlib import Path
import json

from pix4d_alignment import apply_photo_adjustment, normalize_photo_adjustment
from pix4d_photo import PHOTO_PROJECT_KEY, enable_photo_alignment, photo_placement_basis, photo_reference_sources
from project_data import timestamp, write_json


VERTICAL_QC_TOLERANCE_M = 0.03048


def verification_setup(project, manifest):
    from geo_io import CoordinateFrame

    frame = CoordinateFrame(project)
    setup = manifest.get("height_setup") or manifest.get("alignment") or {}
    options = {"height_mode": setup.get("height_mode", "same"), "coordinate_mode": setup.get("coordinate_mode", "calibrated"),
               "z_unit": setup.get("z_unit")}
    if setup.get("xy_unit", "auto") != "auto":
        options["xy_unit"] = setup["xy_unit"]
    placement = manifest.get("placement", {})
    basis = photo_placement_basis(manifest, frame, project, options)
    if placement and placement.get("basis") != basis:
        raise ValueError("Review the flight placement after the change to the survey or coordinate settings.")
    state = enable_photo_alignment(manifest, frame, project=project, **options,
                                   site_adjustment=placement.get("adjustment", (manifest.get("alignment") or {}).get("site_adjustment")))
    return frame, options, basis, state["alignment"]


def verification_keys(project, manifest):
    _, _, basis, alignment = verification_setup(project, manifest)
    shift = normalize_photo_adjustment(alignment.get("site_adjustment"))

    def digest(value):
        return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    return digest([basis, shift["factor"], shift["origin"], shift["shift"][:2]]), digest([basis, shift])


def workflow_status(project, manifest):
    if not manifest:
        return {}
    try:
        xy, xyz = verification_keys(project, manifest)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        return {}
    record = manifest.get("verification", {})
    colmap = record.get("colmap", {})
    colmap_path = Path(colmap["folder"]) if colmap.get("folder") else None
    image_files = colmap_path / "sparse" / "0" if colmap_path else None
    return {
        "horizontal": record.get("horizontal", {}).get("key") == xy,
        "vertical": record.get("vertical", {}).get("key") == xyz,
        "colmap": bool(colmap_path and colmap.get("calibration_id") == manifest["calibration_id"]
                       and all((image_files / filename).is_file() for filename in ("cameras.txt", "images.txt"))),
    }


def save_check(project, manifest, stage, details=None):
    xy, xyz = verification_keys(project, manifest)
    result = deepcopy(manifest)
    result.setdefault("reference_sources", photo_reference_sources(project))
    verified = result.setdefault("verification", {})
    verified[stage] = {"key": xy if stage == "horizontal" else xyz, "at": timestamp(), **(details or {})}
    if stage == "vertical":
        result["alignment"] = verification_setup(project, result)[-1]
    return result


def preserve_photo_references(project):
    """Anchor a legacy saved flight before adding unrelated survey sources."""
    manifest = project.settings.get(PHOTO_PROJECT_KEY)
    if manifest and "reference_sources" not in manifest and workflow_status(project, manifest).get("horizontal"):
        project.settings[PHOTO_PROJECT_KEY] = {**manifest, "reference_sources": photo_reference_sources(project)}


def _verification_evidence(manifest):
    verification = manifest.get("verification", {})
    stages = {stage: verification.get(stage) for stage in ("horizontal", "vertical", "vertical_qc")}
    return sha256(json.dumps(stages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=4)
def _saved_keys(path, _mtime, _size):
    saved = json.loads(path.read_text(encoding="utf-8-sig"))["settings"][PHOTO_PROJECT_KEY]
    return saved["calibration_id"], _verification_evidence(saved)


def verified_on_disk(project, manifest):
    """Require the placement confirmations to match a successfully saved project snapshot."""
    status = workflow_status(project, manifest)
    if not status.get("horizontal") or not status.get("vertical") or not project.path:
        return False
    try:
        path = Path(project.path)
        metadata = path.stat()
        saved = _saved_keys(path, metadata.st_mtime_ns, metadata.st_size)
        return saved == (manifest["calibration_id"], _verification_evidence(manifest))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def apply_vertical_marks(project, manifest, target, measured, records):
    """Hold verified XY and use photo marks to determine the remaining Z shift."""
    _, _, basis, alignment = verification_setup(project, manifest)
    revised = deepcopy(manifest)
    adjustment = normalize_photo_adjustment(alignment.get("site_adjustment"))
    unplaced = apply_photo_adjustment(adjustment, measured, inverse=True)
    correction = float(target[2]) - float(measured[2])
    adjustment["shift"][2] = float(target[2]) - float(unplaced[2])
    placement = dict(revised.get("placement", {}))
    placement.update(adjustment=normalize_photo_adjustment(adjustment), basis=basis)
    revised["placement"] = placement
    return save_check(project, revised, "vertical", {"target": list(target), "fitted": list(measured),
                                                     "unplaced_xyz": unplaced.tolist(), "delta_z": correction,
                                                     "photo_marks": records})


def zero_local_placement(project, manifest, method):
    """Start from the selected CRS and height datum with zero additional site adjustment."""
    setup = manifest.get("height_setup") or manifest.get("alignment") or {}
    references = photo_reference_sources(project)
    _, options, basis, _ = verification_setup(project, {**manifest, "height_setup": setup, "placement": {},
                                                       "alignment": {}, "reference_sources": references})
    result = deepcopy(manifest)
    result.pop("alignment", None)
    result["height_setup"] = options
    result["reference_sources"] = references
    result["placement_method"] = method
    result["placement"] = {"basis": basis, "adjustment": normalize_photo_adjustment()}
    return result


def _control_evidence(control):
    return {key: deepcopy(control[key]) for key in ("id", "label", "description", "xyz", "source", "source_xyz",
                                                    "height_reference", "input_height_reference", "input_height")
            if key in control}


def apply_control_marks(project, manifest, control, measured, records, *, hold_xy):
    """Fit a local shift to one survey control observed in calibrated photographs."""
    target = control["xyz"]
    if hold_xy:
        result = apply_vertical_marks(project, manifest, target, measured, records)
        result["verification"]["vertical"].update(method="Control photo mark fit", control=_control_evidence(control))
        return result
    _, _, basis, alignment = verification_setup(project, manifest)
    adjustment = normalize_photo_adjustment(alignment.get("site_adjustment"))
    delta = [float(official) - float(photo) for official, photo in zip(target, measured, strict=True)]
    unplaced = apply_photo_adjustment(adjustment, measured, inverse=True)
    baseline = apply_photo_adjustment({**adjustment, "shift": [0., 0., 0.]}, unplaced)
    adjustment["shift"] = [float(official) - float(photo) for official, photo in zip(target, baseline, strict=True)]
    revised = deepcopy(manifest)
    revised["placement"] = {"basis": basis, "adjustment": normalize_photo_adjustment(adjustment)}
    evidence = dict(method="Control photo mark fit", control=_control_evidence(control), target=list(target),
                    fitted=list(measured), unplaced_xyz=unplaced.tolist(), delta_xyz=delta, delta_z=delta[2], photo_marks=records)
    return save_check(project, save_check(project, revised, "horizontal", evidence), "vertical", evidence)


def check_control_elevation(project, manifest, control, measured, marks):
    """Report vertical residual at fixed placement. A failed check requires review."""
    frame, _, _, _ = verification_setup(project, manifest)
    _, key = verification_keys(project, manifest)
    target = control["xyz"]
    delta = float(target[2]) - float(measured[2])
    if not isfinite(delta):
        raise ValueError("The control and photo elevations must be finite.")
    residual_m = abs(delta) * frame.vertical_factor
    qc = dict(key=key, at=timestamp(), method="Vertical control QC", control=_control_evidence(control),
              target=list(target), fitted=list(measured), delta_z=delta, residual_m=residual_m,
              tolerance_m=VERTICAL_QC_TOLERANCE_M, passed=residual_m <= VERTICAL_QC_TOLERANCE_M + 1e-9,
              photo_marks=marks)
    result = deepcopy(manifest)
    verification = result.setdefault("verification", {})
    verification.setdefault("vertical_qc", []).append(qc)
    if qc["passed"]:
        return save_check(project, result, "vertical", qc), qc
    verification.pop("vertical", None)
    result.pop("alignment", None)
    return result, qc


def rebind_relocated_grids(project, manifest, previous):
    """Carry valid confirmations through a byte-for-byte copy of the project's geoid grids."""
    result = deepcopy(manifest)
    _, _, basis, _ = verification_setup(project, {**result, "placement": {}})
    if result.get("placement"):
        result["placement"]["basis"] = basis
    keys = verification_keys(project, result)
    for stage, old, new in zip(("horizontal", "vertical"), previous, keys, strict=True):
        record = result.get("verification", {}).get(stage, {})
        if record.get("key") == old:
            record["key"] = new
    for record in result.get("synced_marks", ()):
        if record.get("verification_key") == previous[1]:
            record["verification_key"] = keys[1]
    if result.get("alignment"):
        result["alignment"] = verification_setup(project, result)[-1]
    return result


def flight_cache_path(manifest):
    return Path(manifest["flights_root"]) / f"WYLAS-flight-{manifest['calibration_id'][:16]}.json"


def write_flight_cache(project, manifest):
    if not verified_on_disk(project, manifest):
        raise ValueError("Save the verified flight in the project before publishing a reusable setup.")
    _, options, basis, alignment = verification_setup(project, manifest)
    path = flight_cache_path(manifest)
    write_json(path, {"format": "WYLAS verified flight", "version": 1, "calibration_id": manifest["calibration_id"],
                      "frame": basis["frame"], "height_setup": options,
                      "placement_method": manifest.get("placement_method"),
                      "placement": {**manifest.get("placement", {}),
                                    "adjustment": normalize_photo_adjustment(alignment.get("site_adjustment"))},
                      "verification": deepcopy(manifest["verification"])})
    return path


def reusable_flight_setup(project, manifest):
    path = flight_cache_path(manifest)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if (value["format"], value["version"], value["calibration_id"]) != (
                "WYLAS verified flight", 1, manifest["calibration_id"]):
            return None
        if value["frame"] != verification_setup(project, {**manifest, "height_setup": value["height_setup"]})[2]["frame"]:
            return None
        return value
    except (OSError, TypeError, KeyError, ValueError, RuntimeError):
        return None
