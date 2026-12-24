"""Optimized PIX4Dmapper camera inputs and survey-point photo associations."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import os

import numpy as np
from pyproj import CRS, Transformer
from pyproj.enums import TransformDirection
from scipy.spatial.transform import Rotation

from pix4d_alignment import apply_photo_adjustment, normalize_photo_adjustment
from project_data import GRID_GROUND, UNITS, write_json


PHOTO_PROJECT_KEY = "pix4d_photos"
PHOTO_HEIGHT_MODES = {
    "same": "Same height datum · unit conversion only",
    "geoid18": "PIX4D ellipsoid to project NAVD88 · GEOID18 (CONUS)",
}
PHOTO_COORDINATE_MODES = {
    "calibrated": "Use the calibrated PIX4D coordinate system",
    "project": "Use the same XY numbers as the WYLAS project",
}
_GEOID18_GRID = Path(__file__).resolve().parent / "resources" / "us_noaa_g2018u0.tif"
_CALIBRATION_SUFFIX = "_calibrated_camera_parameters.txt"
_PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_CALIBRATION_LOCATION = Path("1_initial") / "params"


@dataclass(frozen=True)
class CalibratedPhoto:
    name: str
    width: int
    height: int
    intrinsics: list
    radial: list
    tangential: list
    center: list
    rotation: list


def camera_export(selection):
    """Resolve one optimized camera export using the standard PIX4D output layout."""
    if isinstance(selection, str) and not selection.strip():
        raise ValueError("Choose a PIX4D project or its optimized camera export from 1_initial/params.")
    selection = Path(selection)
    if selection.is_file() and selection.name.casefold().endswith(_CALIBRATION_SUFFIX):
        return selection.resolve()
    if selection.is_file() and selection.suffix.casefold() == ".p4d":
        searches = [selection.with_suffix("") / _CALIBRATION_LOCATION, selection.parent / _CALIBRATION_LOCATION]
    elif selection.is_file() and selection.name.casefold() == "report.xml":
        parent = selection.parent
        if parent.name.casefold() == "report":
            searches = [parent.parent / "params"]
        elif parent.name.casefold() == "1_initial":
            searches = [parent / "params"]
        else:
            searches = [parent / _CALIBRATION_LOCATION]
    elif selection.is_dir():
        kind = selection.name.casefold()
        if kind == "params":
            searches = [selection]
        elif kind == "1_initial":
            searches = [selection / "params"]
        elif kind == "report" and selection.parent.name.casefold() == "1_initial":
            searches = [selection.parent / "params"]
        else:
            searches = [selection / _CALIBRATION_LOCATION, selection / "params", selection]
    else:
        raise ValueError(
            "Choose a PIX4Dmapper .p4d project, report.xml, the project output folder, or "
            "*_calibrated_camera_parameters.txt in 1_initial/params."
        )
    files = sorted({path.resolve() for folder in searches if folder.is_dir() for path in folder.iterdir()
                    if path.is_file() and path.name.casefold().endswith(_CALIBRATION_SUFFIX)})
    if len(files) == 1:
        return files[0]
    if files:
        paths = "\n".join(map(str, files))
        raise ValueError(f"Several optimized camera exports were found. Select the intended file directly.\n{paths}")
    paths = "\n".join(map(str, searches))
    raise ValueError(f"No *{_CALIBRATION_SUFFIX} was found. In the PIX4D project output, look under "
                     f"1_initial/params. Searched these folders.\n{paths}")


def _calibration_project(calibration):
    params = calibration.parent
    initial = params.parent
    if params.name.casefold() == "params" and initial.name.casefold() == "1_initial":
        return initial.parent
    return None


def _height_evidence(calibration):
    """Read available report settings without assigning a camera height datum."""
    project = _calibration_project(calibration)
    if project is None:
        return None
    path = project / "1_initial" / "report" / "report.xml"
    try:
        coordinates = ElementTree.parse(path).find("./{*}coordinateSystem")
    except (OSError, ElementTree.ParseError):
        return None
    if coordinates is None:
        return None
    evidence = {}
    for label, section in (("input", "images"), ("output", "output")):
        horizontal = coordinates.find(f"./{{*}}{section}/{{*}}horizontal")
        vertical = coordinates.find(f"./{{*}}{section}/{{*}}vertical")
        if horizontal is not None:
            if crs := horizontal.get("wkt"):
                evidence[f"{label}_horizontal_crs"] = crs
            if units := horizontal.get("linearUnits"):
                evidence[f"{label}_linear_units"] = units
        if vertical is not None:
            if reference := vertical.get("altitudeReference"):
                evidence[f"{label}_vertical_reference"] = reference
            try:
                shift = float(vertical.get("geoidHeight", ""))
            except ValueError:
                continue
            if isfinite(shift):
                evidence[f"{label}_geoid_shift"] = shift
    return dict(report=str(path), **evidence) if evidence else None


def _calibration_descriptor(selection, calibration, prefix):
    selected = Path(selection)
    if selected.suffix.casefold() == ".p4d" and selected.is_file():
        return selected.resolve()
    project = _calibration_project(calibration)
    if project is None:
        return None
    candidates = {folder / f"{stem}.p4d" for folder in (project, project.parent) for stem in (prefix, project.name)}
    available = [path for path in candidates if path.is_file()]
    return available[0] if len(available) == 1 else None


def _camera_rows(path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not lines or lines[0].lower().split() != ["filename", "imagewidth", "imageheight"]:
        raise ValueError("Expected the optimized PIX4Dmapper camera export. Geotag text and .p4r ray data do not contain this model.")
    return lines


def read_cameras(path):
    """Read the documented K, lens coefficients, centered camera position and R blocks."""
    rows = _camera_rows(Path(path))
    if len(rows) < 16 or (len(rows) - 7) % 10:
        raise ValueError("The PIX4D camera export has an incomplete camera block.")
    names = set()
    cameras = []
    for offset in range(7, len(rows), 10):
        try:
            name, width, height = rows[offset].rsplit(maxsplit=2)
            name = name.strip('"')
            width, height = int(width), int(height)
            values = [list(map(float, row.split())) for row in rows[offset + 1:offset + 10]]
            if ([len(value) for value in values] != [3, 3, 3, 3, 2, 3, 3, 3, 3]
                    or not all(np.isfinite(value).all() for value in values)
                    or min(width, height) < 1 or not name
                    or np.any(np.asarray(values[:3]).diagonal() <= 0)
                    or not np.allclose(values[2], [0, 0, 1], atol=1e-8, rtol=0)):
                raise ValueError
            rotation = np.asarray(values[-3:])
            if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6, rtol=0)
                    or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)):
                raise ValueError
            key = name.replace("\\", "/").casefold()
            if key in names:
                raise ValueError("Duplicate calibrated image name")
        except ValueError as error:
            raise ValueError(f"Invalid optimized camera block at camera {len(cameras) + 1}. {error}".rstrip()) from error
        names.add(key)
        cameras.append(CalibratedPhoto(name, width, height, values[:3], *values[3:6], values[-3:]))
    return cameras


def _basename(name):
    return name.replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _original_locations(project):
    if project is None:
        return {}
    result = defaultdict(list)
    try:
        tree = ElementTree.parse(project)
    except (OSError, ElementTree.ParseError) as error:
        raise ValueError(f"Could not read image paths from {project.name}. {error}") from error
    for node in tree.iterfind(".//{*}image"):
        raw = node.get("path")
        if raw:
            result[_basename(raw)].append((project.parent / raw).resolve())
    return result


def resolve_photo_paths(cameras, flights, p4d=None, *, diagnostics=None):
    """Use the selected flights tree and prefer a uniquely matching source path from the .p4d."""
    flights = Path(flights).resolve()
    from PySide6.QtGui import QImageReader

    if not flights.is_dir():
        raise ValueError(f"Choose an existing raw drone flights folder containing the original full-size photographs.\n{flights}")
    original = _original_locations(Path(p4d)) if p4d else {}
    indexed = defaultdict(list)
    wanted = {_basename(camera.name) for camera in cameras}
    jpeg_extensions = {".jpg", ".jpeg"}
    wanted_jpeg = {Path(name).stem for name in wanted if Path(name).suffix in jpeg_extensions}
    jpeg_by_stem = defaultdict(list)
    seen_roots, scan_errors = set(), []
    file_count = 0
    for directory, subdirs, names in os.walk(flights, followlinks=True, onerror=scan_errors.append):
        local = Path(directory)
        try:
            physical = local.resolve()
        except (OSError, RuntimeError) as error:
            scan_errors.append(error)
            subdirs.clear()
            continue
        if physical in seen_roots:
            subdirs.clear()
            continue
        seen_roots.add(physical)
        subdirs[:] = sorted(name for name in subdirs if name != "__MACOSX")
        for name in sorted(names):
            key = name.casefold()
            suffix = Path(key).suffix
            if suffix not in _PHOTO_TYPES:
                continue
            file_count += 1
            path = local / name
            if key in wanted:
                indexed[key].append(path)
            if suffix in jpeg_extensions and Path(key).stem in wanted_jpeg:
                jpeg_by_stem[Path(key).stem].append(path)
    result = []
    outside_folders = []
    for camera in cameras:
        name = _basename(camera.name)
        expected = camera.width, camera.height
        paths, rejected, unreadable = [], [], []
        jpeg_alternates = []
        if Path(name).suffix in jpeg_extensions:
            jpeg_alternates = [path for path in jpeg_by_stem[Path(name).stem] if path.name.casefold() != name]

        for alias, group in ((False, indexed[name]), (True, jpeg_alternates)):
            for path in group:
                reader = QImageReader(str(path))
                size = reader.size()
                if (size.width(), size.height()) == expected:
                    paths.append(path)
                elif size.isValid():
                    rejected.append((path, size))
                else:
                    unreadable.append((path, reader.errorString()))
            if paths:
                break
        recorded = set(original.get(name, ()))
        logical = {path.resolve(): path for path in paths}
        preferred = [logical[path] for path in recorded if path in logical]
        paths = preferred if len(preferred) == 1 else list(logical.values())
        outside = [] if paths else [path for path in sorted(recorded) if not path.is_relative_to(flights) and path.is_file()]
        outside_folders.extend(path.parent for path in outside)
        wrong_size = not paths and not outside and bool(rejected)
        relative = lambda path: path.relative_to(flights).as_posix()
        if len(paths) == 1:
            note = "Matched the original JPEG name with a different extension." if alias else ""
        elif len(paths) > 1:
            note = "Several photos have the expected name and dimensions."
        elif outside:
            note = "PIX4D recorded an existing photo outside the selected folder."
        elif wrong_size:
            note = f"Expected {camera.width} × {camera.height}. " + ", ".join(
                f"{relative(path)} ({size.width()} × {size.height()})" for path, size in rejected[:3])
        elif unreadable:
            note = "Photo could not be read. " + ", ".join(f"{relative(path)} ({error})" for path, error in unreadable[:3])
        else:
            note = "No original photo with this name was found in the selected folder or its subfolders."
        result.append(dict(path=paths[0].relative_to(flights).as_posix() if len(paths) == 1 else "",
                           candidates=[path.relative_to(flights).as_posix() for path in paths] if len(paths) > 1 else [],
                           wrong_size=wrong_size, unreadable=not paths and not outside and not rejected and bool(unreadable),
                           outside_selected=[str(path) for path in outside], match_note=note))
    if diagnostics is not None:
        diagnostics.update(photo_files=file_count, folders=len(seen_roots), skipped_folders=len(scan_errors))
        if outside_folders:
            try:
                common = Path(os.path.commonpath([flights, *outside_folders]))
                if common != common.parent and common != flights:
                    diagnostics["suggested_parent"] = str(common)
            except ValueError:
                pass  # Multiple volumes have no common selectable folder.
    return result


def _verified_offset(path, cameras, offset):
    """Cross-check that the offset and centered poses belong to the same export."""
    if not path.is_file():
        return
    expected = {camera.name.casefold(): np.asarray(camera.center) + offset for camera in cameras}
    for row in path.read_text(encoding="utf-8-sig").splitlines()[1:]:
        if not row.strip():
            continue
        name, x, y, z, *_ = row.rsplit(maxsplit=6)
        if name.casefold() in expected and not np.allclose(expected[name.casefold()], [float(x), float(y), float(z)],
                                                          atol=1e-4, rtol=0):
            raise ValueError("The PIX4D external camera positions disagree with the camera export and offset.")


def build_photo_manifest(source, flights, *, p4d=None):
    calibration = camera_export(source)
    cameras = read_cameras(calibration)
    prefix = calibration.name[:-len(_CALIBRATION_SUFFIX)]
    offset_path = calibration.with_name(prefix + "_offset.xyz")
    crs_path = calibration.with_name(prefix + "_wkt.prj")
    missing = [path.name for path in (offset_path, crs_path) if not path.is_file()]
    if missing:
        raise ValueError(f"Missing PIX4D sidecar files in {calibration.parent}. Keep each file from 1_initial/params "
                         f"beside the camera export.\n" + "\n".join(missing))
    offset = list(map(float, offset_path.read_text(encoding="utf-8-sig").split()))
    if len(offset) != 3 or not np.isfinite(offset).all():
        raise ValueError(f"{offset_path.name} must contain three finite coordinates.")
    source_crs = CRS.from_user_input(crs_path.read_text(encoding="utf-8-sig").strip())
    if not source_crs.is_projected:
        raise ValueError(f"{crs_path.name} must describe the projected PIX4D output CRS.")
    _verified_offset(calibration.with_name(prefix + "_calibrated_external_camera_parameters.txt"), cameras, offset)
    if p4d is None:
        p4d = _calibration_descriptor(source, calibration, prefix)
    flights = Path(flights).resolve()
    diagnostics = {}
    matched = resolve_photo_paths(cameras, flights, p4d, diagnostics=diagnostics)
    source_id = sha256(calibration.read_bytes() + repr(offset).encode() + source_crs.to_wkt().encode()).hexdigest()
    manifest = dict(schema=1, calibration_id=source_id, calibration="optimized PIX4Dmapper",
                    camera_export=str(calibration), flights_root=str(flights), crs=source_crs.to_wkt(), offset=offset,
                    images=[{**asdict(camera), **match} for camera, match in zip(cameras, matched, strict=True)],
                    match_diagnostics=diagnostics)
    if evidence := _height_evidence(calibration):
        manifest["height_evidence"] = evidence
    return manifest


def photo_counts(manifest):
    rows = manifest.get("images", ())
    matched = sum(bool(row.get("path")) for row in rows)
    ambiguous = sum(bool(row.get("candidates")) for row in rows)
    wrong_size = sum(row.get("wrong_size", False) for row in rows)
    return dict(calibrated=len(rows), matched=matched, ambiguous=ambiguous, wrong_size=wrong_size,
                missing=len(rows) - matched - ambiguous - wrong_size)


def project_raw_pixel(camera, centered_xyz):
    """Return upper-left raw image pixels and positive depth for a Brown perspective camera."""
    delta = np.asarray(centered_xyz, dtype=float) - camera["center"]
    xc, yc, depth = np.asarray(camera["rotation"]) @ delta
    if depth <= 0:
        return None
    x, y = xc / depth, yc / depth
    r2 = x * x + y * y
    k1, k2, k3 = camera["radial"]
    p1, p2 = camera["tangential"]
    scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    if scale <= 0 or 1 + r2 * (3 * k1 + r2 * (5 * k2 + r2 * 7 * k3)) <= 0:
        return None
    xd, yd = (x * scale + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
              y * scale + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)
    u, v, _ = np.asarray(camera["intrinsics"]) @ [xd, yd, 1.]
    if 0 <= u < camera["width"] and 0 <= v < camera["height"]:
        return float(u), float(v), float(depth)
    return None


def _frame_snapshot(frame):
    return {"crs": frame.project_crs.to_wkt() if frame.project_crs else None,
            "xy": frame.horizontal_unit, "z": frame.vertical_unit}


def photo_reference_sources(project):
    """Bind a flight to the data used for verification, independently of later imports."""
    from draft_imagery import IMAGERY_KIND

    return sorted(item.id for item in project.datasets if item.kind in {"LAS", "LAZ", IMAGERY_KIND})


def _source_geometry(project, *, legacy_missing_grid=False, references=None):
    records = []
    for item in sorted(project.datasets, key=lambda value: value.id):
        if item.kind in {"LAS", "LAZ"} and (references is None or item.id in references):
            records.append([item.id, item.coordinate_mode, item.effective_crs, item.horizontal_unit, item.vertical_unit,
                            item.coordinate_scales, item.space, item.geoid, item.registrations])
    grid_ground = project.settings.get("grid_ground")
    if grid_ground is None or grid_ground == GRID_GROUND:
        grid_ground = None if legacy_missing_grid else GRID_GROUND
    state = {"point_clouds": records, "grid_ground": grid_ground}
    return sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def _placement_geometry(project, references=None):
    from draft_imagery import IMAGERY_KIND

    rasters = [[item.id, item.coordinate_mode, item.effective_crs, item.horizontal_unit, item.coordinate_scales,
                item.space, item.registrations] for item in sorted(project.datasets, key=lambda value: value.id)
               if item.kind == IMAGERY_KIND and (references is None or item.id in references)]
    return sha256(json.dumps([_source_geometry(project, references=references), rasters], sort_keys=True).encode()).hexdigest()


def photo_placement_basis(manifest, frame, project, setup):
    """Record the source and survey geometry in which a placement or check was measured."""
    return {"source": manifest["calibration_id"], "frame": _frame_snapshot(frame),
            "setup": dict(setup), "geometry": _placement_geometry(project, manifest.get("reference_sources"))}


def _geoid18(frame):
    from survey_geoid import GeoidTransform

    return GeoidTransform("geoid18_conus", _GEOID18_GRID, frame.project_crs, frame.horizontal_factor,
                          frame.vertical_factor)


@lru_cache(maxsize=16)
def _calibrated_crs(wkt):
    return CRS.from_wkt(wkt)


def camera_horizontal_factor(manifest, alignment, project_horizontal_factor=None):
    """Return meters per numeric unit of the raw PIX4D eastings and northings."""
    unit = alignment.get("xy_unit", "auto")
    if unit != "auto":
        if unit not in UNITS:
            raise ValueError("Choose a supported PIX4D horizontal unit.")
        return UNITS[unit]
    if alignment.get("coordinate_mode") == "project" and project_horizontal_factor is not None:
        return project_horizontal_factor
    return _calibrated_crs(manifest["crs"]).axis_info[0].unit_conversion_factor


def _validate_geoid18_photo_alignment(manifest, frame, coordinate_mode, xy_unit="auto"):
    from geo_io import _horizontal

    evidence = manifest.get("height_evidence") or {}
    vertical_reference = str(evidence.get("output_vertical_reference") or "").casefold()
    shift = evidence.get("output_geoid_shift")
    if shift not in (None, ""):
        try:
            shifted = float(shift) != 0.
        except (TypeError, ValueError):
            shifted = False
    else:
        shifted = False
    camera_crs = _calibrated_crs(manifest["crs"])
    if (any(part.is_vertical for part in camera_crs.sub_crs_list) or shifted
            or any(term in vertical_reference for term in ("geoid", "egm", "orthometric", "navd", "msl"))):
        raise ValueError("PIX4D camera elevations already declare a vertical datum or a nonzero geoid shift. "
                         "Choose the ellipsoidal camera export for GEOID18 alignment.")
    geoid = _geoid18(frame)
    centers = [camera["center"] for camera in manifest["images"] if camera["path"]]
    if centers:
        # Test GEOID18 coverage near the flight before accepting photo alignment.
        east, north, _ = np.median(centers, axis=0) + manifest["offset"]
        raw_factor = camera_horizontal_factor(manifest, {"coordinate_mode": coordinate_mode, "xy_unit": xy_unit},
                                              frame.horizontal_factor)
        if coordinate_mode == "calibrated":
            grid = _horizontal(frame.project_crs).to_3d()
            camera_grid = camera_crs.to_3d()
            to_calibrated = raw_factor / camera_grid.axis_info[0].unit_conversion_factor
            east, north, _ = Transformer.from_crs(camera_grid, grid, always_xy=True, allow_ballpark=False).transform(
                east * to_calibrated, north * to_calibrated, 0., errcheck=True)
            to_project = grid.axis_info[0].unit_conversion_factor / frame.horizontal_factor
        else:
            to_project = raw_factor / frame.horizontal_factor
        east, north = east * to_project, north * to_project
        geoid.apply([[east, north, 0.]], inverse=True)


def enable_photo_alignment(manifest, frame, *, z_unit, project, height_mode="same", coordinate_mode="calibrated",
                           site_adjustment=None, xy_unit="auto"):
    """Bind the PIX4D height interpretation and elevation unit to the current project geometry."""
    from geo_io import _horizontal

    if height_mode not in PHOTO_HEIGHT_MODES:
        raise ValueError("Choose an available PIX4D height alignment mode.")
    if coordinate_mode not in PHOTO_COORDINATE_MODES:
        raise ValueError("Choose an available PIX4D XY alignment mode.")
    if xy_unit != "auto" and xy_unit not in UNITS:
        raise ValueError("Choose a supported PIX4D horizontal unit.")
    if frame.project_crs is None or not _horizontal(frame.project_crs).is_projected or z_unit not in UNITS:
        raise ValueError("Set a projected WYLAS coordinate system and choose the PIX4D elevation unit.")
    if height_mode == "geoid18":
        _validate_geoid18_photo_alignment(manifest, frame, coordinate_mode, xy_unit)
    references = manifest.get("reference_sources")
    alignment = {"project_frame": _frame_snapshot(frame), "z_unit": z_unit, "height_mode": height_mode,
                 "coordinate_mode": coordinate_mode, "geometry": _source_geometry(project, references=references)}
    if xy_unit != "auto":
        alignment["xy_unit"] = xy_unit
    if site_adjustment is not None:
        alignment["site_adjustment"] = normalize_photo_adjustment(site_adjustment)
        alignment["placement_geometry"] = _placement_geometry(project, references)
    return {**manifest, "alignment": alignment}


def photo_alignment_active(manifest, project, frame):
    alignment = manifest.get("alignment") or {}
    if (alignment.get("height_mode", "same") not in PHOTO_HEIGHT_MODES or alignment.get("z_unit") not in UNITS
            or alignment.get("xy_unit", "auto") not in {"auto", *UNITS}
            or alignment.get("coordinate_mode", "calibrated") not in PHOTO_COORDINATE_MODES
            or alignment.get("project_frame") != _frame_snapshot(frame)):
        return False
    references = manifest.get("reference_sources")
    if "site_adjustment" in alignment and alignment.get("placement_geometry") != _placement_geometry(project, references):
        return False
    geometry = alignment.get("geometry")
    return geometry == _source_geometry(project, references=references) or (
        "height_mode" not in alignment and geometry == _source_geometry(project, legacy_missing_grid=True, references=references))


def project_point_to_camera(xyz, frame, manifest, alignment):
    """Transform placed survey XYZ back into the absolute calibrated PIX4D coordinates."""
    from geo_io import _horizontal

    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim == 0 or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Photo projection requires finite XYZ coordinates.")
    shape = xyz.shape
    xyz = xyz.reshape(-1, 3)
    if adjustment := alignment.get("site_adjustment"):
        xyz = apply_photo_adjustment(adjustment, xyz, inverse=True)
    height_mode = alignment.get("height_mode", "same")
    if height_mode == "geoid18":
        # Evaluate the local NOAA grid in the survey frame. The camera perspective and
        # distortion still use the original optimized ellipsoidal camera frame.
        xyz = _geoid18(frame).apply(xyz, inverse=True)
    east, north, z = xyz.T
    z_meters = z * frame.vertical_factor
    raw_factor = camera_horizontal_factor(manifest, alignment, frame.horizontal_factor)
    if alignment.get("coordinate_mode", "calibrated") == "calibrated":
        camera_crs = _calibrated_crs(manifest["crs"])
        project_crs = _horizontal(frame.project_crs).to_2d()
        xy_scale = frame.horizontal_factor / project_crs.axis_info[0].unit_conversion_factor
        if height_mode == "geoid18":
            project_grid, camera_grid = project_crs.to_3d(), camera_crs.to_3d()
            # Invert the same camera-to-survey operation used to align the source grid.
            east, north, z = Transformer.from_crs(camera_grid, project_grid, always_xy=True, allow_ballpark=False).transform(
                east * xy_scale, north * xy_scale, z_meters / project_grid.axis_info[2].unit_conversion_factor,
                direction=TransformDirection.INVERSE, errcheck=True)
            z_meters = z * camera_grid.axis_info[2].unit_conversion_factor
        else:
            east, north = Transformer.from_crs(project_crs, camera_crs, always_xy=True).transform(
                east * xy_scale, north * xy_scale, errcheck=True)
        to_raw = camera_crs.axis_info[0].unit_conversion_factor / raw_factor
    else:
        to_raw = frame.horizontal_factor / raw_factor
    return np.column_stack((east * to_raw, north * to_raw, z_meters / UNITS[alignment["z_unit"]])).reshape(shape)


def camera_point_to_project(native_xyz, frame, manifest, alignment):
    """Transform an absolute calibrated point to the project grid before any local placement."""
    from geo_io import _horizontal

    height_mode = alignment.get("height_mode", "same")
    east, north, z = np.asarray(native_xyz, dtype=float)
    z_meters = z * UNITS[alignment["z_unit"]]
    raw_factor = camera_horizontal_factor(manifest, alignment, frame.horizontal_factor)
    if alignment.get("coordinate_mode", "calibrated") == "calibrated":
        camera_crs = _calibrated_crs(manifest["crs"])
        project_crs = _horizontal(frame.project_crs).to_2d()
        xy_scale = project_crs.axis_info[0].unit_conversion_factor / frame.horizontal_factor
        to_calibrated = raw_factor / camera_crs.axis_info[0].unit_conversion_factor
        if height_mode == "geoid18":
            project_grid, camera_grid = project_crs.to_3d(), camera_crs.to_3d()
            east, north, z = Transformer.from_crs(camera_grid, project_grid, always_xy=True, allow_ballpark=False).transform(
                east * to_calibrated, north * to_calibrated,
                z_meters / camera_grid.axis_info[2].unit_conversion_factor, errcheck=True)
            z_meters = z * project_grid.axis_info[2].unit_conversion_factor
        else:
            # Use the inverse of the established survey-to-camera operation for same-datum projection.
            east, north = Transformer.from_crs(project_crs, camera_crs, always_xy=True).transform(
                east * to_calibrated, north * to_calibrated, direction=TransformDirection.INVERSE, errcheck=True)
    else:
        xy_scale = raw_factor / frame.horizontal_factor
    point = np.array([east * xy_scale, north * xy_scale, z_meters / frame.vertical_factor])
    return _geoid18(frame).apply(point)[0] if height_mode == "geoid18" else point


def survey_photo_observations(project, xyz, *, limit=4):
    """Keep candidate photo locations as training provenance after explicit datum confirmation."""
    from geo_io import CoordinateFrame

    manifest = project.settings.get(PHOTO_PROJECT_KEY)
    if not manifest or not (alignment := manifest.get("alignment")):
        return []
    frame = CoordinateFrame(project)
    if not photo_alignment_active(manifest, project, frame):
        return []
    centered = project_point_to_camera(xyz, frame, manifest, alignment) - manifest["offset"]
    root = Path(manifest["flights_root"])
    matches = []
    for camera in manifest["images"]:
        if not camera["path"] or (pixel := project_raw_pixel(camera, centered)) is None:
            continue
        # Rank by slant distance, with no occlusion inference from point-in-image alone.
        distance = np.linalg.norm(centered - camera["center"])
        matches.append((distance, camera, pixel))
    result = []
    for _, camera, (u, v, _) in sorted(matches, key=lambda match: match[0]):
        filename = Path(camera["path"])
        if filename.is_absolute() or ".." in filename.parts or not (root / filename).is_file():
            continue
        result.append(dict(calibration_id=manifest["calibration_id"], image=camera["name"], pixel=[u, v],
                           image_size=[camera["width"], camera["height"]], visibility="unverified",
                           height_mode=alignment.get("height_mode", "same"),
                           coordinate_mode=alignment.get("coordinate_mode", "calibrated")))
        if "site_adjustment" in alignment:
            result[-1]["site_adjustment"] = alignment["site_adjustment"]
        if len(result) >= limit:
            break
    return result


def _check_colmap_export(cancelled):
    if cancelled():
        from project_import import ImportCancelled

        raise ImportCancelled("COLMAP export cancelled.")


def _colmap_model(manifest, staged, cancelled):
    """Write raw-image poses and lens models in COLMAP's known-pose text format."""
    shared = {}
    placed = 0
    with (staged / "cameras.txt").open("w", encoding="utf-8") as cameras, (
            staged / "images.txt").open("w", encoding="utf-8") as images:
        root = Path(manifest["flights_root"])
        for row in manifest["images"]:
            _check_colmap_export(cancelled)
            if not row["path"]:
                continue
            filename = Path(row["path"])
            if filename.is_absolute() or ".." in filename.parts or not (root / filename).is_file():
                continue
            intrinsic = np.asarray(row["intrinsics"])
            if abs(intrinsic[0, 1]) > 1e-8 or abs(intrinsic[1, 0]) > 1e-8:
                raise ValueError("COLMAP FULL_OPENCV cannot represent nonzero camera skew.")
            k1, k2, k3 = row["radial"]
            identity = (row["width"], row["height"], intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2],
                        intrinsic[1, 2], k1, k2, *row["tangential"], k3, 0., 0., 0.)
            if identity not in shared:
                shared[identity] = i = len(shared) + 1
                cameras.write(f"{i} FULL_OPENCV " + " ".join(map(str, identity)) + "\n")
            rotation = np.asarray(row["rotation"])
            quaternion = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
            translate = -rotation @ row["center"]
            placed += 1
            pose = " ".join(f"{value:.17g}" for value in (*quaternion, *translate))
            images.write(f"{placed} {pose} {shared[identity]} {row['path']}\n\n")
    return placed


def _write_colmap_rows(output, local, rgb, first=0):
    if rgb is None:
        rgb = np.full(local.shape, 127, dtype=np.uint8)
    elif rgb.size and rgb.max() > 255:
        rgb = rgb >> 8
    for number, (xyz, channels) in enumerate(zip(local, rgb, strict=True), start=first + 1):
        position = " ".join(f"{value:.10g}" for value in xyz)
        output.write(f"{number} {position} {' '.join(map(str, channels))} 0\n")
    return first + len(local)


def _write_colmap_seed(seed_las, offset, target, cancelled):
    if seed_las is None:
        target.touch()
        return 0
    import laspy

    saved = 0
    with laspy.open(seed_las, read_evlrs=False) as reader, target.open("w", encoding="ascii") as output:
        stride = max(1, ceil(reader.header.point_count / 200_000))
        start = 0
        color = "red" in reader.header.point_format.dimension_names
        for chunk in reader.chunk_iterator(100_000):
            _check_colmap_export(cancelled)
            selected = chunk[(-start % stride)::stride]
            local = np.column_stack((selected.x, selected.y, selected.z)) - offset
            rgb = np.column_stack((selected.red, selected.green, selected.blue)) if color else None
            saved = _write_colmap_rows(output, local, rgb, first=saved)
            start += len(chunk)
    return saved


def _colmap_project_seed(manifest, target, project, source_ids, cancelled, progress):
    from cloud_detail import allocate_point_budget
    from geo_io import _laspy, preview_las_display_with_channels
    from pix4d_verification import verification_keys, verification_setup, verified_on_disk
    from survey_targets import CLOUD_KINDS, default_targets, grouped_targets

    if not verified_on_disk(project, manifest):
        raise ValueError("Save the verified flight placement before preparing its COLMAP seed.")
    if source_ids is None:
        group, _ = default_targets(project)
        source_ids = next((ids for key, _, ids in grouped_targets(project) if key == group), ())
    ids = set(source_ids)
    sources = [dataset for dataset in project.datasets if dataset.id in ids and dataset.kind in CLOUD_KINDS
               and not dataset.missing]
    if not ids or ids != {source.id for source in sources}:
        raise ValueError("Import or select an available project LAS or LAZ to prepare the COLMAP seed.")

    frame, _, _, alignment = verification_setup(project, manifest)
    offset = np.asarray(manifest["offset"])
    capacities = {}
    laspy = _laspy()
    for dataset in sources:
        _check_colmap_export(cancelled)
        with laspy.open(dataset.path, read_evlrs=False) as reader:
            capacities[dataset.id] = reader.header.point_count
    quotas = allocate_point_budget(capacities, 200_000)
    total = sum(quotas.values())
    saved = 0
    with target.open("w", encoding="ascii") as output:
        for dataset in sources:
            _check_colmap_export(cancelled)
            if not (quota := quotas[dataset.id]):
                continue
            if progress is not None:
                progress(.1 + .75 * saved / total, f"Reading COLMAP seed from {dataset.name}")
            points, channels = preview_las_display_with_channels(dataset, frame, cancelled, limit=quota)
            _check_colmap_export(cancelled)
            centered = project_point_to_camera(points, frame, manifest, alignment) - offset
            saved = _write_colmap_rows(output, centered, channels.get("rgb"), first=saved)
    if not saved:
        raise ValueError("The selected project cloud has no measured points to seed COLMAP.")
    return saved, {
        "seed_source_ids": [dataset.id for dataset in sources],
        "seed_coordinate_frame": "centered calibrated PIX4D",
        "verification_key": verification_keys(project, manifest)[1],
    }


def export_colmap_camera_setup(manifest, directory, *, seed_las=None, project=None, source_ids=None,
                               cancelled=lambda: False, progress=None):
    """Export known poses and optionally seed them directly from a verified project cloud."""
    if project is not None and seed_las is not None:
        raise ValueError("Choose either the project cloud or a LAS already in the PIX4D camera frame.")
    target = Path(directory).resolve()
    if target.exists():
        raise ValueError("Choose a new COLMAP export folder.")
    if photo_counts(manifest)["matched"] < 2:
        raise ValueError("Match at least two calibrated photos before exporting the camera setup.")
    with TemporaryDirectory(prefix=".wylas-colmap-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        model = staged / "sparse" / "0"
        model.mkdir(parents=True)
        if progress is not None:
            progress(.05, "Exporting known PIX4D camera poses")
        placed = _colmap_model(manifest, model, cancelled)
        if placed < 2:
            raise ValueError("At least two of the matched photos must still be available.")
        seed_metadata = {}
        if project is not None:
            seed_count, seed_metadata = _colmap_project_seed(manifest, model / "points3D.txt", project, source_ids,
                                                            cancelled, progress)
        else:
            seed_count = _write_colmap_seed(seed_las, np.asarray(manifest["offset"]), model / "points3D.txt", cancelled)
        write_json(staged / "wylas_camera_setup.json", dict(
            calibration_id=manifest["calibration_id"], source_images=manifest["flights_root"], cameras=placed,
            seed_points=seed_count, coordinate_reference=manifest["crs"], world_offset=manifest["offset"], sparse_model="sparse/0",
            camera_model="FULL_OPENCV", image_coordinates="raw; undistort before PINHOLE-only training", **seed_metadata))
        _check_colmap_export(cancelled)
        if progress is not None:
            progress(.97, "Publishing the COLMAP setup")
        # Publish files into a new directory. On Windows a just-written directory
        # can still be held open by a scanner even after all writers have closed.
        with ExitStack() as rollback:
            for directory in (target, target / "sparse", target / "sparse" / "0"):
                directory.mkdir()
                rollback.callback(directory.rmdir)
            for relative in (Path("sparse/0/cameras.txt"), Path("sparse/0/images.txt"), Path("sparse/0/points3D.txt"),
                             Path("wylas_camera_setup.json")):
                _check_colmap_export(cancelled)
                output = target / relative
                rollback.callback(output.unlink, missing_ok=True)
                copyfile(staged / relative, output)
            rollback.pop_all()
    return {"cameras": placed, "seed_points": seed_count}
