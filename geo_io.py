"""Stream survey inputs and export verified survey geometry."""

from __future__ import annotations

from collections.abc import Iterator
import csv
from datetime import datetime
from functools import lru_cache
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import ezdxf
import numpy as np
from pyproj import CRS, Transformer
from pyproj.crs import CompoundCRS
from pyproj.exceptions import CRSError
from pyproj.transformer import TransformerGroup

from project_data import Dataset, GRID_GROUND, LayerRule, Project, UNITS


FORMATS = {".las": "LAS", ".laz": "LAZ", ".tif": "GeoTIFF", ".tiff": "GeoTIFF",
           ".dxf": "DXF", ".gpkg": "GeoPackage", ".shp": "Shapefile", ".xml": "LandXML",
           ".csv": "CSV", ".xyz": "CSV", ".txt": "CSV"}
DXF_UNITS = {"meter": 6, "foot": 2, "us_survey_foot": 21, "degree": 0}
DXF_UNIT_NAMES = {6: "meter", 2: "foot", 21: "us_survey_foot"}
LANDXML_NS = "http://www.landxml.org/schema/LandXML-1.2"
LANDXML_UNITS = {"meter": "meter", "foot": "foot", "us_survey_foot": "USSurveyFoot"}


def _laspy():
    import laspy
    return laspy


def _unit_name(factor: float | None) -> str | None:
    if factor is None:
        return None
    return next((name for name, ratio in UNITS.items()
                 if math.isclose(factor, ratio, rel_tol=1e-8)), None)


@lru_cache(maxsize=128)
def _parse_crs(text: str) -> CRS | None:
    if not text or text.casefold() in {"local", "native", "engineering"}:
        return None
    try:
        return CRS.from_user_input(f"EPSG:{text}" if text.isdecimal() else text)
    except CRSError as exc:
        raise ValueError(f"Unknown coordinate system: {text[:96]}") from exc


def _horizontal(crs: CRS | None) -> CRS | None:
    if crs is None:
        return None
    return next((item for item in crs.sub_crs_list or [crs]
                 if item.is_projected or item.is_geographic or item.is_engineering), None)


def _vertical_axis(crs: CRS | None):
    if crs is None:
        return None
    vertical = next((item for item in crs.sub_crs_list or [crs] if item.is_vertical), None)
    if vertical:
        return vertical.axis_info[0]
    return next((axis for axis in crs.axis_info if axis.direction in {"up", "down"}), None)


def _axis_unit(crs: CRS | None) -> str | None:
    if crs is None:
        return None
    if crs.is_geographic:
        return "degree"
    return _unit_name(crs.axis_info[0].unit_conversion_factor) if crs.axis_info else None


def _vertical_unit(crs: CRS | None) -> str | None:
    axis = _vertical_axis(crs)
    return _unit_name(axis.unit_conversion_factor) if axis else None


def crs_description(crs: str | CRS | None) -> dict:
    if isinstance(crs, str):
        crs = _parse_crs(crs)
    if crs is None:
        return dict(name="Local engineering grid", authority="", datum="Undeclared",
                    horizontal_unit=None, vertical_unit=None)
    horizontal = _horizontal(crs)
    return dict(name=crs.name, authority=":".join(crs.to_authority() or ()),
                datum=horizontal.datum.name if horizontal and horizontal.datum else "Undeclared",
                horizontal_unit=_axis_unit(horizontal), vertical_unit=_vertical_unit(crs))


def _known_crs(text: str) -> CRS | None:
    try:
        return _parse_crs(text)
    except ValueError:
        return None


def _dataset_crs(dataset: Dataset) -> CRS | None:
    return _parse_crs(dataset.crs) if dataset.crs.strip() else _known_crs(dataset.embedded_crs)


def _resolve_unit(choice: str, *defaults: str | None, angular: bool = False) -> str:
    if choice in ("", "auto", None):
        choice = next((item for item in defaults if item), "meter")
    if angular:
        if choice != "degree":
            raise ValueError("Geographic XY coordinates must be in degrees.")
        return choice
    if choice not in UNITS:
        raise ValueError(f"Unsupported linear coordinate unit: {choice}")
    return choice


def _factor(unit: str) -> float:
    return UNITS.get(unit, 1.0)


def _geodetic(crs):
    return crs if crs is not None and (crs.is_projected or crs.is_geographic) else None


@lru_cache(maxsize=128)
def _transformer(source: CRS, target: CRS, vertical: bool = False):
    if source.equals(target, ignore_axis_order=True):
        return None
    group = TransformerGroup(source, target, always_xy=True, allow_ballpark=False)
    if not group.transformers or (vertical and not group.best_available):
        raise ValueError(f"No available accurate coordinate operation from {source.name} to {target.name}. "
                         "Check datum definitions and install required PROJ grids.")
    # A TransformerGroup member shares its native transformer across threads.
    return Transformer.from_pipeline(group.transformers[0].definition)


def grid_ground_coordinates(xyz, settings: dict, *, to_grid: bool) -> np.ndarray:
    """Rotate then scale ground XY about the base and apply grid offsets. Z receives a shift."""
    params = {**GRID_GROUND, **settings}
    values = np.array([float(params[key]) for key in GRID_GROUND])
    if not np.isfinite(values).all() or values[3] <= 0:
        raise ValueError("Grid/ground parameters must be finite and the scale must be positive.")
    base = values[:3]
    scale = values[3]
    angle = math.radians(values[4])
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    delta = values[5:]
    result = np.asarray(xyz, dtype=np.float64).reshape(-1, 3).copy() - base
    if to_grid:
        result[:, :2] = result[:, :2] @ rotation.T * scale
        return result + base + delta
    result -= delta
    result[:, :2] = result[:, :2] @ rotation / scale
    return result + base


class CoordinateFrame:
    """Keep project XYZ in declared public units and run geometry in a small metric frame."""

    def __init__(self, project: Project, primary: Dataset | None = None):
        self.settings = project.settings
        self.primary = primary or project.primary
        source_mode = self.primary is not None and self.primary.coordinate_mode == "source"
        source = _dataset_crs(self.primary) if source_mode else None
        declared = str(self.settings.get("project_crs", "")).strip()
        self.project_crs = _parse_crs(declared) if declared else source
        horizontal = _horizontal(self.project_crs)
        if horizontal is not None and horizontal.is_geographic:
            raise ValueError("Choose a projected project CRS for processing geographic coordinates.")
        inferred_units = self.primary if self.project_crs is None or source_mode else None
        infer_override = inferred_units is None or inferred_units.coordinate_mode != "project_units"
        source_h_unit = self._source_metadata_unit(inferred_units, "horizontal", infer_override=infer_override)
        source_z_unit = self._source_metadata_unit(inferred_units, "vertical", infer_override=infer_override)
        self.horizontal_unit = _resolve_unit(self.settings.get("horizontal_unit", "auto"),
                                             _axis_unit(horizontal), source_h_unit if source_h_unit in UNITS else None)
        self.vertical_unit = _resolve_unit(self.settings.get("vertical_unit", "auto"),
                                           _vertical_unit(self.project_crs), source_z_unit,
                                           source_h_unit if source_h_unit in UNITS else None,
                                           self.horizontal_unit)
        self.horizontal_factor = _factor(self.horizontal_unit)
        self.vertical_factor = _factor(self.vertical_unit)
        self._scale = np.array([self.horizontal_factor, self.horizontal_factor, self.vertical_factor])
        self._geoid_models = {}
        self.origin_xyz = np.zeros(3)
        if self.primary and self.primary.metadata.get("bounds"):
            bounds = np.asarray(self.primary.metadata["bounds"], dtype=float)
            if bounds.shape == (2, 3) and np.isfinite(bounds).all():
                self.origin_xyz = self._normalize_input(bounds[:1], self.primary, horizontal_only=bool(
                    self.primary.geoid or self.primary.kind == "Roadway guide"))[0]
        self.origin_m = self.origin_xyz * self._scale

    @staticmethod
    def _source_metadata_unit(dataset: Dataset | None, axis: str, *, infer_override: bool = True) -> str | None:
        if dataset is None:
            return None
        explicit = getattr(dataset, f"{axis}_unit", None)
        if infer_override and explicit not in ("", "auto", None):
            return explicit
        source = (_dataset_crs(dataset) if dataset.coordinate_mode == "source"
                  else _known_crs(dataset.embedded_crs))
        detected = _axis_unit(_horizontal(source)) if axis == "horizontal" else _vertical_unit(source)
        if dataset.crs.strip() and source is not None and dataset.coordinate_mode == "source":
            return detected
        return dataset.metadata.get(f"{axis}_unit") or detected

    def to_project(self, xyz, dataset: Dataset, *, horizontal_only: bool = False) -> np.ndarray:
        geoid = dataset.geoid and dataset.kind in {"LAS", "LAZ"} and not horizontal_only
        result = self._normalize_input(xyz, dataset, horizontal_only=horizontal_only or bool(geoid))
        if geoid:
            source = _horizontal(_dataset_crs(dataset)) if dataset.coordinate_mode == "source" else None
            target = _horizontal(self.project_crs)
            if source and target and _geodetic(source) and not source.geodetic_crs.to_2d().equals(
                    target.geodetic_crs.to_2d(), ignore_axis_order=True):
                raise ValueError("Geoid conversion requires the source ellipsoid to match the selected project grid's reference frame.")
            from survey_geoid import GeoidTransform

            model = dataset.geoid["model"], dataset.geoid["grid"]
            if model not in self._geoid_models:
                self._geoid_models[model] = GeoidTransform(*model, self.project_crs, self.horizontal_factor, self.vertical_factor)
            result = self._geoid_models[model].apply(result)
        if dataset.registrations:
            from survey_registration import apply_registration

            geometry = result * self._scale
            for adjustment in dataset.registrations:
                if adjustment.get("horizontal_unit", self.horizontal_unit) != self.horizontal_unit or adjustment.get(
                        "vertical_unit", self.vertical_unit) != self.vertical_unit:
                    raise ValueError("This adjustment belongs to different project units. Restore the adjustment's project coordinate settings.")
                crs = self.project_crs.to_string() if self.project_crs else "Local engineering"
                if adjustment.get("project_crs", crs) != crs:
                    raise ValueError("This adjustment belongs to a different project CRS. Restore the adjustment's project coordinate settings.")
                geometry = apply_registration(adjustment["recipe"], geometry, xy_only=horizontal_only)
            result = geometry / self._scale
        return result

    def _normalize_input(self, xyz, dataset: Dataset, *, horizontal_only: bool = False) -> np.ndarray:
        horizontal_scale, vertical_scale = dataset.coordinate_scales
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if (horizontal_scale, vertical_scale) != (1.0, 1.0):
            with np.errstate(over="ignore", invalid="ignore"):
                points = points * [horizontal_scale, horizontal_scale, vertical_scale]
        if not np.isfinite(points).all():
            raise ValueError("Import coordinates or scaled coordinates are not finite.")
        if dataset.coordinate_mode == "project":
            return points.copy()
        if dataset.coordinate_mode == "project_units":
            source_h = _resolve_unit(dataset.horizontal_unit, self.horizontal_unit)
            source_z = _resolve_unit(dataset.vertical_unit, self.vertical_unit)
            return self._convert(points, None, None, source_h, source_z, self.horizontal_unit, self.vertical_unit)
        if dataset.coordinate_mode != "source":
            raise ValueError(f"Unknown import coordinate mode: {dataset.coordinate_mode}")

        source = _dataset_crs(dataset)
        source_h = _horizontal(source)
        project_h = _horizontal(self.project_crs)
        angular = bool(source_h and source_h.is_geographic)
        source_u = _resolve_unit(dataset.horizontal_unit, self._source_metadata_unit(dataset, "horizontal"),
                                 self.horizontal_unit, angular=angular)
        source_z = _resolve_unit(dataset.vertical_unit, self._source_metadata_unit(dataset, "vertical"),
                                 source_u if source_u in UNITS else None, self.vertical_unit)
        same_grid = not (_geodetic(source_h) and _geodetic(project_h)) or source_h.to_2d().equals(
            project_h.to_2d(), ignore_axis_order=True)
        if source_h is not None and source_h.is_geographic and _geodetic(project_h) is None:
            raise ValueError("Assign a projected project CRS before processing geographic data.")
        if dataset.space == "ground" and (not same_grid or angular):
            raise ValueError("Ground XY must use the project grid CRS or local engineering coordinates.")
        target = self.project_crs
        if horizontal_only:
            source = source_h.to_2d() if _geodetic(source_h) else source_h
            target = project_h.to_2d() if _geodetic(project_h) else project_h
        result = self._convert(points, source, target, source_u, source_z,
                               self.horizontal_unit, self.vertical_unit)
        if dataset.space == "ground":
            result = grid_ground_coordinates(result, self.settings.get("grid_ground", {}), to_grid=True)
        elif dataset.space != "grid":
            raise ValueError(f"Unknown input coordinate space: {dataset.space}")
        return result

    def to_project_xy(self, xy, dataset: Dataset) -> np.ndarray:
        points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        xyz = np.column_stack((points, np.zeros(len(points))))
        return self.to_project(xyz, dataset, horizontal_only=True)[:, :2]

    def to_metric(self, xyz, dataset: Dataset) -> np.ndarray:
        return self.project_to_metric(self.to_project(xyz, dataset))

    def from_metric(self, xyz) -> np.ndarray:
        return np.asarray(xyz, dtype=np.float64) / self._scale + self.origin_xyz

    def project_to_metric(self, xyz) -> np.ndarray:
        return (np.asarray(xyz, dtype=np.float64) - self.origin_xyz) * self._scale

    @property
    def output_crs(self) -> CRS | None:
        declared = self.settings.get("output_crs", "").strip()
        return _parse_crs(declared) if declared else self.project_crs

    @property
    def output_units(self) -> tuple[str, str]:
        target = self.output_crs
        target_h = _horizontal(target)
        changed_crs = bool(target and (not self.project_crs or not target.equals(self.project_crs)))
        horizontal = _resolve_unit(self.settings.get("output_horizontal_unit", "auto"),
                                   _axis_unit(target_h) if changed_crs else self.horizontal_unit,
                                   angular=bool(target_h and target_h.is_geographic))
        vertical = _resolve_unit(self.settings.get("output_vertical_unit", "auto"),
                                 _vertical_unit(target) if changed_crs else self.vertical_unit,
                                 self.vertical_unit)
        return horizontal, vertical

    def to_output(self, xyz) -> np.ndarray:
        target = self.output_crs
        source_h, target_h = _horizontal(self.project_crs), _horizontal(target)
        if _geodetic(target_h) and not _geodetic(source_h):
            raise ValueError("Assign the actual project grid CRS before transforming to an output CRS.")
        horizontal, vertical = self.output_units
        space = self.settings.get("output_space", "grid")
        if space == "ground":
            if self.settings.get("output_crs", "").strip() and target != self.project_crs:
                raise ValueError("Ground-coordinate export uses the project grid base and cannot change the grid CRS.")
            result = grid_ground_coordinates(xyz, self.settings.get("grid_ground", {}), to_grid=False)
            return result * np.array([self.horizontal_factor / _factor(horizontal)] * 2 +
                                     [self.vertical_factor / _factor(vertical)])
        if space != "grid":
            raise ValueError(f"Unknown output coordinate space: {space}")
        return self._convert(xyz, self.project_crs, target, self.horizontal_unit,
                             self.vertical_unit, horizontal, vertical)

    @staticmethod
    def _convert(xyz, source, target, input_h, input_z, output_h, output_z):
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3).copy()
        if not len(points):
            return points
        source_h, target_h = _horizontal(source), _horizontal(target)
        source_v, target_v = _vertical_axis(source), _vertical_axis(target)
        if target_v is not None and source_v is None:
            raise ValueError("A target vertical datum is defined but the source vertical datum is undeclared.")
        if source_v is not None and target_v is not None and (source_v.direction != "up" or target_v.direction != "up"):
            raise ValueError("Vertical depth axes are unsupported. Use an elevation CRS with an up axis.")
        if _geodetic(source_h) and _geodetic(target_h):
            native_source_h = _axis_unit(source_h)
            native_target_h = _axis_unit(target_h)
            if not native_source_h or not native_target_h:
                raise ValueError("The selected projected CRS uses an unsupported XY unit.")
            points[:, :2] *= _factor(input_h) / _factor(native_source_h)
            if source_v is not None and target_v is not None:
                native_source_z = _vertical_unit(source)
                native_target_z = _vertical_unit(target)
                if not native_source_z or not native_target_z:
                    raise ValueError("The selected vertical CRS uses an unsupported elevation unit.")
                points[:, 2] *= _factor(input_z) / _factor(native_source_z)
                operation = _transformer(source, target, True)
                if operation:
                    points = np.column_stack(operation.transform(*points.T, errcheck=True))
                points[:, 2] *= _factor(native_target_z) / _factor(output_z)
            else:
                operation = _transformer(source_h.to_2d(), target_h.to_2d())
                if operation:
                    points[:, :2] = np.column_stack(operation.transform(*points[:, :2].T, errcheck=True))
                points[:, 2] *= _factor(input_z) / _factor(output_z)
            points[:, :2] *= _factor(native_target_h) / _factor(output_h)
        else:
            if "degree" in (input_h, output_h):
                raise ValueError("Geographic transformation requires a known projected or geographic CRS.")
            points *= [_factor(input_h) / _factor(output_h)] * 2 + [_factor(input_z) / _factor(output_z)]
        if not np.isfinite(points).all():
            raise ValueError("A coordinate transformation produced a non-finite survey coordinate.")
        return points


def _xyz_rows(path: Path) -> Iterator[tuple[float, float, float]]:
    aliases = (
        {"x", "east", "easting", "e", "lon", "longitude"},
        {"y", "north", "northing", "n", "lat", "latitude"},
        {"z", "elev", "elevation", "height", "altitude", "el"},
    )
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first = next((line for line in stream if line.strip() and not line.lstrip().startswith("#")), "")
        if not first:
            return
        stream.seek(0)
        delimiter = next((value for value in (",", ";", "\t", "|") if value in first), None)
        rows = csv.reader(stream, delimiter=delimiter) if delimiter else (line.split() for line in stream)
        indices = None
        for line, row in enumerate(rows, 1):
            if not row or not any(cell.strip() for cell in row) or row[0].lstrip().startswith("#"):
                continue
            if indices is None:
                try:
                    for cell in row[:3]:
                        float(cell)
                except ValueError:
                    normalized = [re.sub(r"[^a-z]", "", value.lower()) for value in row]
                    try:
                        indices = [next(i for i, value in enumerate(normalized) if value in names)
                                   for names in aliases]
                    except StopIteration as exc:
                        raise ValueError("CSV headers must identify X/Easting, Y/Northing, and Z/Elevation.") from exc
                    continue
                indices = [0, 1, 2]
            try:
                point = tuple(float(row[index]) for index in indices)
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Invalid XYZ coordinate on line {line} of {path.name}.") from exc
            if not all(map(math.isfinite, point)):
                raise ValueError(f"Non-finite XYZ coordinate on line {line} of {path.name}.")
            yield point


def _csv_chunks(path: Path, chunk_size: int) -> Iterator[np.ndarray]:
    data = []
    for row in _xyz_rows(path):
        data.append(row)
        if len(data) == chunk_size:
            yield np.asarray(data, dtype=np.float64)
            data.clear()
    if data:
        yield np.asarray(data, dtype=np.float64)


_GEOKEY_UNITS = {9001: "meter", 9002: "foot", 9003: "us_survey_foot"}


def _las_geokeys(records) -> dict[int, int | float]:
    scalars = {}
    doubles = next((vlr.doubles for vlr in reversed(records) if vlr.record_id == 34736
                    and hasattr(vlr, "doubles")), ())
    for vr in records:
        if vr.record_id != 34735:
            continue
        for key in getattr(vr, "geo_keys", ()):
            if key.count != 1:
                continue
            if key.tiff_tag_location == 0:
                scalars[key.id] = key.value_offset
            elif key.tiff_tag_location == 34736 and key.value_offset < len(doubles):
                scalars[key.id] = doubles[key.value_offset]
    return scalars


def _las_embedded_reference(header) -> tuple[str, dict]:
    """Read WKT independently of GeoKeys so a malformed record cannot mask a valid one."""
    records = [vlr for vlr in [*header.vlrs, *(header.evlrs or ())]
               if vlr.user_id.rstrip("\0 ") == "LASF_Projection"]
    raw_wkt = ""
    for record in reversed(records):
        if record.record_id != 2112:
            continue
        text = getattr(record, "string", "") or record.record_data_bytes().decode("utf-8", errors="replace")
        text = text.rstrip("\0 \r\n")
        raw_wkt = raw_wkt or text
        parsed = _known_crs(text)
        if parsed:
            return parsed.to_wkt(), {"crs_detection": "LAS WKT"}

    keys = _las_geokeys(records)
    projected = keys.get(1024) == 1 or 3072 in keys or 3076 in keys
    code = keys.get(3072 if projected else 2048)
    horizontal = _known_crs(f"EPSG:{code}") if isinstance(code, int) and 0 < code < 32767 else None
    if horizontal is not None and (horizontal.is_projected if projected else horizontal.is_geographic) is False:
        horizontal = None
    vertical_code = keys.get(4096)
    vertical = (_known_crs(f"EPSG:{vertical_code}")
                if isinstance(vertical_code, int) and 0 < vertical_code < 32767 else None)
    metadata = {}
    for axis, unit_key, size_key in (("horizontal", 3076 if projected else 2052, 3077 if projected else 2053),
                                     ("vertical", 4099, None)):
        if axis == "horizontal" and horizontal is not None and horizontal.is_geographic:
            continue
        unit = _GEOKEY_UNITS.get(keys.get(unit_key))
        if unit is None and size_key in keys:
            unit = _unit_name(keys[size_key])
        if unit:
            metadata[f"{axis}_unit"] = unit

    if horizontal:
        combined = horizontal
        if vertical is not None and vertical.is_vertical and _vertical_axis(horizontal) is None:
            combined = CompoundCRS(f"{horizontal.name} + {vertical.name}", [horizontal, vertical])
        metadata["crs_detection"] = "LAS GeoTIFF keys"
        return combined.to_wkt(), metadata
    if metadata:
        metadata["crs_detection"] = "LAS GeoTIFF units only"
        return raw_wkt, metadata
    return raw_wkt, {"crs_detection": "LAS WKT unrecognized" if raw_wkt else "No embedded CRS"}


def _set_crs_metadata(dataset: Dataset) -> None:
    crs = _known_crs(dataset.embedded_crs)
    if crs:
        info = crs_description(crs)
        for key, value in info.items():
            if value:
                dataset.metadata.setdefault(key, value)
        return
    # Some Trimble exports contain a unit-only LOCAL_CS record that PROJ cannot parse.
    if dataset.embedded_crs.upper().lstrip().startswith(("LOCAL_CS", "ENGCRS")):
        match = re.search(r'UNIT\s*\[\s*"[^"]+"\s*,\s*([.0-9eE+\-]+)', dataset.embedded_crs, re.I)
        if match:
            try:
                name = _unit_name(float(match[1]))
            except ValueError:
                return
            if name:
                dataset.metadata.setdefault("horizontal_unit", name)
                dataset.metadata["crs_detection"] = "LAS WKT units only"


def _landxml_breaklines(path: Path) -> tuple[ET.Element, list[np.ndarray]]:
    document = ET.parse(path).getroot()
    if document.tag.split("}")[-1] != "LandXML":
        raise ValueError("Choose a LandXML document containing source breaklines.")
    vectors = []
    for entry in document.findall(".//{*}Breaklines/{*}Breakline"):
        coordinates = entry.find("{*}PntList3D")
        dimensions = 3
        if coordinates is None:
            coordinates = entry.find("{*}PntList2D")
            dimensions = 2
        if coordinates is not None and coordinates.text:
            values = np.asarray([float(value) for value in coordinates.text.split()]).reshape(-1, dimensions)
            if dimensions == 2:
                values = np.column_stack((values[:, 1], values[:, 0], np.zeros(len(values))))
            else:
                values = values[:, [1, 0, 2]]
            if len(values) < 2 or not np.isfinite(values).all():
                raise ValueError("LandXML contains an invalid breakline coordinate list.")
            vectors.append(values)
    if not vectors:
        raise ValueError("This LandXML contains no coordinate-list breaklines.")
    return document, vectors


def inspect_dataset(path: Path | str, *, coordinate_mode: str = "project", cancelled=None) -> Dataset:
    path = Path(path).resolve()
    kind = FORMATS.get(path.suffix.casefold())
    if kind is None:
        raise ValueError(f"Unsupported survey format: {path.suffix or '(no extension)'}")
    stat = path.stat()
    dataset = Dataset(path=path, kind=kind, coordinate_mode=coordinate_mode, original_path=str(path),
                      metadata=dict(size_bytes=stat.st_size, modified_ns=stat.st_mtime_ns))
    info = dataset.metadata
    if kind in {"LAS", "LAZ"}:
        laspy = _laspy()
        with laspy.open(path) as reader:
            header = reader.header
            info.update(point_count=int(header.point_count), bounds=[header.mins.tolist(), header.maxs.tolist()],
                        version=str(header.version), point_format=int(header.point_format.id),
                        compressed=bool(header.are_points_compressed),
                        dimensions=list(header.point_format.dimension_names),
                        copc=any(vlr.user_id == "copc" for vlr in header.vlrs))
            dataset.embedded_crs, crs_details = _las_embedded_reference(header)
            info.update(crs_details)
    elif kind == "CSV":
        minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
        count = 0
        for points in _csv_chunks(path, 100_000):
            if cancelled is not None and cancelled():
                raise InterruptedError("Survey metadata inspection was canceled.")
            minimum = np.minimum(minimum, points.min(axis=0))
            maximum = np.maximum(maximum, points.max(axis=0))
            count += len(points)
        if count == 0:
            raise ValueError("The XYZ file contains no points.")
        info.update(point_count=count, bounds=[minimum.tolist(), maximum.tolist()])
    elif kind == "GeoTIFF":
        import rasterio
        with rasterio.open(path) as raster:
            colors = {item.name for item in raster.colorinterp}
            if {"red", "green", "blue"} <= colors:
                raise ValueError("This GeoTIFF is RGB imagery. Select an elevation DEM or DTM.")
            if raster.count < 1:
                raise ValueError("The GeoTIFF has no elevation band.")
            bounds = raster.bounds
            info.update(point_count=int(raster.width * raster.height), rows=raster.height, columns=raster.width,
                        bounds=[[bounds.left, bounds.bottom, 0], [bounds.right, bounds.top, 0]],
                        resolution=list(raster.res), nodata=(raster.nodata if raster.nodata is not None
                                                            and math.isfinite(raster.nodata) else None),
                        point_count_note="Raster cell count before NoData masking")
            dataset.embedded_crs = raster.crs.to_wkt() if raster.crs else ""
            tags = raster.tags()
            for axis, key in (("horizontal", "xy_units"), ("vertical", "z_units")):
                if tags.get(key) in UNITS:
                    info[f"{axis}_unit"] = tags[key]
    elif kind == "DXF":
        from ezdxf import bbox
        drawing = ezdxf.readfile(path)
        model = drawing.modelspace()
        bounds = bbox.extents(model, fast=True)
        info.update(feature_count=len(model), layer_names=[layer.dxf.name for layer in drawing.layers])
        if drawing.units in DXF_UNIT_NAMES:
            info["horizontal_unit"] = DXF_UNIT_NAMES[drawing.units]
        if bounds.has_data:
            info["bounds"] = [list(bounds.extmin), list(bounds.extmax)]
    elif kind == "LandXML":
        document, vectors = _landxml_breaklines(path)
        info.update(feature_count=len(vectors),
                    bounds=[np.min([points.min(axis=0) for points in vectors], axis=0).tolist(),
                            np.max([points.max(axis=0) for points in vectors], axis=0).tolist()])
        for units in document.findall("{*}Units/*"):
            decoded = {native.casefold(): unit for unit, native in LANDXML_UNITS.items()}
            if units.get("linearUnit", "").casefold() in decoded:
                info["horizontal_unit"] = decoded[units.get("linearUnit").casefold()]
            if units.get("elevationUnit", "").casefold() in {"feet", "meters"}:
                info["vertical_unit"] = {"feet": "foot", "meters": "meter"}[units.get("elevationUnit").casefold()]
        embedded = document.find("{*}CoordinateSystem")
        if embedded is not None:
            postal = embedded.get("epsgCode", "")
            dataset.embedded_crs = (f"EPSG:{postal}" if postal.isdecimal() else embedded.get("ogcWktCode", ""))
    else:
        import pyogrio
        layers = [str(name) for name, geometry in pyogrio.list_layers(path) if geometry is not None]
        if not layers:
            raise ValueError("This vector file contains no spatial layers.")
        vector = pyogrio.read_info(path, layer=layers[0])
        info.update(layer=layers[0], layer_names=layers, geometry_type=vector["geometry_type"],
                    feature_count=int(vector["features"]), fields=vector["fields"].tolist())
        if vector["total_bounds"] is not None:
            west, south, east, north = map(float, vector["total_bounds"])
            if np.isfinite([west, south, east, north]).all():
                info["bounds"] = [[west, south, 0], [east, north, 0]]
        dataset.embedded_crs = vector["crs"] or ""
    _set_crs_metadata(dataset)
    return dataset


def _las_classes(reader, classification, chunk_size: int, cancel) -> tuple[int, ...] | None:
    if isinstance(classification, (list, tuple)):
        return tuple(int(code) for code in classification)
    value = str(classification).casefold()
    if value in {"all", "all classes"}:
        return None
    if value in {"ground", "ground only", "2"}:
        return (2,)
    if value == "ground_road":
        return (2, 11)
    if value in {"unclassified", "unclassified only"}:
        return (0, 1)
    if value != "auto":
        raise ValueError(f"Unknown point classification filter: {classification}")
    ground = False
    for records in reader.chunk_iterator(chunk_size):
        if cancel is not None and cancel():
            return ()
        if np.any(np.asarray(records.classification) == 2):
            ground = True
            break
    reader.seek(0)
    return (2,) if ground else (0, 1)


def iter_points(dataset: Dataset, chunk_size: int = 250_000, *, cancel=None) -> Iterator[np.ndarray]:
    """Yield finite XYZ blocks in native units, honoring masks and selected LAS classes."""
    if chunk_size < 1:
        raise ValueError("Point chunk size must be positive.")
    if dataset.kind in {"LAS", "LAZ"}:
        from terrain_source_layers import ground_rows

        laspy = _laspy()
        with laspy.open(dataset.path, read_evlrs=False) as reader:
            ground = ground_rows(dataset, reader.header.point_count)
            accepted = _las_classes(reader, dataset.classification, chunk_size, cancel)
            if accepted == ():
                return
            first = 0
            for records in reader.chunk_iterator(chunk_size):
                if cancel is not None and cancel():
                    return
                stop = first + len(records)
                if ground is not None:
                    records = records[ground.window(first, stop)]
                first = stop
                xyz = np.column_stack((records.x, records.y, records.z))
                if accepted is not None:
                    xyz = xyz[np.isin(np.asarray(records.classification), accepted)]
                if len(xyz):
                    yield xyz
    elif dataset.kind == "CSV":
        for xyz in _csv_chunks(dataset.path, chunk_size):
            if cancel is not None and cancel():
                return
            yield xyz
    elif dataset.kind == "GeoTIFF":
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(dataset.path) as source:
            width = min(source.width, chunk_size)
            height = max(1, chunk_size // width)
            for row in range(0, source.height, height):
                for col in range(0, source.width, width):
                    if cancel is not None and cancel():
                        return
                    window = Window(col, row, min(width, source.width - col), min(height, source.height - row))
                    band = source.read(1, masked=True, window=window)
                    valid = ~np.ma.getmaskarray(band) & np.isfinite(band.data)
                    rr, cc = np.nonzero(valid)
                    if len(rr):
                        x, y = source.transform * (cc + col + 0.5, rr + row + 0.5)
                        yield np.column_stack((x, y, band.data[rr, cc]))
    else:
        raise ValueError("This vector reference cannot supply a terrain surface.")


def _las_display_windows(count, budget, block_size=65_536):
    """Cover the full record range with a bounded set of contiguous reads."""
    if count <= budget:
        return [(first, min(count, first + block_size)) for first in range(0, count, block_size)]
    # LAS/LAZ acquisitions often store scan strips in order. Partition before choosing reads.
    sections = min(96, budget, (count + block_size - 1) // block_size)
    cuts = np.linspace(0, count, sections + 1, dtype=np.int64)
    capacity = np.diff(cuts)
    sizes = np.full(sections, budget // sections, dtype=np.int64)
    sizes[np.flatnonzero(capacity > sizes)[:budget % sections]] += 1
    fractions = np.linspace(0., 1., sections) if sections > 1 else [.5]
    starts = cuts[:-1] + (fractions * (capacity - sizes)).astype(np.int64)
    return [(int(first), int(first + size)) for first, size in zip(starts, sizes)]


def _las_display_blocks(reader, windows, frame, dataset, cancelled):
    for first, stop in windows:
        if cancelled():
            return
        if reader.points_read != first:
            reader.seek(first)
        records = reader.read_points(stop - first)
        if len(records):
            xyz = np.column_stack((records.x, records.y, records.z))
            yield first, frame.to_project(xyz, dataset), records


def _las_display_channels(records, selector=slice(None)):
    dimensions = set(records.point_format.dimension_names)
    channels = {}
    if {"red", "green", "blue"} <= dimensions:
        channels["rgb"] = np.column_stack((records.red[selector], records.green[selector], records.blue[selector]))
    if "intensity" in dimensions:
        channels["intensity"] = np.asarray(records.intensity[selector], dtype=np.uint16)
    if "classification" in dimensions:
        channels["classification"] = np.asarray(records.classification[selector], dtype=np.uint8)
    return channels


def _preview_las_display(dataset, frame, cancelled, limit, window_observed, with_channels):
    from terrain_source_layers import ground_rows

    limit = int(limit)
    if limit < 1:
        raise ValueError("The LAS display point limit must be positive.")
    pieces = []
    channels = {}
    laspy = _laspy()
    with laspy.open(dataset.path, read_evlrs=False) as reader:
        header = reader.header
        count = int(header.point_count)
        ground = ground_rows(dataset, count)
        mapped = None
        if (count > limit or ground is not None) and count and not header.are_points_compressed:
            try:
                mapped = np.memmap(dataset.path, mode="r", dtype=header.point_format.dtype(),
                                   offset=header.offset_to_point_data, shape=(count,))
            except (OSError, MemoryError, ValueError):
                pass  # A filesystem without mapping support can use the bounded reader.
        if mapped is not None:
            rows = (ground.overview(limit, cancelled) if ground is not None
                    else np.linspace(0, count - 1, limit, dtype=np.int64))
            for group in np.array_split(rows, max(1, min(96, len(rows)))):
                if cancelled():
                    break
                if not len(group):
                    continue
                records = laspy.ScaleAwarePointRecord(mapped[group], header.point_format, header.scales, header.offsets)
                xyz = np.column_stack((records.x, records.y, records.z))
                points = frame.to_project(xyz, dataset)
                if window_observed is not None:
                    window_observed(int(group[0]), int(group[-1]) + 1, points)
                pieces.append(points)
                if with_channels:
                    for key, channel in _las_display_channels(records).items():
                        channels.setdefault(key, []).append(channel)
        else:
            for first, points, records in _las_display_blocks(reader, _las_display_windows(count, limit), frame, dataset,
                                                              cancelled):
                if window_observed is not None:
                    window_observed(first, first + len(points), points)
                if ground is not None:
                    mask = ground.window(first, first + len(points))
                    points, records = points[mask], records[mask]
                pieces.append(points)
                if with_channels:
                    for key, channel in _las_display_channels(records).items():
                        channels.setdefault(key, []).append(channel)
    return (np.concatenate(pieces) if pieces else np.empty((0, 3)),
            {key: np.concatenate(parts) for key, parts in channels.items()})


def preview_las_display(dataset, frame, cancelled=lambda: False, *, limit=200_000, _window_observed=None):
    """Read a bounded LAS/LAZ overview across the file, displaying every class."""
    return _preview_las_display(dataset, frame, cancelled, limit, _window_observed, False)[0]


def preview_las_display_with_channels(dataset, frame, cancelled=lambda: False, *, limit=200_000, _window_observed=None):
    """Read a LAS/LAZ overview and the attributes of the same measured rows."""
    return _preview_las_display(dataset, frame, cancelled, limit, _window_observed, True)


def _shapely_parts(geometry) -> Iterator[np.ndarray]:
    if geometry is None or geometry.is_empty:
        return
    kind = geometry.geom_type
    if kind == "Polygon":
        yield from _shapely_parts(geometry.exterior)
        for item in geometry.interiors:
            yield from _shapely_parts(item)
    elif kind.startswith("Multi") or kind == "GeometryCollection":
        for item in geometry.geoms:
            yield from _shapely_parts(item)
    else:
        xyz = np.asarray(geometry.coords, dtype=np.float64)
        if xyz.shape[1] == 2 or (getattr(geometry, "has_m", False) and not geometry.has_z):
            xyz = np.column_stack((xyz[:, :2], np.zeros(len(xyz))))
        yield xyz[:, :3]


def read_vectors(dataset: Dataset, *, max_features: int | None = None) -> list[np.ndarray]:
    """Return native XYZ reference paths. References without Z are displayed at zero."""
    result = []
    if dataset.kind == "DXF":
        from ezdxf.path import make_path
        model = ezdxf.readfile(dataset.path).modelspace()
        for entity in model:
            if max_features is not None and len(result) >= max_features:
                break
            kind = entity.dxftype()
            if kind == "POINT":
                result.append(np.asarray([entity.dxf.location], dtype=np.float64))
            elif kind == "POLYLINE" and entity.is_3d_polyline:
                vertices = list(entity.points())
                if entity.is_closed and vertices:
                    vertices.append(vertices[0])
                result.append(np.asarray(vertices, dtype=np.float64))
            elif kind in {"LINE", "LWPOLYLINE", "POLYLINE", "ARC", "SPLINE", "CIRCLE", "ELLIPSE"}:
                if kind == "POLYLINE" and not entity.is_2d_polyline:
                    continue
                path = make_path(entity)
                result.append(np.asarray(list(path.flattening(distance=0.05)), dtype=np.float64))
    elif dataset.kind in {"GeoPackage", "Shapefile"}:
        import pyogrio.raw
        import shapely
        _, _, wkb, _ = pyogrio.raw.read(dataset.path, layer=dataset.metadata.get("layer"),
                                         columns=[], max_features=max_features)
        for geometry in shapely.from_wkb(wkb):
            result.extend(_shapely_parts(geometry))
    elif dataset.kind == "LandXML":
        _, result = _landxml_breaklines(dataset.path)
        if max_features is not None:
            result = result[:max_features]
    else:
        raise ValueError("Select a DXF, GeoPackage, Shapefile, or LandXML vector reference.")
    return [xyz for xyz in result if len(xyz) and np.isfinite(xyz).all()]


def read_cad_standard(path: Path | str) -> tuple[dict[str, dict], dict[str, dict]]:
    """Capture portable layer properties and numeric linetype patterns from a standards DXF."""
    drawing = ezdxf.readfile(path)
    layers, linetypes = {}, {}
    for entry in drawing.layers:
        attrs = entry.dxf
        layer = dict(color=entry.get_color(), linetype=attrs.linetype, lineweight=attrs.lineweight,
                     true_color=attrs.get("true_color"), transparency=entry.transparency,
                     description=entry.description, plot=bool(attrs.plot), off=entry.is_off(),
                     locked=entry.is_locked(), frozen=entry.is_frozen())
        for key in ("plotstyle_handle", "material_handle"):
            obj = drawing.entitydb.get(attrs.get(key, ""))
            if obj is not None and obj.dxf.is_supported("name") and obj.dxf.get("name"):
                layer[key.replace("_handle", "")] = obj.dxf.name
        layers[attrs.name] = layer
    for entry in drawing.linetypes:
        tags = entry.pattern_tags.tags
        length = next((float(tag.value) for tag in tags if tag.code == 40), 0.0)
        numbers = [float(tag.value) for tag in tags if tag.code == 49]
        complex_pattern = any(tag.code == 74 and tag.value != 0 for tag in tags)
        if numbers or complex_pattern:
            linetypes[entry.dxf.name] = dict(description=entry.dxf.description,
                                            pattern=[length, *numbers], supported=not complex_pattern)
    return layers, linetypes


def _export_features(project: Project, frame: CoordinateFrame, *, required: bool = True, standards=None):
    from topo_standards import linework_from_shots, standards_for

    standards = standards or standards_for(project)
    known = {feature.id for feature in project.features}
    linked = {(shot_id, feature.draft_code) for feature in project.features for shot_id in feature.draft_shot_ids}
    generated = [feature for feature in linework_from_shots(project.draft_shots, standards, frame)
                 if feature.id not in known and not all((shot_id, feature.draft_code) in linked
                                                        for shot_id in feature.draft_shot_ids)]
    exported = []
    for feature in [*project.features, *generated]:
        rule = project.rule_for(feature.kind)
        if feature.draft_code:
            rule = LayerRule(standards.code_for(feature.draft_code).layer)
        elif feature.draft_planar or feature.kind == "Draft linework":
            rule = LayerRule(rule.layer, enabled=rule.enabled)
        if not rule.enabled or feature.status.casefold() == "rejected":
            continue
        points = np.asarray(feature.xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError(f"Feature {feature.id} requires at least two finite XYZ vertices.")
        repeated = np.all(points[1:] == points[:-1], axis=1)
        points = points[np.r_[True, ~repeated]]
        if len(points) < 2:
            raise ValueError(f"Feature {feature.id} has zero length.")
        metric_length = float(np.linalg.norm(np.diff(frame.project_to_metric(points), axis=0), axis=1).sum())
        exported.append((feature, rule, frame.to_output(points), metric_length))
    if required and not exported:
        raise ValueError("There are no enabled breaklines to export.")
    return exported


def _draft_point_styles(shot, standards):
    """Keep the primary CAD point and each standalone assignment on its own layer."""
    entries = shot.feature_assignments
    if not entries:
        yield "", ("WYLAS-TOPO-POINTS", 7, None)
        return
    used_layers = set()
    for index, entry in enumerate(entries):
        definition = standards.code_for(entry.code)
        if entry.point_only:
            definition = standards.point_code_for(entry.code) or definition
        if index and definition.geometry != "point":
            continue
        style = definition.point_style_for_export()
        key = style[0].casefold()
        if key not in used_layers:
            used_layers.add(key)
            yield entry.code, style


def write_dxf(path: Path | str, project: Project) -> dict:
    """Write audited survey lines, intentionally planar linework, and coded survey points."""
    from ezdxf.lldxf.const import VALID_DXF_LINEWEIGHTS
    from ezdxf.lldxf.validator import is_valid_layer_name
    from topo_standards import draft_shot_rows, standards_for
    path = Path(path)
    frame = CoordinateFrame(project)
    horizontal, vertical = frame.output_units
    units = DXF_UNITS[horizontal] if horizontal == vertical else 0
    drawing = ezdxf.new("R2013", units=units)
    drawing.header["$MEASUREMENT"] = int(horizontal == "meter")
    model = drawing.modelspace()
    catalog = {name.casefold(): values for name, values in project.cad_layers.items()}
    patterns = {name.casefold(): values for name, values in project.cad_linetypes.items()}
    from survey_keymaps import PROJECT_KEY

    native = project.settings.get(PROJECT_KEY, {}).get("layout", {}).get("native", {})
    catalog.update((name.casefold(), values) for name, values in native.get("layers", {}).items())
    standards = standards_for(project)
    exported = _export_features(project, frame, required=False, standards=standards)
    points = draft_shot_rows(project, frame)
    point_entities = [(shot, xyz, code, style) for shot, xyz in points
                      for code, style in _draft_point_styles(shot, standards)]
    if not exported and not points:
        raise ValueError("There are no enabled breaklines or draft shots to export.")
    warnings = set()
    draft_styles = {}

    def draft_layer(layer, aci, rgb):
        candidate = dict(color=aci, true_color=rgb, linetype="Continuous")
        current = draft_styles.setdefault(layer.casefold(), candidate)
        if candidate != current:
            warnings.add(f"Draft codes share layer {layer} with different colors. Used its first code color.")

    for feature, rule, _, _ in exported:
        if feature.draft_code:
            code = standards.code_for(feature.draft_code)
            draft_layer(rule.layer, code.color, code.true_color)
        elif feature.draft_planar or feature.kind == "Draft linework":
            assigned = catalog.get(rule.layer.casefold(), {})
            draft_layer(rule.layer, assigned.get("color", 7), assigned.get("true_color"))
    for _, _, _, style in point_entities:
        draft_layer(*style)
    if draft_styles:
        drawing.appids.add("WYLAS")

    def add_linetype(name):
        if name in drawing.linetypes:
            return name
        stored = patterns.get(name.casefold(), {})
        numbers = stored.get("pattern", [])
        if stored.get("supported", False) and len(numbers) > 1 and all(map(math.isfinite, numbers)):
            drawing.linetypes.new(name, dxfattribs={"description": stored.get("description", ""),
                                                  "pattern": numbers})
            return name
        warnings.add(f"Linetype {name} has no portable numeric pattern and was replaced with Continuous.")
        return "Continuous"

    def configure_layer(name):
        if not name.strip() or not is_valid_layer_name(name):
            raise ValueError(f"Invalid CAD layer name: {name!r}")
        properties = catalog.get(name.casefold(), {})
        if draft := draft_styles.get(name.casefold()):
            properties = {**draft, "lineweight": properties.get("lineweight", -3)}
        if name not in drawing.layers:
            drawing.layers.new(name)
        layer = drawing.layers.get(name)
        layer.set_color(int(properties.get("color", 7)))
        layer.dxf.linetype = add_linetype(properties.get("linetype", "Continuous"))
        standard_weight = int(properties.get("lineweight", -3))
        layer.dxf.lineweight = standard_weight if standard_weight in (*VALID_DXF_LINEWEIGHTS, -3) else -3
        layer.dxf.plot = int(properties.get("plot", True))
        if properties.get("true_color") is not None:
            layer.dxf.true_color = int(properties["true_color"])
        if properties.get("transparency"):
            layer.transparency = float(properties["transparency"])
        if properties.get("description"):
            layer.description = properties["description"]
        if properties.get("off"):
            layer.off()
        if properties.get("locked"):
            layer.lock()
        if properties.get("frozen"):
            layer.freeze()

    names = {rule.layer for _, rule, _, _ in exported}
    names.update(style[0] for _, _, _, style in point_entities)
    for name in sorted(names, key=str.casefold):
        configure_layer(name)

    counts = {}
    checks = []
    for feature, rule, xyz, _ in exported:
        color, lineweight = int(rule.color), int(rule.lineweight)
        if color not in range(257) or lineweight not in (*VALID_DXF_LINEWEIGHTS, -1, -2, -3):
            raise ValueError(f"Invalid color or lineweight override for {feature.kind}.")
        linetype = add_linetype(rule.linetype)
        attrs = {"layer": rule.layer, "color": color, "linetype": linetype, "lineweight": lineweight}
        drafted = feature.draft_code or feature.draft_planar or feature.kind == "Draft linework"
        closed = bool(drafted and len(xyz) >= 4 and np.array_equal(xyz[0], xyz[-1]))
        vertices = xyz[:-1] if closed else xyz
        circle = None
        if feature.cad_circle and closed and horizontal != "degree":
            center = frame.to_output([feature.cad_circle["center"]])[0]
            radii = np.linalg.norm(vertices[:, :2] - center[:2], axis=1)
            radius = float(np.mean(radii))
            if radius > 0. and np.allclose(radii, radius, rtol=1e-8, atol=1e-7) and np.allclose(
                    xyz[:, 2], center[2], rtol=0., atol=1e-7):
                circle = np.array([center, [radius, 0., 0.]])
        if circle is not None:
            entity = model.add_circle(circle[0].tolist(), float(circle[1, 0]), dxfattribs=attrs)
        elif feature.draft_planar and np.all(xyz[:, 2] == xyz[0, 2]):
            entity = model.add_lwpolyline(vertices[:, :2].tolist(), close=closed,
                                         dxfattribs={**attrs, "elevation": float(xyz[0, 2])})
        else:
            entity = model.add_polyline3d(vertices.tolist(), close=closed, dxfattribs=attrs)
        if feature.draft_code:
            entity.set_xdata("WYLAS", [(1000, feature.draft_code)])
        checks.append((entity.dxftype(), rule.layer, color, linetype, lineweight, circle if circle is not None else xyz))
        counts[rule.layer] = counts.get(rule.layer, 0) + 1
        if project.settings.get("export_labels", False):
            point = xyz[len(xyz) // 2]
            height = 0.002 if horizontal == "degree" else 0.25 / _factor(horizontal)
            model.add_text(feature.kind, dxfattribs={"layer": rule.layer, "insert": point.tolist(),
                                                    "height": height})
    for shot, xyz, code, (layer, _, _) in point_entities:
        entity = model.add_point(xyz.tolist(), dxfattribs={"layer": layer, "color": 256,
                                                          "linetype": "BYLAYER", "lineweight": -1})
        metadata = [(1000, code), (1000, str(shot.point_number))]
        if shot.assignments:
            for entry in shot.assignments:
                field_code = standards.delimiter.join(standards.assignment_tokens(entry))
                metadata.extend((1000, field_code[start:start + 240]) for start in range(0, len(field_code), 240))
        entity.set_xdata("WYLAS", metadata)
        checks.append(("POINT", layer, 256, "BYLAYER", -1, xyz.reshape(1, 3)))
        counts[layer] = counts.get(layer, 0) + 1

    with TemporaryDirectory(prefix=".wylas-dxf-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        drawing.saveas(temporary)
        reopened = ezdxf.readfile(temporary)
        audit = reopened.audit()
        entities = list(reopened.modelspace().query("POLYLINE LWPOLYLINE POINT CIRCLE"))
        if audit.errors or audit.fixes or reopened.units != units or len(entities) != len(checks):
            raise ValueError("DXF verification failed after the drawing was written.")
        for entity, (kind, layer, color, linetype, lineweight, xyz) in zip(entities, checks, strict=True):
            if (entity.dxftype() != kind or (kind == "POLYLINE" and not entity.is_3d_polyline)
                    or entity.dxf.layer != layer or entity.dxf.color != color
                    or entity.dxf.linetype != linetype or entity.dxf.lineweight != lineweight
                    or not np.array_equal(_dxf_export_xyz(entity, kind), xyz)):
                raise ValueError(f"DXF verification could not round-trip coordinates and properties on {layer}.")
        temporary.replace(path)
    return dict(entity_count=len(checks), line_count=len(exported), point_count=len(points), point_entities=len(point_entities),
                entities_by_layer=counts, insunits=units, warnings=sorted(warnings))


def _dxf_export_xyz(entity, kind: str) -> np.ndarray:
    if kind == "POINT":
        return np.asarray([entity.dxf.location])
    if kind == "CIRCLE":
        return np.asarray([tuple(entity.dxf.center), (entity.dxf.radius, 0., 0.)])
    if kind == "LWPOLYLINE":
        xy = np.asarray(list(entity.get_points("xy")))
        points = np.column_stack((xy, np.full(len(xy), entity.dxf.elevation)))
        closed = entity.closed
    else:
        points = np.asarray(list(entity.points()))
        closed = entity.is_closed
    return np.vstack((points, points[:1])) if closed else points


def _tagged_output_crs(frame: CoordinateFrame) -> CRS | None:
    """Return a CRS that accurately describes the coordinate units stored in a GIS file."""
    if frame.settings.get("output_space", "grid") == "ground":
        return None
    crs = frame.output_crs
    if not crs or not _geodetic(_horizontal(crs)):
        return None
    horizontal, vertical = frame.output_units
    if _axis_unit(_horizontal(crs)) != horizontal:
        raise ValueError("GIS exports with a CRS require the output XY unit defined by that CRS.")
    if _vertical_axis(crs) is not None and _vertical_unit(crs) != vertical:
        raise ValueError("GIS exports with a vertical CRS require the elevation unit defined by that CRS.")
    return crs


def write_gpkg(path: Path | str, project: Project) -> dict:
    import pyogrio.raw
    from shapely import LineString, to_wkb
    path = Path(path)
    frame = CoordinateFrame(project)
    crs = _tagged_output_crs(frame)
    output = _export_features(project, frame)
    geometry = [LineString(points) for _, _, points, _ in output]
    columns = dict(feature_id=[], classification=[], confidence=[], source_dataset=[],
                   algorithms=[], length=[], length_unit=[], review_status=[], cad_layer=[],
                   profile=[], coordinate_system=[], vertical_unit=[])
    unit = frame.output_units[1]
    label = crs.to_string() if crs else "Local engineering coordinates"
    for feature, rule, _, length in output:
        values = (feature.id, feature.kind, feature.confidence, feature.source, ", ".join(feature.algorithms),
                  length, "m", feature.status, rule.layer, feature.profile or str(project.settings.get("profile", "")),
                  label, unit)
        for column, value in zip(columns.values(), values, strict=True):
            column.append(value)
    with TemporaryDirectory(prefix=".wylas-gpkg-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        pyogrio.raw.write(temporary, to_wkb(geometry), [np.asarray(values) for values in columns.values()],
                          list(columns), layer="breaklines", driver="GPKG", geometry_type="LineString Z",
                          crs=crs.to_wkt() if crs else None)
        temporary.replace(path)
    return dict(entity_count=len(output), layer="breaklines")


def write_csv(path: Path | str, project: Project) -> dict:
    path = Path(path)
    frame = CoordinateFrame(project)
    features = _export_features(project, frame)
    with TemporaryDirectory(prefix=".wylas-xyz-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("feature_id", "classification", "vertex", "X", "Y", "Z", "confidence", "cad_layer"))
            for feature, rule, xyz, _ in features:
                for number, point in enumerate(xyz, 1):
                    writer.writerow((feature.id, feature.kind, number, *point, feature.confidence, rule.layer))
        temporary.replace(path)
    return dict(entity_count=len(features))


def write_landxml(path: Path | str, project: Project) -> dict:
    """Write LandXML 1.2 standard breaklines for a civil application to build its surface."""
    frame = CoordinateFrame(project)
    horizontal, vertical = frame.output_units
    if horizontal != vertical or horizontal not in LANDXML_UNITS:
        raise ValueError("LandXML breaklines require matching linear XY and Z output units.")
    crs = _tagged_output_crs(frame)
    features = _export_features(project, frame)
    path = Path(path)
    now = datetime.now()
    ns_xsi = "http://www.w3.org/2001/XMLSchema-instance"
    document = ET.Element("LandXML", {"xmlns": LANDXML_NS, "xmlns:xsi": ns_xsi,
                                       "xsi:schemaLocation": f"{LANDXML_NS} {LANDXML_NS}/LandXML-1.2.xsd",
                                       "version": "1.2", "language": "English", "readOnly": "false",
                                       "date": now.date().isoformat(), "time": now.time().isoformat(timespec="seconds")})
    units = ET.SubElement(document, "Units")
    if horizontal == "meter":
        ET.SubElement(units, "Metric", linearUnit="meter", areaUnit="squareMeter", volumeUnit="cubicMeter",
                      temperatureUnit="celsius", pressureUnit="HPA", diameterUnit="millimeter")
    else:
        ET.SubElement(units, "Imperial", linearUnit=LANDXML_UNITS[horizontal], areaUnit="squareFoot",
                      volumeUnit="cubicYard", temperatureUnit="fahrenheit", pressureUnit="inHG", diameterUnit="inch")
    if crs is not None:
        attrs = dict(desc=crs.name, ogcWktCode=crs.to_wkt())
        authority = crs.to_authority()
        if authority and authority[0] == "EPSG":
            attrs["epsgCode"] = authority[1]
        ET.SubElement(document, "CoordinateSystem", attrs)
    ET.SubElement(document, "Project", name=project.name)
    ET.SubElement(document, "Application", name="WYLAS Terrain Vision")
    surfaces = ET.SubElement(document, "Surfaces")
    surface = ET.SubElement(surfaces, "Surface", name=f"{project.name} - Breaklines")
    source = ET.SubElement(surface, "SourceData")
    group = ET.SubElement(source, "Breaklines")
    for feature, rule, xyz, _ in features:
        entry = ET.SubElement(group, "Breakline", brkType="standard", name=feature.id,
                              desc=f"{feature.kind} - {rule.layer}")
        coordinates = ET.SubElement(entry, "PntList3D")
        coordinates.text = " ".join(repr(float(value)) for value in xyz[:, [1, 0, 2]].ravel())
    ET.indent(document)
    with TemporaryDirectory(prefix=".wylas-landxml-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        ET.ElementTree(document).write(temporary, encoding="utf-8", xml_declaration=True)
        _, reopened = _landxml_breaklines(temporary)
        if len(reopened) != len(features) or any(not np.array_equal(before[2], after)
                                                 for before, after in zip(features, reopened, strict=True)):
            raise ValueError("LandXML verification could not round-trip the breakline XYZ coordinates.")
        temporary.replace(path)
    return dict(entity_count=len(features))


def write_las(path: Path | str, points, *, crs: CRS | str | None = None,
              classification=2, confidence=None, scale: float = 0.001) -> dict:
    path = Path(path)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("LAS export requires finite XYZ points and a positive coordinate scale.")
    if path.suffix.casefold() not in {".las", ".laz"}:
        raise ValueError("Choose an output file with the .las or .laz extension.")
    laspy = _laspy()
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = points.min(axis=0)
    header.scales = np.maximum(float(scale), np.ptp(points, axis=0) / (2 ** 31 - 2))
    if crs is not None:
        header.add_crs(CRS.from_user_input(crs))
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = points.T
    classes = np.broadcast_to(np.asarray(classification), (len(points),))
    if not np.issubdtype(classes.dtype, np.integer) or classes.min() < 0 or classes.max() > 255:
        raise ValueError("LAS classifications must be integer values between 0 and 255.")
    cloud.classification = classes.astype(np.uint8)
    if confidence is not None:
        cloud.add_extra_dim(laspy.ExtraBytesParams(name="confidence", type=np.float32))
        cloud.confidence = np.broadcast_to(np.asarray(confidence, dtype=np.float32), (len(points),))
    with TemporaryDirectory(prefix=".wylas-las-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        cloud.write(temporary)
        temporary.replace(path)
    return dict(point_count=len(points), scale=header.scales.tolist())


def write_grid_geotiff(path: Path | str, elevation_m, x0_m: float, y0_m: float, step_m: float,
                       frame: CoordinateFrame) -> dict:
    """Write a terrain grid in project coordinates. The origin is the southwest cell center."""
    import rasterio
    from rasterio.transform import from_origin
    path = Path(path)
    elevation_m = np.asarray(elevation_m, dtype=float)
    if elevation_m.ndim != 2 or min(elevation_m.shape) == 0 or step_m <= 0:
        raise ValueError("A terrain grid requires nonempty elevation cells and positive spacing.")
    origin = frame.from_metric([x0_m, y0_m, 0.0])
    step = step_m / frame.horizontal_factor
    west = origin[0] - step / 2
    north = origin[1] + (elevation_m.shape[0] - 0.5) * step
    elevation = elevation_m / frame.vertical_factor + origin[2]
    data = np.where(np.isfinite(elevation), elevation, np.nan).astype(np.float64)[::-1]
    crs = frame.project_crs
    if (_axis_unit(_horizontal(crs)) != frame.horizontal_unit or not _geodetic(_horizontal(crs))
            or (_vertical_axis(crs) is not None and _vertical_unit(crs) != frame.vertical_unit)):
        crs = None
    with TemporaryDirectory(prefix=".wylas-grid-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with rasterio.open(temporary, "w", driver="GTiff", count=1, height=data.shape[0], width=data.shape[1],
                           dtype=data.dtype, nodata=np.nan, transform=from_origin(west, north, step, step),
                           crs=crs.to_wkt() if crs else None, compress="deflate") as output:
            output.write(data, 1)
            output.update_tags(xy_units=frame.horizontal_unit, z_units=frame.vertical_unit)
        temporary.replace(path)
    return dict(rows=data.shape[0], columns=data.shape[1], spacing=step)
