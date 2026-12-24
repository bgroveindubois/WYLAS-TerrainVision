"""Extract preliminary breaklines from a guided, road-only point cloud."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, isclose, isfinite
from numbers import Integral
from pathlib import Path

import numpy as np


Point = tuple[float, float, float]
Bounds = tuple[float, float, float, float]
PointQuery = Callable[[Bounds], np.ndarray]


@dataclass(frozen=True)
class SurveyOptions:
    """Guide stationing and cross-section parameters in native coordinate units."""

    station_interval: float = 10.0
    strip_width: float = 2.0
    half_width: float = 40.0
    lateral_bin: float = 0.5
    minimum_width: float = 8.0
    maximum_width: float = 60.0
    min_points_per_bin: int = 3
    max_empty_bins: int = 1
    elevation_radius: float = 1.5
    min_elevation_points: int = 5

    def __post_init__(self) -> None:
        """Reject parameters that cannot define a cross section."""
        for name in (
            "station_interval", "strip_width", "half_width", "lateral_bin",
            "minimum_width", "maximum_width", "elevation_radius",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive distance.")
        for name, minimum in (
            ("min_points_per_bin", 1), ("max_empty_bins", 0),
            ("min_elevation_points", 3),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        if self.minimum_width > self.maximum_width:
            raise ValueError("minimum_width must be at most maximum_width.")
        if self.lateral_bin > self.half_width:
            raise ValueError("lateral_bin must be at most half_width.")


@dataclass(frozen=True)
class Section:
    """Station measurements and quality indicators for a guided cross section."""

    station: float
    left: Point | None
    center: Point | None
    right: Point | None
    point_count: int
    status: str
    width: float | None = None
    coverage: float | None = None
    elevation_rmse: float | None = None
    crown: Point | None = None


def _validate_guide(guide: np.ndarray) -> np.ndarray:
    array = np.asarray(guide, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 2:
        raise ValueError("The guide must contain at least two easting/northing positions.")
    if not np.isfinite(array).all():
        raise ValueError("The guide coordinates must be finite.")
    distinct = np.any(np.diff(array, axis=0) != 0, axis=1)
    array = array[np.r_[True, distinct]]
    if len(array) < 2:
        raise ValueError("The guide must contain at least two different positions.")
    return array


def read_guide(path: Path) -> np.ndarray:
    """Read a guide CSV with Easting/Northing or X/Y columns in station order."""
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {name.strip().casefold(): name for name in (reader.fieldnames or ())}
        east = columns.get("easting", columns.get("x"))
        north = columns.get("northing", columns.get("y"))
        if east is None or north is None:
            raise ValueError("Guide CSV requires Easting and Northing columns, or X and Y columns.")
        positions = []
        for row in reader:
            try:
                positions.append((float(row[east]), float(row[north])))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid guide coordinate in CSV line {reader.line_num}.") from error
    return _validate_guide(np.asarray(positions, dtype=np.float64))


def _elevation_fit(
    along: np.ndarray,
    across: np.ndarray,
    elevation: np.ndarray,
    target_offset: float,
    options: SurveyOptions,
) -> tuple[float, float] | None:
    across_delta = across - target_offset
    sample = np.hypot(along, across_delta) <= options.elevation_radius
    z = elevation[sample]
    if len(z) < options.min_elevation_points:
        return None
    base_z = float(np.median(z))
    design = np.column_stack((
        np.ones(len(z)),
        along[sample] / options.elevation_radius,
        across_delta[sample] / options.elevation_radius,
    ))
    centered_z = z - base_z
    fit, _, rank, singular_values = np.linalg.lstsq(design, centered_z, rcond=None)
    if rank != 3 or singular_values[-1] < 1e-3 * singular_values[0]:
        return base_z, float(np.sqrt(np.mean(centered_z ** 2)))

    residuals = centered_z - design @ fit
    median = np.median(residuals)
    mad = np.median(np.abs(residuals - median))
    inliers = np.abs(residuals - median) <= max(3.5 * 1.4826 * mad, 1e-9)
    if options.min_elevation_points <= np.count_nonzero(inliers) < len(z):
        trimmed_fit, _, trimmed_rank, singular_values = np.linalg.lstsq(
            design[inliers], centered_z[inliers], rcond=None,
        )
        if trimmed_rank == 3 and singular_values[-1] >= 1e-3 * singular_values[0]:
            fit = trimmed_fit
            residuals = centered_z[inliers] - design[inliers] @ fit
    return float(base_z + fit[0]), float(np.sqrt(np.mean(residuals ** 2)))


def _extract_station(
    station: float,
    position: np.ndarray,
    heading: np.ndarray,
    query: PointQuery,
    options: SurveyOptions,
    edges: np.ndarray,
) -> Section:
    left_normal = np.array((-heading[1], heading[0]))
    half_strip = options.strip_width * 0.5
    margin = np.abs(heading) * half_strip + np.abs(left_normal) * options.half_width
    bounds = tuple(float(value) for value in np.r_[position - margin, position + margin])
    points = np.asarray(query(bounds), dtype=np.float64)
    if points.size == 0:
        return Section(station, None, None, None, 0, "no_points")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("The point query must return an array with three XYZ columns.")
    points = points[np.isfinite(points).all(axis=1)]
    offsets = points[:, :2] - position
    along = offsets @ heading
    across = offsets @ left_normal
    in_strip = (np.abs(along) <= half_strip) & (np.abs(across) <= options.half_width)
    along, across, z = along[in_strip], across[in_strip], points[in_strip, 2]
    count = len(z)
    if not count:
        return Section(station, None, None, None, 0, "no_points")

    bin_count = len(edges) - 1
    bin_ids = np.clip(np.searchsorted(edges, across, side="right") - 1, 0, bin_count - 1)
    bin_populations = np.bincount(bin_ids, minlength=bin_count)
    occupied = np.flatnonzero(bin_populations >= options.min_points_per_bin)
    runs = np.split(occupied, np.flatnonzero(np.diff(occupied) > options.max_empty_bins + 1) + 1)
    center_bin = bin_count // 2
    support = next((run for run in runs if run.size and run[0] <= center_bin <= run[-1]), None)
    if support is None:
        return Section(station, None, None, None, count, "guide_outside_support")
    right_bin, left_bin = int(support[0]), int(support[-1])
    coverage = float(len(support) / (left_bin - right_bin + 1))
    if right_bin == 0 or left_bin == bin_count - 1:
        return Section(station, None, None, None, count, "search_boundary", coverage=coverage)

    right_offset = float(np.quantile(across[bin_ids == right_bin], 0.1))
    left_offset = float(np.quantile(across[bin_ids == left_bin], 0.9))
    width = left_offset - right_offset
    if not options.minimum_width <= width <= options.maximum_width:
        return Section(station, None, None, None, count, "width_out_of_range", width, coverage)

    feature_offsets = left_offset, (left_offset + right_offset) * 0.5, right_offset
    in_support = (bin_ids >= right_bin) & (bin_ids <= left_bin)
    along, across, z = along[in_support], across[in_support], z[in_support]
    features: list[Point | None] = []
    residuals = []
    for offset in feature_offsets:
        estimate = _elevation_fit(along, across, z, offset, options)
        if estimate is None:
            features.append(None)
            continue
        xy = position + left_normal * offset
        elevation, rmse = estimate
        features.append((float(xy[0]), float(xy[1]), elevation))
        residuals.append(rmse)
    left, center, right = features
    status = "ok" if all(feature is not None for feature in features) else "insufficient_elevation_support"
    return Section(station, left, center, right, count, status, width, coverage, max(residuals, default=None))


def extract_sections(guide: np.ndarray, query: PointQuery, options: SurveyOptions) -> list[Section]:
    """Station a guide and estimate coverage edges and midpoint XYZ from source points.

    The input cloud must already be cropped to the target road surface. The
    point query should supply terrain returns if class filtering is appropriate.
    Left and right follow increasing guide station. Each station queries only
    a bounding box around its cross section, then applies the rotated strip.
    """
    vertices = _validate_guide(guide)
    changes = np.diff(vertices, axis=0)
    cumulative = np.r_[0.0, np.cumsum(np.hypot(changes[:, 0], changes[:, 1]))]
    end = float(cumulative[-1])
    stations = np.arange(0.0, end, options.station_interval)
    endpoint_tolerance = options.station_interval * 0.001
    if len(stations) > 1 and isclose(float(stations[-1]), end, abs_tol=endpoint_tolerance, rel_tol=0):
        stations[-1] = end
    else:
        stations = np.append(stations, end)

    def interpolate(distance: float) -> np.ndarray:
        return np.array([np.interp(distance, cumulative, axis) for axis in vertices.T])

    bin_count = ceil(2 * options.half_width / options.lateral_bin) | 1
    edges = np.linspace(-options.half_width, options.half_width, bin_count + 1)
    baseline = options.station_interval * 0.5
    sections = []
    for distance in stations:
        station = float(distance)
        position = interpolate(station)
        direction = interpolate(min(end, station + baseline)) - interpolate(max(0.0, station - baseline))
        length = np.hypot(*direction)
        if length == 0:
            sections.append(Section(station, None, None, None, 0, "undefined_direction"))
            continue
        sections.append(_extract_station(station, position, direction / length, query, options, edges))
    return sections
