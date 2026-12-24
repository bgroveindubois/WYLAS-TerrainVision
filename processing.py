"""Disk-backed survey processing, shared by the desktop and verification tools."""

from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geo_io import CoordinateFrame, iter_points
from legacy_registration import fit_translation
from legacy_roadway import SurveyOptions, extract_sections
from project_data import Feature
from terrain_engine import ExtractionCancelled, TerrainTile, build_models, extract, terrain_derivatives
from tool_settings import project_setting, validate_tiles


GRADEBREAK_TERRAIN_IDS = "gradebreak_terrain_source_ids"


def is_point_source(dataset):
    return dataset.kind in {"LAS", "LAZ", "GeoTIFF", "CSV", "PLY"}


def terrain_sources(project):
    """Return the primary processing surface and every tile in its LAS/LAZ group."""
    primary = project.primary
    if primary is None or not is_point_source(primary):
        return ()
    group = primary.group.strip().casefold()
    if not group or primary.kind not in {"LAS", "LAZ"}:
        return (primary,)
    return (primary, *(item for item in project.datasets if item.id != primary.id and item.kind in {"LAS", "LAZ"}
                       and not item.metadata.get("terrain_stage") and item.group.strip().casefold() == group))


def gradebreak_sources(project):
    """Resolve the automated extractor's terrain independently of viewer visibility."""
    selected = project.settings.get(GRADEBREAK_TERRAIN_IDS)
    if not selected:
        return terrain_sources(project)
    available = {item.id: item for item in project.datasets if item.kind in {"LAS", "LAZ"} and not item.missing
                 and (item.metadata.get("double_grid_model") or item.metadata.get("terrain_stage", {}).get("kind") == "ground")}
    if any(dataset_id not in available for dataset_id in selected):
        raise ValueError("The selected ground source is incomplete. Choose another terrain input or rebuild it.")
    return tuple(replace(available[dataset_id], classification="all" if available[dataset_id].metadata.get("terrain_stage")
                         else [7]) for dataset_id in selected)


def _cancel(cancelled):
    if cancelled():
        raise ExtractionCancelled("Processing cancelled.")


def _in_bounds(points, bounds):
    return ((points[:, :2] >= bounds[:2]) & (points[:, :2] <= bounds[2:])).all(axis=1)


def _metric_source_chunks(dataset, frame, aoi, cancelled):
    for raw in iter_points(dataset, chunk_size=200_000, cancel=cancelled):
        _cancel(cancelled)
        points = frame.to_metric(raw, dataset)
        valid = np.isfinite(points).all(axis=1)
        if aoi is not None:
            valid &= _in_bounds(points, aoi)
        yield len(raw), points if valid.all() else points[valid]


def metric_tile_groups(xy, size):
    """Yield the original row indices within each non-overlapping metric tile."""
    if not len(xy):
        return
    keys = np.floor(xy / size).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    cuts = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_keys, axis=0), axis=1)) + 1, len(xy)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        yield tuple(sorted_keys[start]), order[start:end]


class TileStore:
    """Partition each transformed observation once and stream halo queries from disk."""

    def __init__(self, folder, size, max_points=None):
        self.folder = Path(folder)
        self.size = float(size)
        validate_tiles(self.size)
        self.max_points = int(project_setting({}, "tile_point_limit") if max_points is None else max_points)
        self.keys = set()
        self.count = 0
        self.inputs = []
        self.bounds = np.array([np.inf, np.inf, -np.inf, -np.inf])

    def filename(self, key):
        return self.folder / f"{key[0]}_{key[1]}.xyz64"

    def load(self, datasets, frame, progress, cancelled, aoi=None):
        missing = [dataset.name for dataset in datasets if dataset.missing]
        if missing:
            raise ValueError("Locate the missing terrain source before processing: " + ", ".join(missing))
        for index, dataset in enumerate(datasets):
            self.inputs.append(self._load_source(dataset, frame, progress, cancelled, aoi, index, len(datasets)))
        _cancel(cancelled)
        if not self.count:
            raise ValueError("No usable terrain observations were found. Check the processing area and each source's "
                             "classification filter. Automatic selects class 2 if it exists anywhere in that source.")

    def _load_source(self, dataset, frame, progress, cancelled, aoi, index, source_count):
        total = max(int(dataset.metadata.get("point_count") or 0), 1)
        read = 0
        first_count = self.count
        source_tiles = set()
        for observed, points in _metric_source_chunks(dataset, frame, aoi, cancelled):
            read += observed
            fraction = (index + min(read / total, 1.0)) / source_count
            progress(0.01 + 0.23 * fraction, f"Reading {dataset.name} · {self.count:,} terrain observations staged")
            if not len(points):
                continue
            source_tiles.update(self.stage_metric_block(points))
        return dict(id=dataset.id, name=dataset.name, classification=dataset.classification,
                    source_points=dataset.metadata.get("point_count"), eligible_points=read,
                    points_staged=self.count - first_count, occupied_tiles=len(source_tiles))

    def stage_metric_block(self, points):
        """Stage a nonempty block of finite XYZ in the working metric frame."""
        self.count += len(points)
        self.bounds[:2] = np.minimum(self.bounds[:2], points[:, :2].min(axis=0))
        self.bounds[2:] = np.maximum(self.bounds[2:], points[:, :2].max(axis=0))
        keys = []
        for key, rows in metric_tile_groups(points[:, :2], self.size):
            with self.filename(key).open("ab") as file:
                points[rows].astype("<f8", copy=False).tofile(file)
            self.keys.add(key)
            keys.append(key)
        return keys

    def iter_observations(self, cancelled):
        """Read every staged point once, independent of spatial query limits."""
        for key in sorted(self.keys):
            yield from self.iter_tile(key, cancelled)

    def iter_tile(self, key, cancelled, *, batch_size=131_072):
        with self.filename(key).open("rb") as source:
            while True:
                _cancel(cancelled)
                points = np.fromfile(source, dtype="<f8", count=batch_size * 3).reshape(-1, 3)
                if not len(points):
                    break
                yield points

    def query(self, bounds, cancelled):
        low = np.floor(np.asarray(bounds[:2]) / self.size).astype(int)
        high = np.floor(np.asarray(bounds[2:]) / self.size).astype(int)
        nearby = ((x, y) for x in range(low[0], high[0] + 1) for y in range(low[1], high[1] + 1))
        pieces = []
        count = 0
        for key in nearby:
            if key not in self.keys:
                continue
            with self.filename(key).open("rb") as file:
                while True:
                    _cancel(cancelled)
                    points = np.fromfile(file, dtype="<f8", count=131_072 * 3).reshape(-1, 3)
                    if not len(points):
                        break
                    points = points[_in_bounds(points, bounds)]
                    count += len(points)
                    if count > self.max_points:
                        raise ValueError(f"A processing region exceeds the {self.max_points:,}-observation limit. "
                                         "Increase the processing point limit in Project settings, or reduce tile size, "
                                         "overlap, or the processing area.")
                    if len(points):
                        pieces.append(points)
        return np.concatenate(pieces) if pieces else np.empty((0, 3), dtype=np.float64)

    def keys_in_windows(self, windows):
        selected = set()
        for window in windows:
            left, bottom = np.floor(np.asarray(window[:2]) / self.size).astype(int)
            right, top = np.ceil(np.asarray(window[2:]) / self.size).astype(int)
            if (right - left) * (top - bottom) > len(self.keys):
                selected.update(key for key in self.keys if left <= key[0] < right and bottom <= key[1] < top)
            else:
                selected.update((x, y) for x in range(left, right) for y in range(bottom, top) if (x, y) in self.keys)
        return selected

    def tiles(self, overlap, cancelled, aoi=None, *, keys=None):
        selected = self.keys if keys is None else keys
        for index, key in enumerate(sorted(selected), start=1):
            _cancel(cancelled)
            xy = np.asarray(key) * self.size
            core = np.r_[xy, xy + self.size]
            if aoi is not None:
                core[:2] = np.maximum(core[:2], aoi[:2])
                core[2:] = np.minimum(core[2:], aoi[2:])
                if (core[2:] <= core[:2]).any():
                    continue
            window = core + np.array([-overlap, -overlap, overlap, overlap])
            points = self.query(window, cancelled)
            if len(points) >= 12:
                yield TerrainTile(points, tuple(core), f"{index}/{len(selected)} ({key[0]}, {key[1]})")


def metric_bounds(frame, bounds):
    if bounds is None:
        return None
    xyz = np.array([[bounds[0], bounds[1], 0.0], [bounds[2], bounds[3], 0.0]])
    corner = frame.project_to_metric(xyz)
    return tuple(np.r_[corner[:, :2].min(axis=0), corner[:, :2].max(axis=0)])


def preview_observations(project, dataset, cancelled=lambda: False, limit=38_000, ground_only=False):
    frame = CoordinateFrame(project, project.primary or dataset)
    if ground_only and Path(dataset.path).suffix.lower() in {".las", ".laz"}:
        dataset = replace(dataset, classification="ground")
    expected = max(int(dataset.metadata.get("point_count") or 0), 1)
    stride = max(1, int(np.ceil(expected / limit)))
    pieces = []
    count = 0
    offset = 0
    for part in iter_points(dataset, chunk_size=200_000, cancel=cancelled):
        _cancel(cancelled)
        sample = part[(-offset) % stride::stride]
        offset += len(part)
        if len(sample):
            pieces.append(sample)
            count += len(sample)
        if count > limit * 2 or (expected > 10_000_000 and offset >= 4_000_000 and not ground_only):
            break
    _cancel(cancelled)
    if not pieces:
        return np.empty((0, 3))
    points = np.concatenate(pieces)
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return frame.from_metric(frame.to_metric(points, dataset))


def run_extraction(project, settings, progress, cancelled, bounds=None, cache_dir=None, *, estimate=None):
    sources = gradebreak_sources(project)
    if not sources:
        raise ValueError("Choose a terrain dataset as primary before starting extraction.")
    dataset = sources[0]
    frame = CoordinateFrame(project, project.primary or dataset)
    aoi = metric_bounds(frame, bounds)
    tile_size = float(project_setting(project.settings, "tile_size_m"))
    overlap = float(project_setting(project.settings, "tile_overlap_m"))
    validate_tiles(tile_size, overlap, settings.fit_radius)
    expanded = None if aoi is None else aoi + np.array([-overlap, -overlap, overlap, overlap])
    with TemporaryDirectory(prefix="wylas-tiles-", dir=cache_dir) as folder:
        store = TileStore(folder, tile_size, project_setting(project.settings, "tile_point_limit"))
        progress(0.01, "Reading source and preparing processing tiles")
        store.load(sources, frame, progress, cancelled, expanded)
        progress(0.25, f"Extracting across {len(store.keys):,} processing tiles")

        def extraction_progress(fraction, stage):
            progress(0.25 + 0.73 * fraction, stage)

        if estimate is not None and estimate.passes:
            from gradebreak_plan import extract_gradebreak_plan

            result = extract_gradebreak_plan(store, frame, settings, overlap, aoi, extraction_progress, cancelled, estimate)
        else:
            result = extract(store.tiles(overlap, cancelled, aoi), settings, extraction_progress, cancelled,
                             total_tiles=len(store.keys))
        _cancel(cancelled)
        features = [Feature(kind=item.kind, xyz=frame.from_metric(item.vertices).tolist(), confidence=float(item.confidence),
                            algorithms=list(item.algorithms), source=dataset.id, profile=str(project.settings.get("profile", "")))
                    for item in result.features]
        details = dict(result.statistics)
        details.update(points_staged=store.count, occupied_tiles=len(store.keys), area=list(bounds) if bounds is not None else None,
                       effective_settings=asdict(settings), tile_size_m=tile_size, tile_overlap_m=overlap, profile=project.settings.get("profile", ""),
                       tile_point_limit=store.max_points, terrain_inputs=store.inputs,
                       source=dataset.name, source_path=str(dataset.path), classification=dataset.classification)
        progress(1.0, f"Completed extraction · {len(features):,} candidate breaklines")
        return features, details


def roadway_options(settings):
    return SurveyOptions(station_interval=float(project_setting(settings, "station_interval_m")),
                         strip_width=float(project_setting(settings, "road_strip_width_m")),
                         half_width=float(project_setting(settings, "road_search_m")),
                         lateral_bin=float(project_setting(settings, "road_lateral_bin_m")),
                         minimum_width=float(project_setting(settings, "road_min_width_m")),
                         maximum_width=float(project_setting(settings, "road_max_width_m")),
                         elevation_radius=float(project_setting(settings, "road_elevation_radius_m")))


def guided_extraction(project, guide, progress, cancelled, cache_dir=None):
    sources = terrain_sources(project)
    if not sources:
        raise ValueError("A primary road-only terrain dataset is required.")
    dataset = sources[0]
    frame = CoordinateFrame(project, dataset)
    vertices = np.asarray(guide, dtype=float)
    aoi = metric_bounds(frame, np.r_[vertices.min(axis=0), vertices.max(axis=0)])
    z = np.zeros((len(vertices), 1))
    metric_guide = frame.project_to_metric(np.column_stack((vertices, z)))[:, :2]
    options = roadway_options(project.settings)
    expanded = aoi + np.array([-1, -1, 1, 1]) * (options.half_width + options.strip_width)
    with TemporaryDirectory(prefix="wylas-road-", dir=cache_dir) as folder:
        store = TileStore(folder, project_setting(project.settings, "tile_size_m"),
                          project_setting(project.settings, "tile_point_limit"))
        store.load(sources, frame, progress, cancelled, expanded)
        progress(0.26, "Fitting supported roadway cross sections from the guide")
        sections = extract_sections(metric_guide, lambda region: store.query(region, cancelled), options)
    features = []
    for side, kind in [("left", "Left Edge of Traveled Way"), ("center", "Road Centerline"), ("right", "Right Edge of Traveled Way")]:
        run = []
        qualities = []
        for section in [*sections, None]:
            point = getattr(section, side, None)
            if point is not None:
                run.append(point)
                qualities.append((section.coverage or 0) / (1 + (section.elevation_rmse or 0) / 0.15))
                continue
            if len(run) >= 2:
                features.append(Feature(kind=kind, xyz=frame.from_metric(np.asarray(run)).tolist(),
                                        confidence=float(np.mean(qualities)), algorithms=["Guided cross sections"],
                                        source=dataset.id, profile="Guided roadway"))
            run, qualities = [], []
    details = {"source": dataset.name, "stations": len(sections), "supported_stations": sum(s.status == "ok" for s in sections),
               "terrain_inputs": store.inputs, "points_staged": store.count, "tile_point_limit": store.max_points,
               "effective_settings": asdict(options), "mode": "Guided roadway cross sections"}
    progress(1.0, f"Fitted {details['supported_stations']:,} supported roadway stations")
    return features, details


class _RasterObservations:
    """Sequential raster observations with a bounded RAM buffer and a spill file."""

    def __init__(self, path, max_bytes):
        self.path = path
        self.max_bytes = max_bytes
        self.chunks = deque()
        self.buffered_bytes = 0
        self.count = 0
        self.bounds = np.array([np.inf, np.inf, -np.inf, -np.inf])

    def load(self, sources, frame, aoi, progress, cancelled):
        missing = [dataset.name for dataset in sources if dataset.missing]
        if missing:
            raise ValueError("Locate the missing terrain source before processing: " + ", ".join(missing))
        with self.path.open("wb") as spill:
            for index, dataset in enumerate(sources):
                read = 0
                total = max(1, int(dataset.metadata.get("point_count") or 0))
                for observed, points in _metric_source_chunks(dataset, frame, aoi, cancelled):
                    read += observed
                    if len(points):
                        self.count += len(points)
                        self.bounds[:2] = np.minimum(self.bounds[:2], points[:, :2].min(axis=0))
                        self.bounds[2:] = np.maximum(self.bounds[2:], points[:, :2].max(axis=0))
                        if self.buffered_bytes + points.nbytes <= self.max_bytes and not spill.tell():
                            self.chunks.append(points)
                            self.buffered_bytes += points.nbytes
                        else:
                            points.astype("<f8", copy=False).tofile(spill)
                    fraction = (index + min(read / total, 1.)) / len(sources)
                    progress(.01 + .23 * fraction, f"Reading {dataset.name} · {self.count:,} terrain observations staged")
        _cancel(cancelled)
        if not self.count:
            raise ValueError("No usable terrain observations were found. Check the processing area and each source's "
                             "classification filter. Automatic selects class 2 if it exists anywhere in that source.")

    def iter_observations(self, cancelled):
        # This staging stream is consumed once. Release each buffer after reduction.
        while self.chunks:
            _cancel(cancelled)
            yield self.chunks.popleft()
        with self.path.open("rb") as spill:
            while True:
                _cancel(cancelled)
                points = np.fromfile(spill, dtype="<f8", count=131_072 * 3).reshape(-1, 3)
                if not len(points):
                    return
                yield points


def _raster_buffer_budget():
    import psutil

    return min(2 * 1024**3, psutil.virtual_memory().available // 8)


def terrain_for_area(project, settings, bounds, progress, cancelled, cache_dir=None, *, resources=None):
    sources = terrain_sources(project)
    if not sources:
        raise ValueError("Choose a primary terrain dataset first.")
    dataset = sources[0]
    frame = CoordinateFrame(project, dataset)
    aoi = metric_bounds(frame, bounds)
    with TemporaryDirectory(prefix="wylas-model-", dir=cache_dir) as folder:
        # Reserve the remainder for input chunks, reduction scratch, and mapped output.
        buffer_bytes = _raster_buffer_budget() if resources is None else resources.memory_bytes * 3 // 4
        store = _RasterObservations(Path(folder) / "observations.xyz64", buffer_bytes)
        store.load(sources, frame, aoi, progress, cancelled)
        limits = np.floor(store.bounds / settings.fine_resolution + .5)
        columns, rows = (int(value) for value in limits[2:] - limits[:2] + 1)
        dense_limit = project_setting(project.settings, "tile_point_limit")
        cells = columns * rows
        # Dense runs retain multiple full grids and scratch arrays during smoothing and derivatives.
        dense_bytes = 512 * cells + 96 * store.count
        exceeds_memory = resources is not None and dense_bytes > resources.memory_bytes
        if cells > settings.max_cells or store.count > dense_limit or exceeds_memory:
            from terrain_raster_tiles import build_tiled_raster_models

            models, derived = build_tiled_raster_models(store, settings, progress, cancelled, cache_dir,
                                                       resources=resources)
        else:
            progress(0.4, "Creating multi-resolution terrain models")
            models = build_models(np.concatenate(tuple(store.iter_observations(cancelled))), settings)
            _cancel(cancelled)
            progress(0.8, "Calculating terrain derivatives")
            derived = terrain_derivatives(models["intermediate"])
    progress(1.0, "Ground models and terrain derivatives ready")
    return frame, models, derived


def _registration_region(dataset, frame, bounds, cancelled, maximum=45_000):
    from dataclasses import replace

    generator = np.random.default_rng(4235)
    sample = np.empty((0, 3))
    priorities = np.empty(0)
    for raw in iter_points(replace(dataset, classification="ground"), chunk_size=200_000, cancel=cancelled):
        _cancel(cancelled)
        points = frame.to_metric(raw, dataset)
        points = points[_in_bounds(points, bounds)]
        if not len(points):
            continue
        sample = np.concatenate((sample, points))
        priorities = np.r_[priorities, generator.random(len(points))]
        if len(sample) > maximum:
            use = np.argpartition(priorities, maximum - 1)[:maximum]
            sample, priorities = sample[use], priorities[use]
    _cancel(cancelled)
    return sample


def register(project, secondary, progress, cancelled, bounds=None):
    if project.primary is None or project.primary.id == secondary.id:
        raise ValueError("Select a secondary dataset for registration.")
    if any(Path(item.path).suffix.lower() not in {".las", ".laz"} for item in (project.primary, secondary)):
        raise ValueError("Registration requires LAS or LAZ datasets with ground classification.")
    frame = CoordinateFrame(project, project.primary)
    progress(0.03, "Reading classified ground samples from primary and secondary sources")
    horizontal = float(project_setting(project.settings, "registration_horizontal_m"))
    if bounds is None:
        primary = frame.project_to_metric(preview_observations(project, project.primary, cancelled, limit=45_000, ground_only=True))
        supplemental = frame.project_to_metric(preview_observations(project, secondary, cancelled, limit=45_000, ground_only=True))
    else:
        window = np.asarray(metric_bounds(frame, bounds))
        margin = np.array([-horizontal, -horizontal, horizontal, horizontal])
        primary = _registration_region(project.primary, frame, window + margin, cancelled)
        supplemental = _registration_region(secondary, frame, window, cancelled)
    progress(0.45, "Fitting translation and evaluating withheld ground observations")
    fit = fit_translation(primary / 0.3048, supplemental / 0.3048,
                          max_horizontal_feet=horizontal / 0.3048,
                          max_vertical_feet=float(project_setting(project.settings, "registration_vertical_m")) / 0.3048,
                          max_rmse_feet=float(project_setting(project.settings, "registration_rmse_m")) / 0.3048,
                          min_overlap=float(project_setting(project.settings, "registration_min_overlap")))
    _cancel(cancelled)
    report = dict(fit.report, secondary=secondary.name, affected_extent=list(bounds) if bounds is not None else secondary.metadata.get("bounds"),
                  scope="Local project grid" if bounds is not None else "Global sampled source extent")
    registered = frame.from_metric(supplemental + np.asarray(fit.translation_feet) * 0.3048) if fit.accepted else None
    progress(1.0, f"Registration {report['status']}")
    return report, frame.from_metric(primary), frame.from_metric(supplemental), registered
