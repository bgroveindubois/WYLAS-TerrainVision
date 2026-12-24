"""Export fitted double-grid vertices or classify source LAS returns against the TIN."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from io import StringIO
from multiprocessing import get_context
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import ezdxf
import numpy as np
import psutil

from geo_io import CoordinateFrame, _laspy, _tagged_output_crs
from processing import TileStore, _metric_source_chunks, metric_tile_groups
from site_profile_classification import TinElevationSampler
from terrain_engine import ExtractionCancelled
from tool_settings import project_setting, validate_tiles
from topo_profile_cleanup import clean_profile_outliers
from topo_profiles import (DEFAULT_SECTION_INTERVAL_M, DEFAULT_SECTION_THICKNESS_M, DEFAULT_SECTION_TOLERANCE_M,
                           SECTION_PRESETS, _MAX_STATIONS, fit_cube_profiles)
from topo_tin import TinMesh, TinVertexLimitError, build_tin


FORMATS = (".csv", ".txt", ".las", ".dxf")
_BATCH = 32_768
DEFAULT_CLASSIFY_DISTANCE_M = .03048
_TIN_CLASS = 7
_SITE_TIN_VERTEX_LIMIT = 200_000
_POINT_LAYER = "WYLAS_TERRAIN_PROFILE_NODES"
_KEY_SCALE = 1_000_000
_PROFILE_WORKER_LIMIT = 8
_PROFILE_PARALLEL_MIN_POINTS = 25_000
_CLASSIFICATION_WORKER_BYTES = 128 * 1024**2
_RETAINED = ("FROM vertex AS v WHERE v.vertical OR NOT EXISTS ("
             "SELECT 1 FROM vertex AS w WHERE w.i=v.i AND w.j=v.j AND w.vertical=1)")


@dataclass(frozen=True)
class SiteProfileSettings:
    tile_size_m: float = 45.
    overlap_m: float = 3.
    interval_m: float = DEFAULT_SECTION_INTERVAL_M
    thickness_m: float = DEFAULT_SECTION_THICKNESS_M
    tolerance_m: float = DEFAULT_SECTION_TOLERANCE_M
    preset: str = "standard"
    remove_profile_outliers: bool = False

    def validate(self):
        validate_tiles(self.tile_size_m, self.overlap_m)
        if self.preset not in SECTION_PRESETS:
            raise ValueError("Choose a supported ground profile fit preset.")
        distances = np.array([self.interval_m, self.thickness_m, self.tolerance_m])
        if not np.isfinite(distances).all() or np.any(distances <= 0.):
            raise ValueError("Section interval, thickness, and tolerance must all be positive.")
        station_span = self.tile_size_m + 2. * self.overlap_m + self.thickness_m
        if station_span / self.interval_m >= _MAX_STATIONS:
            raise ValueError("Reduce tile size or overlap, or increase section interval. A tile has too many cross sections.")


def _cancel(cancelled):
    if cancelled():
        raise ExtractionCancelled("Terrain point-cloud export cancelled.")


def _core_vertices(profile, core, tolerance):
    """Clip a fitted section to its tile core and interpolate its seam endpoints."""
    axis = profile.axis
    across = 1 - axis
    if not core[across] - 1e-8 <= profile.station_m <= core[across + 2] + 1e-8:
        return np.empty((0, 3)), np.empty(0, dtype=bool)
    low, high = core[axis], core[axis + 2]
    points = profile.xyz
    start, end = points[:-1], points[1:]
    along = end[:, axis] - start[:, axis]
    vertical = np.abs(along) <= 1e-8
    divisor = np.where(vertical, 1., along)
    a, b = (low - start[:, axis]) / divisor, (high - start[:, axis]) / divisor
    first = np.where(vertical, 0., np.maximum(0., np.minimum(a, b)))
    last = np.where(vertical, 1., np.minimum(1., np.maximum(a, b)))
    keep = (first <= last) & (~vertical | ((start[:, axis] >= low) & (start[:, axis] <= high)))
    delta = end[keep] - start[keep]
    vertices = np.stack((start[keep] + first[keep, None] * delta, start[keep] + last[keep, None] * delta), axis=1)
    vertices = vertices.reshape(-1, 3)
    vertices[:, axis] = np.clip(vertices[:, axis], low, high)
    # Sub-tolerance raster stairs on sloping ground are reconciled like ordinary crossings.
    preserve = np.repeat(vertical[keep] & (np.abs(delta[:, 2]) >= tolerance), 2)
    return vertices, preserve


def _fit_profile_tile(tile, settings, cancelled):
    _cancel(cancelled)
    core = np.asarray(tile.bounds)
    # A lattice-aligned origin gives adjoining tiles exactly the same plan station grid.
    midpoint = (core[:2] + core[2:]) * .5
    lattice = np.rint(midpoint / settings.interval_m) * settings.interval_m
    origin = np.r_[lattice, tile.points[:, 2].min()]
    removed = 0
    try:
        profiles = fit_cube_profiles(tile.points - origin, interval_m=settings.interval_m,
                                     thickness_m=settings.thickness_m, tolerance_m=settings.tolerance_m,
                                     double=True, cover_edges=True, preset=settings.preset, cancelled=cancelled)
        if settings.remove_profile_outliers:
            profiles, removed = clean_profile_outliers(profiles, interval_m=settings.interval_m,
                                                       tolerance_m=settings.tolerance_m, cancelled=cancelled)
    except RuntimeError:
        _cancel(cancelled)
        raise
    return core, origin, profiles, removed


def _profile_worker_count(store, resources=None):
    if len(store.keys) < 2 or store.count < _PROFILE_PARALLEL_MIN_POINTS:
        return 1
    if not getattr(sys, "frozen", False):
        entry = getattr(sys.modules["__main__"], "__file__", "")
        if not entry or entry.startswith("<"):
            return 1
    # Each worker holds query pieces and sorted copies of the largest
    # possible region plus its section scratch.
    tile_points = min(store.count, store.max_points)
    worker_bytes = 256 * 1024**2 + 128 * tile_points
    if resources is None:
        memory_bytes = psutil.virtual_memory().available // 2
        cpu_workers = _PROFILE_WORKER_LIMIT
    else:
        memory_bytes = resources.memory_bytes
        cpu_workers = resources.cpu_workers
    if os.name == "nt":
        # Windows limits the number of process wait handles in each pool.
        cpu_workers = min(cpu_workers, 61)
    return max(1, min(len(store.keys), cpu_workers, os.process_cpu_count() or 1, memory_bytes // worker_bytes))


def _init_profile_worker(folder, size, maximum, keys, settings, stop):
    global _profile_worker_state

    store = TileStore(folder, size, max_points=maximum)
    store.keys = set(keys)
    _profile_worker_state = store, settings, stop


def _process_profile_key(key):
    store, settings, stop = _profile_worker_state
    for tile in store.tiles(settings.overlap_m, stop.is_set, keys=(key,)):
        return _fit_profile_tile(tile, settings, stop.is_set)
    return None


def _parallel_tile_profiles(store, settings, workers, progress, cancelled):
    keys = sorted(store.keys)
    context = get_context("spawn")
    stop = context.Event()
    pending = deque()
    arguments = (store.folder, store.size, store.max_points, keys, settings, stop)
    progress(.24, f"Fitting terrain profiles with {workers} worker processes")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_profile_worker,
                             initargs=arguments) as pool:
        try:
            jobs = iter(enumerate(keys, 1))
            for index, key in jobs:
                pending.append((index, key, pool.submit(_process_profile_key, key)))
                if len(pending) == 2 * workers:
                    break
            while pending:
                index, key, future = pending.popleft()
                while not wait((future,), timeout=.2).done:
                    _cancel(cancelled)
                _cancel(cancelled)
                result = future.result()
                next_job = next(jobs, None)
                if next_job is not None:
                    number, next_key = next_job
                    pending.append((number, next_key, pool.submit(_process_profile_key, next_key)))
                if result is not None:
                    label = f"{index}/{len(keys)} ({key[0]}, {key[1]})"
                    fraction = .24 + .54 * index / len(keys)
                    core, origin, profiles, removed = result
                    progress(fraction, f"Fitted terrain profiles · tile {label}")
                    if removed:
                        progress(fraction, f"Isolated profile vertices removed in tile {label} · {removed:,}")
                    yield core, origin, profiles
        finally:
            stop.set()
            for _, _, future in pending:
                future.cancel()


def _tile_profiles(store, settings, progress, cancelled, *, resources=None):
    _cancel(cancelled)
    workers = _profile_worker_count(store, resources)
    if workers > 1:
        yield from _parallel_tile_profiles(store, settings, workers, progress, cancelled)
        return
    tile_count = len(store.keys)
    for index, tile in enumerate(store.tiles(settings.overlap_m, cancelled), start=1):
        _cancel(cancelled)
        fraction = .24 + .54 * index / tile_count
        progress(fraction, f"Fitting terrain profiles · tile {tile.label}")
        core, origin, profiles, removed = _fit_profile_tile(tile, settings, cancelled)
        if removed:
            progress(fraction, f"Isolated profile vertices removed in tile {tile.label} · {removed:,}")
        yield core, origin, profiles


def _fit_tiles(store, database, settings, progress, cancelled, *, resources=None):
    database.execute("CREATE TABLE vertex (i INTEGER, j INTEGER, vertical INTEGER, k INTEGER, x REAL, y REAL, z REAL, "
                     "PRIMARY KEY(i,j,vertical,k)) WITHOUT ROWID")
    update = ("INSERT INTO vertex VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(i,j,vertical,k) DO UPDATE SET "
              "x=excluded.x, y=excluded.y, z=excluded.z WHERE excluded.z < vertex.z")
    for core, origin, profiles in _tile_profiles(store, settings, progress, cancelled, resources=resources):
        local_core = core - np.tile(origin[:2], 2)
        with database:
            for profile in profiles:
                _cancel(cancelled)
                fitted, preserve = _core_vertices(profile, local_core, settings.tolerance_m)
                points = fitted + origin
                keys = np.rint(points[:, :2] * _KEY_SCALE).astype(np.int64)
                levels = np.rint(np.where(preserve, points[:, 2], 0.) * _KEY_SCALE).astype(np.int64)
                database.executemany(update, ((int(i), int(j), int(keep), int(level), float(x), float(y), float(z))
                                             for (i, j), (x, y, z), keep, level in zip(keys, points, preserve, levels, strict=True)))
    _cancel(cancelled)
    result, = database.execute("SELECT COUNT(*) " + _RETAINED).fetchone()
    return result


def _tin_path(folder, key):
    return folder / f"tin-{key[0]}_{key[1]}.npz"


def _build_classification_tiles(store, folder, settings, progress, cancelled, *, resources=None):
    meshed = set()
    for core, origin, profiles in _tile_profiles(store, settings, progress, cancelled, resources=resources):
        try:
            mesh = build_tin(profiles, interval_m=settings.interval_m, cancelled=cancelled,
                             max_vertices=_SITE_TIN_VERTEX_LIMIT)
        except TinVertexLimitError as error:
            raise ValueError("A terrain TIN tile is too dense. Reduce tile size or increase section interval.") from error
        except RuntimeError:
            _cancel(cancelled)
            raise
        _cancel(cancelled)
        if len(mesh.triangles):
            key = tuple(np.rint(core[:2] / settings.tile_size_m).astype(np.int64))
            np.savez(_tin_path(folder, key), origin=origin, vertices=mesh.vertices, triangles=mesh.triangles)
            meshed.add(key)
    if not meshed:
        raise ValueError("No supported terrain triangles were found. Review the section spacing, width, or cloud coverage.")
    return meshed


def classified_las_names(sources):
    """Return classified filenames in source order, including duplicate source names."""
    used = set()
    names = []
    for dataset in sources:
        stem = Path(dataset.path).stem
        name = f"{stem}-classified.las"
        index = 2
        while name.casefold() in used:
            name = f"{stem}-classified-{index}.las"
            index += 1
        used.add(name.casefold())
        names.append(name)
    return names


def _classify_batches(batches, match, pool, workers, cancelled):
    """Match bounded batches concurrently and hand back original records in file order."""
    if pool is None:
        for records in batches:
            _cancel(cancelled)
            yield records, match(records)
        return
    pending = deque()
    try:
        for records in batches:
            _cancel(cancelled)
            pending.append((records, pool.submit(match, records)))
            if len(pending) == workers:
                first, future = pending.popleft()
                yield first, future.result()
        while pending:
            _cancel(cancelled)
            records, future = pending.popleft()
            yield records, future.result()
    finally:
        for _, future in pending:
            future.cancel()


def _profile_classifier(folder, settings, meshed, distance_m, resources, cancelled):
    """Prefer the tile's own face, then look for real faces in fitted overlap."""
    workers, cache_size = 1, 4
    if resources is not None:
        workers = max(1, min(resources.cpu_workers, resources.memory_bytes // _CLASSIFICATION_WORKER_BYTES))
        # The in-memory polygons, index and per-face arrays are larger than the
        # uncompressed mesh on disk. Share the cache between matching threads.
        largest_mesh = max(_tin_path(folder, key).stat().st_size for key in meshed)
        cache_size = max(1, min(len(meshed), 2 * workers + 4, resources.memory_bytes // (128 * largest_mesh)))

    @lru_cache(maxsize=cache_size)
    def tile_sampler(key):
        with np.load(_tin_path(folder, key), allow_pickle=False) as saved:
            return saved["origin"], TinElevationSampler(TinMesh(saved["vertices"], saved["triangles"]))

    def elevations(key, xy):
        origin, sampler = tile_sampler(key)
        return sampler.elevations(xy - origin[:2], cancelled=cancelled) + origin[2]

    # Axis neighbors have closer tile cores than diagonal neighbors.
    offsets = ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
    overlap = settings.overlap_m
    width = settings.tile_size_m

    @lru_cache(maxsize=12)
    def neighbors(key):
        if not overlap:
            return ()
        adjacent = [(key[0] + dx, key[1] + dy) for dx, dy in offsets]
        return tuple((tile, np.asarray(tile) * width - overlap, (np.asarray(tile) + 1.) * width + overlap)
                     for tile in adjacent if tile in meshed)

    def match(key, xyz):
        _cancel(cancelled)
        owned = key in meshed
        xyz_xy = xyz[:, :2]
        height = elevations(key, xyz_xy) if owned else np.full(len(xyz), np.nan)
        own_cover = np.isfinite(height)
        missing = np.flatnonzero(~own_cover)
        for tile, lower, upper in neighbors(key):
            if not len(missing):
                break
            xy = xyz_xy[missing]
            inside = ((xy >= lower) & (xy <= upper)).all(axis=1)
            if inside.any():
                rows = missing[inside]
                height[rows] = elevations(tile, xyz_xy[rows])
                missing = missing[np.isnan(height[missing])]
        matches = np.abs(xyz[:, 2] - height) <= distance_m + 1e-9
        coverage = (len(xyz) - len(missing), np.count_nonzero(matches & ~own_cover),
                    0 if owned else len(xyz))
        return matches, coverage

    return workers, match


def _fit_coverage(store, meshed, qualified, coverage):
    covered, overlap_recovered, unmeshed_input = map(int, coverage)
    return dict(fit_input_count=store.count, fit_input_tiles=len(store.keys),
                fit_unmeshed_tiles=len(store.keys - meshed), fit_unmeshed_input_count=unmeshed_input,
                fit_no_face_count=int(store.count) - covered, fit_height_rejected_count=covered - int(qualified),
                fit_overlap_recovered_count=overlap_recovered)


def _classify_sources(sources, staged, folder, store, frame, settings, distance_m, progress, cancelled, *,
                      class7_spool=None, resources=None):
    meshed = _build_classification_tiles(store, folder, settings, progress, cancelled, resources=resources)
    if staged is None and class7_spool is not None:
        # The TIN only needs transformed XYZ. The tile spool already holds
        # each finite source return once, so avoid decoding the LAS again.
        classification = _classify_ground_tiles(
            store, folder, meshed, settings, distance_m, class7_spool,
            lambda fraction, text: progress(.8 + .18 * fraction, text), cancelled, resources)
        observations = sum(int(source["eligible_points"]) for source in store.inputs)
        return dict(point_count=observations, meshed_tiles=len(meshed), **classification)

    laspy = _laspy()
    grouped = len(sources) > 1
    done = qualified = changed_to_seven = cleared = 0
    qualified_by_source = {}
    coverage = np.zeros(3, dtype=np.int64)
    workers, match_tile = _profile_classifier(folder, settings, meshed, distance_m, resources, cancelled)

    if grouped and staged is not None:
        staged.mkdir()
    for dataset, name in zip(sources, classified_las_names(sources), strict=True):
        _cancel(cancelled)
        target = staged / name if grouped and staged is not None else staged
        qualified_before = qualified
        with laspy.open(dataset.path) as reader:
            header = reader.header
            if any(vlr.user_id.casefold() == "copc" for vlr in header.vlrs):
                # The copied records are in a plain LAS with different byte offsets.
                header = deepcopy(header)
                header.vlrs[:] = [vlr for vlr in header.vlrs if vlr.user_id.casefold() != "copc"]
            writer = (laspy.open(target, mode="w", header=header, do_compress=False)
                      if target is not None else nullcontext())

            def match(records):
                xyz = frame.to_metric(np.column_stack((records.x, records.y, records.z)), dataset)
                valid = np.flatnonzero(np.isfinite(xyz).all(axis=1))
                matches = np.zeros(len(records), dtype=bool)
                totals = np.zeros(3, dtype=np.int64)
                for key, local_rows in metric_tile_groups(xyz[valid, :2], settings.tile_size_m):
                    rows = valid[local_rows]
                    matches[rows], counts = match_tile(key, xyz[rows])
                    totals += counts
                return xyz, matches, totals

            source_workers = min(workers, (header.point_count + _BATCH - 1) // _BATCH)
            executor = (ThreadPoolExecutor(source_workers, thread_name_prefix="Terrain classification")
                        if source_workers > 1 else nullcontext())
            with writer as output, executor as pool, closing(
                _classify_batches(reader.chunk_iterator(_BATCH), match, pool, source_workers, cancelled)
            ) as batches:
                if pool is not None:
                    progress(.8 + .18 * min(done / store.count, 1.),
                             f"Classifying {dataset.name} with {source_workers} workers")
                first = done
                for records, (xyz, matches, counts) in batches:
                    _cancel(cancelled)
                    old = np.asarray(records.classification)
                    qualified += np.count_nonzero(matches)
                    coverage += counts
                    changed_to_seven += np.count_nonzero(matches & (old != _TIN_CLASS))
                    cleared += np.count_nonzero(~matches & (old != 0))
                    if class7_spool is not None:
                        xyz[matches].astype("<f8", copy=False).tofile(class7_spool)
                    if output is not None:
                        records.classification[:] = np.where(matches, _TIN_CLASS, 0).astype(np.uint8)
                        output.write_points(records)
                    done += len(records)
                    progress(.8 + .18 * min(done / store.count, 1.), f"Classifying {dataset.name} · {done:,} points")
                if done - first != header.point_count:
                    raise ValueError(f"Read an incomplete point record stream from {dataset.name}.")
                if output is not None and reader.evlrs:
                    evlrs = type(reader.evlrs)(vlr for vlr in reader.evlrs if vlr.user_id.casefold() != "copc")
                    output.write_evlrs(evlrs)
        qualified_by_source[dataset.id] = int(qualified - qualified_before)
    return dict(point_count=done, qualified_count=int(qualified), changed_count=int(changed_to_seven), cleared_count=int(cleared),
                meshed_tiles=len(meshed), files=len(sources), qualified_by_source=qualified_by_source,
                **_fit_coverage(store, meshed, qualified, coverage))


def _classify_cloth_first_ground(sources, folder, store, frame, settings, distance_m, cloth,
                                class7_spool, progress, cancelled, *, resources=None):
    """Fit and classify a ground-only working cloud without rewriting any source."""
    from terrain_ground_cleanup import cleanup_ground

    path = folder / "cloth-input.xyz64"
    total = max(1, sum(int(item.metadata.get("point_count") or 0) for item in sources))
    observed = count = 0
    with path.open("xb") as stream:
        for item in sources:
            for read, points in _metric_source_chunks(replace(item, classification="all"), frame, None, cancelled):
                observed += read
                count += len(points)
                points.astype("<f8", copy=False).tofile(stream)
                progress(.17 * min(1., observed / total), f"Reading original returns for cloth · {observed:,} points")
    if not count:
        raise ValueError("No finite observations were found in the original cloud.")
    xyz = np.memmap(path, mode="r", dtype="<f8", shape=(count, 3))
    with xyz.base:
        prefilter = cleanup_ground(xyz, **cloth, remove_statistical_outliers=False,
                                   check_cancel=lambda: _cancel(cancelled),
                                   notify=lambda message: progress(.18, message), scratch=folder, resources=resources)
        if not prefilter.output_count:
            raise ValueError("The cloth prefilter found no ground to fit. Review the cloth settings.")
        for first in range(0, prefilter.output_count, 200_000):
            _cancel(cancelled)
            block = xyz[prefilter.indices[first:first + 200_000]]
            store.stage_metric_block(block)
            progress(.31 + .07 * (first + len(block)) / prefilter.output_count,
                     f"Staging cloth ground for Double Grid · {store.count:,} points")
    del prefilter
    path.unlink()
    mesh_progress = lambda fraction, message: progress(.38 + .45 * fraction, message)
    meshed = _build_classification_tiles(store, folder, settings, mesh_progress, cancelled, resources=resources)
    classification = _classify_ground_tiles(
        store, folder, meshed, settings, distance_m, class7_spool,
        lambda fraction, text: progress(.75 + .24 * fraction, text), cancelled, resources)
    return dict(point_count=observed, csf_input_count=count, csf_ground_count=store.count,
                meshed_tiles=len(meshed), **classification)


def _classify_ground_tiles(store, folder, meshed, settings, distance_m, output, progress, cancelled, resources):
    """Test cloth ground against its fitted mesh once, in bounded tile batches."""
    workers, match_tile = _profile_classifier(folder, settings, meshed, distance_m, resources, cancelled)
    executor = ThreadPoolExecutor(workers, thread_name_prefix="Terrain classification") if workers > 1 else nullcontext()
    qualified = 0
    coverage = np.zeros(3, dtype=np.int64)
    with executor as pool:
        for index, key in enumerate(sorted(store.keys), 1):
            _cancel(cancelled)

            def match(points):
                return match_tile(key, points)

            with closing(store.iter_tile(key, cancelled, batch_size=_BATCH)) as observations, closing(
                _classify_batches(observations, match, pool, workers, cancelled)
            ) as batches:
                for points, (matches, counts) in batches:
                    qualified += int(np.count_nonzero(matches))
                    coverage += counts
                    points[matches].astype("<f8", copy=False).tofile(output)
            progress(index / len(store.keys),
                     f"Classifying terrain against Double Grid · tile {index:,} of {len(store.keys):,}")
    return dict(qualified_count=qualified, **_fit_coverage(store, meshed, qualified, coverage))


def _output_blocks(database, frame, count, progress, cancelled):
    rows = database.execute("SELECT x, y, z " + _RETAINED + " ORDER BY i, j, vertical, k")
    done = 0
    while batch := rows.fetchmany(_BATCH):
        _cancel(cancelled)
        xyz = frame.to_output(frame.from_metric(batch))
        if not np.isfinite(xyz).all():
            raise ValueError("The selected export frame produced nonfinite terrain vertices.")
        done += len(xyz)
        progress(.8 + .13 * done / count, f"Preparing terrain vertices · {done:,} / {count:,}")
        yield xyz


def _write_las(path, points, frame, folder, progress, cancelled, *, classification=2):
    laspy = _laspy()
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    spool = folder / "export-xyz64"
    with spool.open("wb") as output:
        for part in points:
            _cancel(cancelled)
            low = np.minimum(low, part.min(axis=0))
            high = np.maximum(high, part.max(axis=0))
            part.astype("<f8", copy=False).tofile(output)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.generating_software = "WYLAS terrain profile model"
    header.offsets = low
    scale = np.array([1e-8 if frame.output_units[0] == "degree" else .001] * 2 + [.001])
    header.scales = np.maximum(scale, (high - low) / (2**31 - 2))
    if (crs := _tagged_output_crs(frame)) is not None:
        header.add_crs(crs)
    progress(.95, "Writing the terrain LAS")
    with spool.open("rb") as source, laspy.open(path, mode="w", header=header) as output:
        while (part := np.fromfile(source, dtype="<f8", count=_BATCH * 3)).size:
            _cancel(cancelled)
            records = laspy.ScaleAwarePointRecord.zeros(len(part) // 3, header=header)
            records.x, records.y, records.z = part.reshape(-1, 3).T
            records.classification[:] = classification
            output.write_points(records)


def _write_dxf(path, points, frame, count, *, layer=_POINT_LAYER, breaklines=(), contours=(), faces=(), face_count=0):
    from geo_io import DXF_UNITS

    horizontal, vertical = frame.output_units
    drawing = ezdxf.new("R2013", units=DXF_UNITS[horizontal] if horizontal == vertical else 0)
    drawing.header["$MEASUREMENT"] = int(horizontal == "meter")
    drawing.layers.new(layer, dxfattribs={"color": 4})
    model = drawing.modelspace()
    if len(breaklines):
        breakline_layer = "WYLAS_MANUAL_BREAKLINES"
        drawing.layers.new(breakline_layer, dxfattribs={"color": 1})
        for vertices in breaklines:
            model.add_polyline3d(vertices, dxfattribs={"layer": breakline_layer})
    if len(contours):
        contour_layer = "WYLAS_TERRAIN_CONTOURS"
        drawing.layers.new(contour_layer, dxfattribs={"color": 3})
        for vertices in contours:
            model.add_polyline3d(vertices, dxfattribs={"layer": contour_layer})
    face_layer = "WYLAS_TERRAIN_TIN"
    if face_count:
        drawing.layers.new(face_layer, dxfattribs={"color": 8})
    owner = model.block_record_handle
    start = max(0x100000, int(drawing.entitydb.handles.copy().next(), 16))
    drawing.entitydb.handles.reset(f"{start + count + face_count:X}")
    template = StringIO()
    drawing.write(template)
    prefix, marker, trailer = template.getvalue().partition("  2\nENTITIES\n")
    if not marker:
        raise ValueError("Could not prepare the terrain DXF model space.")
    with path.open("w", encoding="utf-8", newline="\n") as output:
        output.write(prefix + marker)
        for part in points:
            for x, y, z in part:
                output.write(f"  0\nPOINT\n  5\n{start:X}\n330\n{owner}\n100\nAcDbEntity\n  8\n{layer}\n"
                             f"100\nAcDbPoint\n 10\n{x:.9f}\n 20\n{y:.9f}\n 30\n{z:.9f}\n")
                start += 1
        for part in faces:
            for triangle in part:
                output.write(f"  0\n3DFACE\n  5\n{start:X}\n330\n{owner}\n100\nAcDbEntity\n  8\n{face_layer}\n"
                             "100\nAcDbFace\n")
                for index, (x, y, z) in enumerate((*triangle, triangle[2])):
                    output.write(f" {10 + index}\n{x:.9f}\n {20 + index}\n{y:.9f}\n {30 + index}\n{z:.9f}\n")
                start += 1
        output.write(trailer)


def _source_stamps(sources):
    stats = (Path(item.path).stat() for item in sources)
    return tuple((stat.st_size, stat.st_mtime_ns) for stat in stats)


def _validate_classification_sources(sources, cancelled):
    laspy = _laspy()
    for dataset in sources:
        _cancel(cancelled)
        with laspy.open(dataset.path, read_evlrs=False) as reader:
            header = reader.header
            flags = header.global_encoding
            if (header.start_of_waveform_data_packet_record or flags.waveform_data_packets_internal
                    or flags.waveform_data_packets_external):
                raise ValueError(f"{dataset.name} references waveform packets. Use a discrete-return LAS or LAZ for this export.")


def selected_profile_sources(project, source_ids):
    requested = set(source_ids)
    sources = [item for item in project.datasets if item.id in requested and item.kind in {"LAS", "LAZ"}]
    if not sources or {item.id for item in sources} != requested:
        raise ValueError("Choose an available LAS or LAZ cloud or group from the rendering targets.")
    return sources


def export_site_profiles(project, source_ids, target, settings, progress, cancelled, cache_dir=None, *,
                         classify_distance_m=None, resources=None):
    """Fit the selected terrain and atomically publish vertices or classified LAS copies."""
    settings.validate()
    path = Path(target)
    suffix = path.suffix.lower()
    sources = selected_profile_sources(project, source_ids)
    originals = {Path(value).resolve() for item in project.datasets for value in (item.path, item.original_path) if value}
    if path.resolve() in originals:
        raise ValueError("Choose a separate export file to preserve the imported sources.")
    classify = classify_distance_m is not None
    grouped = classify and len(sources) > 1
    if classify:
        if not np.isfinite(classify_distance_m) or classify_distance_m <= 0.:
            raise ValueError("Enter a positive vertical distance to the TIN.")
        if not grouped and suffix != ".las":
            raise ValueError("Choose a LAS file for the classified source points.")
        if grouped and path.exists():
            raise FileExistsError("Choose a new folder for the classified LAS copies.")
    elif suffix not in FORMATS:
        raise ValueError("Choose CSV, TXT, LAS, or DXF for the terrain point cloud.")
    frame = CoordinateFrame(project, project.primary or sources[0])
    max_points = project_setting(project.settings, "tile_point_limit")
    _cancel(cancelled)
    with TemporaryDirectory(prefix="wylas-site-ground-", dir=cache_dir) as scratch, \
            TemporaryDirectory(prefix=".wylas-site-export-", dir=path.parent) as pending:
        folder = Path(scratch)
        store = TileStore(folder, settings.tile_size_m, max_points=max_points)
        stamps = _source_stamps(sources) if classify else ()
        if classify:
            _validate_classification_sources(sources, cancelled)
        store.load([replace(item, classification="all") for item in sources], frame, progress, cancelled)
        staged = Path(pending) / path.name
        if classify:
            result = _classify_sources(sources, staged, folder, store, frame, settings,
                                       classify_distance_m, progress, cancelled, resources=resources)
            _cancel(cancelled)
            if _source_stamps(sources) != stamps:
                raise ValueError("A source point cloud changed during classification. Run the export again.")
            if grouped:
                if path.exists():
                    raise FileExistsError("Choose a new folder for the classified LAS copies.")
                staged.rename(path)
            else:
                staged.replace(path)
            return dict(result, returns=store.count, tiles=len(store.keys), classification=_TIN_CLASS,
                        classify_distance_m=classify_distance_m)
        with closing(sqlite3.connect(folder / "fitted-points.sqlite")) as database:
            if resources is not None:
                # This database only exists while staging an atomic export.
                cache_kib = max(512, resources.memory_bytes // (64 * 1024))
                database.execute(f"PRAGMA cache_size = {-min(cache_kib, 256 * 1024)}")
                database.execute("PRAGMA journal_mode = OFF")
                database.execute("PRAGMA synchronous = OFF")
            count = _fit_tiles(store, database, settings, progress, cancelled, resources=resources)
            if not count:
                raise ValueError("No fitted terrain vertices were found. Review the interval, thickness, or cloud coverage.")
            points = _output_blocks(database, frame, count, progress, cancelled)
            if suffix == ".las":
                _write_las(staged, points, frame, folder, progress, cancelled)
            elif suffix == ".dxf":
                _write_dxf(staged, points, frame, count)
            else:
                with staged.open("w", encoding="ascii", newline="\n") as output:
                    if suffix == ".csv":
                        output.write("X,Y,Z\n")
                    for part in points:
                        np.savetxt(output, part, fmt="%.9f", delimiter="," if suffix == ".csv" else " ")
        _cancel(cancelled)
        staged.replace(path)
        return dict(point_count=count, returns=store.count, tiles=len(store.keys), units=frame.output_units)
