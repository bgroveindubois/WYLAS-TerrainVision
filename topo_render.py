"""Generate synchronized, orthographic TOPO LAS previews from measured points."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import product
from math import ceil, cos, radians, remainder, sin, sqrt
from os import process_cpu_count
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np
from terrain_source_layers import ground_rows
import psutil
from scipy import ndimage
from scipy.spatial import cKDTree

from cloud_ram import CloudRamCache
from geo_io import _las_display_channels, _laspy, iter_points, preview_las_display, preview_las_display_with_channels
from las_spatial import LasBlockIndex, display_rows, unread_mapped_rows
from point_styles import DEFAULT_BAND_M, POINT_STYLES, classification_visibility, point_colors as build_point_colors
from point_styles import classification_palette as classification_palette

if TYPE_CHECKING:
    from topo_contours import ContourPreview


# Horizontal and vertical axes, screen directions, and sign of near depth.
# Side faces look straight into the cube with elevation up.
VIEWS = {"top": (0, 1, 1, -1, 1), "left": (1, 2, -1, -1, -1), "front": (0, 2, 1, -1, -1),
         "right": (1, 2, 1, -1, 1), "bottom": (0, 1, 1, 1, -1), "back": (0, 2, -1, -1, 1)}
_DARK = (16, 29, 39)
_DISPLAY_RAM = CloudRamCache(192 * (1 << 20))


class TopoRenderCancelled(RuntimeError):
    """A newer render request superseded this one."""


def _check(cancelled):
    if cancelled():
        raise TopoRenderCancelled("TOPO LAS preview was canceled.")


def _xy_bounds(bounds):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] > bounds[2:]):
        raise ValueError("The LAS query bounds must be a finite XY rectangle.")
    return bounds


@dataclass(frozen=True)
class _PlanRotation:
    degrees: float = 0.
    cosine: float = field(init=False, repr=False)
    sine: float = field(init=False, repr=False)

    def __post_init__(self):
        degrees = float(self.degrees)
        if not np.isfinite(degrees):
            raise ValueError("The TOPO cube rotation must be a finite angle.")
        degrees = remainder(degrees, 360.)
        if degrees == -180.:
            degrees = 180.
        # Keep exact axes and depth ties for the usual square-on views.
        cardinal = {0.: (1., 0.), 90.: (0., 1.), 180.: (-1., 0.), -90.: (0., -1.)}
        if degrees in cardinal:
            cosine, sine = cardinal[degrees]
        else:
            angle = radians(degrees)
            cosine, sine = cos(angle), sin(angle)
        object.__setattr__(self, "degrees", degrees)
        object.__setattr__(self, "cosine", cosine)
        object.__setattr__(self, "sine", sine)

    def apply(self, offsets, *, inverse=False):
        """Rotate metric offsets, retaining XYZ together for arbitrary leading axes."""
        if not self.degrees:
            return offsets
        sine = -self.sine if inverse else self.sine
        easting, northing, elevation = offsets[..., 0], offsets[..., 1], offsets[..., 2]
        return np.stack((easting * self.cosine + northing * sine,
                         northing * self.cosine - easting * sine, elevation), axis=-1)


@dataclass
class _Cloud:
    xyz: np.ndarray
    source_rows: np.ndarray
    channels: dict[str, np.ndarray]
    count: int

    def subset(self, selector):
        return _Cloud(self.xyz[selector], self.source_rows[selector],
                      {key: value[selector] for key, value in self.channels.items()}, self.count)

    def limited(self, limit):
        return self if len(self.xyz) <= limit else self.subset(_display_selection(self.source_rows, limit))


@dataclass(frozen=True)
class ViewCloud:
    xyz: np.ndarray
    channels: dict[str, np.ndarray]
    complete: bool
    available: int | None
    scanned: int


class TopoSource:
    """Read a padded physical cube and index LAS chunks for subsequent nearby requests."""

    def __init__(self, dataset, frame, *, radius_m=15.24, max_points=600_000, chunk_size=65_536, ram_cache=None):
        self.dataset, self.frame = dataset, frame
        self.radius_m, self.max_points, self.chunk_size = float(radius_m), int(max_points), int(chunk_size)
        if not np.isfinite(self.radius_m) or self.radius_m <= 0 or min(self.max_points, self.chunk_size) < 1:
            raise ValueError("TOPO clip radius, sample size, and LAS chunk size must be positive.")
        self.factors = np.array([frame.horizontal_factor, frame.horizontal_factor, frame.vertical_factor])
        self._index = None
        self._cache = None
        self._signature = None
        self._lock = Lock()
        self._display_lock = Lock()
        self._display_signature = self._display_index = None
        self._display_owner = object()
        self.ram_cache = ram_cache
        self._ram_owner = object() if ram_cache is not None else None

    @property
    def available_modes(self):
        modes = {"density", "hillshade", "slope", "elevation", "elevation_bands"}
        dims = set(self.dataset.metadata.get("dimensions", ()))
        if self.dataset.kind in {"LAS", "LAZ"}:
            modes.update({"intensity", "classification"} & dims)
            if "intensity" in dims:
                modes.add("intensity_color")
            if {"red", "green", "blue"} <= dims:
                modes.add("rgb")
        return modes

    def center(self):
        bounds = np.asarray(self.dataset.metadata.get("bounds", ()), dtype=float)
        if bounds.shape == (2, 3) and np.isfinite(bounds).all():
            return self.frame.to_project(bounds.mean(axis=0, keepdims=True), self.dataset)[0]
        return np.asarray(self.frame.origin_xyz, dtype=float).copy()

    def _refresh_signature(self):
        stamp = self.dataset.path.stat()
        signature = stamp.st_size, stamp.st_mtime_ns
        if signature != self._signature:
            if self.ram_cache is not None and self._signature is not None:
                self.ram_cache.discard_source(self._ram_owner)
            self._cache = self._index = None
            self._signature = signature

    def invalidate_cache(self):
        """Discard the sampled clip and spatial index before a manual reload."""
        with self._lock:
            if self.ram_cache is not None:
                self.ram_cache.discard_source(self._ram_owner)
            self._cache = self._index = None

    def invalidate_display_cache(self):
        """Clear only main-view data before rereading a file or changing projects."""
        with self._display_lock:
            self._clear_display_cache()

    def _clear_display_cache(self):
        _DISPLAY_RAM.discard_source(self._display_owner)
        self._display_index = None

    def overview(self, cancelled=lambda: False, *, limit=200_000):
        """Build a bounded whole-file display sample."""
        return self._overview(preview_las_display, cancelled, limit)

    def overview_with_channels(self, cancelled=lambda: False, *, limit=200_000):
        """Return sampled XYZ and the color and classification attributes of those rows."""
        return self._overview(preview_las_display_with_channels, cancelled, limit)

    def _overview(self, read, cancelled, limit):
        with self._lock:
            _check(cancelled)
            self._refresh_signature()
            sample = read(self.dataset, self.frame, cancelled, limit=limit)
            _check(cancelled)
            return sample

    def _point_reader(self, reader, *, use_ram_cache=True):
        laspy = _laspy()
        header = reader.header
        mapped = None
        if header.point_count and not header.are_points_compressed:
            try:
                mapped = np.memmap(self.dataset.path, mode="r", dtype=header.point_format.dtype(),
                                   offset=header.offset_to_point_data, shape=(int(header.point_count),))
            except (OSError, MemoryError, ValueError):
                pass

        def coordinates(records):
            xyz = self.frame.to_project(np.column_stack((records.x, records.y, records.z)), self.dataset)
            return xyz, records

        def point_record(values):
            return laspy.ScaleAwarePointRecord(values, header.point_format, header.scales, header.offsets)

        def read_mapped(rows):
            return coordinates(point_record(mapped[rows]))

        def read(start, stop):
            if mapped is not None:
                return read_mapped(slice(start, stop))
            if reader.points_read != start:
                reader.seek(start)
            return coordinates(reader.read_points(stop - start))

        read_mapped = read_mapped if mapped is not None else None
        if use_ram_cache and self.ram_cache is not None and self.ram_cache.budget_bytes:
            return self._ram_reader(header, read, read_mapped, point_record)
        return read, read_mapped

    def _ram_reader(self, header, read, read_mapped, point_record):
        cache, owner = self.ram_cache, self._ram_owner
        generation = cache.generation
        point_count = int(header.point_count)
        index_size = self.chunk_size if header.are_points_compressed else min(self.chunk_size, 4096)
        block_size = self.chunk_size // index_size * index_size
        point_bytes = 3 * np.dtype(np.float64).itemsize + header.point_format.dtype().itemsize

        def read_range(start, stop):
            first = start // block_size * block_size
            end = min(first + block_size, point_count)
            if stop > end or start == stop:
                return read(start, stop)
            key = first
            block = cache.get(owner, key, generation)
            if block is None and not header.are_points_compressed and stop - start < (end - first) // 4:
                # A narrow view on an already indexed file can keep just the requested range.
                first, end = start, stop
                key = first, end
                block = cache.get(owner, key, generation)
            if block is None:
                if not cache.permits((end - first) * point_bytes, generation):
                    return read(start, stop)
                xyz, records = read(first, end)
                raw = np.asarray(records.array)
                if read_mapped is not None:
                    try:
                        raw = raw.copy()
                    except MemoryError:
                        rows = slice(start - first, stop - first)
                        return xyz[rows], point_record(raw[rows])
                block = xyz, raw
                cache.put(owner, key, *block, generation)
            xyz, raw = block
            rows = slice(start - first, stop - first)
            return xyz[rows], point_record(raw[rows])

        def read_rows(rows):
            if isinstance(rows, slice):
                return read_range(rows.start, rows.stop)
            if not len(rows):
                return read_mapped(rows)
            blocks = rows // block_size
            boundaries = np.r_[0, np.flatnonzero(blocks[1:] != blocks[:-1]) + 1, len(rows)]
            lookups = [(start, stop, int(blocks[start]) * block_size)
                       for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)]
            cached = [cache.get(owner, first, generation) for _, _, first in lookups]
            if not any(block is not None for block in cached):
                return read_mapped(rows)
            xyz = np.empty((len(rows), 3), dtype=np.float64)
            raw = np.empty(len(rows), dtype=header.point_format.dtype())
            for (start, stop, first), block in zip(lookups, cached, strict=True):
                if block is None:
                    xyz[start:stop], records = read_mapped(rows[start:stop])
                    raw[start:stop] = records.array
                else:
                    points, records = block
                    take = rows[start:stop] - first
                    xyz[start:stop], raw[start:stop] = points[take], records[take]
            return xyz, point_record(raw)

        return read_range, read_rows if read_mapped is not None else None

    def _block_index(self, reader, read, cancelled):
        if self._index is None:
            self._index = LasBlockIndex(reader.header.point_count, self.chunk_size,
                                        compressed=reader.header.are_points_compressed)
        self._index.build(lambda start, stop: read(start, stop)[0], cancelled)
        _check(cancelled)
        return self._index

    def clip_xy(self, bounds, cancelled=lambda: False, *, limit=250_000):
        """Return measured XYZ limited to the requested project XY rectangle."""
        return self._query_view(bounds, cancelled, limit, None, False).xyz

    def clip_xy_with_channels(self, bounds, cancelled=lambda: False, *, limit=250_000):
        """Return sampled XYZ and aligned attributes in a project XY rectangle."""
        cloud = self.query_view(bounds, cancelled, limit=limit)
        return cloud.xyz, cloud.channels

    def read_xy_exact(self, bounds, cancelled=lambda: False):
        """Return every measured project XYZ row in the XY rectangle, at any elevation."""
        bounds = _xy_bounds(bounds)
        samples = []

        def collect(xyz, parts, first=None, ground=None):
            xy = xyz[:, :2]
            inside = ((bounds[:2] <= xy) & (xy <= bounds[2:])).all(axis=1)
            if ground is not None:
                inside &= ground.window(first, first + len(xyz))
            if inside.any():
                parts.append(xyz[inside])

        with self._lock:
            _check(cancelled)
            self._refresh_signature()
            if self.dataset.kind in {"LAS", "LAZ"}:
                with _laspy().open(self.dataset.path, read_evlrs=False) as reader:
                    ground = ground_rows(self.dataset, reader.header.point_count)
                    read, _ = self._point_reader(reader)
                    display_index = self._display_index
                    use_display_index = (display_index is not None and display_index.ready
                                         and self._display_signature == self._signature
                                         and self._display_index is display_index)
                    if use_display_index:
                        # A complete envelope is immutable and can be reused without taking the display lock.
                        self._index = display_index
                    indexed = self._index.indexed_records if self._index is not None else 0
                    fresh = []

                    def index_read(first, stop):
                        xyz, records = read(first, stop)
                        collect(xyz, fresh, first, ground)
                        return xyz, records

                    index = self._block_index(reader, index_read, cancelled)
                    generation = _DISPLAY_RAM.generation
                    for first, stop in index.intersecting(bounds[:2], bounds[2:]):
                        if first >= indexed:
                            break  # These rows were collected while building the index.
                        _check(cancelled)
                        cached = _DISPLAY_RAM.get(self._display_owner, int(first), generation) if use_display_index else None
                        xyz, _ = cached if cached is not None else read(int(first), int(stop))
                        collect(xyz, samples, first, ground)
                    samples.extend(fresh)
            else:
                for raw in iter_points(self.dataset, self.chunk_size, cancel=cancelled):
                    _check(cancelled)
                    collect(self.frame.to_project(raw, self.dataset), samples)
            _check(cancelled)
        return np.concatenate(samples) if samples else np.empty((0, 3), dtype=float)

    def query_view(self, bounds, cancelled=lambda: False, *, limit=250_000, visible=None):
        """Find view points before sampling, optionally applying a projected visibility mask."""
        return self._query_view(bounds, cancelled, limit, visible, True)

    def stream_view(self, bounds, cancelled, *, limit, camera, update, hidden_classes=()):
        """Progressively fill a display sample using measured, camera-visible returns."""
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] > bounds[2:]):
                raise ValueError("The LAS display bounds must be a finite XY rectangle.")
        if limit < 1:
            raise ValueError("The LAS display point limit must be positive.")
        show_class = classification_visibility(hidden_classes) if hidden_classes else None
        # A survey or terrain query can use the same source while the display is indexing.
        with self._display_lock:
            _check(cancelled)
            stamp = self.dataset.path.stat()
            signature = stamp.st_size, stamp.st_mtime_ns
            if signature != self._display_signature:
                self._clear_display_cache()
                self._display_signature = signature
            with _laspy().open(self.dataset.path, read_evlrs=False) as reader:
                header = reader.header
                ground = ground_rows(self.dataset, header.point_count)
                read, _ = self._point_reader(reader, use_ram_cache=False)
                if self._display_index is None:
                    self._display_index = LasBlockIndex(header.point_count, self.chunk_size,
                                                         compressed=header.are_points_compressed)
                index = self._display_index
                preview_after = monotonic() + .08
                preview_limit = min(16_384, self.chunk_size, max(1, limit // 10))

                def index_block(first, stop):
                    nonlocal preview_after
                    xyz, records = read(first, stop)
                    now = monotonic()
                    if now >= preview_after:
                        _check(cancelled)
                        inside = _camera_rows(xyz, bounds, camera)
                        if ground is not None:
                            inside = inside[ground.rows(first + inside)]
                        if show_class is not None:
                            inside = inside[show_class[np.asarray(records.classification[inside], dtype=np.uint8)]]
                        if len(inside):
                            take = inside[camera.select_points(xyz[inside], preview_limit, cancelled=cancelled)]
                            update(ViewCloud(xyz[take], _las_display_channels(records, take), False, None, stop))
                            preview_after = float("inf")
                        else:
                            preview_after = now + .08
                    return xyz

                index.build(index_block, cancelled)
                _check(cancelled)
                target = max(128_000, limit + min(limit // 2, 524_288))
                windows = _camera_windows(index, bounds, camera, target, cancelled)
                return self._stream_windows(windows, bounds, limit, target, camera, update, cancelled, read, show_class,
                                            ground)

    def _stream_windows(self, windows, bounds, limit, target, camera, update, cancelled, read, show_class, ground=None):
        if not len(windows):
            return ViewCloud(np.empty((0, 3)), {}, True, 0, 0)
        counts = np.cumsum(windows[:, 1] - windows[:, 0])
        # Cover the view before stopping even when a few early blocks could fill the budget.
        initial = min(len(windows), np.searchsorted(counts, target, side="left") + 1)
        generation = _DISPLAY_RAM.generation
        resident = _DISPLAY_RAM.resident_windows(self._display_owner, generation)
        warm = np.fromiter((int(first) in resident for first in windows[:, 0]), bool, len(windows))
        first_pass, refine = windows[:initial], windows[initial:]
        first_warm, refine_warm = warm[:initial], warm[initial:]
        windows = np.concatenate((first_pass[first_warm], first_pass[~first_warm],
                                  refine[refine_warm], refine[~refine_warm]))
        samples = []
        found = scanned = 0
        next_update, minimum_growth = monotonic() + .08, min(self.chunk_size, max(1, limit // 10))
        for step, (first, stop) in enumerate(windows):
            _check(cancelled)
            if step >= initial and found >= limit:
                break
            first, stop = int(first), int(stop)
            cached = _DISPLAY_RAM.get(self._display_owner, first, generation)
            xyz, records = cached if cached is not None else read(first, stop)
            scanned += len(xyz)
            inside = _camera_rows(xyz, bounds, camera)
            if ground is not None:
                inside = inside[ground.rows(first + inside)]
            if not len(inside):
                continue
            if cached is not None:
                channels = {name: records[name][inside] for name in records.dtype.names}
            else:
                full_channels = _las_display_channels(records)
                size = xyz.nbytes + sum(values.nbytes for values in full_channels.values())
                if _DISPLAY_RAM.permits(size, generation):
                    # Keep only display attributes. Full raw records stay with survey readers.
                    packed = np.empty(len(xyz), dtype=[(name, values.dtype, values.shape[1:])
                                                       for name, values in full_channels.items()])
                    for name, values in full_channels.items():
                        packed[name] = values
                    _DISPLAY_RAM.put(self._display_owner, first, xyz, packed, generation)
                channels = {name: values[inside] for name, values in full_channels.items()}
            if show_class is not None and "classification" in channels:
                selected = show_class[channels["classification"]]
                inside = inside[selected]
                if not len(inside):
                    continue
                channels = {name: values[selected] for name, values in channels.items()}
            points = xyz[inside]
            samples.append((points, channels))
            found += len(points)
            now = monotonic()
            if found >= minimum_growth and now >= next_update and scanned < counts[-1]:
                _check(cancelled)
                points, channels = _camera_sample(samples, camera, limit, cancelled)
                update(ViewCloud(points, channels, False, None, scanned))
                next_update = monotonic() + .20
                minimum_growth = found + max(self.chunk_size, found // 2)

        _check(cancelled)
        points, channels = _camera_sample(samples, camera, limit, cancelled)
        available = found if scanned == counts[-1] else None
        return ViewCloud(points, channels, available == len(points), available, scanned)

    def _query_view(self, bounds, cancelled, limit, visible, with_channels):
        bounds, limit = np.asarray(bounds, dtype=float), int(limit)
        if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] > bounds[2:]):
            raise ValueError("The LAS display bounds must be a finite XY rectangle.")
        if limit < 1:
            raise ValueError("The LAS display point limit must be positive.")
        with self._lock:
            _check(cancelled)
            self._refresh_signature()
            samples = []
            retained = found = scanned = 0
            prune_at = limit + max(min(4 * self.chunk_size, limit), limit // 4)
            with _laspy().open(self.dataset.path, read_evlrs=False) as reader:
                ground = ground_rows(self.dataset, reader.header.point_count)
                read, read_mapped = self._point_reader(reader)
                index = self._block_index(reader, read, cancelled)
                windows = index.intersecting(bounds[:2], bounds[2:])
                read_budget = max(128_000, 4 * limit)
                narrow = index.narrow(bounds)
                sampled = display_rows(windows, read_budget) if read_mapped is not None and not narrow else None
                if sampled is None:
                    first_pass, remaining = index.display_ranges(windows, read_budget, bounds, spread=not narrow)
                    passes = ((False, first_pass), (True, remaining))
                else:
                    pieces = (len(sampled) + self.chunk_size - 1) // self.chunk_size
                    passes = ((False, np.array_split(sampled, pieces)), (True, windows))
                for refining, selections in passes:
                    for selection in selections:
                        _check(cancelled)
                        if refining and found >= limit:
                            break
                        if sampled is None:
                            first, stop = selection
                            xyz, records = read(int(first), int(stop))
                        else:
                            if refining:
                                selection = unread_mapped_rows(*selection, sampled)
                                if isinstance(selection, slice):
                                    first = selection.start
                                elif not len(selection):
                                    continue
                            xyz, records = read_mapped(selection)
                        scanned += len(xyz)
                        inside = np.flatnonzero(((xyz[:, :2] >= bounds[:2]) & (xyz[:, :2] <= bounds[2:])).all(axis=1))
                        if visible is not None and len(inside):
                            inside = inside[np.asarray(visible(xyz[inside]), dtype=bool)]
                        ids = first + inside if sampled is None or isinstance(selection, slice) else selection[inside]
                        if ground is not None:
                            selected = ground.rows(ids)
                            inside, ids = inside[selected], ids[selected]
                        if not len(inside):
                            continue
                        channels = _las_display_channels(records, inside) if with_channels else {}
                        samples.append(_Cloud(xyz[inside], ids, channels, len(inside)))
                        found += len(inside)
                        retained += len(inside)
                        if retained >= prune_at:
                            samples = [_merge_clouds(samples, found).limited(limit)]
                            retained = limit
            _check(cancelled)
            cloud = _merge_clouds(samples, found).limited(limit)
            if len(cloud.xyz) > 1 and np.any(cloud.source_rows[1:] < cloud.source_rows[:-1]):
                cloud = cloud.subset(np.argsort(cloud.source_rows))
            available = found if scanned == (windows[:, 1] - windows[:, 0]).sum() else None
            return ViewCloud(cloud.xyz, cloud.channels, available == len(cloud.xyz), available, scanned)

    def _blocks(self, center, radius_m, cancelled, rotation):
        dataset = self.dataset
        if dataset.kind not in {"LAS", "LAZ"}:
            offset = 0
            for raw in iter_points(dataset, self.chunk_size, cancel=cancelled):
                yield offset, self.frame.to_project(raw, dataset), None
                offset += len(raw)
            return
        with _laspy().open(dataset.path, read_evlrs=False) as reader:
            read, _ = self._point_reader(reader)
            index = self._block_index(reader, read, cancelled)
            distance = radius_m / self.factors
            distance[:2] *= abs(rotation.cosine) + abs(rotation.sine)
            for first, stop in index.intersecting(center - distance, center + distance):
                _check(cancelled)
                xyz, chunk = read(int(first), int(stop))
                yield int(first), xyz, chunk

    def clip(self, center, radius_m, cancelled, *, limit=None, rotation_deg=0.):
        limit = self.max_points if limit is None else int(limit)
        if limit < 1:
            raise ValueError("The TOPO LAS point budget must be positive.")
        rotation = _PlanRotation(rotation_deg)
        with self._lock:
            _check(cancelled)
            self._refresh_signature()
            cached_exact_clip = False
            if self._cache is not None:
                location, saved_radius, saved_rotation, sample = self._cache
                if saved_rotation == rotation:
                    separation = rotation.apply((location - center) * self.factors)
                    delta = np.max(np.abs(separation))
                    if radius_m + delta <= saved_radius and sample.count == len(sample.xyz):
                        return self._from_complete_clip(sample, center, radius_m, limit, rotation)
                    cached_exact_clip = delta == 0 and radius_m == saved_radius
                    if cached_exact_clip and len(sample.xyz) >= limit:
                        return sample.limited(limit)

            sample, saved_radius = self._read_clip(center, radius_m, cancelled, limit, rotation,
                                                  include_halo=not cached_exact_clip)
            _check(cancelled)
            self._cache = (center.copy(), saved_radius, rotation, sample)
            if saved_radius == radius_m:
                return sample
            return self._from_complete_clip(sample, center, radius_m, limit, rotation)

    def _from_complete_clip(self, cloud, center, radius_m, limit, rotation):
        rows = np.flatnonzero(self._in_clip(cloud.xyz, center, radius_m, rotation))
        count = len(rows)
        if count > limit:
            rows = rows[_display_selection(cloud.source_rows[rows], limit)]
        selected = cloud.subset(rows)
        selected.count = count
        return selected

    def _in_clip(self, xyz, center, radius_m, rotation):
        offsets = rotation.apply((xyz - center) * self.factors)
        return (np.abs(offsets) <= radius_m).all(axis=1)

    def iter_cube_points(self, center, radius_m, rotation, cancelled):
        """Yield every return in the rotated cube in local meters."""
        with self._lock:
            _check(cancelled)
            self._refresh_signature()
            ground = ground_rows(self.dataset)
            for first, xyz, _ in self._blocks(center, radius_m, cancelled, rotation):
                _check(cancelled)
                local = rotation.apply((xyz - center) * self.factors)
                selected = (np.abs(local) <= radius_m).all(axis=1)
                if ground is not None:
                    selected &= ground.window(first, first + len(xyz))
                subset = local[selected]
                if len(subset):
                    yield subset

    def _read_clip(self, center, radius_m, cancelled, limit, rotation, *, include_halo):
        # Keep a complete halo when it fits. If it fills the budget, switch to
        # the exact cube during the same read, before dropping any halo rows.
        clip_radius = radius_m * 1.25 if include_halo else radius_m
        samples = []
        count = retained = 0
        ground = ground_rows(self.dataset)
        prune_at = limit + max(min(4 * self.chunk_size, limit), min(limit // 4, 1_000_000))
        for offset, xyz, chunk in self._blocks(center, clip_radius, cancelled, rotation):
            _check(cancelled)
            take = np.flatnonzero(self._in_clip(xyz, center, clip_radius, rotation))
            if ground is not None:
                take = take[ground.rows(offset + take)]
            if not len(take):
                continue
            channels = _las_display_channels(chunk, take) if chunk is not None else {}
            samples.append(_Cloud(xyz[take], offset + take, channels, len(take)))
            count += len(take)
            retained += len(take)
            if clip_radius > radius_m and count > limit:
                inner = self._from_complete_clip(_merge_clouds(samples, count), center, radius_m, limit, rotation)
                samples, count, retained = [inner], inner.count, len(inner.xyz)
                clip_radius = radius_m
            elif retained >= prune_at:
                # The same stable sample survives across batches. Compacting in
                # batches avoids re-sorting the entire budget for every block.
                samples = [_merge_clouds(samples, count).limited(limit)]
                retained = limit
        _check(cancelled)
        return _merge_clouds(samples, count).limited(limit), clip_radius


def _merge_clouds(clouds, count):
    if not clouds:
        return _Cloud(np.empty((0, 3)), np.empty(0, dtype=np.int64), {}, 0)
    if len(clouds) == 1:
        return clouds[0]
    return _Cloud(np.concatenate([cloud.xyz for cloud in clouds]), np.concatenate([cloud.source_rows for cloud in clouds]),
                  {name: np.concatenate([cloud.channels[name] for cloud in clouds]) for name in clouds[0].channels}, count)


def _camera_windows(index, bounds, camera, target, cancelled):
    if bounds is None:
        ids = np.arange(len(index.low))
    else:
        ids = np.flatnonzero(((index.low[:, :2] <= bounds[2:]) & (index.high[:, :2] >= bounds[:2])).all(axis=1))
    scores = np.empty(len(ids))
    for start in range(0, len(ids), 8192):
        _check(cancelled)
        rows = ids[start:start + 8192]
        scores[start:start + len(rows)] = camera.node_priorities(np.column_stack((index.low[rows], index.high[rows])))
    order = np.flatnonzero(scores > 0)
    ids = ids[order[np.argsort(-scores[order], kind="stable")]]
    side = min(8, int(sqrt(target / index.block_size)))
    if len(ids) and side > 1:
        # Offer each part of the display a high-priority block before adding density to any one part.
        centers = (index.low[ids] + index.high[ids]) / 2
        pixels, _ = camera.project(centers)
        cells = np.floor(np.clip(pixels / np.maximum(camera.size, 1), 0., 1.) * side).astype(np.intp)
        cells = np.minimum(cells, side - 1)
        _, heads = np.unique(cells[:, 0] * side + cells[:, 1], return_index=True)
        first_pass = np.zeros(len(ids), dtype=bool)
        first_pass[heads] = True
        ids = np.concatenate((ids[first_pass], ids[~first_pass]))
    starts = ids * index.block_size
    return np.column_stack((starts, np.minimum(starts + index.block_size, index.point_count)))


def _camera_rows(xyz, bounds, camera):
    if bounds is None:
        return np.flatnonzero(camera.contains_points(xyz))
    inside = np.flatnonzero(((xyz[:, :2] >= bounds[:2]) & (xyz[:, :2] <= bounds[2:])).all(axis=1))
    return inside[camera.contains_points(xyz[inside])]


def _camera_sample(samples, camera, limit, cancelled):
    if not samples:
        return np.empty((0, 3)), {}
    points = np.concatenate([points for points, _ in samples]) if len(samples) > 1 else samples[0][0]
    take = camera.select_points(points, limit, cancelled=cancelled) if len(points) > limit else slice(None)
    channels = {}
    for name in samples[0][1]:
        _check(cancelled)
        arrays = [channels[name] for _, channels in samples]
        channels[name] = (np.concatenate(arrays) if len(arrays) > 1 else arrays[0])[take]
    return points[take], channels


def _display_selection(rows, count):
    # A stable hash avoids favoring the first scan lines while retaining the same sample on rerender.
    priority = rows.astype(np.uint64) * np.uint64(11400714819323198485)
    return np.argpartition(priority, count - 1)[:count]


def available_modes(source: TopoSource) -> set[str]:
    return source.available_modes


def observation_colors(cloud, mode, *, band_size=DEFAULT_BAND_M):
    """Return consistent direct observation colors for the 2D and 3D cube views."""
    return build_point_colors(cloud.xyz, cloud.channels, mode, band_size=band_size)


@dataclass
class TopoFrame:
    pixels: np.ndarray
    reference_xyz: np.ndarray
    stats: dict
    axes: tuple[int, int]
    origin_pixels: np.ndarray
    pixel_factors: np.ndarray
    _sample: _Cloud
    _source: TopoSource
    _tree: cKDTree | None
    _visible_rows: np.ndarray
    _view: str
    point_colors: np.ndarray | None = None
    _rotation: _PlanRotation = field(default_factory=_PlanRotation, repr=False)
    point_mask: np.ndarray | None = field(default=None, repr=False)
    contour_preview: ContourPreview | None = field(default=None, repr=False)
    terrain_surface: object | None = field(default=None, repr=False)
    mesh_base_pixels: np.ndarray | None = field(default=None, repr=False)
    low_pick_paths: tuple[np.ndarray, ...] = ()

    @property
    def contours(self):
        return self.contour_preview.lines if self.contour_preview is not None else ()

    @property
    def rotation_deg(self):
        return self._rotation.degrees

    def to_local(self, xyz):
        """Return rotated cube coordinates in meters about the cube center."""
        offsets = (np.asarray(xyz, dtype=float) - self.reference_xyz) * self._source.factors
        return self._rotation.apply(offsets)

    def from_local(self, offsets):
        """Convert rotated cube coordinates in meters to original project XYZ."""
        metric = self._rotation.apply(np.asarray(offsets, dtype=float), inverse=True)
        return metric / self._source.factors + self.reference_xyz

    def project(self, xyz_rows):
        xyz = np.asarray(xyz_rows, dtype=float).reshape(-1, 3)
        if not self.rotation_deg:
            # Retain the original multiply order at zero for stable raster cell edges.
            return (xyz - self.reference_xyz)[:, self.axes] * self.pixel_factors + self.origin_pixels
        factors = self.pixel_factors / self._source.factors[list(self.axes)]
        return self.to_local(xyz)[:, self.axes] * factors + self.origin_pixels

    def unproject(self, pixel_pair, prior_xyz):
        prior = np.asarray(self.reference_xyz if prior_xyz is None else prior_xyz, dtype=float).copy()
        axes = list(self.axes)
        offset = (np.asarray(pixel_pair, dtype=float) - self.origin_pixels) / self.pixel_factors
        if not self.rotation_deg:
            prior[axes] = offset + self.reference_xyz[axes]
            return prior
        local = self.to_local(prior)
        local[axes] = offset * self._source.factors[axes]
        return self.from_local(local)

    @property
    def observations(self):
        return self._sample

    def observation(self, row, distance_px, view=None):
        actual = self._sample.xyz[row].copy()
        kind = "LAS" if self._source.dataset.kind in {"LAS", "LAZ"} else "terrain"
        source, source_row = self._source.dataset.id, int(self._sample.source_rows[row])
        if hasattr(self._source, "provenance_for_row"):
            source, source_row = self._source.provenance_for_row(source_row)
        provenance = {"method": f"sampled {kind} observation", "view": self._view if view is None else view,
                      "source": source, "source_row": source_row,
                      "distance_px": float(distance_px)}
        for key, values in self._sample.channels.items():
            provenance[key] = values[row].tolist()
        return actual, provenance

    def nearest(self, pixel_pair):
        if self._tree is None:
            return None
        count = min(8, len(self._visible_rows))
        distances, indices = self._tree.query(np.asarray(pixel_pair, dtype=float), k=count, distance_upper_bound=10.0)
        distances, indices = np.atleast_1d(distances), np.atleast_1d(indices)
        if not np.isfinite(distances[0]):
            return None
        closest = indices[np.abs(distances - distances[0]) <= 1e-8]
        if len(closest) == count < len(self._visible_rows):
            closest = self._tree.query_ball_point(pixel_pair, float(distances[0]) + 1e-8)
        tied = self._visible_rows[closest]
        normal = next(axis for axis in range(3) if axis not in self.axes)
        depths = self.to_local(self._sample.xyz[tied])[:, normal] * VIEWS[self._view][-1]
        order = np.lexsort((self._sample.source_rows[tied], -depths))
        row = int(tied[order[0]])
        return self.observation(row, distances[0])


def _resample(values, method, oversampling):
    if method == "nearest" or oversampling <= 1:
        return values
    if values.ndim == 3:
        return np.stack([_resample(values[..., channel], method, oversampling)
                         for channel in range(values.shape[2])], axis=-1)
    order = 1 if method == "bilinear" else 3
    height, width = values.shape[:2]
    factor = min(max(1, int(sqrt(oversampling))), max(1, int(sqrt(2_000_000 / (width * height)))))
    if factor == 1:
        # Sample fractional offsets at full viewport resolution without allocating a larger image.
        offsets = (-0.25, 0.25)
        zoomed = sum(ndimage.shift(values, (dy, dx), order=order, mode="nearest")
                     for dy in offsets for dx in offsets) * 0.25
    else:
        zoomed = ndimage.zoom(values, (factor, factor), order=order, mode="nearest")
        zoomed = zoomed.reshape(height, factor, width, factor).mean(axis=(1, 3))
    return zoomed


def _present_raster(colors, size, mpp, cell, method, background):
    width, height = size
    rows, columns = colors.shape[:2]
    if (columns, rows) == (width, height) and cell == mpp:
        return colors
    y = (np.arange(height) + .5 - height / 2) * mpp / cell + rows / 2 - .5
    x = (np.arange(width) + .5 - width / 2) * mpp / cell + columns / 2 - .5
    coordinates = np.asarray(np.meshgrid(y, x, indexing="ij"))
    order = {"nearest": 0, "bilinear": 1, "cubic": 3}[method]
    if colors.ndim == 2:
        return ndimage.map_coordinates(colors, coordinates, order=order, mode="constant", cval=background[0])
    return np.stack([ndimage.map_coordinates(colors[..., channel], coordinates, order=order,
                                              mode="constant", cval=background[channel])
                     for channel in range(3)], axis=-1)


def _point_raster(shape, visible_cells, visible_rows, depth, point_colors, point_size):
    colors = np.broadcast_to(np.asarray(_DARK, dtype=np.uint8), (*shape, 3)).copy()
    if point_size == 1:
        colors.reshape(-1, 3)[visible_cells] = point_colors[visible_rows]
        drawn = np.zeros(shape, dtype=bool)
        drawn.flat[visible_cells] = True
        return colors, drawn
    order = np.argsort(depth, kind="stable")
    indices = np.full(shape, -1, dtype=np.int32)
    indices.flat[visible_cells[order]] = np.arange(len(visible_rows))
    indices = ndimage.maximum_filter(indices, size=point_size, mode="constant", cval=-1)
    drawn = indices >= 0
    colors[drawn] = point_colors[visible_rows[order[indices[drawn]]]]
    return colors, drawn


def _nearest_raster_returns(cells, depth, nearest_depth, source_rows):
    """Choose each cell's front-most return, then its first source record on ties."""
    candidates = np.flatnonzero(depth == nearest_depth[cells])
    candidate_cells = cells[candidates]
    candidate_ids = source_rows[candidates]
    first_source = np.full(len(nearest_depth), np.iinfo(candidate_ids.dtype).max, dtype=candidate_ids.dtype)
    np.minimum.at(first_source, candidate_cells, candidate_ids)
    first = candidate_ids == first_source[candidate_cells]
    selected = np.full(len(nearest_depth), len(cells), dtype=np.intp)
    np.minimum.at(selected, candidate_cells[first], candidates[first])
    return selected[selected < len(cells)]


def _raster_rows(projected, size, raster_size, mpp, cell):
    rows = np.flatnonzero(((projected >= 0) & (projected < size)).all(axis=1))
    origin = np.asarray(size) * .5
    raster = (projected[rows] - origin) * (mpp / cell) + np.asarray(raster_size) * .5
    raster_width, raster_height = raster_size
    xy = np.clip(raster.astype(int), 0, [raster_width - 1, raster_height - 1])
    return rows, xy[:, 1] * raster_width + xy[:, 0]


def _nearest_depth(cells, depth, cell_count):
    near_depth = np.full(cell_count, -np.inf)
    np.maximum.at(near_depth, cells, depth)
    return near_depth


def _front_layer(cells, depth, near_depth, cell):
    """Count returns within one physical cell of the camera-facing layer."""
    return near_depth[cells] - depth <= cell


def _resampling_method(settings):
    method = settings.get("resampling", "cubic")
    if method not in {"nearest", "bilinear", "cubic"}:
        raise ValueError("Choose nearest, bilinear, or cubic resampling.")
    return method


def _density_shades(total, occupied, density_max, settings, method, *, mesh_mode=False):
    low = float(settings.get("density_min", 0))
    high = (max(low + 1., density_max) if settings.get("density_auto_max", True)
            else float(settings.get("density_max", 15)))
    if mesh_mode and high <= low:
        high = max(low + 1., density_max)
    gamma = float(settings.get("gamma", .25))
    if not np.isfinite([low, high, gamma]).all() or high <= low or gamma <= 0:
        raise ValueError("Density requires a finite increasing range and positive gamma.")
    oversampling = int(settings.get("oversampling", 16))
    field = np.where(occupied, _resample(total.astype(np.float32), method, oversampling), 0)
    shade = 1.0 - np.clip((field - low) / (high - low), 0, 1)
    return np.floor(255 * shade ** (1.0 / gamma)).astype(np.uint8), high


def _present_density(colors, size, mpp, cell, method, projected, rows, cells):
    fitted = _present_raster(colors, size, mpp, cell, method, (255, 255, 255))
    if cell < mpp and len(rows):
        # Interpolation alone can miss isolated occupied cells between display-pixel centers.
        sx, sy = projected[rows].astype(int).T
        np.minimum.at(fitted, (sy, sx), colors.flat[cells])
    return np.repeat(fitted[..., None], 3, axis=2)


def render_isometric_density(frame, camera, settings, cancelled=lambda: False):
    """Project the measurements already held by a TOPO frame onto an isometric density raster."""
    _check(cancelled)
    size = tuple(map(int, camera.size))
    width, height = size
    if min(size) < 1 or width * height > 2_000_000:
        raise ValueError("A TOPO preview requires positive dimensions and cannot exceed two million pixels.")
    if not np.isfinite(camera.scale) or camera.scale <= 0:
        raise ValueError("The isometric view requires a positive finite camera scale.")
    mpp = 1. / camera.scale
    cell = float(settings.get("cell_size_m", 0)) or mpp
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError("The TOPO raster cell size must be a positive finite distance or automatic.")
    method = _resampling_method(settings)
    raster_size = size
    if cell != mpp:
        radius = float(frame.stats["cube_width_m"]) * .5
        corners, _ = camera.project(np.asarray(list(product((-radius, radius), repeat=3))))
        # Size the native raster to the projected cube in each direction.
        origin = np.asarray(size) * .5
        extent = np.minimum(np.abs(corners - origin).max(axis=0) * 2., size)
        raster_size = tuple(ceil(span * mpp / cell) + 2 for span in extent)
    raster_width, raster_height = raster_size
    cell_count = raster_width * raster_height
    if cell_count > 2_000_000:
        raise ValueError("Increase the TOPO raster cell size or reduce the cube width to stay below two million cells.")
    sampled = frame.observations.xyz
    projected, depth = camera.project(frame.to_local(sampled))
    rows, cells = _raster_rows(projected, size, raster_size, mpp, cell)
    depth = depth[rows]
    _check(cancelled)
    front = _front_layer(cells, depth, _nearest_depth(cells, depth, cell_count), cell)
    rows, cells = rows[front], cells[front]
    total = np.bincount(cells, minlength=cell_count).reshape(raster_height, raster_width)
    occupied = total > 0
    density_min, density_max = int(total.min()), int(total.max())
    _check(cancelled)
    colors, high = _density_shades(total, occupied, density_max, settings, method,
                                    mesh_mode=settings.get("mode") in {"hillshade", "slope"})
    _check(cancelled)
    pixels = _present_density(colors, size, mpp, cell, method, projected, rows, cells)
    _check(cancelled)
    return pixels, dict(density_min=density_min, density_max=density_max, density_display_max=high,
                        points=len(rows), sampled=len(sampled), occupied_pixels=int(occupied.sum()),
                        meters_per_pixel=mpp, cell_size_m=cell, raster_width=raster_width, raster_height=raster_height)


def _view_frame(source, cloud, view, size, center, radius_m, settings, point_colors, cancelled, mpp,
                rotation, mm, offsets):
    width, height = map(int, size)
    width, height = max(width, 2), max(height, 2)
    if width * height > 2_000_000:
        raise ValueError("A TOPO preview cannot exceed two million pixels.")
    x, y, horizontal_sign, vertical_sign, facing = VIEWS[view]
    axes = (x, y)
    orthogonal = next(axis for axis in range(3) if axis not in axes)
    view_span = radius_m * 2.0
    mode = settings.get("mode", "density")
    mesh_mode = mode in {"hillshade", "slope"}
    density_image = mode == "density" or mesh_mode
    cell = mpp if point_colors is not None or mesh_mode else (float(settings.get("cell_size_m", 0)) or mpp)
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError("The TOPO raster cell size must be a positive finite distance or automatic.")
    # Fine rasters cover the cube plus a one-cell border. Blank space around a
    # face can change with the docking layout without changing the native raster.
    raster_width, raster_height = (width, height) if cell == mpp else (ceil(view_span / cell) + 2,) * 2
    if raster_width * raster_height > 2_000_000:
        raise ValueError("Increase the TOPO raster cell size or reduce the cube width to stay below two million cells.")
    origin = np.array([width / 2, height / 2])
    factors = source.factors[list(axes)] * np.array([horizontal_sign, vertical_sign]) / mpp
    if rotation.degrees:
        projected = mm[:, axes] * (factors / source.factors[list(axes)]) + origin
    else:
        projected = offsets[:, axes] * factors + origin
    size = width, height
    rows, cells = _raster_rows(projected, size, (raster_width, raster_height), mpp, cell)
    cell_count = raster_width * raster_height
    raster_shape = (raster_height, raster_width)
    depth = mm[rows, orthogonal] * facing
    near_depth = _nearest_depth(cells, depth, cell_count)
    if density_image:
        front = _front_layer(cells, depth, near_depth, cell)
        density_rows, density_cells = rows[front], cells[front]
    else:
        selected = _nearest_raster_returns(cells, depth, near_depth, cloud.source_rows[rows])
        visible_rows, visible_cells = rows[selected], cells[selected]
        density_rows, density_cells = rows, cells
    total = np.bincount(density_cells, minlength=cell_count).reshape(raster_shape)
    density_min, density_max = int(total.min()), int(total.max())
    occupied = total > 0
    _check(cancelled)

    method = _resampling_method(settings)
    drawn = None
    if point_colors is not None:
        point_size = int(settings.get("point_size", 2))
        if not 1 <= point_size <= 5:
            raise ValueError("The point display size must be between 1 and 5 pixels.")
        colors, drawn = _point_raster(raster_shape, visible_cells, visible_rows, depth[selected], point_colors, point_size)
    else:
        colors, high = _density_shades(total, occupied, density_max, settings, method, mesh_mode=mesh_mode)
    _check(cancelled)
    fitted = (_present_density(colors, size, mpp, cell, method, projected, density_rows, density_cells)
              if density_image else _present_raster(colors, size, mpp, cell, method, _DARK))
    stats = dict(points=int(len(density_rows)), clip_points=int(cloud.count), sampled=int(len(cloud.xyz)),
                 point_budget=settings.get("point_budget", source.max_points),
                 occupied_pixels=int(occupied.sum()), meters_per_pixel=float(mpp), cell_size_m=float(cell),
                 cube_width_m=float(view_span), raster_width=raster_width, raster_height=raster_height,
                 width=width, height=height, mode=mode, density_min=density_min, density_max=density_max,
                 rotation_deg=rotation.degrees)
    if mode == "density":
        stats["density_display_max"] = high
    pick_rows = rows if mesh_mode else density_rows
    tree = cKDTree(projected[pick_rows], compact_nodes=False, balanced_tree=False) if len(pick_rows) else None
    return TopoFrame(fitted, center.copy(), stats, axes, origin, factors, cloud, source, tree, pick_rows, view,
                     point_colors, rotation, drawn if view == "top" else None)


def _face_workers(face_count, point_count, raster_cells):
    if face_count < 2 or (point_count < 20_000 and raster_cells < 65_536):
        return 1
    # Each face creates its own projected coordinates, cell reductions and
    # resampling temporaries. The measured clip itself is shared.
    scratch_per_face = 160 * point_count + 128 * raster_cells
    scratch_budget = min(2 * 1024**3, psutil.virtual_memory().available // 8)
    return max(1, min(face_count, 4, (process_cpu_count() or 1) // 2, scratch_budget // scratch_per_face))


def _draw_faces(draw, faces, *, point_count, raster_cells, cancelled):
    """Run independent numerical raster work and keep the requested order."""
    _check(cancelled)
    workers = _face_workers(len(faces), point_count, raster_cells)
    if workers == 1:
        return list(map(draw, faces))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="TOPO face") as pool:
        return list(pool.map(draw, faces))


def render_views(source: TopoSource, settings: dict, sizes: dict, *, center=None, scale=1.0,
                 surface_center=None, surface_cache=None, breaklines=(), breakline_revision=0,
                 cancelled=lambda: False) -> dict[str, TopoFrame]:
    """Read the measured neighborhood once and draw the requested linked views."""
    center = np.asarray(source.center() if center is None else center, dtype=float).reshape(3)
    if not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("TOPO LAS requires a finite center and a positive view scale.")
    mode = settings.get("mode", "density")
    if mode not in source.available_modes:
        raise ValueError(f"The active dataset does not provide {mode} values.")
    width_m = float(settings.get("cube_width_m", 0)) or 2.0 * source.radius_m
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError("The TOPO clip cube width must be a positive physical distance.")
    radius_m = width_m * .5 * float(scale)
    mpp = max((2. * radius_m / max(1, min(size) - 8) for size in sizes.values()), default=0.)
    rotation = _PlanRotation(settings.get("rotation_deg", 0.))
    cloud = source.clip(center, radius_m, cancelled, limit=settings.get("point_budget"), rotation_deg=rotation.degrees)
    offsets = cloud.xyz - center
    mm = rotation.apply(offsets * source.factors)
    point_colors = None
    if mode in POINT_STYLES:
        band_size = float(settings.get("elevation_band_m", DEFAULT_BAND_M)) / source.factors[2]
        point_colors = observation_colors(cloud, mode, band_size=band_size)

    def draw(item):
        _check(cancelled)
        view, size = item
        return _view_frame(source, cloud, view, size, center, radius_m, settings, point_colors, cancelled,
                           mpp, rotation, mm, offsets)

    raster_cells = max((int(width) * int(height) for width, height in sizes.values()), default=0)
    if mode == "density" and (cell := float(settings.get("cell_size_m", 0))) > 0 and np.isfinite(cell):
        raster_cells = max(raster_cells, min(2_000_000, (ceil(2. * radius_m / cell) + 2) ** 2))
    frames = _draw_faces(draw, sizes.items(), point_count=len(cloud.xyz), raster_cells=raster_cells, cancelled=cancelled)
    result = dict(zip(sizes, frames, strict=True))
    if mode == "density" and (profile := settings.get("low_pick_profile")) is not None:
        from topo_low_pick import view_low_pick_profiles

        paths = view_low_pick_profiles(source, cloud, mm, center, radius_m, rotation, result,
                                       cancelled=cancelled, **profile)
        for view, section in paths.items():
            result[view].low_pick_paths = section
    contours = bool(settings.get("contours") and "top" in result)
    if result and (mode in {"hillshade", "slope"} or settings.get("profile_lines")
                   or settings.get("main_surface") or settings.get("ground_brush") or contours):
        from topo_surface import install_surface

        install_surface(result, cloud, mm, source, center, rotation, radius_m, settings | {"contours": contours}, surface_cache,
                        breaklines, breakline_revision, cancelled, surface_center=surface_center,
                        surface_radius=width_m * .5)
    if contours:
        from topo_contours import tin_contours

        result["top"].contour_preview = tin_contours(
            result["top"], interval=settings.get("contour_interval"), cancelled=cancelled,
        )
    return result
