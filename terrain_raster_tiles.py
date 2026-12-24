"""Whole-site terrain rasterization and analysis over disk-backed blocks."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from functools import lru_cache, partial
from itertools import islice
from math import isqrt
from os import process_cpu_count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from psutil import virtual_memory

from terrain_engine import ExtractionCancelled, TerrainModel, _interpolate, _smooth_mesh, terrain_derivatives


_MIN_PARALLEL_BYTES = 2 * 1024**2
_MIN_PARALLEL_OBSERVATIONS = 1_000_000
_MAX_WINDOW_SCRATCH_BYTES = 384 * 1024**2
_MAX_MAPPED_BYTES = 512 * 1024**2
_REDUCTION_CHUNK_SCRATCH_BYTES = 200_000 * 128


def _check(cancelled):
    if cancelled():
        raise ExtractionCancelled("Raster terrain processing cancelled.")


class TiledRaster:
    """A southwest-origin raster containing only the blocks with data."""

    def __init__(self, workspace, name, resolution, origin, shape, block_size):
        self._workspace = workspace
        self.name = name
        self.resolution = resolution
        self.origin = tuple(origin)
        self.shape = tuple(shape)
        self.block_size = block_size
        self._keys = set()

    @property
    def cache_dir(self):
        return Path(self._workspace.name)

    @property
    def block_count(self):
        return len(self._keys)

    def _file(self, key):
        return self.cache_dir / f"{self.name}-{key[0]}-{key[1]}.npy"

    def _window(self, key):
        row, col = (index * self.block_size for index in key)
        return row, col, min(self.block_size, self.shape[0] - row), min(self.block_size, self.shape[1] - col)

    def _update(self, key, fill_value, dtype):
        path = self._file(key)
        if key not in self._keys:
            data = np.lib.format.open_memmap(path, mode="w+", shape=self._window(key)[2:], dtype=dtype)
            data.fill(fill_value)
            self._keys.add(key)
            return data
        return np.lib.format.open_memmap(path, mode="r+")

    def _write(self, key, values):
        if np.isfinite(values).any():
            np.save(self._file(key), values, allow_pickle=False)
            self._keys.add(key)

    def _delete(self):
        for key in self._keys:
            self._file(key).unlink(missing_ok=True)
        self._keys.clear()

    def iter_blocks(self, cancelled=lambda: False):
        """Yield south-up blocks with global integer row and column offsets."""
        for key in sorted(self._keys):
            _check(cancelled)
            row, col, _, _ = self._window(key)
            yield row, col, np.load(self._file(key), allow_pickle=False)

    def read(self, row, col, height, width):
        values = np.full((height, width), np.nan)
        r0, c0 = max(0, row), max(0, col)
        r1, c1 = min(row + height, self.shape[0]), min(col + width, self.shape[1])
        if r1 <= r0 or c1 <= c0:
            return values
        step = self.block_size
        for by in range(r0 // step, (r1 - 1) // step + 1):
            for bx in range(c0 // step, (c1 - 1) // step + 1):
                key = (by, bx)
                if key not in self._keys:
                    continue
                block_row, block_col, bh, bw = self._window(key)
                start_row, start_col = max(r0, block_row), max(c0, block_col)
                stop_row, stop_col = min(r1, block_row + bh), min(c1, block_col + bw)
                part = np.load(self._file(key), mmap_mode="r", allow_pickle=False)
                values[start_row - row:stop_row - row, start_col - col:stop_col - col] = part[
                    start_row - block_row:stop_row - block_row, start_col - block_col:stop_col - block_col
                ]
        return values


def _layout_layer(workspace, name, cell, bounds, block_size):
    grid = np.floor(np.asarray(bounds) / cell + 0.5)
    if not np.isfinite(grid).all() or np.max(np.abs(grid)) >= 2 ** 53:
        raise ValueError("Terrain coordinates are outside the precision of the requested raster spacing.")
    west, south, east, north = map(int, grid)
    return TiledRaster(workspace, name, cell, (west * cell, south * cell),
                       (north - south + 1, east - west + 1), block_size), np.array([west, south])


def _derived_layer(source, name):
    return TiledRaster(source._workspace, name, source.resolution, source.origin, source.shape, source.block_size)


def _block_groups(model, blocks):
    if np.all(blocks == blocks[0]):
        yield blocks[0], slice(None)
        return
    columns = (model.shape[1] + model.block_size - 1) // model.block_size
    rows = (model.shape[0] + model.block_size - 1) // model.block_size
    if rows * columns <= np.iinfo(np.int64).max:
        address = blocks[:, 1] * columns + blocks[:, 0]
        order = np.argsort(address, kind="stable")
        address = address[order]
        changes = address[1:] != address[:-1]
    else:
        order = np.lexsort((blocks[:, 0], blocks[:, 1]))
        sorted_blocks = blocks[order]
        changes = np.any(sorted_blocks[1:] != sorted_blocks[:-1], axis=1)
    groups = np.r_[0, np.flatnonzero(changes) + 1, len(order)]
    for start, end in zip(groups[:-1], groups[1:]):
        yield blocks[order[start]], order[start:end]


def _accumulate(model, start_xy, xyz, elevation_block, count_block):
    cell = np.floor(xyz[:, :2] / model.resolution + 0.5).astype(np.int64) - start_xy
    blocks = cell // model.block_size
    for block, rows in _block_groups(model, blocks):
        bx, by = block
        key = int(by), int(bx)
        col, row = (cell[rows] - block * model.block_size).T
        indices = row, col
        np.fmin.at(elevation_block(key), indices, xyz[rows, 2])
        if count_block is not None:
            np.add.at(count_block(key), indices, 1)


def _rasterize_observations(store, layers, counts, progress, cancelled, resources):
    # Each reduction owns a resolution. No worker can write to another's blocks.
    intermediate = layers[1][0]
    bytes_per_block = intermediate.block_size**2 * np.dtype(np.float64).itemsize
    if resources is None:
        budget = min(_MAX_MAPPED_BYTES, virtual_memory().available // 16)
        workers = min(len(layers), process_cpu_count() or 1)
    else:
        budget = resources.memory_bytes // 8
        # One share for mapped blocks and a separate share for point-reduction scratch.
        workers = max(1, min(len(layers), resources.cpu_workers, budget // _REDUCTION_CHUNK_SCRATCH_BYTES))
    cache_size = max(1, budget // (4 * bytes_per_block))
    elevations = [lru_cache(maxsize=cache_size)(partial(layer._update, fill_value=np.nan, dtype=np.float64))
                  for layer, _ in layers]
    density = lru_cache(maxsize=cache_size)(partial(counts._update, fill_value=0, dtype=np.int64))
    executor = (ThreadPoolExecutor(max_workers=workers, thread_name_prefix="Terrain resolution")
                if store.count >= _MIN_PARALLEL_OBSERVATIONS and workers > 1 else nullcontext())
    done, total = 0, max(1, store.count)
    try:
        with executor as pool:
            for xyz in store.iter_observations(cancelled):
                _check(cancelled)
                jobs = []
                for (layer, start_xy), elevation in zip(layers, elevations, strict=True):
                    args = (layer, start_xy, xyz, elevation, density if layer is intermediate else None)
                    if pool is None:
                        _accumulate(*args)
                    else:
                        jobs.append(pool.submit(_accumulate, *args))
                for job in jobs:
                    job.result()
                done += len(xyz)
                progress(.25 + .25 * min(done / total, 1.), "Rasterizing minimum elevations at project spacing")
    finally:
        for cache in (*elevations, density):
            cache.cache_clear()


def _halo(layer, key, padding):
    row, col, height, width = layer._window(key)
    r0, c0 = max(0, row - padding), max(0, col - padding)
    r1, c1 = min(layer.shape[0], row + height + padding), min(layer.shape[1], col + width + padding)
    values = layer.read(r0, c0, r1 - r0, c1 - c0)
    origin = layer.origin[0] + c0 * layer.resolution, layer.origin[1] + r0 * layer.resolution
    core = np.s_[row - r0:row - r0 + height, col - c0:col - c0 + width]
    return origin, values, core, (r0, c0)


def _window_bytes(layer, padding, bytes_per_cell):
    width = layer.block_size + 2 * padding
    return min(layer.shape[0], width) * min(layer.shape[1], width) * bytes_per_cell


def _window_jobs(keys, evaluate, cancelled, bytes_per_window, resources=None):
    """Evaluate bounded independent windows and commit them in tile order."""
    if len(keys) < 4 or bytes_per_window < _MIN_PARALLEL_BYTES:
        workers = 1
    else:
        if resources is None:
            budget = min(_MAX_WINDOW_SCRATCH_BYTES, virtual_memory().available // 8)
            cpu_limit = min(8, (process_cpu_count() or 1) - 1)
        else:
            # The observation buffers and reduction maps have already been released.
            budget = resources.memory_bytes // 2
            cpu_limit = resources.cpu_workers
        # Allow one result to be written while the other workers process windows.
        workers = max(1, min(cpu_limit, budget // bytes_per_window - 1, len(keys)))

    def checked(key):
        _check(cancelled)
        result = evaluate(key)
        _check(cancelled)
        return result

    if workers == 1:
        for key in keys:
            yield key, checked(key)
        return

    pending = deque()
    keys = iter(keys)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="Terrain raster") as pool:
        try:
            pending.extend((key, pool.submit(checked, key)) for key in islice(keys, workers))
            while pending:
                key, job = pending.popleft()
                while not wait((job,), timeout=.05).done:
                    _check(cancelled)
                result = job.result()
                _check(cancelled)
                next_key = next(keys, None)
                if next_key is not None:
                    pending.append((next_key, pool.submit(checked, next_key)))
                yield key, result
        finally:
            for _, job in pending:
                job.cancel()


def _smoothed_coarse(raw, settings, progress, cancelled, resources):
    output = _derived_layer(raw, "smooth-coarse")
    keys = sorted(raw._keys)
    total = max(1, len(keys))
    padding = settings.smooth_iterations + 1

    def evaluate(key):
        origin, height, core, _ = _halo(raw, key, padding)
        mesh_grid = TerrainModel("coarse", raw.resolution, origin, height, np.zeros_like(height, dtype=np.int64))
        values = _smooth_mesh(mesh_grid, mesh_grid, settings.smooth_iterations, settings.smooth_factor).elevation
        return values[core].copy()

    with closing(_window_jobs(keys, evaluate, cancelled, _window_bytes(raw, padding, 160), resources)) as jobs:
        for index, (key, values) in enumerate(jobs, 1):
            output._write(key, values)
            progress(.50 + .10 * index / total, "Smoothing the observed coarse terrain grid")
    return output


def _keys_for_window(layer, row, col, end_row, end_col):
    step = layer.block_size
    row, col = max(0, row), max(0, col)
    end_row, end_col = min(layer.shape[0], end_row), min(layer.shape[1], end_col)
    if end_row > row and end_col > col:
        for by in range(row // step, (end_row - 1) // step + 1):
            for bx in range(col // step, (end_col - 1) // step + 1):
                yield by, bx


def _resample_smoothed(fine, coarse, progress, cancelled, resources):
    output = _derived_layer(fine, "smoothed")
    keys = set()
    ratio = coarse.resolution / fine.resolution
    start_x = (coarse.origin[0] - fine.origin[0]) / fine.resolution
    start_y = (coarse.origin[1] - fine.origin[1]) / fine.resolution
    for row, col, z in coarse.iter_blocks(cancelled):
        ry, cx = np.nonzero(np.isfinite(z))
        top = int(np.ceil(start_y + (row + int(ry.max()) + .5) * ratio)) + 1
        right = int(np.ceil(start_x + (col + int(cx.max()) + .5) * ratio)) + 1
        bottom = int(np.floor(start_y + (row + int(ry.min()) - .5) * ratio))
        left = int(np.floor(start_x + (col + int(cx.min()) - .5) * ratio))
        keys.update(_keys_for_window(fine, bottom, left, top, right))
    total = max(1, len(keys))

    def evaluate(key):
        row, col, height, width = fine._window(key)
        x = (np.arange(col, col + width) * fine.resolution + fine.origin[0] - coarse.origin[0]) / coarse.resolution
        y = (np.arange(row, row + height) * fine.resolution + fine.origin[1] - coarse.origin[1]) / coarse.resolution
        ci, ri = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        r0, c0 = int(ri[0]), int(ci[0])
        support = coarse.read(r0, c0, int(ri[-1]) - r0 + 1, int(ci[-1]) - c0 + 1)
        return support[np.ix_(ri - r0, ci - c0)]

    with closing(_window_jobs(sorted(keys), evaluate, cancelled, _window_bytes(fine, 0, 32), resources)) as jobs:
        for index, (key, values) in enumerate(jobs, 1):
            output._write(key, values)
            progress(.60 + .12 * index / total, "Sampling the smoothed coarse mesh on the fine grid")
    return output


def _interpolated_coarse(raw, limit, progress, cancelled, resources):
    output = _derived_layer(raw, "coarse")
    padding = int(np.ceil(limit / raw.resolution)) + 1
    keys = set()
    for key in raw._keys:
        row, col, height, width = raw._window(key)
        keys.update(_keys_for_window(raw, row - padding, col - padding, row + height + padding, col + width + padding))
    total = max(1, len(keys))

    def evaluate(key):
        origin, z, core, _ = _halo(raw, key, padding)
        block = TerrainModel("coarse", raw.resolution, origin, z, np.zeros_like(z, dtype=np.int64))
        return _interpolate(block, limit).elevation[core].copy()

    with closing(_window_jobs(sorted(keys), evaluate, cancelled, _window_bytes(raw, padding, 480), resources)) as jobs:
        for index, (key, values) in enumerate(jobs, 1):
            output._write(key, values)
            progress(.72 + .08 * index / total, "Interpolating supported gaps in the coarse model")
    return output


def _derivatives(model, counts, progress, cancelled, resources):
    if min(model.shape) < 3:
        raise ValueError("Terrain derivatives need at least three rows and columns.")
    layers = {"elevation": model}
    total = max(1, model.block_count)

    def evaluate(key):
        origin, z, core, (r0, c0) = _halo(model, key, 2)
        density = counts.read(r0, c0, *z.shape)
        block = TerrainModel(model.name, model.resolution, origin, z, density)
        return {name: values[core] for name, values in terrain_derivatives(block).items() if name != "elevation"}

    with closing(_window_jobs(sorted(model._keys), evaluate, cancelled, _window_bytes(model, 2, 320), resources)) as jobs:
        for index, (key, values) in enumerate(jobs, 1):
            for name, data in values.items():
                if name not in layers:
                    layers[name] = _derived_layer(model, name)
                layers[name]._write(key, data)
            progress(.80 + .19 * index / total, "Calculating terrain derivatives across the site")
    return layers


def build_tiled_raster_models(store, settings, progress, cancelled, cache_dir=None, *, resources=None):
    """Build exact-spacing whole-site rasters without allocating the site envelope."""
    workspace = TemporaryDirectory(prefix="wylas-raster-blocks-", dir=cache_dir)
    try:
        block_size = min(384, max(1, isqrt(settings.max_cells) - 4))
        coarse_name = "coarse-observed" if settings.interpolate_coarse else "coarse"
        layers = [_layout_layer(workspace, name, cell, store.bounds, block_size) for name, cell in (
            ("fine", settings.fine_resolution), ("intermediate", settings.intermediate_resolution),
            (coarse_name, settings.coarse_resolution)
        )]
        fine, intermediate, coarse = (layer for layer, _ in layers)
        counts = _derived_layer(intermediate, "observation-count")
        _rasterize_observations(store, layers, counts, progress, cancelled, resources)
        smoothed_coarse = _smoothed_coarse(coarse, settings, progress, cancelled, resources)
        smoothed = _resample_smoothed(fine, smoothed_coarse, progress, cancelled, resources)
        smoothed_coarse._delete()
        if settings.interpolate_coarse:
            observed = coarse
            coarse = _interpolated_coarse(observed, settings.max_model_interpolation, progress, cancelled, resources)
            observed._delete()
        derivatives = _derivatives(intermediate, counts, progress, cancelled, resources)
        counts._delete()
        _check(cancelled)
        return dict(fine=fine, intermediate=intermediate, coarse=coarse, smoothed=smoothed), derivatives
    except BaseException:
        workspace.cleanup()
        raise
