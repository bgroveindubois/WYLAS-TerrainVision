"""Recover measured ground for a painted terrain repair without writing the source cloud."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from processing import TileStore, _in_bounds, _metric_source_chunks
from site_profile_classification import TinElevationSampler
from site_profile_export import SiteProfileSettings, _build_classification_tiles, _cancel, _source_stamps, _tin_path
from terrain_brush import brush_mask
from terrain_ground_cleanup import cleanup_ground
from tool_settings import project_setting
from topo_tin import TinMesh


_READ_ROWS = 65_536
_XYZ = np.dtype("<f8")


@dataclass(frozen=True)
class TerrainSourceRecovery:
    xyz: np.ndarray
    observed_count: int
    classified_count: int
    cloth_count: int
    used_saved_class7: bool = False

    @property
    def retained_count(self):
        return len(self.xyz)


def _metric_blocks(path, cancelled):
    with Path(path).open("rb") as source:
        while True:
            _cancel(cancelled)
            points = np.fromfile(source, dtype=_XYZ, count=_READ_ROWS * 3)
            if not len(points):
                break
            if len(points) % 3:
                raise ValueError("The saved Class 7 source ends with an incomplete measured point.")
            yield points.reshape(-1, 3)


def _retain(points, footprint, cancelled):
    return points[brush_mask(points[:, :2], footprint, check_cancel=lambda: _cancel(cancelled))]


def _result(parts, observed, classified, cloth=0, *, used_saved_class7=False):
    xyz = np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.float64)
    return TerrainSourceRecovery(xyz, observed, classified, cloth, used_saved_class7)


def _check_memory(estimated, resources):
    if resources is not None and estimated > resources.memory_bytes:
        raise ValueError("Ground recovery exceeds the terrain RAM limit. Use a smaller brush or increase the terrain RAM limit.")


def _fit_local_double_grid(sources, frame, footprint, options, scratch, progress, cancelled, resources):
    profile = options.profile or SiteProfileSettings()
    profile.validate()
    distance = options.classify_distance_m
    if not np.isfinite(distance) or distance <= 0.:
        raise ValueError("Double Grid recovery needs a positive vertical distance to the fitted TIN.")
    zones = np.asarray(footprint.bounds)
    # Fit on the usual project-axis tile grid with context outside the brush.
    # Rounding out to complete tile cores avoids shortening their profiles
    # at the brush edge. Keep the configured tile and section overlap.
    halo = max(profile.overlap_m, profile.thickness_m, profile.interval_m)
    extent = np.r_[np.floor(zones[:2] / profile.tile_size_m) * profile.tile_size_m - halo,
                   np.ceil(zones[2:] / profile.tile_size_m) * profile.tile_size_m + halo]
    point_limit = project_setting(frame.settings, "tile_point_limit")
    if resources is not None:
        _check_memory(64 * 1024**2, resources)
        point_limit = min(point_limit, resources.memory_bytes // 256)
    store = TileStore(scratch, profile.tile_size_m, max_points=point_limit)
    store.load(sources, frame, progress, cancelled, aoi=extent)
    meshed = _build_classification_tiles(store, scratch, profile, progress, cancelled, resources=resources)
    # A painted boundary lying on the next tile includes measured points
    # assigned to that tile. The final mask still clips exactly to the brush.
    visible_keys = sorted(meshed & store.keys_in_windows((zones + [-1e-8, -1e-8, 1e-8, 1e-8],)))
    parts, count = [], 0
    for index, key in enumerate(visible_keys, start=1):
        _cancel(cancelled)
        progress(.80 + .19 * (index - 1) / len(visible_keys), f"Checking recovered ground · tile {index} of {len(visible_keys)}")
        path = _tin_path(scratch, key)
        sampler_bytes = 48 * path.stat().st_size
        _check_memory(sampler_bytes + count * 96, resources)
        with np.load(path, allow_pickle=False) as asset:
            origin = asset["origin"]
            sampler = TinElevationSampler(TinMesh(asset["vertices"], asset["triangles"]))
        for block in _metric_blocks(store.filename(key), cancelled):
            measured = _retain(block, footprint, cancelled)
            if not len(measured):
                continue
            local = measured - origin
            elevation = sampler.elevations(local[:, :2], cancelled=cancelled)
            points = measured[np.abs(local[:, 2] - elevation) <= distance + 1e-9]
            if len(points):
                count += len(points)
                _check_memory(sampler_bytes + count * 96, resources)
                parts.append(points)
    return _result(parts, store.count, count)


def _collect_cloth_input(sources, frame, cached_path, extent, path, progress, cancelled, resources):
    count = 0
    with path.open("wb") as output:
        if sources:
            for index, dataset in enumerate(sources):
                total = max(1, int(dataset.metadata.get("point_count") or 0))
                read = 0
                for observed, points in _metric_source_chunks(dataset, frame, extent, cancelled):
                    read += observed
                    count += len(points)
                    _check_memory(count * 128, resources)
                    points.astype(_XYZ, copy=False).tofile(output)
                    fraction = (index + min(1., read / total)) / len(sources)
                    progress(.03 + .32 * fraction, f"Reading original ground observations · {count:,} local")
        else:
            total = max(1, cached_path.stat().st_size // (_XYZ.itemsize * 3))
            read = 0
            for block in _metric_blocks(cached_path, cancelled):
                points = block[_in_bounds(block, extent)]
                count += len(points)
                read += len(block)
                _check_memory(count * 128, resources)
                points.tofile(output)
                progress(.03 + .32 * min(1., read / total), f"Reading saved Class 7 · {count:,} local")
    return count


def _refilter_local_cloth(sources, frame, footprint, options, scratch, progress, cancelled, resources, cached_path):
    if (not np.isfinite([options.cloth_resolution_m, options.cloth_threshold_m]).all()
            or min(options.cloth_resolution_m, options.cloth_threshold_m) <= 0.):
        raise ValueError("Cloth resolution and ground error threshold must be positive distances.")
    halo = max(3. * options.cloth_resolution_m, 4. * options.cloth_threshold_m)
    extent = np.asarray(footprint.bounds) + [-halo, -halo, halo, halo]
    path = scratch / "cloth-observations.xyz64"
    count = _collect_cloth_input(sources, frame, cached_path, extent, path, progress, cancelled, resources)
    if not count:
        return _result([], 0, 0, used_saved_class7=not bool(sources))

    def notify(message):
        stage = .71 if message.startswith("Statistical") else .39
        if sources:
            message = message.replace("class 7 points", "local original returns")
        progress(stage, message)

    points = np.memmap(path, mode="r", dtype=_XYZ, shape=(count, 3))
    with points.base:
        cleaned = cleanup_ground(points, cloth_resolution=options.cloth_resolution_m,
                                 cloth_iterations=options.cloth_iterations, cloth_threshold=options.cloth_threshold_m,
                                 cloth_slope=options.cloth_slope, sor_neighbors=options.sor_neighbors,
                                 sor_sigma=options.sor_sigma, csf_meters_per_unit=frame.horizontal_factor,
                                 check_cancel=lambda: _cancel(cancelled), notify=notify, scratch=scratch,
                                 resources=resources)
        progress(.9, "Keeping measured ground inside the painted area")
        _check_memory(points.nbytes + len(cleaned.indices) * 96, resources)
        measured = _retain(points[cleaned.indices], footprint, cancelled)
    return _result([measured], count, cleaned.output_count, cleaned.cloth_count,
                   used_saved_class7=not bool(sources))


def recover_source_ground(sources, frame, footprint, options, folder, *, progress, cancelled,
                          resources=None, fallback_class7_path=None):
    """Fit or reclassify local original observations and return only painted metric XYZ.

    A saved Class 7 file can support the cloth filter when the original source
    is unavailable. The filter can recover previously rejected Class 7 rows
    from that file. An alternate Double Grid fit always uses original returns.
    """
    _cancel(cancelled)
    if options.mode not in {"double-grid", "cloth"}:
        raise ValueError("Choose Double Grid or Cloth for original-ground recovery.")
    if footprint.is_empty:
        return _result([], 0, 0)
    if not np.isfinite(footprint.bounds).all() or not footprint.is_valid:
        raise ValueError("The painted terrain area is invalid.")
    originals = tuple(replace(item, classification="all") for item in sources)
    cached = Path(fallback_class7_path) if fallback_class7_path else None
    if any(item.kind not in {"LAS", "LAZ"} or item.missing for item in originals):
        raise ValueError("Locate the associated original LAS or LAZ before recovering painted terrain.")
    if not originals and (options.mode == "double-grid" or cached is None or not cached.is_file()):
        raise ValueError("Locate the associated original LAS or LAZ before recovering painted terrain.")
    if not originals and cached.stat().st_size % (3 * _XYZ.itemsize):
        raise ValueError("The saved Class 7 source ends with an incomplete measured point.")
    stamps = _source_stamps(originals)
    Path(folder).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="wylas-painted-ground-", dir=folder) as working:
        scratch = Path(working)
        if options.mode == "double-grid":
            result = _fit_local_double_grid(originals, frame, footprint, options, scratch, progress, cancelled, resources)
        else:
            result = _refilter_local_cloth(originals, frame, footprint, options, scratch, progress, cancelled, resources, cached)
    _cancel(cancelled)
    if _source_stamps(originals) != stamps:
        raise ValueError("An original cloud changed during painted-ground recovery. Apply the brush again.")
    progress(1., f"Recovered {result.retained_count:,} measured ground returns")
    return result
