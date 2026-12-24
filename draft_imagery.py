"""Managed raster references for plan drafting, with georeferenced previews."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
import os
import re
import subprocess

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp, MaskFlags, Resampling
from rasterio.errors import RasterioIOError
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window

from geo_io import CoordinateFrame, _axis_unit, _dataset_crs, _factor, _geodetic, _horizontal, _resolve_unit, inspect_dataset
from project_data import Dataset
from project_import import ImportCancelled, _prepare
from raster_registration import RasterAdjustment, RasterGrid, needs_xy_warp


IMAGERY_KIND = "Drafting imagery"
IMAGERY_SUFFIXES = {".tif", ".tiff", ".ecw"}
IMAGERY_FILTER = "Drafting imagery (*.tif *.tiff *.ecw)"


@dataclass
class ImagePreview:
    rgba: np.ndarray
    corners: np.ndarray


def _image_transform(source):
    if source.crs is None and source.transform == Affine.identity():
        return Affine(1, 0, 0, 0, -1, source.height)
    return source.transform


def _inspect_open_image(path, source):
    transform = _image_transform(source)
    corners = np.asarray([transform * point for point in ((0, 0), (source.width, 0), (0, source.height), (source.width, source.height))])
    dimensions = dict(width=source.width, height=source.height, band_count=source.count, driver=source.driver,
                      bounds=[[*corners.min(axis=0), 0], [*corners.max(axis=0), 0]],
                      pixel_grid=source.crs is None and source.transform == Affine.identity())
    return Dataset(path=Path(path), kind=IMAGERY_KIND, embedded_crs=source.crs.to_wkt() if source.crs else "",
                   coordinate_mode="project", metadata=dimensions)


def inspect_imagery(path):
    with rasterio.open(path) as source:
        return _inspect_open_image(path, source)


def prepare_survey_tiff(path, project, *, report=None, cancelled=None):
    """Stage a TIFF and distinguish photographic imagery from numeric terrain rasters."""
    def inspect(value):
        with rasterio.open(value) as source:
            colors = set(source.colorinterp)
            if ({ColorInterp.red, ColorInterp.green, ColorInterp.blue} <= colors
                    or ColorInterp.palette in colors or colors == {ColorInterp.gray, ColorInterp.alpha}):
                return _inspect_open_image(value, source), None
        return inspect_dataset(value, cancelled=cancelled), None

    return _prepare(path, project, "copy", inspect, report=report, cancelled=cancelled)[0]


def _converter():
    override = os.environ.get("WYLAS_GDAL_TRANSLATE")
    if override and Path(override).is_file():
        return Path(override), os.environ.copy()
    program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    installations = sorted(program_files.glob("QGIS *"), key=lambda path: tuple(map(int, re.findall(r"\d+", path.name))), reverse=True)
    for root in installations:
        executable = root / "bin" / "gdal_translate.exe"
        plugins = root / "apps" / "gdal" / "lib" / "gdalplugins"
        if executable.is_file() and any(plugins.glob("*ECW*.dll")):
            settings = os.environ.copy()
            settings.update(GDAL_DRIVER_PATH=str(plugins), GDAL_DATA=str(root / "apps" / "gdal" / "share" / "gdal"),
                            PROJ_DATA=str(root / "share" / "proj"), PATH=str(root / "bin") + os.pathsep + settings.get("PATH", ""))
            return executable, settings
    executable = which("gdal_translate")
    if executable:
        return Path(executable), os.environ.copy()
    raise ValueError("ECW requires a GDAL installation with an ECW decoder. Use the QGIS installation with ECW support or set WYLAS_GDAL_TRANSLATE to the decoder's gdal_translate executable.")


def _convert_ecw(source, output, cancelled):
    executable, environment = _converter()
    arguments = [str(executable), "-q", "-of", "GTiff", "-co", "TILED=YES", "-co", "COMPRESS=DEFLATE",
                 "-co", "BIGTIFF=IF_SAFER", str(source), str(output)]
    binary_paths = environment.get("PATH", "")
    environment["PATH"] = str(executable.parent) + os.pathsep + binary_paths
    with Popen(arguments, env=environment, stdout=PIPE, stderr=PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as task:
        while True:
            try:
                _, diagnostics = task.communicate(timeout=.20)
                break
            except TimeoutExpired:
                if cancelled and cancelled():
                    task.kill()
                    task.communicate()
                    raise ImportCancelled("Imagery import canceled.")
        if task.returncode or not output.is_file():
            reason = diagnostics.decode(errors="replace").strip() or "No GeoTIFF was produced."
            raise ValueError(f"The installed GDAL converter could not decode the ECW image. {reason}")


def prepare_imagery(path, project, *, report=None, cancelled=None):
    path = Path(path).resolve()
    if path.suffix.lower() not in IMAGERY_SUFFIXES:
        raise ValueError("Choose a TIFF or ECW image.")
    if path.suffix.lower() == ".ecw":
        try:
            inspect_imagery(path)
        except RasterioIOError:
            with TemporaryDirectory(prefix="wylas-ecw-", dir=project.path.parent) as temporary:
                tif = Path(temporary) / (path.stem + ".tif")
                if report:
                    report(0., f"Decoding {path.name} with GDAL")
                _convert_ecw(path, tif, cancelled)
                dataset, _ = _prepare(tif, project, "copy", lambda value: (inspect_imagery(value), None),
                                      report=report, cancelled=cancelled)
                dataset.metadata["decoded_ecw"] = str(path)
                return dataset
    return _prepare(path, project, "copy", lambda value: (inspect_imagery(value), None), report=report, cancelled=cancelled)[0]


def _display_indices(source):
    indices = [source.colorinterp.index(kind) + 1 for kind in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
               if kind in source.colorinterp]
    if len(indices) != 3:
        indices = [1, 2, 3] if source.count >= 3 and source.colorinterp[0] != ColorInterp.palette else [1]
    return indices


def _palette(source, indices):
    return len(indices) == 1 and source.colorinterp[indices[0] - 1] == ColorInterp.palette


def _rgb(source, indices, shape, nodata_mask, *, window=None, sampling=Resampling.cubic):
    if _palette(source, indices):
        sampling = Resampling.nearest
    bands = source.read(indices, window=window, out_shape=(len(indices), *shape), resampling=sampling)
    return _display_rgb(source, indices, bands, nodata_mask)


def _display_rgb(source, indices, bands, nodata_mask):
    palette = _palette(source, indices)
    if bands.dtype == np.uint8:
        values = bands
    else:
        values = []
        for band in bands:
            valid = band[(nodata_mask != 0) & np.isfinite(band)]
            low, high = np.percentile(valid, (2, 98)) if len(valid) else (0., 1.)
            normalized = np.nan_to_num((band - low) / max(high - low, 1e-8))
            values.append(np.clip(normalized * 255, 0, 255).astype(np.uint8))
        values = np.asarray(values)
    if len(indices) == 1:
        if palette:
            colors = source.colormap(indices[0])
            lut = np.zeros((max(colors.keys(), default=0) + 1, 3), dtype=np.uint8)
            for key, color in colors.items():
                lut[key] = color[:3]
            return lut[np.minimum(bands[0], len(lut) - 1)]
        values = np.repeat(values, 3, axis=0)
    return np.moveaxis(values, 0, -1)


def _project_raster(dataset, frame, resources):
    target = _horizontal(frame.project_crs)
    source_crs = _horizontal(_dataset_crs(dataset)) if dataset.coordinate_mode == "source" else None
    source = resources.enter_context(rasterio.open(dataset.path))
    # Reproject a genuinely different grid before fitting a Euclidean XY adjustment.
    if _geodetic(target) and _geodetic(source_crs) and not target.to_2d().equals(source_crs.to_2d(), ignore_axis_order=True):
        native_unit = _axis_unit(source_crs)
        input_unit = _resolve_unit(dataset.horizontal_unit, frame._source_metadata_unit(dataset, "horizontal"),
                                   frame.horizontal_unit, angular=source_crs.is_geographic)
        scale = dataset.coordinate_scales[0] * _factor(input_unit) / _factor(native_unit)
        transform = Affine.scale(scale) * _image_transform(source)
        source_wkt, target_wkt = source_crs.to_2d().to_wkt(), target.to_2d().to_wkt()
        corners = RasterGrid(transform, source.width, source.height).corners
        bounds = np.r_[corners.min(axis=0), corners.max(axis=0)]
        target_transform, width, height = calculate_default_transform(
            source_wkt, target_wkt, source.width, source.height, *bounds,
        )
        has_palette = ColorInterp.palette in source.colorinterp
        source = resources.enter_context(WarpedVRT(
            source, src_crs=source_wkt, src_transform=transform, crs=target_wkt,
            transform=target_transform, width=width, height=height,
            resampling=Resampling.nearest if has_palette else Resampling.cubic,
            add_alpha=source.nodata is None and ColorInterp.alpha not in source.colorinterp and not has_palette,
        ))
        # The virtual image is already in the target CRS and its native units.
        dataset = replace(dataset, crs=target.to_wkt(), horizontal_unit="auto", horizontal_scale=1.)
    return source, dataset


def _registration_geometry(frame, dataset, source, width, height, max_side=None):
    native = RasterGrid(_image_transform(source), source.width, source.height).corners
    corrected = frame.to_project_xy(native, dataset)
    recipes = tuple(adjustment["recipe"] for adjustment in dataset.registrations)
    if needs_xy_warp(recipes):
        original = frame.to_project_xy(native, replace(dataset, registrations=[]))
        grid = RasterGrid.from_corners(original, width, height)
        warp = RasterAdjustment(grid, recipes, frame.horizontal_factor, max_side)
        return warp.target, warp
    return RasterGrid.from_corners(corrected, width, height), None


def _alpha_max(dtype):
    dtype = np.dtype(dtype)
    return np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.


def _has_internal_mask(source):
    return any(MaskFlags.per_dataset in flags and MaskFlags.alpha not in flags for flags in source.mask_flag_enums)


def _imagery_coverage(source, *, window=None, shape=None):
    if ColorInterp.alpha in source.colorinterp:
        alpha_index = source.colorinterp.index(ColorInterp.alpha) + 1
        alpha = source.read(alpha_index, window=window, out_shape=shape, resampling=Resampling.nearest)
        coverage = np.clip(np.nan_to_num(alpha.astype(np.float32)) / _alpha_max(alpha.dtype), 0., 1.)
        if not _has_internal_mask(source) and source.nodata is None:
            return coverage
    else:
        coverage = None
    mask = source.dataset_mask(window=window, out_shape=shape, resampling=Resampling.nearest).astype(np.float32) / 255.
    return np.minimum(mask, coverage) if coverage is not None else mask


def _preview_rgba(rgb, coverage, corners):
    rgba = np.dstack((rgb, np.rint(coverage * 255).astype(np.uint8)))
    return ImagePreview(np.ascontiguousarray(rgba), corners)


def read_image_preview(dataset, project, max_side=2400):
    """Sample a bounded image and its registered corners in project XY."""
    frame = CoordinateFrame(project, project.primary or dataset)
    with ExitStack() as resources:
        source, dataset = _project_raster(dataset, frame, resources)
        ratio = min(1.0, float(max_side) / max(source.width, source.height))
        shape = (max(1, round(source.height * ratio)), max(1, round(source.width * ratio)))
        coverage = _imagery_coverage(source, shape=shape)
        indices = _display_indices(source)
        # Cubic decimation reads through strips a coarse preview skips with nearest sampling.
        skip_strips = (source.height >= 4 * shape[0] and source.block_shapes[indices[0] - 1][0] == 1
                       and not source.overviews(indices[0]))
        sampling = Resampling.nearest if skip_strips else Resampling.cubic
        rgb = _rgb(source, indices, shape, coverage, sampling=sampling)
        grid, warp = _registration_geometry(frame, dataset, source, shape[1], shape[0], max_side)
        if warp is None:
            return _preview_rgba(rgb, coverage, grid.corners)

        def preview_pixels(window):
            rows, columns = window.toslices()
            return np.moveaxis(rgb[rows, columns], -1, 0), coverage[rows, columns]

        rgba = np.empty((grid.height, grid.width, 4), dtype=np.uint8)
        for window in grid.windows():
            colors, alpha = warp.read(window, preview_pixels, 3, np.uint8)
            rows, columns = window.toslices()
            rgba[rows, columns, :3] = np.moveaxis(colors, 0, -1)
            rgba[rows, columns, 3] = np.rint(alpha * 255).astype(np.uint8)
        return ImagePreview(rgba, grid.corners)


def _detail_window(grid, bounds):
    low, high = bounds
    outline = grid.corners
    if np.any(outline.max(axis=0) <= low) or np.any(outline.min(axis=0) >= high):
        return None
    corners = np.array([[low[0], low[1]], [low[0], high[1]], [high[0], low[1]], [high[0], high[1]]])
    raster_xy = np.column_stack(~grid.transform * corners.T)
    # These and the project XY axes are the separating axes for the two parallelograms.
    lower = np.maximum(np.floor(raster_xy.min(axis=0)), 0)
    upper = np.minimum(np.ceil(raster_xy.max(axis=0)), [grid.width, grid.height])
    if np.any(upper <= lower):
        return None
    return Window(*map(int, lower), *map(int, upper - lower))


def _detail_grid(grid, window, max_side):
    ratio = min(1., max_side / max(window.width, window.height))
    width, height = (max(1, round(size * ratio)) for size in (window.width, window.height))
    transform = grid.transform * Affine.translation(window.col_off, window.row_off)
    transform *= Affine.scale(window.width / width, window.height / height)
    return RasterGrid(transform, width, height)


def _check_image_detail(cancelled):
    if cancelled and cancelled():
        raise ImportCancelled("Orthophoto detail canceled.")


def read_image_detail(dataset, project, bounds, *, max_side=2400, cancelled=lambda: False):
    """Read imagery for the requested project-XY extent without upsampling an overview."""
    _check_image_detail(cancelled)
    bounds = np.asarray(bounds, dtype=float).reshape(2, 2)
    if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]) or not 1 <= max_side <= 2**31 - 1:
        raise ValueError("Orthophoto detail requires a finite extent and positive image size.")
    frame = CoordinateFrame(project, project.primary or dataset)
    with ExitStack() as resources:
        source, dataset = _project_raster(dataset, frame, resources)
        grid, warp = _registration_geometry(frame, dataset, source, source.width, source.height)
        window = _detail_window(grid, bounds)
        if window is None:
            return None
        detail = _detail_grid(grid, window, int(max_side))
        shape = (detail.height, detail.width)
        indices = _display_indices(source)
        _check_image_detail(cancelled)
        if warp is None:
            coverage = _imagery_coverage(source, window=window, shape=shape)
            _check_image_detail(cancelled)
            if not coverage.any():
                return None
            rgb = _rgb(source, indices, shape, coverage, window=window)
        else:
            warp.target = detail
            dtype = np.dtype(source.dtypes[indices[0] - 1])
            bands = np.empty((len(indices), *shape), dtype=dtype)
            coverage = np.empty(shape, dtype=np.float32)

            def read_source(tile):
                _check_image_detail(cancelled)
                return source.read(indices, window=tile), _imagery_coverage(source, window=tile)

            nearest = _palette(source, indices)
            for tile in detail.windows():
                _check_image_detail(cancelled)
                values, weights = warp.read(tile, read_source, len(indices), dtype, nearest=nearest)
                rows, columns = tile.toslices()
                bands[:, rows, columns], coverage[rows, columns] = values, weights
            if not coverage.any():
                return None
            rgb = _display_rgb(source, indices, bands, coverage)
        _check_image_detail(cancelled)
        return _preview_rgba(rgb, coverage, detail.corners)


def write_adjusted_imagery(target, dataset, project, *, cancelled=lambda: False):
    """Export a new GeoTIFF using the dataset's saved project XY registration."""
    target = Path(target).resolve()
    if target == dataset.path.resolve():
        raise ValueError("Choose a different path for the adjusted GeoTIFF.")
    frame = CoordinateFrame(project, project.primary or dataset)
    project_grid = _horizontal(frame.project_crs)
    crs = project_grid.to_2d() if _geodetic(project_grid) else None
    factor = frame.horizontal_factor / crs.axis_info[0].unit_conversion_factor if crs is not None else 1.
    with TemporaryDirectory(prefix="wylas-adjusted-raster-", dir=target.parent) as temporary, ExitStack() as resources:
        resources.enter_context(rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True))
        source, normalized = _project_raster(dataset, frame, resources)
        grid, warp = _registration_geometry(frame, normalized, source, source.width, source.height)
        staged = Path(temporary) / target.name
        dtype = source.dtypes[0]
        fill = source.nodata if source.nodata is not None else 0
        palettes = [index for index, interp in enumerate(source.colorinterp, 1) if interp == ColorInterp.palette]
        alpha = next((index for index, interp in enumerate(source.colorinterp) if interp == ColorInterp.alpha), None)
        store_mask = alpha is None or _has_internal_mask(source)

        def read_source(window):
            mask = _imagery_coverage(source, window=window) if warp else source.dataset_mask(window=window)
            return source.read(window=window), mask

        with rasterio.open(staged, "w", driver="GTiff", width=grid.width, height=grid.height, count=source.count,
                           dtype=dtype, nodata=source.nodata, crs=crs.to_wkt() if crs else None,
                           transform=Affine.scale(factor) * grid.transform, tiled=True, blockxsize=256, blockysize=256,
                           compress="deflate", BIGTIFF="IF_SAFER") as output:
            output.colorinterp = source.colorinterp
            output.descriptions = source.descriptions
            output.units = source.units
            output.scales = source.scales
            output.offsets = source.offsets
            for index in palettes:
                output.write_colormap(index, source.colormap(index))
            for window in grid.windows():
                if cancelled():
                    raise ImportCancelled("Adjusted imagery export canceled.")
                if warp is None:
                    pixels, mask = read_source(window)
                else:
                    pixels, coverage = warp.read(window, read_source, source.count, dtype, fill=fill, nearest=bool(palettes))
                    if alpha is not None:
                        values = coverage * _alpha_max(dtype)
                        pixels[alpha] = np.rint(values) if np.issubdtype(np.dtype(dtype), np.integer) else values
                    else:
                        mask = np.rint(coverage * 255).astype(np.uint8)
                output.write(pixels, window=window)
                if store_mask and (warp is None or alpha is None):
                    output.write_mask(mask, window=window)
        if cancelled():
            raise ImportCancelled("Adjusted imagery export canceled.")
        staged.replace(target)
    return target
