"""Windowed deliverables and previews for full-resolution tiled terrain grids."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geo_io import _axis_unit, _geodetic, _horizontal, _laspy, _tagged_output_crs, _vertical_axis, _vertical_unit
from terrain_contour_spacing import validate_min_contour_spacing
from terrain_engine import ExtractionCancelled
from terrain_products import (DEFAULT_RASTER_CONTOUR_MIN_VERTICES, _connected_paths, _contour_features, _eligible_contour_paths,
                              validate_min_contour_vertices, validate_min_island_area)


_CONTOUR_ROW_BATCH = 32_768
_MAX_CONTOUR_LEVELS = 10_000
_QUAD_OFFSETS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


def _check(cancelled):
    if cancelled():
        raise ExtractionCancelled("Terrain output cancelled.")


def _xyz(model, row, column, elevation):
    return np.column_stack((model.origin[0] + column * model.resolution,
                            model.origin[1] + row * model.resolution, elevation))


def raster_preview(model, values, limit=55_000):
    """Take a fixed-size, deterministic sample of the live grid cells."""
    if limit < 1:
        raise ValueError("Terrain preview point budget must be positive.")
    rng = np.random.default_rng(1234)
    ranks = np.empty(0)
    points = np.empty((0, 3))
    colors = np.empty(0)
    for row, column, block in model.iter_blocks():
        color = block if model is values else values.read(row, column, *block.shape)
        y, x = np.nonzero(np.isfinite(block) & np.isfinite(color))
        priority = rng.random(len(y))
        if len(ranks) == limit:
            keep = priority < ranks.max()
            y, x, priority = y[keep], x[keep], priority[keep]
        if not len(y):
            continue
        ranks = np.concatenate((ranks, priority))
        points = np.vstack((points, _xyz(model, row + y, column + x, block[y, x])))
        colors = np.concatenate((colors, color[y, x]))
        if len(ranks) > limit:
            keep = np.argpartition(ranks, limit - 1)[:limit]
            ranks, points, colors = ranks[keep], points[keep], colors[keep]
    return points, colors


def write_tiled_geotiff(path, model, frame, progress, cancelled):
    """Write the whole model at source resolution in north-up project coordinates."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    path = Path(path)
    rows, columns = model.shape
    origin = frame.from_metric([*model.origin, 0.])
    step = model.resolution / frame.horizontal_factor
    transform = from_origin(origin[0] - .5 * step, origin[1] + (rows - .5) * step, step, step)
    crs = frame.project_crs
    if (_axis_unit(_horizontal(crs)) != frame.horizontal_unit or not _geodetic(_horizontal(crs))
            or (_vertical_axis(crs) is not None and _vertical_unit(crs) != frame.vertical_unit)):
        crs = None
    _check(cancelled)
    with TemporaryDirectory(prefix=".wylas-grid-", dir=path.parent) as directory:
        target = Path(directory) / path.name
        with rasterio.open(target, "w", driver="GTiff", count=1, height=rows, width=columns, dtype="float64",
                           nodata=np.nan, transform=transform, crs=crs.to_wkt() if crs else None, compress="deflate",
                           tiled=True, blockxsize=256, blockysize=256, predictor=3, BIGTIFF="IF_SAFER") as output:
            for number, (row, column, block) in enumerate(model.iter_blocks(cancelled), 1):
                _check(cancelled)
                height, width = block.shape
                data = (block / frame.vertical_factor + origin[2])[::-1]
                output.write(data, 1, window=Window(column, rows - row - height, width, height))
                progress(.98 * number / max(model.block_count, 1), f"Writing raster tile {number:,}")
            output.update_tags(xy_units=frame.horizontal_unit, z_units=frame.vertical_unit)
        _check(cancelled)
        target.replace(path)
    progress(1., "Terrain GeoTIFF written")
    return dict(rows=rows, columns=columns, spacing=step)


def _output_blocks(model, frame, output_frame, cancelled):
    for row, column, block in model.iter_blocks(cancelled):
        _check(cancelled)
        y, x = np.nonzero(np.isfinite(block))
        if len(y):
            points = _xyz(model, row + y, column + x, block[y, x])
            positions = output_frame.to_output(frame.from_metric(points))
            if not np.isfinite(positions).all():
                raise ValueError("The selected output frame produced nonfinite terrain coordinates.")
            yield positions


def write_tiled_las(path, model, frame, progress, cancelled, *, output_frame=None):
    """Write ground cells in bounded batches with one quantization frame for the site."""
    path = Path(path)
    if path.suffix.casefold() not in {".las", ".laz"}:
        raise ValueError("Choose an output file with the .las or .laz extension.")
    output_frame = frame if output_frame is None else output_frame
    crs = _tagged_output_crs(output_frame)
    minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
    count = 0
    for number, positions in enumerate(_output_blocks(model, frame, output_frame, cancelled), 1):
        minimum = np.minimum(minimum, positions.min(axis=0))
        maximum = np.maximum(maximum, positions.max(axis=0))
        count += len(positions)
        progress(.45 * number / max(model.block_count, 1), f"Checking output coordinates in tile {number:,}")
    if not count:
        raise ValueError("The terrain model has no elevation cells to export.")
    laspy = _laspy()
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = minimum
    scale = 1e-8 if output_frame.output_units[0] == "degree" else .001
    header.scales = np.maximum(scale, (maximum - minimum) / (2 ** 31 - 2))
    if crs is not None:
        header.add_crs(crs)
    with TemporaryDirectory(prefix=".wylas-las-", dir=path.parent) as directory:
        target = Path(directory) / path.name
        with laspy.open(target, mode="w", header=header) as output:
            for number, positions in enumerate(_output_blocks(model, frame, output_frame, cancelled), 1):
                points = laspy.ScaleAwarePointRecord.zeros(len(positions), header=header)
                points.x, points.y, points.z = positions.T
                points.classification[:] = 2
                output.write_points(points)
                progress(.45 + .53 * number / max(model.block_count, 1), f"Writing terrain point tile {number:,}")
        _check(cancelled)
        target.replace(path)
    progress(1., "Terrain point cloud written")
    return dict(point_count=count, scale=header.scales.tolist())


def _contour_triangles(model, row, column, block):
    # The southwest vertex owns a quad, including quads spanning two tiles.
    height = min(block.shape[0], model.shape[0] - row - 1)
    width = min(block.shape[1], model.shape[1] - column - 1)
    if height <= 0 or width <= 0:
        return
    z = model.read(row, column, height + 1, width + 1)
    valid = np.isfinite(z)
    y, x = np.nonzero(valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:])
    for first in range(0, len(y), _CONTOUR_ROW_BATCH):
        stop = first + _CONTOUR_ROW_BATCH
        corners = np.column_stack((x[first:stop], y[first:stop]))[:, None, :] + _QUAD_OFFSETS
        xy = (corners + [column, row]) * model.resolution
        xyz = np.concatenate((xy, z[corners[:, :, 1], corners[:, :, 0]][:, :, None]), axis=2)
        yield np.concatenate((xyz[:, (0, 1, 2)], xyz[:, (0, 2, 3)]))


def _level_hits(triangles, step, datum, cancelled):
    elevation = triangles[:, :, 2]
    first = np.floor((elevation.min(axis=1) + datum) / step) + 1
    last = np.floor((elevation.max(axis=1) + datum) / step)
    lowest, highest = first.min(), last.max()
    if (not np.isfinite([lowest, highest]).all() or max(abs(lowest), abs(highest)) >= 2 ** 52
            or highest - lowest >= _MAX_CONTOUR_LEVELS):
        raise ValueError("The contour interval generates too many or unresolvable levels. Use a larger interval.")
    valid = first <= last
    triangles, first, last = triangles[valid], first[valid], last[valid]
    order = np.argsort(first, kind="stable")
    starts, stops = first[order], last[order]
    cursor = 0
    active = np.empty(0, dtype=np.intp)
    for level in range(int(lowest), int(highest) + 1):
        _check(cancelled)
        end = np.searchsorted(starts, level, side="right")
        active = np.concatenate((active[stops[active] >= level], np.arange(cursor, end)))
        cursor = end
        if not len(active):
            continue
        z = level * step - datum
        selected = triangles[order[active]]
        following = np.roll(selected, -1, axis=1)
        crosses = (selected[:, :, 2] < z) != (following[:, :, 2] < z)
        start, finish = selected[crosses], following[crosses]
        reverse = start[:, 2] > finish[:, 2]
        start[reverse], finish[reverse] = finish[reverse], start[reverse]
        fraction = (z - start[:, 2]) / (finish[:, 2] - start[:, 2])
        hits = start[:, :2] + fraction[:, None] * (finish[:, :2] - start[:, :2])
        yield level, hits.reshape(-1, 2, 2)


def tiled_model_contours(model, frame, interval, progress, cancelled, source, *,
                         min_vertices=DEFAULT_RASTER_CONTOUR_MIN_VERTICES, min_island_area_m2=0., min_spacing_m=0.):
    """Trace the model's raster-triangle contours and connect them across tiles."""
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Contour interval must be a positive distance.")
    min_vertices = validate_min_contour_vertices(min_vertices)
    min_island_area_m2 = validate_min_island_area(min_island_area_m2)
    min_spacing_m = validate_min_contour_spacing(min_spacing_m)
    step = interval * frame.vertical_factor
    datum = frame.origin_m[2]
    with TemporaryDirectory(prefix="wylas-contour-segments-", dir=model.cache_dir) as directory:
        folder = Path(directory)
        levels = set()
        for number, (row, column, block) in enumerate(model.iter_blocks(cancelled), 1):
            _check(cancelled)
            for triangles in _contour_triangles(model, row, column, block):
                for level, edges in _level_hits(triangles, step, datum, cancelled):
                    levels.add(level)
                    with (folder / str(level)).open("ab") as target:
                        edges.tofile(target)
            progress(.7 * number / max(model.block_count, 1), f"Tracing raster tile {number:,}")
        if levels and max(levels) - min(levels) >= _MAX_CONTOUR_LEVELS:
            raise ValueError("The contour interval generates too many levels. Use a larger interval.")

        def check_cancel():
            _check(cancelled)

        def traces():
            for number, level in enumerate(sorted(levels), 1):
                check_cancel()
                edges = np.fromfile(folder / str(level), dtype=np.float64).reshape(-1, 2, 2)
                z = level * step - datum
                paths = _connected_paths(edges, model.resolution * 1e-8)
                yield from _eligible_contour_paths(paths, model.origin, z, min_vertices, min_island_area_m2, check_cancel)
                progress(.7 + .24 * number / len(levels), f"Joining contour level {level * interval:,.3f}")
            if min_spacing_m > 0.:
                progress(.95, "Applying contour vertex spacing")

        return list(_contour_features(traces(), model, frame, source, min_spacing_m, check_cancel))
