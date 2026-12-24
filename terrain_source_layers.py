"""Durable, exportable layers produced by the staged terrain build."""

from dataclasses import replace
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from project_data import Dataset, Project
from terrain_engine import ExtractionCancelled


_CHUNK = 250_000
_STAGE = "terrain_stage"
_KINDS = {"points": "Terrain points", "paths": "Terrain paths", "polygons": "Terrain polygons"}
_BIT_COUNTS = np.asarray([int(number).bit_count() for number in range(256)], dtype=np.uint8)
TERRAIN_NORMAL_FIELDS = ("Dip_deg", "Dip_direction_deg")
TERRAIN_NORMAL_VECTOR_FIELDS = ("Normal_X", "Normal_Y", "Normal_Z")


def terrain_stage(dataset):
    return dataset.metadata.get(_STAGE, {})


def linked_terrain_stage(project, dataset):
    """Resolve a final contour source to the selected TIN revision."""
    entry = terrain_stage(dataset)
    key = entry.get("tin_id")
    if key:
        model = next((item for item in project.tins if item.id == key and not item.missing), None)
        if model is not None:
            metadata = {**dataset.metadata, "feature_count": model.contour_count, _STAGE: {**entry, "tin_asset": True}}
            return replace(dataset, path=model.path, metadata=metadata)
    return dataset


def _check(cancelled):
    if cancelled():
        raise ExtractionCancelled("Terrain source operation cancelled.")


class GroundRows:
    """Map original LAS record indexes to an immutable CSF selection bitmap."""

    def __init__(self, dataset, point_count=None):
        entry = terrain_stage(dataset)
        stat = dataset.path.stat()
        self.count = int(entry["original_count"])
        self.selected_count = int(dataset.metadata["point_count"])
        if ((point_count is not None and point_count != self.count)
                or (stat.st_size, stat.st_mtime_ns) != tuple(entry["source_stamp"])):
            raise ValueError("The original cloud has changed. Rebuild this CSF ground selection.")
        self.bits = np.load(entry["mask_path"], mmap_mode="r", allow_pickle=False)
        if self.bits.dtype != np.uint8 or self.bits.shape != ((self.count + 7) // 8,):
            raise ValueError("This CSF ground selection does not match the original cloud.")

    def rows(self, indexes):
        indexes = np.asarray(indexes)
        return ((self.bits[indexes // 8] >> (indexes % 8)) & 1).astype(bool)

    def window(self, start, stop):
        offset = start % 8
        return np.unpackbits(self.bits[start // 8:(stop + 7) // 8], bitorder="little")[offset:offset + stop - start].view(bool)

    def overview(self, limit, cancelled):
        ranks = np.linspace(0, self.selected_count - 1, min(self.selected_count, limit), dtype=np.int64)
        samples, consumed, head = [], 0, 0
        for start in range(0, self.count, _CHUNK):
            _check(cancelled)
            selected = self.window(start, min(self.count, start + _CHUNK))
            end_rank = consumed + np.count_nonzero(selected)
            stop = np.searchsorted(ranks, end_rank)
            if stop > head:
                samples.append(start + np.flatnonzero(selected)[ranks[head:stop] - consumed])
            head, consumed = stop, end_rank
            if head == len(ranks):
                break
        return np.concatenate(samples) if samples else np.empty(0, dtype=np.intp)


def ground_rows(dataset, point_count=None):
    return GroundRows(dataset, point_count) if terrain_stage(dataset).get("kind") == "ground" else None


def stage_ground_layer(folder, source, name, source_rows, *, bounds=None, group="", cancelled=lambda: False):
    """Record CSF membership without copying LAS XYZ, attributes or classifications."""
    rows = np.asarray(source_rows)
    count = int(source.metadata.get("point_count", 0))
    if count <= 0:
        from geo_io import _laspy

        with _laspy().open(source.path, read_evlrs=False) as reader:
            count = int(reader.header.point_count)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or rows.min() < 0 or rows.max() >= count):
        raise ValueError("CSF ground indexes must be valid original cloud record numbers.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    path = folder / f"{identifier}.ground.npy"
    selected = np.zeros((count + 7) // 8, dtype=np.uint8)
    for start in range(0, len(rows), _CHUNK):
        _check(cancelled)
        part = rows[start:start + _CHUNK]
        np.bitwise_or.at(selected, part // 8, (1 << (part % 8)).astype(np.uint8))
    ground_count = sum(int(_BIT_COUNTS[selected[start:start + _CHUNK]].sum())
        for start in range(0, len(selected), _CHUNK))
    stat = source.path.stat()
    recorded = (source.metadata.get("size_bytes"), source.metadata.get("modified_ns"))
    if all(value is not None for value in recorded) and recorded != (stat.st_size, stat.st_mtime_ns):
        raise ValueError("The original cloud changed during terrain processing. Reload the source and rebuild.")
    with TemporaryDirectory(prefix=".ground-", dir=folder) as temp:
        pending = Path(temp) / path.name
        np.save(pending, selected, allow_pickle=False)
        _check(cancelled)
        pending.replace(path)
    metadata = {**source.metadata, "point_count": ground_count, _STAGE: dict(kind="ground", source_id=source.id,
                mask_path=str(path.resolve()), original_count=count, source_stamp=[stat.st_size, stat.st_mtime_ns],
                virtual_class=7)}
    if bounds is not None:
        metadata["bounds"] = np.asarray(bounds, dtype=float).tolist()
    return replace(source, id=identifier, name=name, group=group, metadata=metadata, visible=True,
                   role="secondary", classification="all", storage="reference", copied_files=[])


def _polygon_transform(geometry, frame, *, output=False):
    import shapely

    def apply(xy):
        xyz = np.column_stack((xy, np.zeros(len(xy))))
        return (frame.to_output(xyz) if output else frame.from_metric(xyz))[:, :2]

    return shapely.transform(geometry, apply)


def stage_terrain_layer(folder, name, values, frame, *, kind="points", visible=False, grid=None,
                        point_scalars=None, cancelled=lambda: False):
    """Stage a generated terrain point grid, contour paths or gap polygons in project coordinates."""
    if kind not in _KINDS:
        raise ValueError("Choose a terrain point, path, or polygon layer.")
    entry = {"kind": kind}
    scalars = {} if point_scalars is None else point_scalars
    if scalars:
        if kind != "points":
            raise ValueError("Scalar fields require a terrain point layer.")
        entry["scalar_fields"] = list(scalars)
    if grid is not None:
        origin = np.asarray(grid["origin_m"], dtype=float)
        spacing = float(grid["cell_m"])
        if kind != "points" or origin.shape != (2,) or not np.isfinite([*origin, spacing]).all() or spacing <= 0:
            raise ValueError("A terrain raster needs a positive cell size and finite metric XY corner.")
        entry["grid"] = dict(cell_m=spacing, origin_m=origin.tolist(), frame_origin_xyz=frame.origin_xyz.tolist(),
                             crs=frame.project_crs.to_wkt() if frame.project_crs else "",
                             horizontal_unit=frame.horizontal_unit, vertical_unit=frame.vertical_unit)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    path = folder / f"{identifier}.{'npy' if kind == 'points' else 'npz'}"
    with TemporaryDirectory(prefix=".terrain-stage-", dir=folder) as temp:
        pending = Path(temp) / path.name
        bounds, count = _write_terrain_layer(pending, values, frame, kind, tuple(scalars.values()), cancelled)
        _check(cancelled)
        pending.replace(path)
    return Dataset(path, name=name, id=identifier, kind=_KINDS[kind], visible=visible, coordinate_mode="project",
                   horizontal_unit=frame.horizontal_unit, vertical_unit=frame.vertical_unit,
                   metadata={"point_count" if kind == "points" else "feature_count": count,
                             "bounds": bounds, _STAGE: entry})


def stage_terrain_normal_layer(folder, name, xyz_m, frame, dip_deg, direction_deg, *, normals=None, parent_source_ids=(),
                               visible=False, cancelled=lambda: False):
    """Save an original-order point cloud with dip and compass dip direction in degrees."""
    scalars = dict(zip(TERRAIN_NORMAL_FIELDS, (dip_deg, direction_deg), strict=True))
    if normals is not None:
        vectors = np.asarray(normals)
        if vectors.ndim != 2 or vectors.shape[1] != 3:
            raise ValueError("Terrain normal vectors require three components per point.")
        scalars.update(zip(TERRAIN_NORMAL_VECTOR_FIELDS, vectors.T, strict=True))
    layer = stage_terrain_layer(folder, name, xyz_m, frame, visible=visible, point_scalars=scalars,
                                cancelled=cancelled)
    if parent_source_ids:
        terrain_stage(layer)["parent_source_ids"] = list(dict.fromkeys(parent_source_ids))
    return layer


def _write_terrain_layer(path, values, frame, kind, scalar_values, cancelled):
    bounds, count = None, 0
    if kind == "points":
        metric = np.asarray(values, dtype=float).reshape(-1, 3)
        count = len(metric)
        scalars = tuple(np.asarray(values) for values in scalar_values)
        if any(values.ndim != 1 or len(values) != count or values.dtype.kind not in "fiu" for values in scalars):
            raise ValueError("Each terrain scalar field needs one numeric value per point.")
        shape = (count, 3 + len(scalars))
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        if count:
            points = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)
            try:
                for first in range(0, count, _CHUNK):
                    _check(cancelled)
                    xyz = frame.from_metric(metric[first:first + _CHUNK])
                    rows = slice(first, first + len(xyz))
                    points[rows, :3] = xyz
                    if scalars and not np.isfinite(xyz).all():
                        raise ValueError("Terrain point scalar fields require finite project XYZ coordinates.")
                    for column, values in enumerate(scalars, start=3):
                        block = values[rows]
                        if np.isinf(block).any():
                            raise ValueError("Terrain scalar fields can contain finite values or NaN.")
                        points[rows, column] = block
                    low, high = np.minimum(low, xyz.min(axis=0)), np.maximum(high, xyz.max(axis=0))
                points.flush()
            finally:
                points._mmap.close()
            bounds = [low.tolist(), high.tolist()]
        else:
            np.save(path, np.empty(shape), allow_pickle=False)
    elif kind == "paths":
        parts = [frame.from_metric(np.asarray(part, dtype=float).reshape(-1, 3)) for part in values if len(part)]
        count = len(parts)
        points = np.concatenate(parts) if parts else np.empty((0, 3))
        if len(points):
            bounds = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
        np.savez_compressed(path, points=points, starts=np.r_[0, np.cumsum([len(part) for part in parts], dtype=np.intp)])
    else:
        import shapely

        geometry = _polygon_transform(values, frame)
        parts = [part for part in shapely.get_parts(geometry) if part.geom_type == "Polygon" and not part.is_empty]
        geometry = shapely.MultiPolygon(parts)
        count = len(parts)
        if count:
            a, b, c, d = geometry.bounds
            bounds = [[a, b, frame.origin_xyz[2]], [c, d, frame.origin_xyz[2]]]
        np.savez_compressed(path, geometry=np.frombuffer(geometry.wkb, dtype=np.uint8))
    return bounds, count


def read_terrain_stage_points(dataset, frame, *, limit=None):
    """Read a generated point stage as metric XYZ for TIN rebuilding or preview."""
    if terrain_stage(dataset).get("kind") != "points":
        raise ValueError("Select a generated terrain point layer.")
    points = np.load(dataset.path, mmap_mode="r", allow_pickle=False)
    try:
        if limit and len(points) > limit:
            return frame.project_to_metric(points[np.linspace(0, len(points) - 1, limit, dtype=np.intp), :3])
        return frame.project_to_metric(points[:, :3])
    finally:
        if hasattr(points, "_mmap"):
            points._mmap.close()


def read_terrain_normal_fields(dataset, *, limit=None, include_vectors=False):
    """Read normal attributes in the same order as the XYZ rows."""
    fields = tuple(terrain_stage(dataset).get("scalar_fields", ()))
    if fields not in (TERRAIN_NORMAL_FIELDS, TERRAIN_NORMAL_FIELDS + TERRAIN_NORMAL_VECTOR_FIELDS):
        raise ValueError("Select a terrain point layer with computed normals.")
    columns = slice(3, 3 + (len(fields) if include_vectors else len(TERRAIN_NORMAL_FIELDS)))
    points = np.load(dataset.path, mmap_mode="r", allow_pickle=False)
    try:
        if limit and len(points) > limit:
            return points[np.linspace(0, len(points) - 1, limit, dtype=np.intp), columns]
        return points[:, columns].copy()
    finally:
        points._mmap.close()


def _read_geometry(dataset):
    import shapely

    with np.load(dataset.path, allow_pickle=False) as source:
        return shapely.from_wkb(source["geometry"].tobytes())


def terrain_stage_preview(dataset, frame, limit=100_000):
    """Return project XYZ points or vector paths for the existing viewport."""
    kind = terrain_stage(dataset).get("kind")
    if kind == "points":
        return frame.from_metric(read_terrain_stage_points(dataset, frame, limit=limit))
    if kind == "polygons":
        from geo_io import _shapely_parts

        paths = list(_shapely_parts(_read_geometry(dataset)))
        for path in paths:
            path[:, 2] = frame.origin_xyz[2]
        return paths
    with np.load(dataset.path, allow_pickle=False) as source:
        if terrain_stage(dataset).get("tin_asset"):
            points, starts = source["contours"], source["contour_offsets"]
        else:
            points, starts = source["points"], source["starts"]
        return [points[a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]


def persist_terrain_stage_assets(datasets, target):
    """Copy staged files into the project, and follow relocated original sources."""
    folder = target.with_name(f"{target.stem}_data") / "terrain_layers"
    sources = {dataset.id: dataset for dataset in datasets}
    result, created = [], []
    try:
        for dataset in datasets:
            entry = terrain_stage(dataset)
            if not entry:
                result.append(dataset)
                continue
            mask = entry.get("mask_path")
            original_asset = Path(mask) if mask else dataset.path
            stored = folder / original_asset.name
            if stored != original_asset and original_asset.is_file() and not stored.exists():
                folder.mkdir(parents=True, exist_ok=True)
                temporary = stored.with_name(f".{uuid4().hex}.tmp")
                try:
                    copy2(original_asset, temporary)
                    temporary.replace(stored)
                    created.append(stored)
                finally:
                    temporary.unlink(missing_ok=True)
            persisted = stored if stored.is_file() else original_asset
            if mask:
                parent = sources.get(entry["source_id"])
                result.append(replace(dataset, path=parent.path if parent is not None else dataset.path,
                                      metadata={**dataset.metadata, _STAGE: {**entry, "mask_path": str(persisted)}}))
            else:
                result.append(replace(dataset, path=persisted))
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return result, created


def terrain_stage_export_filters(dataset):
    stage = terrain_stage(dataset)
    kind = stage.get("kind")
    if kind == "ground":
        return "LAS (*.las);;LAZ (*.laz)"
    if kind == "points":
        if stage.get("scalar_fields"):
            return "CSV (*.csv);;LAS (*.las);;LAZ (*.laz)"
        formats = "CSV (*.csv);;LAS (*.las);;LAZ (*.laz);;DXF (*.dxf)"
        return "GeoTIFF (*.tif);;" + formats if stage.get("grid") else formats
    return "GeoPackage (*.gpkg);;DXF (*.dxf)"


def _write_ground(dataset, target, progress, cancelled):
    from geo_io import _laspy

    laspy = _laspy()
    with laspy.open(dataset.path) as reader:
        chosen = GroundRows(dataset, reader.header.point_count)
        written, first = 0, 0
        with laspy.open(target, mode="w", header=reader.header) as output:
            for block in reader.chunk_iterator(_CHUNK):
                _check(cancelled)
                flag = chosen.window(first, first + len(block))
                if flag.any():
                    output.write_points(block[flag])
                    written += int(flag.sum())
                first += len(block)
                progress(.99 * first / max(chosen.count, 1), "Writing selected original LAS records")
            if reader.evlrs:
                output.write_evlrs(reader.evlrs)
    if written != chosen.selected_count:
        raise ValueError("The CSF mask does not match the saved ground count.")
    return written


def _write_las_points(path, points, frame, progress, cancelled, scalar_fields=()):
    from geo_io import _laspy, _tagged_output_crs

    laspy = _laspy()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for first in range(0, len(points), _CHUNK):
        _check(cancelled)
        xyz = frame.to_output(points[first:first + _CHUNK, :3])
        if not np.isfinite(xyz).all():
            raise ValueError("The selected export frame produced nonfinite terrain coordinates.")
        low, high = np.minimum(low, xyz.min(axis=0)), np.maximum(high, xyz.max(axis=0))
    header = laspy.LasHeader(point_format=6, version="1.4")
    if len(points):
        header.offsets = low
        xy_scale = .00000001 if frame.output_units[0] == "degree" else .001
        header.scales = np.maximum([xy_scale, xy_scale, .001], (high - low) / (2 ** 31 - 2))
    if crs := _tagged_output_crs(frame):
        header.add_crs(crs)
    if scalar_fields:
        header.add_extra_dims([laspy.ExtraBytesParams(name=name, type=np.float64) for name in scalar_fields])
    with laspy.open(path, mode="w", header=header) as output:
        for first in range(0, len(points), _CHUNK):
            _check(cancelled)
            rows = points[first:first + _CHUNK]
            xyz = frame.to_output(rows[:, :3])
            block = laspy.ScaleAwarePointRecord.zeros(len(xyz), header=header)
            block.x, block.y, block.z = xyz.T
            block.classification[:] = 2
            for column, name in enumerate(scalar_fields, start=3):
                block[name] = rows[:, column]
            output.write_points(block)
            progress(.99 * min(len(points), first + _CHUNK) / max(1, len(points)), "Writing terrain point cells")


def _dxf_stage(dataset, frame):
    import ezdxf

    from geo_io import DXF_UNIT_NAMES

    doc = ezdxf.new("R2010")
    doc.units = next((code for code, unit in DXF_UNIT_NAMES.items() if unit == frame.output_units[0]), 0)
    doc.layers.new(dataset.name)
    return doc, {"layer": dataset.name}


def _write_stage_grid(path, points, grid, progress, cancelled, resources):
    """Rehydrate only occupied tiles of the exact raster saved for this stage."""
    from geo_io import CoordinateFrame
    from terrain_raster_products import write_tiled_geotiff
    from terrain_raster_tiles import TiledRaster, _block_groups

    if not len(points):
        raise ValueError("This stage has no raster cells to export.")
    frame = CoordinateFrame(Project(settings=dict(project_crs=grid["crs"] or "local",
                                                  horizontal_unit=grid["horizontal_unit"],
                                                  vertical_unit=grid["vertical_unit"])))
    frame.origin_xyz = np.asarray(grid["frame_origin_xyz"], dtype=float)
    origin, cell = np.asarray(grid["origin_m"], dtype=float), float(grid["cell_m"])

    def cells(block):
        metric = frame.project_to_metric(block)
        position = (metric[:, :2] - origin) / cell
        # Serialized absolute XYZ may round at grid divisions. Move values by
        # at most the working- and project-coordinate precision at each row.
        xy = np.maximum(np.maximum(np.abs(block[:, :2]), np.abs(frame.origin_xyz[:2])), 1.)
        fuzz = 8. * np.spacing(np.maximum(np.abs(position), 1.))
        fuzz += 2. * np.spacing(xy) * (frame.horizontal_factor / cell)
        if not np.isfinite(position).all() or np.abs(position).max() >= 2. ** 51:
            raise ValueError("Stored terrain cells exceed the precision of this raster grid.")
        return np.floor(position + fuzz).astype(np.int64), metric[:, 2]

    maximum = np.iinfo(np.int64).max
    minimum, upper = np.full(2, maximum, dtype=np.int64), np.full(2, -maximum, dtype=np.int64)
    for start in range(0, len(points), _CHUNK):
        _check(cancelled)
        indexes, _ = cells(points[start:start + _CHUNK])
        minimum = np.minimum(minimum, indexes.min(axis=0))
        upper = np.maximum(upper, indexes.max(axis=0))
    columns, rows = map(int, upper - minimum + 1)
    block_size = 256
    tile_count = ((columns + block_size - 1) // block_size) * ((rows + block_size - 1) // block_size)
    index_budget = min(512 * 1024**2, resources.memory_bytes // 4) if resources else 512 * 1024**2
    if max(rows, columns) > 2**31 - 1 or tile_count * 16 > index_budget:
        raise ValueError("The raster tile index exceeds the safe size for this cell spacing and extent. Use an XYZ export.")

    workspace = TemporaryDirectory(prefix=".wylas-grid-tiles-", dir=path.parent)
    with workspace:
        # TiledRaster records a southwest center while the build records the
        # southwest grid division from which its binned cells were selected.
        southwest = origin + (minimum + .5) * cell
        raster = TiledRaster(workspace, "stage", cell, southwest, (rows, columns), block_size)
        for start in range(0, len(points), _CHUNK):
            _check(cancelled)
            indexes, elevation = cells(points[start:start + _CHUNK])
            indexes -= minimum
            blocks = indexes // block_size
            for block, selected in _block_groups(raster, blocks):
                _check(cancelled)
                column, row = (indexes[selected] - block * block_size).T
                key = int(block[1]), int(block[0])
                tile = raster._update(key, np.nan, np.float64)
                try:
                    np.fmin.at(tile, (row, column), elevation[selected])
                finally:
                    tile._mmap.close()
            progress(.55 * min(len(points), start + _CHUNK) / len(points), "Preparing occupied terrain tiles")
        write_tiled_geotiff(path, raster, frame, lambda portion, text: progress(.55 + .44 * portion, text), cancelled)


def export_terrain_stage(dataset, target, frame, progress, cancelled, *, resources=None):
    """Write an atomic stage export without changing source records or project layers."""
    from geo_io import _tagged_output_crs

    path = Path(target).resolve()
    entry = terrain_stage(dataset)
    kind = entry.get("kind")
    suffix = path.suffix.casefold()
    scalar_fields = entry.get("scalar_fields", ())
    if path == dataset.path:
        raise ValueError("Choose an output different from the source file.")
    if scalar_fields and suffix not in {".csv", ".las", ".laz"}:
        raise ValueError("Export this terrain point layer as CSV, LAS, or LAZ to retain its scalar fields.")
    _check(cancelled)
    with TemporaryDirectory(prefix=".wylas-terrain-export-", dir=path.parent) as folder:
        staged = Path(folder) / path.name
        if kind == "ground" and suffix in {".las", ".laz"}:
            count = _write_ground(dataset, staged, progress, cancelled)
        elif kind == "points" and suffix in {".csv", ".las", ".laz", ".dxf", ".tif", ".tiff"}:
            points = np.load(dataset.path, mmap_mode="r", allow_pickle=False)
            try:
                count = len(points)
                if suffix in {".tif", ".tiff"}:
                    if not entry.get("grid"):
                        raise ValueError("GeoTIFF export requires a raster stage with a known grid.")
                    _write_stage_grid(staged, points, entry["grid"], progress, cancelled, resources)
                elif suffix == ".csv":
                    with staged.open("w", encoding="utf-8", newline="") as output:
                        output.write(",".join(("Easting", "Northing", "Elevation", *scalar_fields)) + "\n")
                        for first in range(0, count, _CHUNK):
                            _check(cancelled)
                            rows = points[first:first + _CHUNK]
                            xyz = frame.to_output(rows[:, :3])
                            values = np.column_stack((xyz, rows[:, 3:])) if scalar_fields else xyz
                            np.savetxt(output, values, delimiter=",", fmt="%.9f")
                            progress(.98 * min(count, first + _CHUNK) / max(1, count), "Writing terrain point cells")
                elif suffix == ".dxf":
                    if resources is not None and count * 1100 > resources.memory_bytes:
                        raise ValueError("This DXF would exceed the terrain RAM limit. Choose CSV, LAS, or LAZ.")
                    doc, attributes = _dxf_stage(dataset, frame)
                    for first in range(0, count, _CHUNK):
                        _check(cancelled)
                        for point in frame.to_output(points[first:first + _CHUNK]):
                            doc.modelspace().add_point(tuple(point), dxfattribs=attributes)
                    doc.saveas(staged)
                else:
                    _write_las_points(staged, points, frame, progress, cancelled, scalar_fields)
            finally:
                if hasattr(points, "_mmap"):
                    points._mmap.close()
        elif kind in {"paths", "polygons"} and suffix in {".dxf", ".gpkg"}:
            import shapely

            if kind == "polygons":
                geometry = _polygon_transform(_read_geometry(dataset), frame, output=True)
                objects = list(shapely.get_parts(geometry))
            else:
                objects = [shapely.LineString(frame.to_output(part)) for part in terrain_stage_preview(dataset, frame)
                           if len(part) >= 2]
            count = len(objects)
            if suffix == ".gpkg":
                import pyogrio.raw

                crs = _tagged_output_crs(frame)
                pyogrio.raw.write(staged, shapely.to_wkb(objects), [], [], driver="GPKG", layer=dataset.name,
                                  geometry_type="Polygon" if kind == "polygons" else "LineString Z",
                                  crs=crs.to_wkt() if crs else None)
            else:
                doc, attributes = _dxf_stage(dataset, frame)
                for obj in objects:
                    _check(cancelled)
                    if obj.geom_type == "Polygon":
                        for ring in (obj.exterior, *obj.interiors):
                            doc.modelspace().add_lwpolyline(ring.coords[:-1], close=True, dxfattribs=attributes)
                    else:
                        doc.modelspace().add_polyline3d(obj.coords, dxfattribs=attributes)
                doc.saveas(staged)
        else:
            raise ValueError("Choose an export format supported by this terrain stage.")
        _check(cancelled)
        staged.replace(path)
    progress(1., "Terrain source exported")
    return count
