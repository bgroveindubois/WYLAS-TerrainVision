"""Build terrain normals and sample measured returns by angle and elevation."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geo_io import CoordinateFrame, iter_points
from project_data import Dataset
from terrain_band_sampling import sample_terrain_bands
from terrain_csf_build import CsfRasterSettings, _check, _stamps
from terrain_normals import DEFAULT_NORMAL_SPACING_M, compute_terrain_normals
from terrain_source_layers import stage_terrain_layer, stage_terrain_normal_layer, terrain_stage


_ELEVATION_TOLERANCE_M = .05 * .3048
_DIP_INTERVAL = 2.
_DIP_TOLERANCE = .25


@dataclass(frozen=True)
class TerrainSamplingSettings:
    disk_spacing_m: float = DEFAULT_NORMAL_SPACING_M
    sample_spacing_m: float = 5. * .3048
    starting_cell_m: float = CsfRasterSettings.resolution_m


@dataclass(frozen=True)
class TerrainSampleResult:
    normal_layer: Dataset | None
    angle_layer: Dataset
    elevation_layer: Dataset
    history: dict


def _read_ground(sources, ground_input, frame, path, progress, cancelled):
    count = 0
    with path.open("xb") as output:
        for index, source in enumerate(sources):
            progress(.12 * index / len(sources), f"Reading ground from {source.name}")
            selected = replace(source, classification="ground" if ground_input == "class2" else "all")
            for block in iter_points(selected, cancel=cancelled):
                _check(cancelled)
                metric = frame.to_metric(block, source)
                xyz = metric[np.isfinite(metric).all(axis=1)]
                xyz.tofile(output)
                count += len(xyz)
    _check(cancelled)
    if not count:
        ground = "LAS class 2 ground returns" if ground_input == "class2" else "ground returns"
        raise ValueError(f"The selected source has no finite {ground}.")
    return count


def _sample_layer(folder, name, points, frame, scalars, parents, cancelled, **metadata):
    layer = stage_terrain_layer(folder, name, points, frame, point_scalars=scalars, cancelled=cancelled)
    terrain_stage(layer).update(parent_source_ids=list(parents), **metadata)
    return layer


def build_terrain_samples(project, source_ids, ground_input, name, folder, settings, progress, cancelled,
                          resources=None, *, angle_name="Angle Points", elevation_name="Elevation Points"):
    """Use the selected ground records in full resolution and original order."""
    sources = tuple(item for item in project.datasets if item.id in source_ids)
    if (not sources or len(sources) != len(source_ids) or
            any(item.missing or item.kind not in {"LAS", "LAZ"} for item in sources)):
        raise ValueError("Choose an available LAS or LAZ ground source.")
    if ground_input not in {"class2", "all", "saved"}:
        raise ValueError("Choose the ground records to process.")
    if any((terrain_stage(item).get("kind") == "ground") != (ground_input == "saved") for item in sources):
        raise ValueError("Select saved ground layers separately from original point clouds.")
    frame = CoordinateFrame(project, sources[0])
    stamps = _stamps(sources)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not all(np.isfinite(value) and value > 0. for value in asdict(settings).values()):
        raise ValueError("Choose positive distances for the disk, sample spacing, and starting cell.")
    check = lambda: _check(cancelled)
    common = dict(sample_spacing_m=settings.sample_spacing_m, outlier_tolerance_m=settings.starting_cell_m,
                  resources=resources, check_cancel=check)
    with TemporaryDirectory(prefix=".terrain-bands-", dir=folder) as scratch:
        staging = Path(scratch) / "layers"
        path = Path(scratch) / "ground.f64"
        count = _read_ground(sources, ground_input, frame, path, progress, cancelled)
        points = np.memmap(path, mode="r", dtype=np.float64, shape=(count, 3))
        try:
            progress(.12, "Sampling measured elevation bands")
            if resources is not None and 32 * count > resources.memory_bytes:
                raise ValueError("Terrain sampling exceeds the terrain RAM limit.")
            elevation_rows, elevations = sample_terrain_bands(
                points, points[:, 2] + frame.origin_m[2], interval=settings.starting_cell_m,
                tolerance=_ELEVATION_TOLERANCE_M, **common,
                progress=lambda fraction, _: progress(.12 + .23 * fraction, "Sampling measured elevation bands"))
            elevation = _sample_layer(staging, elevation_name, points[elevation_rows], frame,
                                      {"Elevation_Band": elevations / frame.vertical_factor}, source_ids, cancelled,
                                      band_unit=frame.vertical_unit)
            del elevation_rows, elevations
            normals = compute_terrain_normals(
                points, settings.disk_spacing_m, resources=resources,
                progress=lambda fraction, message: progress(.36 + .42 * fraction, message), check_cancel=check)
            valid_count = int(np.count_nonzero(normals.valid))
            normal = None
            if valid_count:
                progress(.79, "Storing the terrain normals")
                normal = stage_terrain_normal_layer(staging, name, points, frame, normals.dip_deg, normals.azimuth_deg,
                                                   normals=normals.normals, parent_source_ids=source_ids,
                                                   cancelled=cancelled)
            progress(.83, "Sampling measured dip bands")
            angle_rows, angles = sample_terrain_bands(
                points, normals.dip_deg, interval=_DIP_INTERVAL, tolerance=_DIP_TOLERANCE, minimum=2., maximum=90.,
                **common, progress=lambda fraction, _: progress(.83 + .13 * fraction, "Sampling measured dip bands"))
            angle_parents = (normal.id,) if normal is not None else source_ids
            angle = _sample_layer(staging, angle_name, points[angle_rows], frame,
                                  {"Dip_deg": normals.dip_deg[angle_rows],
                                   "Dip_direction_deg": normals.azimuth_deg[angle_rows],
                                   "Dip_Band_deg": angles}, angle_parents, cancelled, band_unit="degree")
        finally:
            points._mmap.close()
        check()
        if _stamps(sources) != stamps:
            raise ValueError("A source changed during processing. Run the tool again when it is stable.")
        published = folder / f"terrain-bands-{angle.id}"
        staging.replace(published)
        for layer in (normal, angle, elevation):
            if layer is not None:
                layer.path = published / layer.path.name
    effective = {**asdict(settings), "ground_input": ground_input, "dip_step_deg": _DIP_INTERVAL,
                 "dip_tolerance_deg": _DIP_TOLERANCE, "elevation_tolerance_m": _ELEVATION_TOLERANCE_M}
    progress(1., "Terrain normals and point samples ready")
    return TerrainSampleResult(normal, angle, elevation, dict(
        source_ids=list(source_ids), normal_layer_id=normal.id if normal else None, angle_layer_id=angle.id,
        elevation_layer_id=elevation.id, point_count=count, valid_count=valid_count, tin_face_count=normals.face_count,
        disk_samples=len(normals.sample_indices), angle_point_count=len(angle_rows),
        elevation_point_count=elevation.metadata["point_count"], effective_settings=effective))
