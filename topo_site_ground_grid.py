"""Export inferred ground-grid proposals in the project's coordinate frame."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geo_io import CoordinateFrame
from processing import TileStore
from site_profile_classification import TinElevationSampler
from site_profile_export import _SITE_TIN_VERTEX_LIMIT, _tile_profiles
from tool_settings import project_setting
from topo_ground_sampling import (DEFAULT_GROUND_ANGLE_DEG, _check, _grid_batches, _grid_limits,
                                  eligible_ground_faces, validate_ground_angle)
from topo_tin import TinMesh, TinVertexLimitError, build_tin


def _tile_grid(mesh, core, origin, phase, spacing, tile_size, angle, cancelled):
    eligible = eligible_ground_faces(mesh.vertices, mesh.triangles, max_angle_deg=angle)
    if not eligible.any():
        return
    faces = mesh.triangles[eligible]
    bounds = mesh.vertices[np.unique(faces), :2] + origin[:2]
    first, last = _grid_limits((bounds.min(axis=0) - phase) / spacing, (bounds.max(axis=0) - phase) / spacing)
    # Recompute seams from integer tile keys so the right edge of one tile
    # has exactly the same floating-point value as the left edge of its neighbor.
    key = np.rint(core[:2] / tile_size)
    edges = (np.stack((key, key + 1.)) * tile_size - phase) / spacing
    lower, upper = np.ceil(np.nextafter(edges, -np.inf)).astype(np.int64)
    first, last = np.maximum(first, lower), np.minimum(last, upper - 1)
    if np.any(first > last):
        return

    sampler = TinElevationSampler(TinMesh(mesh.vertices, faces))
    rows = ((row, first[0], last[0]) for row in range(first[1], last[1] + 1))
    for xy in _grid_batches(rows, phase, spacing):
        _check(cancelled)
        z = sampler.elevations(xy - origin[:2], cancelled=cancelled)
        covered = np.isfinite(z)
        if covered.any():
            yield np.column_stack((xy[covered], z[covered] + origin[2]))


def export_site_ground_grid(project, source_ids, target, profile_settings, *, spacing_m, max_angle_deg=DEFAULT_GROUND_ANGLE_DEG,
                            progress=lambda *_: None, cancelled=lambda: False, cache_dir=None):
    """Fit the selected cloud and atomically write proposal XYZ in project units."""
    profile_settings.validate()
    if not np.isfinite(spacing_m) or spacing_m <= 0.:
        raise ValueError("Ground point spacing must be a positive distance.")
    validate_ground_angle(max_angle_deg)
    path = Path(target)
    if path.suffix.lower() != ".csv":
        raise ValueError("Choose a CSV file for the ground-grid proposals.")
    requested = set(source_ids)
    sources = [item for item in project.datasets if item.id in requested and item.kind in {"LAS", "LAZ"}]
    if not sources or {item.id for item in sources} != requested:
        raise ValueError("Choose an available LAS or LAZ cloud or group for ground-grid sampling.")
    inputs = {Path(value).resolve() for item in project.datasets for value in (item.path, item.original_path) if value}
    if path.resolve() in inputs:
        raise ValueError("Choose a different file to preserve the imported sources.")

    frame = CoordinateFrame(project, project.primary or sources[0])
    # Anchor at project XY zero. Removing whole steps keeps the metric phase
    # near the internal origin even when the project coordinates are large.
    step_units = spacing_m / frame.horizontal_factor
    phase = np.remainder(-frame.origin_xyz[:2], step_units) * frame.horizontal_factor
    _check(cancelled)
    with TemporaryDirectory(prefix="wylas-grid-tiles-", dir=cache_dir) as scratch, \
            TemporaryDirectory(prefix=".wylas-grid-export-", dir=path.parent) as pending:
        store = TileStore(scratch, profile_settings.tile_size_m, project_setting(project.settings, "tile_point_limit"))
        store.load([replace(item, classification="all") for item in sources], frame, progress, cancelled)
        lattice_extent = (store.bounds - np.tile(phase, 2)) / spacing_m
        if not np.isfinite(lattice_extent).all() or np.any(np.abs(lattice_extent) >= 2.**52):
            raise ValueError("Increase the ground point spacing for the extent of the selected cloud.")
        staged = Path(pending) / path.name
        count = surfaced_tiles = 0
        with staged.open("w", encoding="ascii", newline="\n") as output:
            output.write("X,Y,Z\n")
            for index, (core, origin, profiles) in enumerate(_tile_profiles(store, profile_settings, progress, cancelled), 1):
                _check(cancelled)
                try:
                    mesh = build_tin(profiles, interval_m=profile_settings.interval_m, cancelled=cancelled,
                                     max_vertices=_SITE_TIN_VERTEX_LIMIT)
                except TinVertexLimitError as error:
                    raise ValueError("A terrain TIN tile is too dense. Reduce tile size or increase section interval.") from error
                except RuntimeError:
                    _check(cancelled)
                    raise
                before = count
                for points in _tile_grid(mesh, core, origin, phase, spacing_m, profile_settings.tile_size_m,
                                         max_angle_deg, cancelled):
                    np.savetxt(output, frame.from_metric(points), fmt="%.9f", delimiter=",")
                    count += len(points)
                surfaced_tiles += count > before
                progress(.24 + .54 * index / len(store.keys), f"Sampling ground proposals · {count:,} points")
        _check(cancelled)
        if not count:
            raise ValueError("No eligible ground points were found. Review the mesh angle, grid spacing, or cloud coverage.")
        staged.replace(path)
        progress(1., f"Saved {count:,} ground-grid proposals for review")
        return dict(point_count=count, returns=store.count, tiles=len(store.keys), surfaced_tiles=surfaced_tiles,
                    units=(frame.horizontal_unit, frame.vertical_unit))
