"""Clean original terrain candidates with CSF and nearest-neighbor distances."""

from dataclasses import dataclass
import json
from math import isfinite, prod
from mmap import mmap
from operator import index
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class GroundCleanup:
    indices: np.ndarray
    input_count: int
    cloth_count: int

    @property
    def output_count(self) -> int:
        return len(self.indices)


def require_csf():
    """Load the CSF extension or fail before starting a long terrain export."""
    try:
        from CSF_3DFin import CSF
    except ImportError as error:
        raise ValueError("The Cloth Simulation Filter is unavailable. Install CSF-3DFin to clean the class 7 ground.") from error
    return CSF


def cleanup_ground(xyz, *, cloth_resolution, cloth_iterations=500, cloth_threshold, cloth_slope=True,
                   cloth_rigidness=2, sor_neighbors=15, sor_sigma=0.25, csf_meters_per_unit=1.0,
                   apply_cloth=True, remove_statistical_outliers=True,
                   check_cancel=None, notify=None, scratch=None, resources=None) -> GroundCleanup:
    """Return retained original row indices from the chosen cleanup stages.

    Coordinates, cloth resolution, and classification tolerance are in meters.
    Run the cloth simulation in the selected project unit to match its fixed
    simulation constants. SOR is independent of the choice of length unit.
    """
    cloth_iterations = index(cloth_iterations)
    cloth_rigidness = index(cloth_rigidness)
    sor_neighbors = index(sor_neighbors)
    if not all(isfinite(value) and value > 0 for value in (cloth_resolution, cloth_threshold, csf_meters_per_unit)):
        raise ValueError("Cloth resolution, distance threshold, and unit factor must be positive and finite.")
    if not 0 < cloth_iterations <= np.iinfo(np.int32).max or cloth_rigidness not in (1, 2, 3):
        raise ValueError("Choose a valid cloth scene and a positive iteration count.")
    if sor_neighbors < 2 or not isfinite(sor_sigma) or sor_sigma < 0:
        raise ValueError("Outlier removal needs at least two search points and a nonnegative finite deviation multiplier.")
    points = np.asarray(xyz, dtype=np.float64, order="C")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Ground cleanup requires finite XYZ coordinates.")
    if not len(points):
        return GroundCleanup(np.empty(0, dtype=np.intp), 0, 0)
    if check_cancel is not None:
        check_cancel()

    if apply_cloth:
        if notify is not None:
            notify(f"Cloth simulation on {len(points):,} terrain observations")
        ground = _cloth_ground_indices(points, xyz, cloth_resolution, cloth_iterations, cloth_threshold, cloth_slope,
                                       cloth_rigidness, csf_meters_per_unit, check_cancel, scratch, resources)
    else:
        ground = np.arange(len(points), dtype=np.intp)
    if check_cancel is not None:
        check_cancel()

    if not remove_statistical_outliers:
        return GroundCleanup(ground, len(points), len(ground))
    if notify is not None:
        notify(f"Statistical outlier removal on {len(ground):,} ground points")
    # CloudCompare needs more than k rows for this test. Keep the smaller
    # cloud intact when there are too few cloth ground points for that search.
    if len(ground) <= sor_neighbors:
        return GroundCleanup(ground, len(points), len(ground))
    cloth_points = points if len(ground) == len(points) else points[ground]
    keep = _statistical_ground_mask(cloth_points, sor_neighbors, sor_sigma, check_cancel, resources)
    return GroundCleanup(ground[keep], len(points), len(ground))


def _check_cloth_grid(points, resolution, resources):
    # The upstream implementation indexes both the input and the rectangular
    # cloth with signed 32-bit integers, including its four border cells.
    spans = np.ptp(points[:, :2], axis=0) / resolution
    max_native_size = np.iinfo(np.int32).max
    cells = prod(int(span) + 4 for span in spans) if np.isfinite(spans).all() else max_native_size + 1
    if len(points) > max_native_size or cells > max_native_size:
        raise ValueError("The cloth grid exceeds the native filter limit. Increase the cloth resolution or reduce the site extent.")
    # Include cloth particles, their neighbor lists and raster workspace, and
    # the point buffers used by the native filter and the later KD-tree.
    estimated_bytes = 1024 * cells + 128 * len(points)
    if estimated_bytes > 0.75 * psutil.virtual_memory().available:
        raise ValueError("The estimated ground cleanup memory exceeds available RAM. "
                         "Increase the cloth resolution or reduce the site extent.")
    if resources is not None and estimated_bytes > resources.memory_bytes:
        raise ValueError("The estimated ground cleanup memory exceeds the terrain RAM setting. "
                         "Increase the terrain RAM allowance, increase the cloth resolution, or reduce the site extent.")


def _run_csf_process(request, check_cancel, resources):
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append(str(Path(__file__).with_name("main.py").resolve()))
    command.extend(("--internal-csf-worker", str(request)))
    environment = os.environ.copy()
    if resources is None:
        environment.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
    else:
        environment["OMP_NUM_THREADS"] = str(resources.cpu_workers)
        environment["OMP_THREAD_LIMIT"] = str(resources.cpu_workers)
    with subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as worker:
        try:
            while worker.poll() is None:
                if check_cancel is not None:
                    check_cancel()
                try:
                    worker.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            worker.kill()
            worker.wait()
            raise
        if worker.returncode:
            failure = request.with_name("failure.txt")
            details = failure.read_text(encoding="utf-8") if failure.is_file() else f"exit code {worker.returncode}"
            raise ValueError(f"Cloth simulation failed. {details}")


def _cloth_ground_indices(points, original, resolution, iterations, threshold, slope, rigidness, meters_per_unit,
                          check_cancel, scratch, resources=None):
    _check_cloth_grid(points, resolution, resources)
    require_csf()

    # The native binding holds the Python GIL for the entire simulation. A
    # child process keeps the desktop responsive and lets the user cancel.
    with TemporaryDirectory(prefix="wylas-csf-", dir=scratch) as directory:
        folder = Path(directory).resolve()
        if (isinstance(original, np.memmap) and original.mode == "r" and isinstance(original.base, mmap)
                and original.dtype == points.dtype and original.flags.c_contiguous):
            source = Path(original.filename).resolve()
            offset = original.offset
        else:
            source = folder / "points.bin"
            offset = 0
            with source.open("wb") as output:
                for first in range(0, len(points), 262_144):
                    if check_cancel is not None:
                        check_cancel()
                    points[first:first + 262_144].tofile(output)
        request = folder / "request.json"
        request.write_text(json.dumps({
            "source": str(source), "offset": offset, "count": len(points),
            "resolution": float(resolution), "iterations": iterations, "threshold": float(threshold),
            "slope": bool(slope), "rigidness": rigidness, "meters_per_unit": float(meters_per_unit),
        }), encoding="utf-8")

        _run_csf_process(request, check_cancel, resources)
        return np.load(folder / "ground.npy", allow_pickle=False)


def cleanup_wall_flank_groups(groups, *, cloth_resolution, cloth_iterations=500, cloth_threshold, cloth_slope=True,
                              cloth_rigidness=2, csf_meters_per_unit=1., check_cancel=None, notify=None,
                              scratch=None, resources=None):
    """Classify independent wall flanks in one cancellable CSF worker.

    Group XYZ values are metric. Results index the original local rows of
    each group in input order, including empty groups.
    """
    iterations = index(cloth_iterations)
    rigidness = index(cloth_rigidness)
    if not all(isfinite(value) and value > 0. for value in (cloth_resolution, cloth_threshold, csf_meters_per_unit)):
        raise ValueError("Cloth resolution, distance threshold, and unit factor must be positive and finite.")
    if not 0 < iterations <= np.iinfo(np.int32).max or rigidness not in (1, 2, 3):
        raise ValueError("Choose a valid cloth scene and a positive iteration count.")
    if check_cancel is not None:
        check_cancel()
    counts = []
    with TemporaryDirectory(prefix="wylas-wall-csf-", dir=scratch) as directory:
        folder = Path(directory).resolve()
        source = folder / "points.bin"
        with source.open("xb") as output:
            for group in groups:
                if check_cancel is not None:
                    check_cancel()
                points = np.asarray(group, dtype=np.float64, order="C")
                if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                    raise ValueError("Wall-flank cleanup requires groups of finite XYZ coordinates.")
                counts.append(len(points))
                if not len(points):
                    continue
                _check_cloth_grid(points, cloth_resolution, resources)
                for first in range(0, len(points), 262_144):
                    if check_cancel is not None:
                        check_cancel()
                    points[first:first + 262_144].tofile(output)
        if check_cancel is not None:
            check_cancel()
        if not any(counts):
            return tuple(np.empty(0, dtype=np.intp) for _ in counts)
        # Native grids are processed one at a time. The aggregate retained
        # indexes and per-group array headers are read after the worker exits.
        output_bytes = 8 * sum(counts) + 160 * len(counts)
        if (output_bytes > .75 * psutil.virtual_memory().available
                or (resources is not None and output_bytes > resources.memory_bytes)):
            raise ValueError("The estimated wall-flank cleanup result exceeds the terrain RAM allowance.")
        require_csf()
        if notify is not None:
            notify(f"Cloth simulation on {sum(bool(count) for count in counts):,} wall-flank groups")
        request = folder / "request.json"
        request.write_text(json.dumps({
            "source": str(source), "wall_group_counts": counts,
            "resolution": float(cloth_resolution), "iterations": iterations, "threshold": float(cloth_threshold),
            "slope": bool(cloth_slope), "rigidness": rigidness, "meters_per_unit": float(csf_meters_per_unit),
        }), encoding="utf-8")
        _run_csf_process(request, check_cancel, resources)
        if check_cancel is not None:
            check_cancel()
        sizes = np.load(folder / "group-counts.npy", allow_pickle=False)
        kept = np.fromfile(folder / "ground.bin", dtype=np.intp)
        return tuple(np.split(kept, np.cumsum(sizes[:-1], dtype=np.intp)))


def _simulate_wall_groups(request, folder):
    sizes, offset = [], 0
    settings = [request[name] for name in ("resolution", "iterations", "threshold", "slope",
                                           "rigidness", "meters_per_unit")]
    with (folder / "ground.bin").open("xb") as output:
        for index, count in enumerate(request["wall_group_counts"], start=1):
            if not count:
                sizes.append(0)
                continue
            points = np.memmap(request["source"], mode="r", dtype=np.float64, offset=offset, shape=(count, 3))
            try:
                kept = _simulate_cloth(points, *settings)
            except Exception as error:
                raise ValueError(f"Wall-flank group {index} ({count:,} observations): {error}") from error
            finally:
                points.base.close()
            kept.tofile(output)
            sizes.append(len(kept))
            offset += count * 3 * np.dtype(np.float64).itemsize
    np.save(folder / "group-counts.npy", np.asarray(sizes, dtype=np.intp), allow_pickle=False)


def run_csf_worker(request_path):
    """Execute native CSF for one cloud or independent wall-flank groups."""
    request_path = Path(request_path)
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if "wall_group_counts" in request:
            _simulate_wall_groups(request, request_path.parent)
            return 0
        points = np.memmap(request["source"], mode="r", dtype=np.float64, offset=request["offset"],
                           shape=(request["count"], 3))
        kept = _simulate_cloth(points, request["resolution"], request["iterations"], request["threshold"],
                               request["slope"], request["rigidness"], request["meters_per_unit"])
        np.save(request_path.with_name("ground.npy"), kept, allow_pickle=False)
    except Exception as error:
        request_path.with_name("failure.txt").write_text(str(error), encoding="utf-8")
        return 1
    return 0


def _simulate_cloth(points, resolution, iterations, threshold, slope, rigidness, meters_per_unit):
    csf = require_csf()
    cloth = csf()
    cloth.params.cloth_resolution = resolution / meters_per_unit
    cloth.params.class_threshold = threshold / meters_per_unit
    cloth.params.iterations = iterations
    cloth.params.smooth_slope = bool(slope)
    cloth.params.rigidness = rigidness
    cloth.params.verbose = False
    # Translate the projected coordinates before simulation to avoid loss of
    # precision. Keep original point positions for export and SOR.
    local_points = points - points[0]
    local_points /= meters_per_unit
    cloth.set_point_cloud(local_points)
    ground, _ = cloth.classify_ground()
    kept = np.array(ground, dtype=np.intp, copy=True)
    kept.sort()
    return kept


def _statistical_ground_mask(points, neighbors, sigma, check_cancel, resources=None):
    tree = cKDTree(points)
    average_distances = np.empty(len(points), dtype=np.float64)
    # Bound the query work arrays independently of the chosen neighbor count.
    query_cells = 1_048_576
    if resources is None:
        workers = min(16, os.cpu_count() or 1)
    else:
        workers = resources.cpu_workers
        query_cells = min(query_cells, resources.memory_bytes // (32 * 8))
    batch_size = max(1, min(65_536, query_cells // neighbors))
    for first in range(0, len(points), batch_size):
        if check_cancel is not None:
            check_cancel()
        last = min(first + batch_size, len(points))
        distances, indices = tree.query(points[first:last], k=neighbors, workers=workers)
        # Like CloudCompare SOR, k includes the query when present. A
        # coincident point can displace the query from the k nearest.
        is_query = (indices == np.arange(first, last)[:, None]).any(axis=1)
        average_distances[first:last] = distances.sum(axis=1) / (neighbors - is_query)
    if check_cancel is not None:
        check_cancel()
    maximum = average_distances.mean() + sigma * average_distances.std()
    return average_distances <= maximum


def _isolated_elevation_errors(points, candidates, distances, neighbors, spacing, threshold):
    valid = np.isfinite(distances) & (neighbors != candidates[:, None])
    neighborhood = points[np.where(valid, neighbors, candidates[:, None])] - points[candidates, None, :]
    x, y, z = np.moveaxis(neighborhood, 2, 0)
    x /= spacing
    y /= spacing
    # Confirm a spike only where measured ground brackets it. In particular,
    # a hole edge or narrow strip may have statistically long distances.
    left, right = x < -1e-6, x > 1e-6
    below, above = y < -1e-6, y > 1e-6
    supported = (valid.sum(axis=1) >= 6) & (left & below).any(axis=1) & (left & above).any(axis=1)
    supported &= (right & below).any(axis=1) & (right & above).any(axis=1)
    weight = valid / (1. + (distances / spacing)**2)
    total = weight.sum(axis=1)
    weight /= np.where(total > 0., total, 1.)[:, None]

    def mean(values):
        return np.einsum("ij,ij->i", weight, values)

    mx, my, mz = mean(x), mean(y), mean(z)
    rx, ry, rz = x - mx[:, None], y - my[:, None], z - mz[:, None]
    xx, yy, xy = mean(rx * rx), mean(ry * ry), mean(rx * ry)
    xz, yz = mean(rx * rz), mean(ry * rz)
    determinant = xx * yy - xy * xy
    supported &= determinant > .04 * (xx + yy)**2
    denominator = np.where(supported, determinant, 1.)
    slope_x = (yy * xz - xy * yz) / denominator
    slope_y = (xx * yz - xy * xz) / denominator
    local_z = z - slope_x[:, None] * x - slope_y[:, None] * y
    predicted = mz - slope_x * mx - slope_y * my
    roughness = np.sqrt(mean((local_z - predicted[:, None])**2))
    limit = np.maximum(threshold, 4. * roughness)
    # A nearby point that agrees with the candidate after accounting for grade
    # can be part of a measured ledge, curb, or other narrow terrain feature.
    peer = valid & (distances <= 1.5 * spacing) & (abs(local_z) <= limit[:, None])
    return supported & (abs(predicted) > limit) & ~peer.any(axis=1)


def _terrain_statistical_ground_mask(points, neighbors, sigma, check_cancel, resources=None, *,
                                     spacing_m, threshold_m, max_gap_m):
    """Confirm distance outliers against local, measured last-low ground."""
    proposed = _statistical_ground_mask(points, neighbors, sigma, check_cancel, resources)
    candidates = np.flatnonzero(~proposed)
    keep = np.ones(len(points), dtype=bool)
    count = min(20, len(points))
    if not len(candidates) or count < 7:
        return keep
    xy = np.ascontiguousarray(points[:, :2])
    tree = cKDTree(xy)
    radius = min(2.75 * spacing_m, max_gap_m)
    workers = min(16, os.cpu_count() or 1) if resources is None else resources.cpu_workers
    batch = 16_384
    if resources is not None:
        spare = max(0, resources.memory_bytes - 112 * len(points))
        batch = max(1, min(batch, spare // (160 * count)))
    for start in range(0, len(candidates), batch):
        if check_cancel is not None:
            check_cancel()
        rows = candidates[start:start + batch]
        distances, nearest = tree.query(xy[rows], k=count, distance_upper_bound=radius, workers=workers)
        isolated = _isolated_elevation_errors(points, rows, distances, nearest, spacing_m, threshold_m)
        keep[rows[isolated]] = False
    if check_cancel is not None:
        check_cancel()
    return keep
