"""Select original terrain samples in regularly spaced value bands."""

from math import ceil, floor

import numpy as np
from scipy.spatial import cKDTree


_NEIGHBORS = 15
_BATCH = 32_768
_EPS = 1e-7
_MAX_EXACT_BAND = 2**51


def _spaced_rows(points, error, spacing, check):
    """Take deterministically ordered observed rows at pairwise XY spacing."""
    cell_coordinates = (points[:, :2] - points[:, :2].min(axis=0)) / spacing
    if not np.isfinite(cell_coordinates).all() or np.max(cell_coordinates) >= _MAX_EXACT_BAND:
        raise ValueError("Band sample spacing is too fine for the terrain extent.")
    cells = np.floor(cell_coordinates).astype(np.int64)
    offset = cell_coordinates - cells - .5
    center_distance = np.einsum("ij,ij->i", offset, offset)
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0], center_distance, error,
                        cells[:, 1], cells[:, 0]))
    accepted = {}
    result = []
    limit = spacing * spacing
    for first in range(0, len(order), _BATCH):
        check()
        for row in order[first:first + _BATCH]:
            a, b = cells[row]
            key = (a, b)
            x, y = points[row, :2]
            nearby = (accepted.get((a + i, b + j), ()) for i in (-1, 0, 1) for j in (-1, 0, 1))
            if any((x - u)**2 + (y - v)**2 < limit for entries in nearby for u, v in entries):
                continue
            accepted.setdefault(key, []).append((x, y))
            result.append(row)
    return np.asarray(result, dtype=np.intp)


def _coherent_support(points, rows, neighbors, valid, scale, resolution):
    center = points[rows, None, :]
    local = np.where(valid[:, :, None], points[np.where(valid, neighbors, rows[:, None])] - center, 0.)
    local[:, :, :2] /= scale
    count = valid.sum(axis=1)
    mean = local.sum(axis=1) / np.maximum(count, 1)[:, None]
    slope_samples = (local - mean[:, None, :]) * valid[:, :, None]
    x, z = slope_samples[:, :, :2], slope_samples[:, :, 2]
    scatter = np.einsum("nki,nkj->nij", x, x)
    eigenvalue, axes = np.linalg.eigh(scatter)
    supported_axes = (eigenvalue > 1e-7 * eigenvalue[:, -1:]) & (eigenvalue > _EPS**2)
    rank = supported_axes.sum(axis=1)
    rhs = np.einsum("nki,nk->ni", x, z)
    tangents = np.einsum("nij,ni->nj", axes, rhs)
    directions = np.divide(tangents, eigenvalue, out=np.zeros_like(tangents), where=supported_axes)
    slope = np.einsum("nij,nj->ni", axes, directions)
    departure = mean[:, 2] - np.einsum("ni,ni->n", mean[:, :2], slope)
    fit_error = np.abs(z - np.einsum("nki,ni->nk", x, slope)).max(axis=1)
    lateral = np.abs(np.einsum("ni,ni->n", mean[:, :2], axes[:, :, 0])) * scale
    return ((rank > 0) & (count > rank) & ((rank == 2) | (lateral <= resolution))
            & (abs(departure) <= resolution) & (fit_error <= resolution))


def _coherence_radius(xy, tree, spacing, resolution, workers):
    """Scale confirmation to raw band density before final XY thinning."""
    probes = xy[::max(1, ceil(len(xy) / 4_096))]
    nearest = tree.query(probes, k=4, workers=workers)[0]
    distinct = np.where(nearest > _EPS, nearest, np.inf).min(axis=1)
    distinct = distinct[np.isfinite(distinct)]
    local = np.median(distinct) if len(distinct) else resolution
    return min(3. * spacing, max(3. * resolution, 4. * local))


def _statistical_support(points, spacing, resolution, workers, check):
    """Check 3D distances to 15 neighbors while keeping coherent ends."""
    if len(points) <= _NEIGHBORS:
        return np.ones(len(points), dtype=bool)
    tree = cKDTree(points)
    distances = np.empty(len(points))
    batch = _BATCH // (_NEIGHBORS + 1)
    for first in range(0, len(points), batch):
        check()
        rows = points[first:first + batch]
        nearest, _ = tree.query(rows, k=_NEIGHBORS + 1, workers=workers)
        distances[first:first + len(rows)] = nearest[:, 1:].mean(axis=1)
    keep = distances <= np.median(distances) + resolution
    candidates = np.flatnonzero(~keep)
    if len(candidates):
        xy = points[:, :2]
        support = cKDTree(xy)
        radius = _coherence_radius(xy, support, spacing, resolution, workers)
        for first in range(0, len(candidates), _BATCH // 12):
            check()
            rows = candidates[first:first + _BATCH // 12]
            _, neighbors = support.query(xy[rows], k=12, distance_upper_bound=radius, workers=workers)
            valid = (neighbors < len(points)) & (neighbors != rows[:, None])
            keep[rows] = _coherent_support(points, rows, neighbors, valid, radius, resolution)
    return keep


def _band_limit(value, interval, rounding):
    if value is None:
        return None
    scaled = value / interval
    if not np.isfinite(scaled) or abs(scaled) >= _MAX_EXACT_BAND:
        raise ValueError("Band interval is too fine for the value range.")
    # Decimal project settings such as .3 and .1 should include center .3.
    adjusted = np.nextafter(scaled, -np.inf if rounding is ceil else np.inf)
    return rounding(adjusted)


def _band_rows(xyz, values, interval, tolerance, lower, upper, check):
    rows, bands = [], []
    for first in range(0, len(values), _BATCH):
        check()
        block = values[first:first + _BATCH]
        valid = np.flatnonzero(np.isfinite(block))
        if not len(valid):
            continue
        with np.errstate(over="ignore"):
            scaled = block[valid] / interval
        if not np.isfinite(scaled).all() or np.max(abs(scaled)) >= _MAX_EXACT_BAND:
            raise ValueError("Band interval is too fine for the value range.")
        bins = np.floor(np.nextafter(scaled + .5, np.inf)).astype(np.int64)
        if lower is not None:
            np.maximum(bins, lower, out=bins)
        if upper is not None:
            np.minimum(bins, upper, out=bins)
        center = bins * interval
        actual = block[valid]
        # Allow for subtraction roundoff only. The window endpoints are
        # inclusive even when a value lands there through a unit conversion.
        epsilon = 2. * np.spacing(np.maximum(abs(actual), abs(center)))
        matched = abs(actual - center) <= tolerance + epsilon
        valid, bins = valid[matched], bins[matched]
        finite = np.isfinite(xyz[first + valid]).all(axis=1)
        if finite.any():
            rows.append(first + valid[finite])
            bands.append(bins[finite])
    if not rows:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    return np.concatenate(rows), np.concatenate(bands)


def sample_terrain_bands(xyz_m, values, *, interval, tolerance, sample_spacing_m, outlier_tolerance_m,
                         minimum=None, maximum=None, resources=None, check_cancel=None, progress=None):
    """Return original row indices and corresponding value-band centers.

    Centers are multiples of the interval. Each finite value is assigned to
    its nearest allowed center when within the inclusive tolerance window.
    SOR and hard horizontal spacing run independently in each band.
    """
    xyz = np.asarray(xyz_m, dtype=float)
    scalar = np.asarray(values, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or scalar.shape != (len(xyz),):
        raise ValueError("Terrain band sampling requires matching XYZ coordinates and scalar values.")
    if (not np.isfinite((interval, tolerance, sample_spacing_m, outlier_tolerance_m)).all()
            or not np.isfinite(0. if minimum is None else minimum)
            or not np.isfinite(0. if maximum is None else maximum)
            or min(interval, sample_spacing_m, outlier_tolerance_m) <= 0. or tolerance < 0.):
        raise ValueError("Use finite band limits, nonnegative tolerance, and positive interval and distances.")
    lower = _band_limit(minimum, interval, ceil)
    upper = _band_limit(maximum, interval, floor)
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("The band center limits do not include a complete band.")

    def check():
        if check_cancel is not None:
            check_cancel()

    check()
    # Include metric input, the workflow's retained normal/elevation fields,
    # and one working band's sorted rows and spatial indices.
    if resources is not None and 240 * len(xyz) > resources.memory_bytes:
        raise ValueError("Terrain band sampling exceeds the selected terrain RAM limit.")
    rows, bands = _band_rows(xyz, scalar, interval, tolerance, lower, upper, check)
    if not len(rows):
        return rows, np.empty(0, dtype=float)
    order = np.argsort(bands, kind="stable")
    rows, bands = rows[order], bands[order]
    del order
    boundaries = np.r_[0, np.flatnonzero(np.diff(bands)) + 1, len(rows)]
    workers = 1 if resources is None else resources.cpu_workers
    retained, centers = [], []
    for index, (first, last) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        check()
        center = float(bands[first] * interval)
        if progress is not None:
            progress(index / (len(boundaries) - 1), f"Filtering terrain band {center:.6g}")
        original = rows[first:last]
        points = xyz[original]
        keep = _statistical_support(points, sample_spacing_m, outlier_tolerance_m, workers, check)
        if not keep.all():
            original, points = original[keep], points[keep]
        if len(original):
            chosen = _spaced_rows(points, abs(scalar[original] - center), sample_spacing_m, check)
            retained.append(original[chosen])
            centers.append(np.full(len(chosen), center))
    if progress is not None:
        progress(1., "Terrain band samples ready")
    if not retained:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=float)
    rows = np.concatenate(retained)
    centers = np.concatenate(centers)
    order = np.argsort(rows)
    return rows[order], centers[order]
