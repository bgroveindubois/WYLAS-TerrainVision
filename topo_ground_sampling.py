"""Sample ground points in painted areas of an existing metric TIN."""

from math import radians

import numpy as np

from site_profile_classification import TinElevationSampler
from terrain_engine import ExtractionCancelled
from topo_tin import TinMesh


DEFAULT_GROUND_ANGLE_DEG = 3.
MAX_GROUND_ANGLE_DEG = 180.
_GRID_BATCH = 32_768


def validate_ground_angle(max_angle_deg):
    if not np.isfinite(max_angle_deg) or not 0. <= max_angle_deg <= MAX_GROUND_ANGLE_DEG:
        raise ValueError(f"The ground face angle must be between 0 and {MAX_GROUND_ANGLE_DEG:g} degrees.")


def eligible_ground_faces(vertices, triangles, *, max_angle_deg=DEFAULT_GROUND_ANGLE_DEG):
    """Identify faces whose shared-edge neighbors all meet the normal angle limit."""
    validate_ground_angle(max_angle_deg)
    vertices, triangles = np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.intp)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("Ground sampling needs XYZ vertices and triangular faces.")
    xyz = vertices[triangles]
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.flatnonzero(np.isfinite(lengths) & (lengths > 0.) & (normals[:, 2] != 0.))
    eligible = np.zeros(len(triangles), dtype=bool)
    if len(valid) < 2:
        return eligible

    # Orient normals upward so triangle winding has no effect on the angle.
    upward = normals[valid] * (np.sign(normals[valid, 2]) / lengths[valid])[:, None]
    edges = np.sort(triangles[valid][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    sorted_edges = edges[order]
    incident = order // 3
    starts = np.r_[0, 1 + np.flatnonzero(np.any(sorted_edges[1:] != sorted_edges[:-1], axis=1)), len(incident)]
    counts = np.diff(starts)
    shared = starts[:-1][counts == 2]
    left, right = incident[shared], incident[shared + 1]
    a, b = upward[left], upward[right]
    # atan2 preserves small changes and distinguishes acute and obtuse bends.
    sine = np.linalg.norm(np.cross(a, b), axis=1)
    cosine = np.einsum("ij,ij->i", a, b)
    limit = radians(max_angle_deg) + 8 * np.finfo(float).eps
    sharp = np.arctan2(sine, cosine) > limit
    eligible[valid[left]] = eligible[valid[right]] = True
    eligible[valid[left[sharp]]] = eligible[valid[right[sharp]]] = False
    # A manifold terrain edge has at most two faces. Leave ambiguous edges out.
    ambiguous = np.repeat(counts > 2, counts)
    eligible[valid[incident[ambiguous]]] = False
    return eligible


def _merge_intervals(first, last):
    """Merge overlapping or touching inclusive intervals of grid indices."""
    if not len(first):
        return ()
    order = np.argsort(first)
    first, last = first[order], np.maximum.accumulate(last[order])
    cuts = np.r_[0, 1 + np.flatnonzero(first[1:] > last[:-1] + 1), len(first)]
    return zip(first[cuts[:-1]], last[cuts[1:] - 1], strict=True)


def _grid_limits(low, high):
    return (np.ceil(np.nextafter(low, -np.inf)).astype(np.int64),
            np.floor(np.nextafter(high, np.inf)).astype(np.int64))


def _check(cancelled):
    if cancelled():
        raise ExtractionCancelled("Ground sampling cancelled.")


def _brush_rows(centers, radii, low, high, cancelled):
    first, last = _grid_limits(np.maximum(centers[:, 1] - radii, low[1]),
                               np.minimum(centers[:, 1] + radii, high[1]))
    present = first <= last
    for bottom, top in _merge_intervals(first[present], last[present]):
        for row in range(bottom, top + 1):
            _check(cancelled)
            active = (row >= first) & (row <= last)
            offset = np.abs(row - centers[active, 1])
            radii_at_row = radii[active]
            reach = np.sqrt(np.maximum(0., radii_at_row - offset) * (radii_at_row + offset))
            x = centers[active, 0]
            left, right = _grid_limits(np.maximum(x - reach, low[0]), np.minimum(x + reach, high[0]))
            present = left <= right
            for start, stop in _merge_intervals(left[present], right[present]):
                yield row, start, stop


def _grid_batches(rows, origin, spacing):
    block = np.empty((_GRID_BATCH, 2))
    used = 0
    for row, left, right in rows:
        while left <= right:
            count = min(right - left + 1, len(block) - used)
            block[used:used + count, 0] = np.arange(left, left + count)
            block[used:used + count, 1] = row
            used += count
            left += count
            if used == len(block):
                yield origin + spacing * block
                used = 0
    if used:
        yield origin + spacing * block[:used]


def sample_ground_mesh(vertices, triangles, brush_centers, brush_radius_m, *, spacing_m, max_angle_deg=DEFAULT_GROUND_ANGLE_DEG,
                       grid_origin_xy=(0., 0.), cancelled=lambda: False):
    """Sample eligible faces within the union of circular brush stamps on an XY lattice."""
    _check(cancelled)
    vertices, triangles = np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.intp)
    centers = np.asarray(brush_centers, dtype=float)
    if not centers.size:
        centers = np.empty((0, 2))
    origin = np.asarray(grid_origin_xy, dtype=float)
    if not np.isfinite(spacing_m) or spacing_m <= 0.:
        raise ValueError("Ground point spacing must be a positive distance.")
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("The ground sample grid needs a finite XY origin.")
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("Ground brush stamps need finite XY centers.")
    radii = np.asarray(brush_radius_m, dtype=float)
    if radii.ndim == 0:
        radii = np.full(len(centers), radii)
    if radii.shape != (len(centers),) or not np.isfinite(radii).all() or np.any(radii <= 0.):
        raise ValueError("Each ground brush stamp needs a positive radius.")

    eligible = eligible_ground_faces(vertices, triangles, max_angle_deg=max_angle_deg)
    if not len(centers) or not eligible.any():
        return np.empty((0, 3))
    faces = triangles[eligible]
    bounds = vertices[np.unique(faces), :2]
    low, high = (bounds.min(axis=0) - origin) / spacing_m, (bounds.max(axis=0) - origin) / spacing_m
    centers, radii = (centers - origin) / spacing_m, radii / spacing_m
    extends = np.r_[low, high, (centers - radii[:, None]).ravel(), (centers + radii[:, None]).ravel()]
    if not np.isfinite(extends).all() or np.any(np.abs(extends) >= 2.**52):
        raise ValueError("Increase the ground point spacing or move the grid origin closer to the painted area.")
    sampler = TinElevationSampler(TinMesh(vertices, faces))
    rows = _brush_rows(centers, radii, low, high, cancelled)
    samples = []
    for xy in _grid_batches(rows, origin, spacing_m):
        _check(cancelled)
        z = sampler.elevations(xy, cancelled=cancelled)
        keep = np.isfinite(z)
        if keep.any():
            samples.append(np.column_stack((xy[keep], z[keep])))
    return np.concatenate(samples) if samples else np.empty((0, 3))
