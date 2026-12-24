"""Ground models and measured-data terrain structure lines in local metric coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, isfinite
from time import perf_counter
from typing import Iterable

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError, cKDTree

from tool_settings import EXTRACTION_FIELDS, STRATEGIES

RASTER = "Slope and curvature"
DIRECT = "Direct 3D covariance"
INTERSECTION = "Measured surface intersection"


class ExtractionCancelled(RuntimeError):
    """The user cancelled processing before committing a result."""


@dataclass(frozen=True)
class ExtractionSettings:
    strategy: str = "automatic"
    fine_resolution: float = EXTRACTION_FIELDS["fine_resolution"].default
    intermediate_resolution: float = EXTRACTION_FIELDS["intermediate_resolution"].default
    coarse_resolution: float = EXTRACTION_FIELDS["coarse_resolution"].default
    minimum_slope_change: float = EXTRACTION_FIELDS["minimum_slope_change"].default
    min_length: float = EXTRACTION_FIELDS["min_length"].default
    gap_distance: float = EXTRACTION_FIELDS["gap_distance"].default
    minimum_confidence: float = EXTRACTION_FIELDS["minimum_confidence"].default
    max_cells: int = EXTRACTION_FIELDS["max_cells"].default
    fit_radius: float = EXTRACTION_FIELDS["fit_radius"].default
    max_model_interpolation: float = EXTRACTION_FIELDS["max_model_interpolation"].default
    interpolate_coarse: bool = EXTRACTION_FIELDS["interpolate_coarse"].default
    smooth_iterations: int = EXTRACTION_FIELDS["smooth_iterations"].default
    smooth_factor: float = EXTRACTION_FIELDS["smooth_factor"].default
    output_vertex_spacing: float = EXTRACTION_FIELDS["output_vertex_spacing"].default
    weights: dict[str, float] = field(default_factory=dict)
    plane_residual_floor_m: float = EXTRACTION_FIELDS["plane_residual_floor_m"].default

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Unknown extraction strategy {self.strategy!r}.")
        positive = (self.fine_resolution, self.intermediate_resolution, self.coarse_resolution,
                    self.minimum_slope_change, self.min_length, self.fit_radius, self.plane_residual_floor_m)
        nonnegative = (self.gap_distance, self.max_model_interpolation, self.output_vertex_spacing)
        if any(not isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Resolution, slope-change threshold, length, fitting radius and residual tolerance must be positive.")
        if any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("Interpolation, gap and vertex distances must be finite and nonnegative.")
        if not self.fine_resolution <= self.intermediate_resolution <= self.coarse_resolution:
            raise ValueError("Fine, intermediate, and coarse resolutions must be ascending.")
        if not 0 <= self.minimum_confidence <= 1 or not 0 <= self.smooth_factor <= 1:
            raise ValueError("Confidence and smoothing factor must lie between zero and one.")
        if not isinstance(self.max_cells, int) or self.max_cells < 9:
            raise ValueError("The raster cell limit must be an integer of at least nine.")
        if not isinstance(self.smooth_iterations, int) or self.smooth_iterations < 0:
            raise ValueError("Smoothing iterations must be a nonnegative integer.")
        if any(not isfinite(x) or not 0 <= x <= 1 for x in self.weights.values()):
            raise ValueError("Algorithm weights must lie between zero and one.")


@dataclass(frozen=True)
class TerrainTile:
    points: np.ndarray
    bounds: tuple[float, float, float, float] | None = None
    label: str = "Terrain"


@dataclass(frozen=True)
class TerrainModel:
    name: str
    resolution: float
    origin: tuple[float, float]
    elevation: np.ndarray
    counts: np.ndarray

    @property
    def valid(self):
        return np.isfinite(self.elevation)


@dataclass(frozen=True)
class Feature:
    vertices: np.ndarray
    kind: str
    confidence: float
    algorithms: tuple[str, ...]
    bridged_m: float = 0.0


@dataclass(frozen=True)
class ExtractionResult:
    features: list[Feature]
    statistics: dict


def _points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Terrain observations must be a numeric N-by-3 XYZ array.")
    valid = np.isfinite(points).all(axis=1)
    return points if np.all(valid) else points[valid]


def _layout(points, cell, max_cells):
    # Globally aligned cell centers make overlap comparable between neighboring tiles.
    minimum = np.floor(points[:, :2].min(axis=0) / cell + 0.5).astype(np.int64)
    maximum = np.floor(points[:, :2].max(axis=0) / cell + 0.5).astype(np.int64)
    nx, ny = (int(n) for n in maximum - minimum + 1)
    if nx * ny > max_cells:
        raise ValueError(f"This tile needs {nx * ny:,} cells at {cell:g} m. Reduce the tile size or increase the resolution.")
    address = np.floor(points[:, :2] / cell + 0.5).astype(np.int64) - minimum
    return tuple(minimum * cell), (ny, nx), address[:, 1] * nx + address[:, 0]


def _rasterize(points, cell, max_cells, name):
    origin, shape, ids = _layout(points, cell, max_cells)
    bins = shape[0] * shape[1]
    elevation = np.full(bins, np.inf)
    np.minimum.at(elevation, ids, points[:, 2])
    elevation[np.isinf(elevation)] = np.nan
    counts = np.bincount(ids, minlength=bins)
    model = TerrainModel(name, cell, origin, elevation.reshape(shape), counts.reshape(shape))
    return model, ids


def _interpolate(model, limit):
    original = model.elevation
    known = np.argwhere(model.valid)
    if len(known) < 3 or limit <= 0 or model.valid.all():
        return model
    try:
        triangles = Delaunay(known)
    except QhullError:
        return model
    corners = known[triangles.simplices]
    width = np.linalg.norm(corners - corners[:, (1, 2, 0)], axis=-1).max(axis=1)
    holes = np.argwhere(~model.valid)
    index = triangles.find_simplex(holes)
    take = (index >= 0) & (width[np.maximum(index, 0)] * model.resolution <= limit)
    index = index[take]
    locations = holes[take]
    change = locations - triangles.transform[index, 2]
    ab = np.einsum("mij,mj->mi", triangles.transform[index, :2], change)
    weights = np.column_stack((ab, 1 - ab.sum(axis=1)))
    source_z = original[tuple(corners[index].transpose(2, 0, 1))]
    result = original.copy()
    result[tuple(locations.T)] = np.sum(weights * source_z, axis=1)
    return replace(model, elevation=result)


def _smooth_mesh(coarse, fine, iterations, factor):
    vertices = coarse.elevation.copy()
    known = coarse.valid
    # Each fully observed quad contributes two triangles with a consistent diagonal.
    quads = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]
    vertices_padded = np.pad(vertices, 1, constant_values=np.nan)
    interior = np.pad(quads[:-1, :-1] & quads[1:, 1:] & quads[:-1, 1:] & quads[1:, :-1], 1)
    if min(known.shape) >= 3 and interior.shape == known.shape:
        z = vertices_padded[1:-1, 1:-1]
        neighbors = (vertices_padded[1:-1, :-2], vertices_padded[1:-1, 2:],
                     vertices_padded[:-2, 1:-1], vertices_padded[2:, 1:-1],
                     vertices_padded[:-2, :-2], vertices_padded[2:, 2:])
        for _ in range(iterations):
            average = sum(neighbors) / len(neighbors)
            z[interior] += factor * (average[interior] - z[interior])
        vertices = z
    row, col = np.indices(fine.elevation.shape)
    native = (col * fine.resolution + fine.origin[0], row * fine.resolution + fine.origin[1])
    ci = np.rint((native[0] - coarse.origin[0]) / coarse.resolution).astype(int)
    ri = np.rint((native[1] - coarse.origin[1]) / coarse.resolution).astype(int)
    on_grid = (ci >= 0) & (ri >= 0) & (ci < known.shape[1]) & (ri < known.shape[0])
    result = np.full(fine.elevation.shape, np.nan)
    used = np.zeros(known.shape, dtype=bool)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        used[dy:dy + quads.shape[0], dx:dx + quads.shape[1]] |= quads
    measured = np.where(used, vertices, np.nan)
    result[on_grid] = measured[ri[on_grid], ci[on_grid]]
    return TerrainModel("smoothed", fine.resolution, fine.origin, result, np.zeros_like(fine.counts))


def build_models(points, settings=None) -> dict[str, TerrainModel]:
    """Build minimum-elevation grids, and nearest-sample the smoothed coarse mesh."""
    settings = settings or ExtractionSettings()
    points = _points(points)
    if not len(points):
        raise ValueError("The selected area contains no finite terrain observations.")
    models = {name: _rasterize(points, getattr(settings, f"{name}_resolution"), settings.max_cells, name)[0]
              for name in ("fine", "intermediate", "coarse")}
    models["smoothed"] = _smooth_mesh(models["coarse"], models["fine"], settings.smooth_iterations,
                                      settings.smooth_factor)
    if settings.interpolate_coarse:
        models["coarse"] = _interpolate(models["coarse"], settings.max_model_interpolation)
    return models


def _fill(z, sigma):
    mask = np.isfinite(z)
    weights = ndimage.gaussian_filter(mask.astype(float), sigma, mode="constant")
    summed = ndimage.gaussian_filter(np.where(mask, z, 0), sigma, mode="constant")
    return np.divide(summed, weights, out=np.full_like(z, np.nan), where=weights >= 0.45)


def _principal_curvature(xx, yy, xy):
    """Principal response and direction of a symmetric local grade-change matrix."""
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    trace = (xx + yy) / 2
    spread = np.hypot((xx - yy) / 2, xy)
    major = trace + np.copysign(spread, trace)
    return major, angle + np.where(trace < 0, np.pi / 2, 0)


def _hessian(z, cell):
    # Reuses the central-difference Hessian design of Virtual Road Surveyor's gradebreaks.py.
    padded = np.pad(z, 1, constant_values=np.nan)
    xx = (padded[1:-1, : -2] - 2 * z + padded[1:-1, 2:]) / cell**2
    yy = (padded[: -2, 1:-1] - 2 * z + padded[2:, 1:-1]) / cell**2
    xy = (padded[: -2, : -2] - padded[: -2, 2:] - padded[2:, : -2] + padded[2:, 2:]) / (4 * cell**2)
    major, angle = _principal_curvature(xx, yy, xy)
    return major, angle, xx, yy, xy


def terrain_derivatives(model: TerrainModel) -> dict[str, np.ndarray]:
    """Return metric terrain derivatives on the observed-cell mask."""
    z, cell, valid = model.elevation, model.resolution, model.valid
    if min(z.shape) < 3:
        raise ValueError("Terrain derivatives need at least three rows and columns.")
    north, east = np.gradient(z, cell)
    grade = np.hypot(east, north)
    normal = np.stack((-east, -north, np.ones_like(z)), axis=-1) / np.hypot(grade, 1)[..., None]
    major, _, xx, yy, xy = _hessian(z, cell)
    ux = np.divide(east, grade, out=np.zeros_like(z), where=grade > 1e-8)
    uy = np.divide(north, grade, out=np.zeros_like(z), where=grade > 1e-8)
    plane = (xx * ux**2 + 2 * xy * ux * uy + yy * uy**2) / (1 + grade**2)**1.5
    transverse = xx * uy**2 - 2 * xy * ux * uy + yy * ux**2
    sun = np.array([-0.5, 0.5, np.sqrt(0.5)])
    pad = np.pad(z, 1, constant_values=np.nan)
    residual = np.zeros_like(z)
    samples = np.zeros(z.shape, dtype=np.uint8)
    for dy, dx in _NEIGHBORS:
        h, w = z.shape
        neighbor = pad[dy + 1:dy + 1 + h, dx + 1:dx + 1 + w]
        error = neighbor - z - (east * dx + north * dy) * cell
        finite = np.isfinite(error)
        residual += np.where(finite, error**2, 0)
        samples += finite
    return {
        "elevation": z, "slope": np.degrees(np.arctan(grade)),
        "aspect": np.where(grade > 1e-8, np.degrees(np.arctan2(-east, -north)) % 360, np.nan),
        "curvature": major, "profile_curvature": plane,
        "plan_curvature": np.divide(transverse, grade, out=np.full_like(z, np.nan), where=grade > 1e-8),
        "density": np.where(valid, model.counts / cell**2, np.nan),
        "roughness": np.sqrt(np.divide(residual, samples, out=np.full_like(z, np.nan), where=samples >= 4)),
        "relief": np.where(valid, ndimage.maximum_filter(np.where(valid, z, -np.inf), 5)
                           - ndimage.minimum_filter(np.where(valid, z, np.inf), 5), np.nan),
        "hillshade": 255 * np.maximum(normal @ sun, 0), "normal_change": np.abs(major) * cell,
    }


_NEIGHBORS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy)


def _paths(mask):
    # Zhang–Suen thinning and pixel-graph rules follow Virtual Road Surveyor network.py.
    pixels = np.pad(mask, 1)
    center = pixels[1:-1, 1:-1]
    neighbors = (pixels[:-2, 1:-1], pixels[:-2, 2:], pixels[1:-1, 2:], pixels[2:, 2:],
                 pixels[2:, 1:-1], pixels[2:, :-2], pixels[1:-1, :-2], pixels[:-2, :-2])
    n, _, e, _, s, _, w, _ = neighbors
    while center.any():
        deleted = False
        for a, b in (((n, e, s), (e, s, w)), ((n, e, w), (n, s, w))):
            degree = sum(neighbors, np.zeros_like(center, dtype=np.uint8))
            turns = sum((~first & second for first, second in zip(neighbors, (*neighbors[1:], neighbors[0]))),
                        np.zeros_like(center, dtype=np.uint8))
            drop = center & (degree >= 2) & (degree <= 6) & (turns == 1)
            drop &= ~(a[0] & a[1] & a[2]) & ~(b[0] & b[1] & b[2])
            deleted |= bool(np.any(drop))
            center[drop] = False
        if not deleted:
            break
    nodes = {tuple(point) for point in np.argwhere(center)}
    graph = {}
    for row, col in sorted(nodes):
        graph[row, col] = {(row + dy, col + dx) for dy, dx in _NEIGHBORS
                           if (row + dy, col + dx) in nodes
                           and (not (dx and dy) or ((row + dy, col) not in nodes and (row, col + dx) not in nodes))}
    terminals = [node for node, neighbors in graph.items() if len(neighbors) != 2]
    visited = set()
    for start in (*terminals, *graph):
        for second in sorted(graph[start]):
            edge = frozenset((start, second))
            if edge in visited:
                continue
            visited.add(edge)
            path = [start, second]
            while len(graph[path[-1]]) == 2 and path[-1] != start:
                following, = graph[path[-1]] - {path[-2]}
                edge = frozenset((path[-1], following))
                if edge in visited:
                    break
                path.append(following)
                visited.add(edge)
            yield np.asarray(path, dtype=int)


def _analysis_model(points, settings):
    best = None
    best_coverage = -1.0
    span = np.ptp(points[:, :2], axis=0)
    uses_covariance = settings.strategy in ("automatic", "direct") and _weight(settings, DIRECT, "direct") > 0
    # Analyze the established intermediate ground model first. The fine minimum
    # grid retains sampling texture that can fragment long lines in scan data.
    for cell in dict.fromkeys((settings.intermediate_resolution, settings.coarse_resolution,
                               settings.fine_resolution)):
        if np.prod(np.ceil(span / cell) + 1) > settings.max_cells:
            continue
        model, addresses = _rasterize(points, cell, settings.max_cells, "analysis")
        if min(model.elevation.shape) < 3:
            continue
        known = model.valid
        footprint = ndimage.binary_fill_holes(ndimage.binary_closing(known, iterations=2)) | known
        coverage = np.count_nonzero(known) / np.count_nonzero(footprint)
        result = (model, addresses if uses_covariance else None)
        if coverage > best_coverage:
            best, best_coverage = result, coverage
        if coverage >= 0.82:
            return result
    if best is None:
        raise ValueError("No ground grid fits this tile. Reduce the tile size or use a coarser resolution.")
    return best


def _proposal(strength, angle, grid, threshold):
    rows, cols = np.where(grid & np.isfinite(strength) & (strength >= threshold))
    theta = angle[rows, cols]
    dx, dy = np.cos(theta), np.sin(theta)
    score = np.where(np.isfinite(strength), strength, 0)
    limit = np.maximum(ndimage.map_coordinates(score, (rows + dy, cols + dx), order=1),
                       ndimage.map_coordinates(score, (rows - dy, cols - dx), order=1))
    result = np.zeros_like(grid)
    keep = strength[rows, cols] >= limit * 0.72
    result[rows[keep], cols[keep]] = True
    return result


def _surface_variation(values):
    """Normalized minimum eigenvalue adapted from Dena Bazazian's MIT implementation."""
    smallest, middle, largest = values.T
    total = np.add(np.add(smallest, middle), largest)
    return np.divide(np.maximum(smallest, 0), np.maximum(total, 1e-10))


def _direct_surface(points, model, addresses, cancelled):
    """Compute batched covariance from measured XYZ moments on local XY neighborhoods."""
    known = model.valid
    count = ndimage.uniform_filter(known.astype(float), 3, mode="constant")
    positions = np.flatnonzero(count >= 5 / 9 - 1e-8)
    if not len(positions):
        return np.zeros(known.shape), np.zeros(known.shape)
    samples = count.ravel()[positions]
    local = points - [*model.origin, np.median(points[:, 2])]

    def average(values):
        accum = np.bincount(addresses, weights=values, minlength=known.size).reshape(known.shape)
        # Normalize each observed bin before combining it with neighbors so that a
        # dense scanner pass cannot overwhelm sparse observations on the other side.
        grid = np.divide(accum, model.counts, out=np.zeros_like(accum), where=known)
        return ndimage.uniform_filter(grid, 3, mode="constant").ravel()[positions] / samples

    mean = np.column_stack([average(local[:, axis]) for axis in range(3)])
    covariance = np.empty((len(positions), 3, 3))
    for i in range(3):
        for j in range(i + 1):
            product = average(local[:, i] * local[:, j])
            covariance[:, i, j] = covariance[:, j, i] = product - mean[:, i] * mean[:, j]
    slopes = np.full((known.size, 2), np.nan)
    variation = np.zeros(known.size)
    for start in range(0, len(positions), 8192):
        _check(cancelled)
        batch = slice(start, start + 8192)
        index = positions[batch]
        values, vectors = np.linalg.eigh(covariance[batch])
        normals = vectors[:, :, 0]
        keep = (np.abs(normals[:, 2]) > 0.12) & (values[:, 1] > model.resolution**2 * 0.04)
        slopes[index[keep]] = -normals[keep, :2] / normals[keep, 2, None]
        variation[index] = _surface_variation(values)
    yy, yx = np.gradient(slopes[:, 1].reshape(known.shape))
    xy, xx = np.gradient(slopes[:, 0].reshape(known.shape))
    curvature, angle = _principal_curvature(xx, yy, (yx + xy) / 2)
    # The smaller covariance eigenvalue modestly boosts a normal-change proposal.
    scale = 1 + np.minimum(variation.reshape(known.shape) * 12, 0.6)
    return np.abs(curvature) * scale, angle


def _side_planes(design, z, mask):
    def fit(mask):
        masked = np.where(mask[..., None], design, 0)
        equations = masked.transpose(0, 2, 1)
        gram = equations @ masked
        rhs = equations @ z[..., None]
        supported = (mask.sum(axis=1) >= 6) & (np.linalg.det(gram) > 8e-5)
        result = np.full((len(mask), 3), np.nan)
        result[supported] = np.linalg.solve(gram[supported], rhs[supported])[:, :, 0]
        residual = z - (design @ result[..., None])[..., 0]
        return result, residual

    _, residual = fit(mask)
    center = np.sort(np.where(mask, np.abs(residual), np.inf), axis=1)
    median = center[np.arange(len(mask)), np.maximum(0, mask.sum(axis=1) // 2 - 1)]
    trimmed = mask & (np.abs(residual) <= np.maximum(0.012, 3.8 * median)[:, None])
    result, residual = fit(trimmed)
    squared = np.where(trimmed, residual**2, 0).sum(axis=1)
    rms = np.sqrt(squared / np.maximum(1, trimmed.sum(axis=1)))
    return result, rms, trimmed.sum(axis=1)


def _raw_cloud(points, model, settings):
    if len(points) < 12000:
        return points
    step = max(min(model.resolution / 2, settings.fit_radius / 7), settings.fine_resolution / 2)
    keys = np.floor((points[:, :2] - model.origin) / step + 0.5).astype(np.int64)
    order = np.lexsort((points[:, 2], keys[:, 1], keys[:, 0]))
    ordered_keys = keys[order]
    keep = np.r_[True, np.any(np.diff(ordered_keys, axis=0), axis=1)]
    return points[order[keep]]


def _classify(left, right, threshold):
    cross = 0.09 * threshold
    # 0 unclassified, 1 convex ridge, 2 concave valley, 3 crest, 4 toe.
    flat = np.minimum(np.abs(left), np.abs(right)) < np.maximum(np.abs(left), np.abs(right)) * 0.35
    return np.select(((left > cross) & (right < -cross), (left < -cross) & (right > cross),
                      flat & (right < left), flat & (right > left)), (1, 2, 3, 4), default=0)


def _measured_intersections(points, model, positions, orientation, score, settings, cancelled):
    cell = model.resolution
    radius = max(settings.fit_radius, 2.55 * cell)
    cloud = _raw_cloud(points, model, settings)
    tree = cKDTree(cloud[:, :2])
    accepted = np.zeros(len(positions), dtype=bool)
    xyz = np.full((len(positions), 3), np.nan)
    confidence = np.zeros(len(positions))
    kinds = np.zeros(len(positions), dtype=np.uint8)
    neighbors = min(len(cloud), 184)
    minimum_angle = np.arctan(settings.minimum_slope_change)
    residual_floor = settings.plane_residual_floor_m
    residual_ceiling = max(0.075, residual_floor)
    for start in range(0, len(positions), 512):
        _check(cancelled)
        batch = slice(start, start + 512)
        rows, cols = positions[batch].T
        local = np.column_stack((cols, rows)) * cell + model.origin
        normal = np.column_stack((np.cos(orientation[batch]), np.sin(orientation[batch])))
        tangent = normal[:, ::-1] * (-1, 1)
        distance, index = tree.query(local, k=neighbors, distance_upper_bound=radius)
        observed = cloud[np.minimum(index, len(cloud) - 1)]
        offsets = observed[..., :2] - local[:, None, :]
        across = np.einsum("nki,ni->nk", offsets, normal)
        along = np.einsum("nki,ni->nk", offsets, tangent)
        design = np.concatenate((np.ones((*across.shape, 1)), offsets / radius), axis=-1)
        ref_z = model.elevation[rows, cols]
        z = observed[..., 2] - ref_z[:, None]
        available = np.isfinite(distance) & (np.abs(along) <= radius * 0.68)
        # The exclusion band keeps a transition from contaminating either side fit.
        near = min(0.46 * cell, radius * 0.16)
        left, err_l, n_left = _side_planes(design, z, available & (across <= -near))
        right, err_r, n_right = _side_planes(design, z, available & (across >= near))
        l_grade = np.sum(left[:, 1:] * normal, axis=1) / radius
        r_grade = np.sum(right[:, 1:] * normal, axis=1) / radius
        delta = r_grade - l_grade
        grades = np.abs(np.arctan(r_grade) - np.arctan(l_grade))
        cross = np.divide(left[:, 0] - right[:, 0], delta, out=np.full_like(delta, np.nan), where=np.abs(delta) > 1e-8)
        errors = np.maximum(err_l, err_r)
        tolerance = np.clip(np.abs(delta) * radius * 0.105, residual_floor, residual_ceiling)
        displacement = 0.68 if settings.strategy == "intersection" else 0.88
        enough = ((grades >= minimum_angle) & (np.abs(cross) <= displacement * cell)
                  & (errors <= tolerance))
        accepted[batch] = enough
        xyz[batch, :2] = local + normal * cross[:, None]
        xyz[batch, 2] = ref_z + left[:, 0] + cross * l_grade
        geometric = np.clip(grades / minimum_angle / 3, 0, 1)
        samples = np.clip(np.minimum(n_left, n_right) / 18, 0, 1)
        residual = np.clip(1 - errors / tolerance, 0, 1)
        confidence[batch] = 0.35 * geometric + 0.21 * samples + 0.25 * residual + 0.19 * score[batch]
        kinds[batch] = _classify(l_grade, r_grade, settings.minimum_slope_change)
    return accepted, xyz, confidence, kinds


def _length(xyz):
    return float(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum())


def _deduplicate(xyz, tolerance):
    keep = np.r_[True, np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) > tolerance]
    return xyz[keep]


def _feature_kind(kinds):
    names = ("Breakline", "Ridge", "Valley", "Top of Slope", "Toe of Slope")
    count = np.bincount(kinds, minlength=len(names))
    winner = int(count.argmax())
    return names[winner] if count[winner] >= len(kinds) * 0.64 else names[0]


def _source_tiles(tiles):
    if isinstance(tiles, np.ndarray):
        return [TerrainTile(tiles)]
    if isinstance(tiles, TerrainTile):
        return [tiles]
    return tiles


def _check(cancelled):
    if cancelled and cancelled():
        raise ExtractionCancelled("Extraction cancelled.")


def _weight(settings, name, short_name):
    return settings.weights.get(name, settings.weights.get(short_name, 1.0))


def _extract_tile(tile, settings, cancelled, report):
    points = _points(tile.points)
    if len(points) < 18 or min(np.ptp(points[:, :2], axis=0)) <= settings.coarse_resolution:
        return [], 0, 0
    model, addresses = _analysis_model(points, settings)
    _check(cancelled)
    cell, known = model.resolution, model.valid
    minimum = settings.minimum_slope_change
    raster_score = np.zeros(known.shape)
    direct_score = np.zeros(known.shape)
    raster_angle = np.zeros(known.shape)
    direct_angle = np.zeros(known.shape)
    raster_weight = _weight(settings, RASTER, "raster")
    direct_weight = _weight(settings, DIRECT, "direct")
    if settings.strategy != "direct" and raster_weight > 0:
        report("Computing slope and curvature")
        curvature, raster_angle, *_ = _hessian(_fill(model.elevation, 0.57), cell)
        strength = np.abs(curvature) * cell
        keep = _proposal(strength, raster_angle, known, minimum * 0.19)
        raster_score[keep] = np.minimum(1, strength[keep] / minimum)
        raster_score *= raster_weight
    if addresses is not None:
        report("Computing local point covariances and normal changes")
        strength, direct_angle = _direct_surface(points, model, addresses, cancelled)
        keep = _proposal(strength, direct_angle, known, minimum * 0.18)
        direct_score[keep] = np.minimum(1, strength[keep] / minimum)
        direct_score *= direct_weight
    del addresses
    locations = np.argwhere((raster_score > 0) | (direct_score > 0))
    if not len(locations):
        return [], 0, 0
    address = tuple(locations.T)
    a, b = raster_score[address], direct_score[address]
    choose_raster = (b == 0) | (a >= b * 1.15)
    angle = np.where(choose_raster, raster_angle[address], direct_angle[address])
    combined = np.maximum(a, b) + 0.35 * np.minimum(a, b) * (1 - np.maximum(a, b))
    report(f"Fitting measured surfaces around {len(locations):,} geometric candidates")
    accepted, vertices, confidence, kinds = _measured_intersections(points, model, locations, angle, combined,
                                                                   settings, cancelled)
    # The lower confidence floor admits a strong single detector, with confidence from the side fits.
    accepted &= confidence >= settings.minimum_confidence
    if settings.strategy == "drainage":
        accepted &= (kinds == 1) | (kinds == 2)
    location_ids = np.full(known.shape, -1, dtype=int)
    location_ids[address] = np.arange(len(locations))
    mask = np.zeros_like(known)
    mask[tuple(locations[accepted].T)] = True
    if tile.bounds is not None:
        minimum_xy = np.asarray(tile.bounds[:2])
        maximum_xy = np.asarray(tile.bounds[2:])
        # The lattice owns each overlap vertex deterministically. With refined XY,
        # a tiny XY excursion at the seam can move points between tiles and break topology.
        centers = locations[:, ::-1] * cell + model.origin
        owned = np.all((centers >= minimum_xy) & (centers < maximum_xy), axis=1)
        mask[tuple(locations[~owned].T)] = False
    report("Connecting accepted breakline vertices")
    found = []
    for path in _paths(mask):
        ids = location_ids[tuple(path.T)]
        points = _deduplicate(vertices[ids], cell * 0.05)
        if len(points) < 2 or _length(points) < min(settings.min_length / 3, cell * 2):
            continue
        used = tuple(name for name, support in ((RASTER, np.mean(a[ids] > 0)), (DIRECT, np.mean(b[ids] > 0)))
                     if support >= 0.12)
        found.append(Feature(points, _feature_kind(kinds[ids]), float(np.mean(confidence[ids])),
                             (*used, INTERSECTION)))
    return found, len(locations), int(accepted.sum())


def _stitch(features, settings, cancelled):
    if settings.gap_distance <= 0 or len(features) < 2:
        return features
    while len(features) > 1:
        _check(cancelled)
        endpoints = []
        for index, feature in enumerate(features):
            line = feature.vertices
            if len(line) < 2 or np.linalg.norm(line[0, :2] - line[-1, :2]) < 1e-8:
                continue
            for end, path in enumerate((line, line[::-1])):
                length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
                anchor = min(len(path) - 1, np.searchsorted(length, settings.gap_distance * 1.5))
                direction = path[0] - path[anchor]
                size = np.linalg.norm(direction[:2])
                if size > 1e-8:
                    endpoints.append((index, end, path[0], direction / size))
        if len(endpoints) < 2:
            return features
        coords = np.asarray([endpoint[2][:2] for endpoint in endpoints])
        pairs = cKDTree(coords).query_pairs(settings.gap_distance, output_type="ndarray")
        choices = {}
        for first, second in pairs:
            a, _, start, outward = endpoints[first]
            b, _, stop, inward = endpoints[second]
            if a == b or min(features[a].confidence, features[b].confidence) < settings.minimum_confidence:
                continue
            if features[a].kind != features[b].kind and "Breakline" not in (features[a].kind, features[b].kind):
                continue
            change = stop - start
            distance = float(np.linalg.norm(change[:2]))
            if distance <= 1e-8:
                # Preserve graph junctions. Existing branches share an exact node.
                continue
            direction = change[:2] / distance
            if min(direction @ outward[:2], -direction @ inward[:2]) < 0.84:
                continue
            difference = abs(change[2] - (outward[2] - inward[2]) * distance / 2)
            if difference > max(0.06, distance * 0.16):
                continue
            for key, other in ((first, second), (second, first)):
                choice = (distance, other)
                if key not in choices or choice < choices[key]:
                    choices[key] = choice
        preferred = sorted((dist, first, second) for first, (dist, second) in choices.items()
                           if first < second and choices.get(second, (0, -1))[1] == first)
        if not preferred:
            break
        removed = set()
        joined = []
        for gap, first, second in preferred:
            a, end_a, *_ = endpoints[first]
            b, end_b, *_ = endpoints[second]
            if a in removed or b in removed:
                continue
            l, r = features[a], features[b]
            left = l.vertices if end_a else l.vertices[::-1]
            right = r.vertices[::-1] if end_b else r.vertices
            span_l, span_r = _length(left), _length(right)
            length = span_l + span_r + gap
            confidence = max(l.confidence, r.confidence) if length <= 1e-8 else (
                (l.confidence * span_l + r.confidence * span_r + min(l.confidence, r.confidence) * gap * 0.5)
                / length)
            kind = r.kind if l.kind == "Breakline" else l.kind
            joined.append(Feature(np.vstack((left, right)), kind, confidence, tuple(dict.fromkeys((*l.algorithms, *r.algorithms))),
                                  l.bridged_m + r.bridged_m + gap))
            removed.update((a, b))
        features = [f for i, f in enumerate(features) if i not in removed] + joined
    return features


def _simplify(xyz, tolerance):
    if len(xyz) < 3:
        return xyz
    pending = [(0, len(xyz) - 1)]
    keep = np.zeros(len(xyz), dtype=bool)
    keep[[0, -1]] = True
    while pending:
        start, stop = pending.pop()
        if stop - start < 2:
            continue
        interior = xyz[start + 1:stop] - xyz[start]
        segment = xyz[stop] - xyz[start]
        norm = segment @ segment
        if norm > 1e-12:
            interior -= np.clip(interior @ segment / norm, 0, 1)[:, None] * segment
        distance = np.linalg.norm(interior, axis=1)
        i = start + 1 + int(np.argmax(distance))
        if distance[i - start - 1] > tolerance:
            keep[i] = True
            pending.extend(((start, i), (i, stop)))
    return xyz[keep]


def _densify(xyz, spacing):
    if spacing <= 0:
        return xyz
    length = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
    at = np.r_[0, np.cumsum(length)]
    count = int(ceil(at[-1] / spacing))
    if count > 1_000_000:
        raise ValueError("Output vertex interval is too small for the extracted length.")
    target = np.unique(np.r_[at, np.arange(count) * spacing])
    return np.column_stack([np.interp(target, at, xyz[:, dim]) for dim in range(3)])


def extract(tiles: Iterable[TerrainTile] | TerrainTile | np.ndarray, settings=None, progress=None, cancelled=None,
            *, total_tiles=None) -> ExtractionResult:
    """Generate connected surveyed-elevation candidates from metric tiles with halos.

    Any core bounds are half-open in X and Y. No partial result is returned on cancellation.
    """
    settings = settings or ExtractionSettings()
    tiles = _source_tiles(tiles)
    if total_tiles is None and hasattr(tiles, "__len__"):
        total_tiles = len(tiles)
    start = perf_counter()
    features = []
    stats = dict(tiles=0, points_processed=0, candidate_edges=0, accepted_vertices=0, rejected_vertices=0,
                 accepted_breaklines=0, rejected_features=0)
    if progress:
        progress(0.0, "Starting terrain extraction")

    for number, tile in enumerate(tiles):
        _check(cancelled)
        if not isinstance(tile, TerrainTile):
            raise TypeError("Extraction requires TerrainTile records or an N-by-3 array.")
        fraction = number / max(total_tiles or (number + 3), number + 1)

        def report(message):
            if progress:
                progress(0.02 + fraction * 0.90, f"{tile.label} | {message}")

        report("Preparing ground observations")
        found, proposed, supported = _extract_tile(tile, settings, cancelled, report)
        features.extend(found)
        stats["tiles"] += 1
        stats["points_processed"] += len(tile.points)
        stats["candidate_edges"] += proposed
        stats["accepted_vertices"] += supported
        stats["rejected_vertices"] += proposed - supported
    _check(cancelled)
    if progress:
        progress(0.94, "Checking continuity and joining supported breaklines")
    stitched = _stitch(features, settings, cancelled)
    final = []
    for feature in stitched:
        _check(cancelled)
        length = _length(feature.vertices) - feature.bridged_m
        if length < settings.min_length or feature.confidence < settings.minimum_confidence:
            continue
        geometry = _simplify(feature.vertices, min(0.022, 0.14 * settings.fine_resolution))
        final.append(replace(feature, vertices=_densify(geometry, settings.output_vertex_spacing)))
    stats["accepted_breaklines"] = len(final)
    stats["rejected_features"] = len(stitched) - len(final)
    stats["elapsed_seconds"] = perf_counter() - start
    if progress:
        progress(1.0, f"Extracted {len(final):,} connected breaklines")
    return ExtractionResult(final, stats)
