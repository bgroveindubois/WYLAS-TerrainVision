"""Compute ground normals at a metric Poisson disk sampling scale."""

from dataclasses import dataclass
from math import floor, isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from terrain_ground_sampling import sparse_ground_indices


DEFAULT_NORMAL_SPACING_M = .6096
_QUERY_BATCH = 65_536
_FIT_BATCH = 2048
_FIT_NEIGHBORS = 32
_FIT_RADII = (2., 3., 4.)
_MAX_FACE_EDGE = 2.75
_MAX_FACE_CENTER_GAP = 1.4
_FLAT_TOLERANCE = 1e-12
_FACE_TOLERANCE = 1e-10


@dataclass(frozen=True)
class TerrainNormals:
    normals: np.ndarray
    dip_deg: np.ndarray
    azimuth_deg: np.ndarray
    sample_indices: np.ndarray
    face_count: int

    @property
    def valid(self):
        return np.isfinite(self.dip_deg)


def _memory(resources, required):
    if resources is not None and required > resources.memory_bytes:
        raise ValueError("Terrain normals exceed the terrain RAM limit. Increase Poisson spacing or the RAM limit.")


def _validate(xyz, spacing, check):
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Terrain normals need an array of metric XYZ points.")
    if not isfinite(spacing) or spacing <= 0.:
        raise ValueError("Poisson disk spacing must be a positive finite distance.")
    for start in range(0, len(points), _QUERY_BATCH):
        check()
        if not np.isfinite(points[start:start + _QUERY_BATCH]).all():
            raise ValueError("Terrain normals need finite XYZ points.")
    return points


def _poisson_disk(points, spacing, resources, check, progress=None):
    if not len(points):
        return np.empty(0, dtype=np.intp)
    # Preselect measured returns in half-width cells to avoid processing dense
    # stacks as darts. The subsequent disk test supplies the actual separation.
    _memory(resources, 64 * len(points) + 192 * min(len(points), 250_000))
    candidates = sparse_ground_indices(points, .5 * spacing, check_cancel=check)
    _memory(resources, 24 * len(points) + 264 * len(candidates))
    coords = points[candidates, :2]
    order = np.lexsort((points[candidates, 2], coords[:, 1], coords[:, 0]))
    order = order[np.random.default_rng(0).permutation(len(order))]
    local = (coords[order] - coords.min(axis=0)) / spacing
    accepted = np.empty(len(order), dtype=bool)
    cells = {}
    offsets = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for start in range(0, len(local), _QUERY_BATCH):
        check()
        for row, (x, y) in enumerate(local[start:start + _QUERY_BATCH], start):
            col, line = floor(x), floor(y)
            clear = True
            for i, j in offsets:
                near = cells.get((col + i, line + j), ())
                if any((x - a)**2 + (y - b)**2 < 1. for a, b in near):
                    clear = False
                    break
            if clear:
                cells.setdefault((col, line), []).append((x, y))
            accepted[row] = clear
        if progress is not None:
            progress(.25 * (row + 1) / len(local), "Sampling measured ground with Poisson disks")
    check()
    return np.sort(candidates[order[accepted]])


def poisson_disk_indices(xyz_m, spacing_m=DEFAULT_NORMAL_SPACING_M, *, resources=None, check_cancel=None):
    """Select original measured rows with at least the requested XY separation."""
    check = (lambda: None) if check_cancel is None else check_cancel
    points = _validate(xyz_m, spacing_m, check)
    return _poisson_disk(points, spacing_m, resources, check)


def _supported_faces(points, faces, tree, workers, check):
    support = np.empty(len(faces), dtype=bool)
    for start in range(0, len(faces), _QUERY_BATCH):
        check()
        block = faces[start:start + _QUERY_BATCH]
        xy = points[block, :2]
        lengths = np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=-1)
        ab, ac = (xy[:, 1:] - xy[:, :1]).transpose(1, 0, 2)
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        close = tree.query(xy.mean(axis=1), workers=workers)[0] <= _MAX_FACE_CENTER_GAP
        support[start:start + len(block)] = close & (lengths.max(axis=1) <= _MAX_FACE_EDGE) & (abs(area) > 1e-8)
    return support


def _face_normals(points, faces, check):
    # Area-weighted incident normals supply the fallback at unsupported fits.
    normal = np.zeros_like(points)
    for start in range(0, len(faces), _QUERY_BATCH):
        check()
        block = faces[start:start + _QUERY_BATCH]
        xyz = points[block]
        vectors = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        vectors[vectors[:, 2] < 0.] *= -1.
        for corner in block.T:
            np.add.at(normal, corner, vectors)
    return normal


def _component_ids(faces, count):
    start, end = faces[:, [0, 0, 1]].ravel(), faces[:, [1, 2, 2]].ravel()
    graph = csr_matrix((np.ones(len(start), dtype=bool), (start, end)), shape=(count, count))
    return connected_components(graph, directed=False, return_labels=True)[1]


def _fit_quadratics(offsets, distances, eligible):
    x, y, z = offsets.transpose(2, 0, 1)
    design = np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)
    weights = np.exp(-distances**2 / 8.)
    slopes = np.full((len(x), 2), np.nan)
    for radius in _FIT_RADII:
        available = eligible & (distances <= radius)
        fitting = np.flatnonzero(np.isnan(slopes[:, 0]) & (available.sum(axis=1) >= 6))
        if not len(fitting):
            continue
        a = design[fitting]
        weighted = a * (weights[fitting] * available[fitting])[:, :, None]
        system = weighted.transpose(0, 2, 1) @ a
        eigenvalues = np.linalg.eigvalsh(system)
        stable = eigenvalues[:, 0] > 1e-10 * eigenvalues[:, -1]
        chosen = fitting[stable]
        if len(chosen):
            rhs = weighted[stable].transpose(0, 2, 1) @ z[chosen, :, None]
            coefficients = np.linalg.solve(system[stable], rhs)[:, :, 0]
            slopes[chosen] = coefficients[:, 1:3]
    return slopes


def _vertex_normals(points, faces, tree, workers, batch, report, check):
    normal = _face_normals(points, faces, check)
    vertices = np.flatnonzero(normal[:, 2] > 0.)
    components = _component_ids(faces, len(points))
    k = min(_FIT_NEIGHBORS, len(points))
    for start in range(0, len(vertices), batch):
        check()
        rows = vertices[start:start + batch]
        distances, nearby = tree.query(points[rows, :2], k=k, distance_upper_bound=_FIT_RADII[-1], workers=workers)
        available = nearby < len(points)
        nearby = np.where(available, nearby, rows[:, None])
        local = points[nearby] - points[rows, None]
        available &= components[nearby] == components[rows, None]
        slopes = _fit_quadratics(local, distances, available)
        good = np.isfinite(slopes).all(axis=1)
        normal[rows[good], :2] = -slopes[good]
        normal[rows[good], 2] = 1.
        report(.42 + .33 * (start + len(rows)) / len(vertices), "Fitting local quadratic ground normals")
    normal[vertices] /= np.linalg.norm(normal[vertices], axis=1)[:, None]
    return normal


def _barycentric(tin, faces, xy):
    transform = tin.transform[faces]
    weight = np.einsum("ijk,ik->ij", transform[:, :2], xy - transform[:, 2])
    return np.column_stack((weight, 1. - weight.sum(axis=1)))


def _supported_positions(tin, supported, xy):
    located = tin.find_simplex(xy, tol=_FACE_TOLERANCE)
    rows = np.flatnonzero(located >= 0)
    faces = located[rows]
    weights = _barycentric(tin, faces, xy[rows])
    # A point on a shared boundary can be assigned to its rejected neighbor
    # by Qhull. Use the supported face on the other side when the weight is zero.
    rejected = np.flatnonzero(~supported[faces])
    if len(rejected):
        adjacent = tin.neighbors[faces[rejected]]
        touching = ((weights[rejected] <= _FACE_TOLERANCE) & (adjacent >= 0)
                    & supported[np.maximum(adjacent, 0)])
        recovered, side = np.nonzero(touching)
        targets = rejected[recovered]
        faces[targets] = adjacent[recovered, side]
        weights[targets] = _barycentric(tin, faces[targets], xy[rows[targets]])
    keep = supported[faces] & np.isfinite(weights).all(axis=1)
    weights = np.maximum(weights[keep], 0.)
    weights /= weights.sum(axis=1)[:, None]
    return rows[keep], faces[keep], weights


def _interpolate(points, origin, spacing, tin, supported, at_vertices, normals, report, check):
    for start in range(0, len(points), _QUERY_BATCH):
        check()
        block = points[start:start + _QUERY_BATCH]
        xy = (block[:, :2] - origin[:2]) / spacing
        rows, faces, weights = _supported_positions(tin, supported, xy)
        values = np.einsum("ij,ijk->ik", weights, at_vertices[tin.simplices[faces]])
        normals[start + rows] = values / np.linalg.norm(values, axis=1)[:, None]
        end = start + len(block)
        report(.75 + .24 * end / len(points), "Interpolating terrain normals onto ground returns")


def _angles(normals):
    dips = np.degrees(np.arctan2(np.hypot(normals[:, 0], normals[:, 1]), normals[:, 2]))
    flat = dips <= np.degrees(_FLAT_TOLERANCE)
    dips[flat] = 0.
    normals[flat] = (0., 0., 1.)
    azimuth = np.mod(np.degrees(np.arctan2(normals[:, 0], normals[:, 1])), 360.)
    azimuth[azimuth >= 360.] = 0.
    azimuth[flat] = np.nan
    return dips, azimuth


def compute_terrain_normals(xyz_m, spacing_m=DEFAULT_NORMAL_SPACING_M, *, resources=None, progress=None,
                            check_cancel=None):
    """Return upward ENZ normals, dip and downslope bearings on supported ground rows.

    Input XYZ uses meters. Coverage gaps carry NaN. Flat ground has a valid
    zero dip and no azimuth because it has no preferred downhill direction.
    """
    check = (lambda: None) if check_cancel is None else check_cancel
    report = (lambda _fraction, _message: None) if progress is None else progress
    points = _validate(xyz_m, spacing_m, check)
    report(0., "Sampling measured ground with Poisson disks")
    samples = _poisson_disk(points, spacing_m, resources, check, report)
    persistent = 96 * len(points) + 750 * len(samples)
    _memory(resources, persistent)
    batch = _FIT_BATCH if resources is None else max(1, min(_FIT_BATCH, (resources.memory_bytes - persistent) // 6000))
    normals = np.full(points.shape, np.nan)
    count = 0
    if len(samples) >= 3:
        report(.28, "Building the Poisson-sampled ground TIN")
        origin = points[samples[0]]
        local = (points[samples] - origin) / spacing_m
        if not np.isfinite(local).all():
            raise ValueError("Terrain coordinates exceed the numeric range for the selected spacing.")
        workers = 1 if resources is None else max(1, resources.cpu_workers)
        check()
        try:
            tin = Delaunay(local[:, :2])
        except QhullError:
            tin = None
        check()
        if tin is not None:
            tree = cKDTree(local[:, :2])
            supported = _supported_faces(local, tin.simplices, tree, workers, check)
            faces = tin.simplices[supported]
            count = len(faces)
            if count:
                at_vertices = _vertex_normals(local, faces, tree, workers, batch, report, check)
                _interpolate(points, origin, spacing_m, tin, supported, at_vertices, normals, report, check)
                included = at_vertices[:, 2] > 0.
                normals[samples[included]] = at_vertices[included]
    check()
    dips, azimuth = _angles(normals)
    report(1., "Terrain normals ready")
    return TerrainNormals(normals, dips, azimuth, samples, count)
