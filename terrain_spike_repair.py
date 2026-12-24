"""Remove isolated TIN height defects without smoothing the surrounding terrain."""

from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy.sparse import csr_matrix

from terrain_drainage import _protected_rows
from terrain_edge_alignment import _survey_tree
from topo_tin import TinMesh, _XY_EPSILON


_BATCH = 16_384
_COS_SHARP_CHANGE = np.cos(np.deg2rad(14.))
_COS_PLANE_AGREEMENT = np.cos(np.deg2rad(10.))


@dataclass(frozen=True)
class SpikeRepairResult:
    mesh: TinMesh
    raised_count: int = 0
    lowered_count: int = 0
    max_shift_m: float = 0.
    skipped_reason: str = ""


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _normals(corners):
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals *= np.where(normals[:, 2:] < 0., -1., 1.)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths, _XY_EPSILON**2)[:, None]
    return normals


def _normal_candidates(vertices, faces, check_cancel):
    normals = np.empty((len(faces), 3), dtype=float)
    for start in range(0, len(faces), _BATCH):
        _check(check_cancel)
        rows = faces[start:start + _BATCH]
        normals[start:start + len(rows)] = _normals(vertices[rows])
    face_vertices = faces.ravel()
    mean = np.column_stack([np.bincount(face_vertices, np.repeat(component, 3), minlength=len(vertices))
                            for component in normals.T])
    mean /= np.maximum(np.linalg.norm(mean, axis=1), _XY_EPSILON)[:, None]
    turns = np.zeros(len(vertices), dtype=np.intp)
    for start in range(0, len(faces), _BATCH):
        _check(check_cancel)
        rows = faces[start:start + _BATCH]
        reference = normals[start:start + len(rows)]
        angle = np.einsum("ijk,ik->ij", mean[rows], reference)
        sharp = (reference[:, 2:3] > _XY_EPSILON) & (angle < _COS_SHARP_CHANGE)
        np.add.at(turns, rows[sharp], 1)
    return normals, turns >= 2


def _mesh_neighborhood(faces, size):
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    first, second = edges.T
    vertices = faces.ravel()
    offsets = np.r_[0, np.cumsum(np.bincount(vertices, minlength=size))]
    incident = np.argsort(vertices, kind="stable") // 3
    graph = csr_matrix((np.ones(2 * len(edges), dtype=bool), (np.r_[first, second], np.r_[second, first])),
                       shape=(size, size))
    return graph, edges[counts != 2], incident, offsets


def _control_faces(fixed, vertices, faces, fixed_xyz, check_cancel):
    if not len(fixed_xyz):
        return
    controls = shapely.STRtree(shapely.points(np.asarray(fixed_xyz, dtype=float)[:, :2]))
    for start in range(0, len(faces), _BATCH):
        _check(check_cancel)
        rows = faces[start:start + _BATCH]
        containing, _ = controls.query(shapely.polygons(vertices[rows, :2]), predicate="covers")
        fixed[rows[containing]] = True


def _surrounds(xy):
    bearings = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
    gaps = np.diff(np.r_[bearings, bearings[0] + 2. * np.pi])
    return gaps.max() < np.pi - .02


def _terrain_plane(offset, scale):
    design = np.column_stack((offset[:, :2] / scale, np.ones(len(offset))))
    z = offset[:, 2]
    coefficients, _, rank, _ = np.linalg.lstsq(design, z, rcond=1e-4)
    if rank < 3:
        return None
    residual = z - design @ coefficients
    center = np.median(residual)
    scatter = 1.4826 * np.median(np.abs(residual - center))
    keep = np.abs(residual - center) <= max(.02, 3. * scatter)
    if keep.sum() < max(4, .75 * len(offset)) or not _surrounds(offset[keep, :2]):
        return None
    if not keep.all():
        coefficients, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=1e-4)
        if rank < 3:
            return None
        residual = z[keep] - design[keep] @ coefficients
    roughness = np.sqrt(np.mean(residual**2))
    slope = coefficients[:2] / scale
    normal = np.r_[-slope, 1.]
    return float(coefficients[2]), slope, normal / np.linalg.norm(normal), float(roughness)


def _visible_offsets(vertices, center_row, neighbors, radius, blockers):
    center = vertices[center_row]
    offsets = vertices[neighbors] - center
    distance = np.linalg.norm(offsets[:, :2], axis=1)
    offsets = offsets[(distance > _XY_EPSILON) & (distance <= radius)]
    if blockers is None or not len(offsets):
        return offsets
    end = offsets[:, :2] + center[:2]
    rays = shapely.linestrings(np.stack((np.broadcast_to(center[:2], end.shape), end), axis=1))
    crossed, _ = blockers.query(rays, predicate="intersects")
    keep = np.ones(len(offsets), dtype=bool)
    keep[crossed] = False
    return offsets[keep]


def _candidate_shift(vertices, faces, normals, row, near, broader, face_ids, spacing):
    near_fit, wide_fit = _terrain_plane(near, spacing), _terrain_plane(broader, spacing)
    if near_fit is None or wide_fit is None:
        return 0.
    shift, slope, normal, roughness = near_fit
    surrounding_shift, _, surrounding_normal, surrounding_noise = wide_fit
    amplitude = abs(shift)
    if (amplitude < max(.05, .10 * spacing, 5. * roughness, 5. * surrounding_noise)
            or abs(shift - surrounding_shift) > max(.015, .20 * amplitude)
            or normal @ surrounding_normal < _COS_PLANE_AGREEMENT):
        return 0.
    neighbors = near[:, 2] - (near[:, :2] @ slope + shift)
    if (neighbors * -np.sign(shift) > .42 * amplitude).any():
        return 0.
    # A genuine single-point defect turns most incident faces away from the
    # surrounding plane. Compare actual face normals before and after moving it.
    old = normals[face_ids] @ normal
    if np.count_nonzero(old < _COS_SHARP_CHANGE) * 2 < len(old):
        return 0.
    local_faces = faces[face_ids]
    corners = vertices[local_faces].copy()
    corners[:, :, 2] += (local_faces == row) * shift
    revised = _normals(corners) @ normal
    if np.median(revised) < _COS_PLANE_AGREEMENT or np.median(1. - revised) > .35 * np.median(1. - old):
        return 0.
    return shift


def repair_isolated_spikes(mesh, cell_size_m, *, breaklines=(), fixed_xyz=(), resources=None, check_cancel=None,
                           progress=None):
    """Repair steep isolated defects supported by matching TIN neighborhoods.

    Each candidate is left out of both terrain fits. A height change needs
    agreement between the immediately adjacent terrain and a broader ring on
    the same side of survey edges and coverage boundaries.
    """
    spacing = float(cell_size_m)
    if not np.isfinite(spacing) or spacing <= _XY_EPSILON:
        raise ValueError("TIN spike repair requires a positive terrain cell size.")
    _check(check_cancel)
    vertices, faces = mesh.vertices, mesh.triangles
    if not len(faces):
        return SpikeRepairResult(mesh)
    if resources is not None and 250 * len(vertices) + 384 * len(faces) > resources.memory_bytes:
        return SpikeRepairResult(mesh, skipped_reason="TIN spike repair exceeds the terrain RAM limit.")
    if progress is not None:
        progress(0., "Checking TIN face normals for isolated spikes")
    normals, sharp = _normal_candidates(vertices, faces, check_cancel)
    if not sharp.any():
        return SpikeRepairResult(mesh)
    graph, boundary_edges, incident, offsets = _mesh_neighborhood(faces, len(vertices))
    paths = tuple(np.asarray(path, dtype=float) for path in breaklines if len(path) >= 2)
    protected = _protected_rows(vertices, np.unique(boundary_edges), paths, fixed_xyz, check_cancel)
    _control_faces(protected, vertices, faces, fixed_xyz, check_cancel)
    candidates = np.flatnonzero(sharp & ~protected & (np.diff(graph.indptr) >= 4))
    if not len(candidates):
        return SpikeRepairResult(mesh)
    survey = _survey_tree(paths)
    boundary = shapely.linestrings(vertices[boundary_edges, :2])
    constrained = boundary if survey is None else np.concatenate((boundary, survey.geometries))
    blockers = shapely.STRtree(constrained) if len(constrained) else None
    shifts = np.zeros(len(vertices))
    radius = 4. * spacing
    for index, row in enumerate(candidates):
        if index % 128 == 0:
            _check(check_cancel)
            if progress is not None:
                progress(.35 + .65 * index / len(candidates), "Comparing narrow and broad TIN neighborhoods")
        first = graph.indices[graph.indptr[row]:graph.indptr[row + 1]]
        near = _visible_offsets(vertices, row, first, radius, blockers)
        if len(near) < 4 or not _surrounds(near[:, :2]):
            continue
        adjacent = np.unique(np.concatenate([graph.indices[graph.indptr[n]:graph.indptr[n + 1]] for n in first]))
        distant = np.setdiff1d(adjacent, np.r_[first, row])
        broader = _visible_offsets(vertices, row, distant, radius, blockers)
        if len(broader) < 6 or not _surrounds(broader[:, :2]):
            continue
        face_ids = incident[offsets[row]:offsets[row + 1]]
        shifts[row] = _candidate_shift(vertices, faces, normals, row, near, broader, face_ids, spacing)
    _check(check_cancel)
    if progress is not None:
        progress(1., "TIN spike repair complete")
    raised = int(np.count_nonzero(shifts > 0.))
    lowered = int(np.count_nonzero(shifts < 0.))
    if not raised and not lowered:
        return SpikeRepairResult(mesh)
    adjusted = vertices.copy()
    adjusted[:, 2] += shifts
    return SpikeRepairResult(replace(mesh, vertices=adjusted), raised, lowered, float(np.max(np.abs(shifts))))
