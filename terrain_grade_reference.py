"""Use measured last-low cells to infer the local slope of a supported surface."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from terrain_ground_sampling import sparse_ground_indices


_RADIUS = 2
_OFFSETS = np.stack(np.meshgrid(np.arange(-_RADIUS, _RADIUS + 1),
                               np.arange(-_RADIUS, _RADIUS + 1)), axis=-1).reshape(-1, 2)
_QUERY_BATCH = 16_384
_NEIGHBOR_BYTES = 160 * len(_OFFSETS)
_RESULT_BYTES = 3 * np.dtype(np.float64).itemsize + np.dtype(bool).itemsize


@dataclass(frozen=True)
class TerrainGradeSamples:
    """Gradient in m/m, elevation in metres, and the mask of supported queries."""

    gradient: np.ndarray
    elevation: np.ndarray
    supported: np.ndarray


class TerrainGradeReference:
    """Index measured XY-cell minima and fit local elevations on demand."""

    def __init__(self, reference_xyz, spacing_m, *, max_roughness_m=.03048,
                 resources=None, check_cancel=None):
        if not all(isfinite(value) and value > 0. for value in (spacing_m, max_roughness_m)):
            raise ValueError("Terrain reference spacing and roughness tolerance must be positive distances.")
        points = np.asarray(reference_xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Terrain grade reference needs finite metric XYZ coordinates.")
        self.spacing_m = spacing_m
        self.max_roughness_m = max_roughness_m
        self._budget = None if resources is None else resources.memory_bytes
        self._resident = 0
        self._grid = None
        if check_cancel is not None:
            check_cancel()
        if not len(points):
            self._points = points
            return
        if self._budget is not None and 144 * len(points) > self._budget:
            raise ValueError("The terrain grade reference exceeds the terrain RAM limit.")
        rows = sparse_ground_indices(points, spacing_m, lowest_xy=True, check_cancel=check_cancel)
        # Use the same lattice as the site builder, even for negative coordinates.
        origin = np.floor(points[:, :2].min(axis=0) / spacing_m) * spacing_m
        self._xy_origin, self._z_origin = origin, points[rows[0], 2]
        self._points = points[rows]
        self._points[:, :2] = (self._points[:, :2] - origin) / spacing_m
        self._points[:, 2] -= self._z_origin
        cells = np.floor(self._points[:, :2]).astype(np.int64)
        self._shape = cells.max(axis=0) + 1
        cell_count = int(self._shape[0]) * int(self._shape[1])
        if cell_count > np.iinfo(np.int64).max:
            raise ValueError("The terrain is too wide for its grade-reference spacing.")
        self._stride = self._shape[1]
        indices = cells[:, 0] * self._stride + cells[:, 1]
        if check_cancel is not None:
            check_cancel()
        grid_bytes = cell_count * np.dtype(np.intp).itemsize
        if (cell_count <= max(4096, 4 * len(rows))
                and (self._budget is None or grid_bytes + self._points.nbytes < self._budget // 2)):
            self._grid = np.full(cell_count, -1, dtype=np.intp)
            self._grid[indices] = np.arange(len(rows), dtype=np.intp)
            self._resident = self._points.nbytes + self._grid.nbytes
        else:
            order = np.argsort(indices)
            self._keys = indices[order]
            self._points = self._points[order]
            self._resident = self._points.nbytes + self._keys.nbytes

    def _neighbors(self, xy):
        cells = np.floor(xy).astype(np.int64)[:, None, :] + _OFFSETS
        inside = ((cells >= 0) & (cells < self._shape)).all(axis=-1)
        cells[~inside] = 0
        keys = cells[:, :, 0] * self._stride + cells[:, :, 1]
        if self._grid is not None:
            rows = self._grid[keys]
            inside &= rows >= 0
        else:
            rows = np.searchsorted(self._keys, keys).clip(max=len(self._keys) - 1)
            inside &= self._keys[rows] == keys
        rows[~inside] = 0
        return self._points[rows], inside

    def _fit(self, xy):
        points, occupied = self._neighbors(xy)
        offsets = points[:, :, :2] - xy[:, None, :]
        # The coordinate at an unoccupied cell is an indexing placeholder.
        offsets[~occupied] = 0.
        elevation = np.where(occupied, points[:, :, 2], 0.)
        dx, dy = np.moveaxis(offsets, 2, 0)
        distance2 = dx * dx + dy * dy
        support = (occupied.sum(axis=1) >= 6)
        support &= (occupied & (distance2 <= 1.25 ** 2)).any(axis=1)
        # Support in each quadrant keeps the query inside the convex hull
        # of its nearby measured points, even at a diagonal coverage edge.
        left, right = dx < 0., dx > 0.
        below, above = dy < 0., dy > 0.
        support &= (left & below).any(axis=1) & (left & above).any(axis=1)
        support &= (right & below).any(axis=1) & (right & above).any(axis=1)

        weight = occupied / (1. + distance2)
        total = weight.sum(axis=1)
        weight /= np.where(total > 0., total, 1.)[:, None]
        mx = (weight * dx).sum(axis=1)
        my = (weight * dy).sum(axis=1)
        mz = (weight * elevation).sum(axis=1)
        x, y, z = dx - mx[:, None], dy - my[:, None], elevation - mz[:, None]
        wx, wy = weight * x, weight * y
        xx, yy, xy_cov = (wx * x).sum(axis=1), (wy * y).sum(axis=1), (wx * y).sum(axis=1)
        xz, yz = (wx * z).sum(axis=1), (wy * z).sum(axis=1)
        determinant = xx * yy - xy_cov * xy_cov
        spread = determinant > .16 * (xx + yy)
        scale = np.where(spread, determinant, 1.)
        sx = (yy * xz - xy_cov * yz) / scale
        sy = (xx * yz - xy_cov * xz) / scale
        trend = sx[:, None] * x + sy[:, None] * y
        residual = z - trend
        roughness = np.sqrt((weight * residual ** 2).sum(axis=1))
        signal = np.sqrt((weight * trend ** 2).sum(axis=1))
        rise = np.hypot(sx, sy)
        # The fit needs a stronger trend than the noise, and a single
        # steep discontinuity must not supply a false contour direction.
        support &= spread & (roughness <= self.max_roughness_m)
        support &= (signal > roughness) & (rise > .001 * self.spacing_m)
        gradient = np.column_stack((sx, sy)) / self.spacing_m
        estimated = self._z_origin + mz - sx * mx - sy * my
        gradient[~support], estimated[~support] = np.nan, np.nan
        return gradient, estimated, support

    def sample(self, xy, *, check_cancel=None):
        """Infer grade only at positions with a coherent measured neighborhood."""
        queries = np.asarray(xy, dtype=np.float64)
        if queries.ndim != 2 or queries.shape[1] != 2 or not np.isfinite(queries).all():
            raise ValueError("Terrain grade queries need finite metric XY coordinates.")
        if check_cancel is not None:
            check_cancel()
        available = None if self._budget is None else self._budget - self._resident - _RESULT_BYTES * len(queries)
        minimum = _NEIGHBOR_BYTES if len(queries) and len(self._points) else 0
        if available is not None and available < minimum:
            raise ValueError("Terrain grade queries exceed the terrain RAM limit.")
        batch = _QUERY_BATCH if available is None else min(_QUERY_BATCH, max(1, available // _NEIGHBOR_BYTES))
        gradients = np.full((len(queries), 2), np.nan)
        elevations = np.full(len(queries), np.nan)
        supported = np.zeros(len(queries), dtype=bool)
        if len(self._points):
            for first in range(0, len(queries), batch):
                if check_cancel is not None:
                    check_cancel()
                points = (queries[first:first + batch] - self._xy_origin) / self.spacing_m
                rows = np.flatnonzero(((points >= 0.) & (points < self._shape)).all(axis=1))
                if len(rows):
                    gradients[first + rows], elevations[first + rows], supported[first + rows] = self._fit(points[rows])
        return TerrainGradeSamples(gradients, elevations, supported)
