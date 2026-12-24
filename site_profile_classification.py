"""Sample the actual terrain TIN faces for point-cloud classification."""

import numpy as np
import shapely

from terrain_engine import ExtractionCancelled


_QUERY_BATCH = 65_536


class TinElevationSampler:
    """Index the supported triangles of a metric TIN once for many XY queries."""

    def __init__(self, mesh):
        faces = np.asarray(mesh.vertices, dtype=float)[mesh.triangles]
        origin = faces[:, 0]
        ab, ac = faces[:, 1] - origin, faces[:, 2] - origin
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        valid = np.isfinite(faces).all(axis=(1, 2)) & (area != 0.)
        self._tree = shapely.STRtree(shapely.polygons(faces[valid, :, :2]))
        self._origin = origin[valid]
        self._ab, self._ac = ab[valid], ac[valid]
        self._area = area[valid]

    def elevations(self, xy, *, cancelled=lambda: False):
        """Return metric elevations at Nx2 XY locations, with NaN off the mesh."""
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("TIN sampling needs an array of XY coordinates.")
        result = np.full(len(xy), np.nan)
        face_count = len(self._origin)
        for start in range(0, len(xy), _QUERY_BATCH):
            if cancelled():
                raise ExtractionCancelled("Terrain classification cancelled.")
            if not face_count:
                break
            block = xy[start:start + _QUERY_BATCH]
            finite = np.flatnonzero(np.isfinite(block).all(axis=1))
            # Query the actual polygons and include their boundaries. Rebuilding
            # a Delaunay triangulation could fill holes or cross a constraint.
            points, faces = self._tree.query(shapely.points(block[finite]), predicate="covered_by")
            hit = np.full(len(finite), face_count, dtype=np.intp)
            np.minimum.at(hit, points, faces)
            covered = hit < face_count
            rows, faces = finite[covered], hit[covered]
            origin = self._origin[faces]
            dx, dy = (block[rows] - origin[:, :2]).T
            ab, ac = self._ab[faces], self._ac[faces]
            area = self._area[faces]
            b = (dx * ac[:, 1] - dy * ac[:, 0]) / area
            c = (ab[:, 0] * dy - ab[:, 1] * dx) / area
            result[start + rows] = origin[:, 2] + b * ab[:, 2] + c * ac[:, 2]
        return result
