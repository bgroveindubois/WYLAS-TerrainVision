"""Project a main-view terrain brush onto the editable TIN."""

import numpy as np
import shapely


_EPSILON = 1e-8


class TinBrushPicker:
    def __init__(self, vertices, triangles, bounds):
        self.vertices, self.triangles, self.bounds = vertices, triangles, bounds
        self.index = shapely.STRtree(shapely.polygons(vertices[triangles, :2]))

    def pick(self, origin, direction, near):
        """Return the frontmost supported XYZ on the camera ray."""
        lower, upper = self.bounds
        moving = np.abs(direction) > 1e-14
        if ((origin < lower - _EPSILON) & ~moving).any() or ((origin > upper + _EPSILON) & ~moving).any():
            return None
        span = np.sort((self.bounds[:, moving] - origin[moving]) / direction[moving], axis=0)
        back, front = float(span[0].max()), min(float(span[1].min()), near)
        if back > front + _EPSILON:
            return None
        ends = origin + np.array([[back], [front]]) * direction
        xy = ends[:, :2]
        probe = shapely.Point(xy[0]) if np.allclose(xy[0], xy[1], rtol=0., atol=_EPSILON) else shapely.LineString(xy)
        rows = self.index.query(probe, predicate="dwithin", distance=_EPSILON)
        if not len(rows):
            return None
        faces = self.vertices[self.triangles[rows]]
        anchor = faces[:, 0]
        ab, ac = faces[:, 1] - anchor, faces[:, 2] - anchor
        normal = np.cross(ab, ac)
        az = normal[:, 2]
        divisor = normal @ direction
        valid = (az != 0.) & (np.abs(divisor) > 1e-12 * np.linalg.norm(normal, axis=1))
        depth = np.divide(np.einsum("ij,ij->i", normal, anchor - origin), divisor,
                          out=np.zeros(len(divisor)), where=valid)
        hit = origin + depth[:, None] * direction
        u, v = self._weights(hit[:, :2] - anchor[:, :2], ab, ac, az)
        inside = valid & (depth >= back - _EPSILON) & (depth <= front + _EPSILON)
        inside &= (u >= -_EPSILON) & (v >= -_EPSILON) & (u + v <= 1. + _EPSILON)
        if inside.any():
            return hit[int(np.argmax(np.where(inside, depth, -np.inf)))]
        return None

    @staticmethod
    def _weights(offset, ab, ac, area):
        dx, dy = offset.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return ((dx * ac[:, 1] - dy * ac[:, 0]) / area, (dy * ab[:, 0] - dx * ab[:, 1]) / area)

    def drape(self, xy, default_z):
        """Project brush outlines on supported terrain, using a nearby Z for gaps."""
        height = np.full(len(xy), default_z, dtype=float)
        coordinates, faces = self.index.query(shapely.points(xy), predicate="covered_by")
        matched = np.full(len(xy), len(self.triangles), dtype=np.intp)
        np.minimum.at(matched, coordinates, faces)
        valid = matched < len(self.triangles)
        vertices = self.vertices[self.triangles[matched[valid]]]
        first = vertices[:, 0]
        ab, ac = vertices[:, 1] - first, vertices[:, 2] - first
        u, v = self._weights(xy[valid] - first[:, :2], ab, ac, ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
        z = first[:, 2] + u * ab[:, 2] + v * ac[:, 2]
        height[valid] = np.where(np.isfinite(z), z, default_z)
        return np.column_stack((xy, height))
