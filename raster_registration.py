"""Bounded inverse resampling of image bands in project XY coordinates."""

from dataclasses import dataclass
from math import ceil

from affine import Affine
import numpy as np
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

from survey_registration import apply_registration, forward_registration_bounds, inverse_registration_xy


@dataclass(frozen=True)
class RasterGrid:
    transform: Affine
    width: int
    height: int

    @classmethod
    def from_corners(cls, corners, width, height):
        origin, right, bottom = np.asarray(corners, dtype=float)[:3]
        u, v = (right - origin) / width, (bottom - origin) / height
        return cls(Affine(u[0], v[0], origin[0], u[1], v[1], origin[1]), width, height)

    @property
    def corners(self):
        return np.array([self.transform * point for point in ((0, 0), (self.width, 0), (0, self.height),
                                                               (self.width, self.height))])

    def windows(self, tile=256):
        for row in range(0, self.height, tile):
            for column in range(0, self.width, tile):
                yield Window(column, row, min(tile, self.width - column), min(tile, self.height - row))


def needs_xy_warp(recipes):
    return any(recipe.get("local") and np.any(np.asarray(recipe["local"]["offsets_xyz_m"])[:, :2])
               for recipe in recipes)


class RasterAdjustment:
    """Map target pixel centers back to a source raster in normalized project XY."""

    def __init__(self, source, recipes, meters_per_unit, max_side=None):
        self.source = source
        self.recipes = tuple(recipes)
        self.factor = meters_per_unit
        self._source_inverse = ~source.transform
        affine_xy = bound_xy = source.corners * self.factor
        for recipe in self.recipes:
            affine_xy = apply_registration({key: value for key, value in recipe.items() if key != "local"},
                                           affine_xy, xy_only=True)
            bound_xy = self._forward_envelope(recipe, bound_xy)
        bounds = bound_xy / self.factor
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        aligned = RasterGrid.from_corners(affine_xy / self.factor, source.width, source.height)
        inverse = ~aligned.transform
        steps = 1 / np.hypot([inverse.a, inverse.b], [inverse.d, inverse.e])
        width, height = (high - low) / steps
        if max_side:
            steps *= max(1., max(width, height) / max_side)
        width, height = np.ceil((high - low) / steps).astype(int)
        if max_side:
            width, height = min(width, max_side), min(height, max_side)
        transform = Affine(steps[0], 0, low[0], 0, -steps[1], high[1])
        self.target = RasterGrid(transform, max(1, width), max(1, height))

    @staticmethod
    def _forward_envelope(recipe, outline):
        if not needs_xy_warp((recipe,)):
            return apply_registration(recipe, outline, xy_only=True)
        left, bottom, right, top = forward_registration_bounds(recipe, np.r_[outline.min(axis=0), outline.max(axis=0)])
        return np.array([[left, bottom], [right, bottom], [left, top], [right, top]])

    def _source_coordinates(self, window):
        grid = self.target.transform
        rows, columns = np.indices((int(window.height), int(window.width)), dtype=float)
        columns += window.col_off + .5
        rows += window.row_off + .5
        x, y = grid * (columns, rows)
        xy = np.column_stack((x.ravel(), y.ravel())) * self.factor
        for recipe in reversed(self.recipes):
            xy = inverse_registration_xy(recipe, xy)
        columns, rows = self._source_inverse * (xy / self.factor).T
        return np.array([rows - .5, columns - .5]).reshape(2, int(window.height), int(window.width))

    def read(self, window, read_source, band_count, dtype, *, fill=0, nearest=False):
        """Return a target tile's native-dtype pixels and normalized alpha coverage."""
        coordinates = self._source_coordinates(window)
        return self._sample(coordinates, read_source, band_count, np.dtype(dtype), fill, int(not nearest))

    def _sample(self, coordinates, read_source, count, dtype, fill, order):
        shape = coordinates.shape[1:]
        data = np.full((count, *shape), fill, dtype=dtype)
        mask = np.zeros(shape, dtype=np.float32)
        limit = np.array([self.source.height, self.source.width])
        inside = ((coordinates >= -.5) & (coordinates < limit[:, None, None] - .5)).all(axis=0)
        if not inside.any():
            return data, mask

        points = coordinates[:, inside]
        start = np.maximum(0, np.floor(points.min(axis=1)).astype(int))
        stop = np.minimum(limit, np.floor(points.max(axis=1)).astype(int) + 2)
        height, width = stop - start
        if width * height > 1_048_576:
            # Subdivide target samples when rotated or anisotropic input would require a large source window.
            axis = 1 + int(shape[1] > shape[0])
            data_parts, mask_parts = zip(*(self._sample(part, read_source, count, dtype, fill, order)
                                           for part in np.array_split(coordinates, 2, axis=axis)))
            return np.concatenate(data_parts, axis=axis), np.concatenate(mask_parts, axis=axis - 1)

        values, weights = read_source(Window(int(start[1]), int(start[0]), int(width), int(height)))
        positions = points - start[:, None]
        coverage = map_coordinates(weights, positions, order=order, mode="nearest", prefilter=False)
        mask[inside] = coverage
        for output, band in zip(data, values):
            if order == 0:
                sampled = map_coordinates(band, positions, order=0, mode="nearest", prefilter=False)
                sampled[coverage == 0] = fill
            else:
                weighted = np.zeros(band.shape, dtype=np.result_type(dtype, np.float32))
                np.multiply(band, weights, out=weighted, where=weights > 0)
                numerator = map_coordinates(weighted, positions, order=order, mode="nearest", prefilter=False)
                sampled = np.divide(numerator, coverage, out=np.full_like(numerator, fill), where=coverage > 0)
                if np.issubdtype(dtype, np.integer):
                    info = np.iinfo(dtype)
                    sampled = np.rint(sampled).clip(info.min, info.max)
            output[inside] = sampled.astype(dtype)
        return data, mask
