"""Offline NAD83(2011) ellipsoid-to-NAVD88 conversion using official NOAA grids."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
import rasterio


GEOID_MODELS = {
    "geoid18_conus": "g2018u0",
    "geoid12b_conus": "g2012bu0",
    "geoid12b_alaska": "g2012ba0",
}


@lru_cache(maxsize=3)
def _load_grid(path, model, _size, _modified):
    try:
        with rasterio.open(path) as grid:
            tags = grid.tags()
            description = tags.get("TIFFTAG_IMAGEDESCRIPTION", "").casefold()
            if (grid.count != 1 or min(grid.width, grid.height) < 2 or grid.crs is None or grid.crs.to_epsg() != 6319 or
                    tags.get("target_crs_epsg_code") != "5703" or
                    tags.get("TYPE") != "VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL" or
                    GEOID_MODELS[model] not in description):
                raise ValueError("Choose the official PROJ GeoTIFF for the selected NOAA geoid model and region.")
            geometry = grid.transform
            if geometry.b != 0 or geometry.d != 0 or geometry.a <= 0 or geometry.e >= 0:
                raise ValueError("The geoid grid must use a north-up geographic pixel layout.")
            values = np.asarray(grid.read(1, masked=True).astype(np.float32).filled(np.nan))
            values.flags.writeable = False
            return values, ~geometry, (grid.bounds.left + grid.bounds.right) / 2
    except (OSError, rasterio.errors.RasterioError) as error:
        raise ValueError(f"Could not read geoid grid {Path(path).name}: {error}") from error


class GeoidTransform:
    def __init__(self, model, grid_path, project_crs, horizontal_factor, vertical_factor):
        if model not in GEOID_MODELS:
            raise ValueError(f"Unknown geoid model: {model}")
        horizontal = self.validate_crs(project_crs)
        self._geographic = Transformer.from_crs(horizontal, CRS.from_epsg(6318), always_xy=True, allow_ballpark=False)
        self._xy_factor = float(horizontal_factor) / horizontal.axis_info[0].unit_conversion_factor
        self._z_factor = float(vertical_factor)
        if not np.isfinite((self._xy_factor, self._z_factor)).all() or min(self._xy_factor, self._z_factor) <= 0:
            raise ValueError("Geoid conversion requires positive linear project XY and Z units.")
        grid = Path(grid_path).resolve()
        try:
            signature = grid.stat()
        except OSError as error:
            raise ValueError(f"Locate the offline grid for the selected model: {grid.name}") from error
        self._values, self._pixels, self._center_lon = _load_grid(grid, model, signature.st_size, signature.st_mtime_ns)
        self._filename = grid.name

    @staticmethod
    def validate_crs(project_crs):
        if project_crs is None:
            raise ValueError("Set the projected NAD83(2011) project CRS before choosing this geoid model.")
        try:
            crs = CRS.from_user_input(project_crs)
        except ProjError as error:
            raise ValueError("Select a valid projected NAD83(2011) project CRS.") from error
        projected = next((part for part in crs.sub_crs_list if part.is_projected), crs)
        if (not projected.is_projected or not projected.geodetic_crs.to_2d().equals(
                CRS.from_epsg(6318), ignore_axis_order=True)):
            raise ValueError("The selected NOAA geoid requires a projected NAD83(2011) grid and NAD83(2011) ellipsoid heights.")
        vertical = next((part for part in crs.sub_crs_list if part.is_vertical), None)
        if vertical is not None and vertical.datum != CRS.from_epsg(5703).datum:
            raise ValueError("This grid produces NAVD88 heights. Select a compatible project vertical datum.")
        return projected.to_2d()

    def apply(self, xyz, *, inverse=False):
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3).copy()
        if not len(points):
            return points
        if not np.isfinite(points).all():
            raise ValueError("Geoid conversion requires finite survey coordinates.")
        try:
            longitude, latitude = self._geographic.transform(*(points[:, :2] * self._xy_factor).T, errcheck=True)
        except ProjError as error:
            raise ValueError("The coordinates cannot be located on the selected project grid.") from error
        longitude += np.round((self._center_lon - longitude) / 360.0) * 360.0
        columns, rows = self._pixels * (longitude, latitude)
        columns, rows = columns - .5, rows - .5
        height, width = self._values.shape
        valid = ((rows >= -1e-8) & (columns >= -1e-8) & (rows <= height - 1 + 1e-8) & (columns <= width - 1 + 1e-8))
        if not valid.all():
            raise ValueError(f"The survey extends beyond the coverage of {self._filename}.")
        rows, columns = np.clip(rows, 0, height - 1), np.clip(columns, 0, width - 1)
        lower_r, lower_c = np.minimum(rows.astype(int), height - 2), np.minimum(columns.astype(int), width - 2)
        row_fraction, col_fraction = rows - lower_r, columns - lower_c
        grid = self._values
        north = grid[lower_r, lower_c] * (1 - col_fraction) + grid[lower_r, lower_c + 1] * col_fraction
        south = grid[lower_r + 1, lower_c] * (1 - col_fraction) + grid[lower_r + 1, lower_c + 1] * col_fraction
        separation = north * (1 - row_fraction) + south * row_fraction
        if not np.isfinite(separation).all():
            raise ValueError(f"The survey intersects missing geoid cells in {self._filename}.")
        points[:, 2] += separation / self._z_factor * (1 if inverse else -1)
        return points
