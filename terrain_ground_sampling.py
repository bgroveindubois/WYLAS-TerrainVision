"""Keep measured ground returns at the spacing requested for a sparse DXF."""

from math import isfinite
from numbers import Integral

import numpy as np


OCTREE_MAX_LEVEL = 21
DEFAULT_TERRAIN_OCTREE_LEVEL = 17
_BATCH_SIZE = 250_000


def _cells_per_axis(level):
    if isinstance(level, bool) or not isinstance(level, Integral) or not 1 <= level <= OCTREE_MAX_LEVEL:
        raise ValueError(f"Choose an octree level from 1 to {OCTREE_MAX_LEVEL}.")
    return 2 ** level


def sparse_ground_cell_size(final_low, octree_level=None):
    """Derive horizontal spacing or a CloudCompare-style cubic cell width."""
    multiplier = 3 if octree_level is None else (2 ** OCTREE_MAX_LEVEL) // _cells_per_axis(octree_level)
    spacing = final_low * multiplier
    if not isfinite(spacing) or spacing <= 0:
        raise ValueError("Final low-return cell size must be finite and positive.")
    return spacing


def terrain_octree_cell_size(resolution_m, level=DEFAULT_TERRAIN_OCTREE_LEVEL):
    """Link the terrain sampling cell to 3× resolution at the default level."""
    return 3. * resolution_m * (_cells_per_axis(DEFAULT_TERRAIN_OCTREE_LEVEL) / _cells_per_axis(level))


def _cell_representatives(points, origin, cell_size, half_box_cells, lowest_xy):
    positions = (points[:, :len(origin)] - origin) / cell_size
    if not np.isfinite(positions).all() or np.abs(positions).max() >= 2 ** 53:
        raise ValueError("Ground coordinates are invalid for the selected sampling cell size.")
    cells = np.floor(positions).astype(np.int64)
    if half_box_cells is not None:
        np.clip(cells, -half_box_cells, half_box_cells - 1, out=cells)
    positions -= cells
    positions -= 0.5
    distances = np.einsum("ij,ij->i", positions, positions)
    ranking = (distances, points[:, 2]) if lowest_xy else (distances,)
    order = np.lexsort((*ranking, *cells.T[::-1]))
    ordered = cells[order]
    first_in_cell = np.empty(len(order), dtype=bool)
    first_in_cell[0] = True
    first_in_cell[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    return order[first_in_cell]


def sparse_ground_indices(xyz, cell_size, *, octree_level=None, octree_bounds=None, lowest_xy=False, check_cancel=None):
    """Select one original row per occupied cell, in source order.

    XY cells retain the nearest center return or the lowest return when
    requested. Octree cells are cubic and centered around the cloud bounds.
    Supply shared octree bounds to sample multiple subsets on the same grid.
    """
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Ground sampling requires an array of XYZ points.")
    if not isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Ground sampling cell size must be finite and positive.")
    if lowest_xy and octree_level is not None:
        raise ValueError("Minimum-return sampling uses horizontal cells.")
    if octree_bounds is not None and octree_level is None:
        raise ValueError("Shared octree bounds require an octree level.")
    half_box_cells = _cells_per_axis(octree_level) // 2 if octree_level is not None else None
    if check_cancel is not None:
        check_cancel()
    if len(points) == 0:
        return np.empty(0, dtype=np.intp)
    if half_box_cells is None:
        origin = np.floor(points[:, :2].min(axis=0) / cell_size) * cell_size
    else:
        if octree_bounds is None:
            minimum, maximum = points.min(axis=0), points.max(axis=0)
        else:
            bounds = np.asarray(octree_bounds, dtype=float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
                raise ValueError("Supply ordered, finite XYZ bounds for the octree.")
            minimum, maximum = bounds
        extent = maximum - minimum
        if (extent > cell_size * (2 * half_box_cells)).any():
            raise ValueError("The octree box cannot contain the ground cloud. Increase the sampling cell size or octree level.")
        # The cloud center is an exact division plane at every supported level.
        origin = minimum + extent * 0.5
    winners = []
    for first in range(0, len(points), _BATCH_SIZE):
        if check_cancel is not None:
            check_cancel()
        winners.append(first + _cell_representatives(points[first:first + _BATCH_SIZE], origin, cell_size,
                                                      half_box_cells, lowest_xy))
    rows = winners[0] if len(winners) == 1 else np.concatenate(winners)
    if len(winners) > 1:
        if check_cancel is not None:
            check_cancel()
        rows = rows[_cell_representatives(points[rows], origin, cell_size, half_box_cells, lowest_xy)]
    if check_cancel is not None:
        check_cancel()
    return np.sort(rows)
