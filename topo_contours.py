"""Project and temporary terrain contours for the linked TOPO views."""

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import ceil, floor

import numpy as np
import shapely

from project_data import UNITS
from terrain_products import _connected_paths
from topo_render import _check
from topo_surface import clip_pairs


DEFAULT_CONTOUR_INTERVAL_M = UNITS["foot"]
_MODEL = "double-grid TIN"
_MAX_LEVELS = 350
_MAX_LEVEL_TESTS = 18_000_000
_MAX_SEGMENTS = 250_000
_XY_TOLERANCE_M = 1e-8
_WORK_LIMIT = "Increase the contour interval or zoom in for a faster preview."
_PROJECT_INDEX_SEGMENTS = 48


@dataclass(frozen=True)
class ContourPreview:
    lines: tuple[tuple[float, np.ndarray], ...] = ()
    model: str | None = None
    cell_size: float | None = None
    notice: str = ""


@dataclass
class ProjectContourOverlay:
    """Index short sections of saved contour polylines for repeat cube queries."""

    paths: tuple[np.ndarray, ...]

    @cached_property
    def _index(self):
        blocks = tuple(path[start:start + _PROJECT_INDEX_SEGMENTS + 1] for path in self.paths
                       for start in range(0, len(path) - 1, _PROJECT_INDEX_SEGMENTS))
        bounds = np.array([(path.min(axis=0), path.max(axis=0)) for path in blocks]).reshape(-1, 2, 3)
        lower, upper = bounds[:, 0], bounds[:, 1]
        boxes = shapely.box(lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1])
        return blocks, bounds, shapely.STRtree(boxes)

    def clip(self, frame):
        """Return saved 3D contour segments inside the cube shared by the current views."""
        radius = float(frame.stats["cube_width_m"]) / 2.
        bounds = np.full(3, -radius), np.full(3, radius)
        corners = frame.from_local(np.asarray(list(product(*zip(*bounds)))))
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        blocks, extents, tree = self._index
        candidates = tree.query(shapely.box(lower[0], lower[1], upper[0], upper[1]))
        z_range = extents[candidates, :, 2]
        selected = candidates[(z_range[:, 0] <= upper[2]) & (z_range[:, 1] >= lower[2])]
        if not len(selected):
            return np.empty((0, 2, 3))
        segments = np.concatenate([np.stack((blocks[row][:-1], blocks[row][1:]), axis=1) for row in selected])
        local = frame.to_local(segments)
        start, end, _ = clip_pairs(local[:, 0], local[:, 1], bounds)
        return frame.from_local(np.stack((start, end), axis=1))


def tin_contours(frame, *, interval=None, cancelled=lambda: False):
    """Trace exact triangle intersections at public elevation levels inside the visible cube."""
    _check(cancelled)
    vertical_factor = float(frame._source.factors[2])
    try:
        interval = DEFAULT_CONTOUR_INTERVAL_M / vertical_factor if interval is None else float(interval)
    except (ValueError, TypeError):
        return ContourPreview(model=_MODEL, notice="Enter a numeric contour interval.")
    if not np.isfinite(interval) or interval <= 0.:
        return ContourPreview(model=_MODEL, notice="Enter a positive contour interval.")
    surface = frame.terrain_surface
    if surface is None or surface.geometry is None or not len(surface.geometry[1]):
        note = (surface.notice if surface is not None else "") or "No double-grid TIN is available for contours."
        return ContourPreview(model=_MODEL, notice=note)

    vertices, faces = surface.geometry
    triangles = frame.to_local(vertices)[faces]
    radius = float(frame.stats["cube_width_m"]) * .5
    bounds = np.full(2, -radius), np.full(2, radius)
    tolerance = min(_XY_TOLERANCE_M, interval * vertical_factor * 1e-4)
    minimum, maximum = triangles.min(axis=1), triangles.max(axis=1)
    visible = ((minimum <= radius + tolerance) & (maximum >= -radius - tolerance)).all(axis=1)
    visible &= maximum[:, 2] - minimum[:, 2] > tolerance
    if not visible.any():
        return ContourPreview(model=_MODEL, notice="No sloping TIN triangles intersect this view.")
    triangles = triangles[visible]
    low, high = minimum[visible, 2], maximum[visible, 2]
    datum = float(frame.reference_xyz[2])
    z_min = max(-radius, float(low.min())) - tolerance
    z_max = min(radius, float(high.max())) + tolerance
    with np.errstate(over="ignore", invalid="ignore"):
        indices = (datum + np.array([z_min, z_max]) / vertical_factor) / interval
    if not np.isfinite(indices).all():
        return ContourPreview(model=_MODEL, notice=_WORK_LIMIT)
    first, last = ceil(indices[0]), floor(indices[1])
    level_count = last - first + 1
    if level_count > _MAX_LEVELS or level_count * len(triangles) > _MAX_LEVEL_TESTS:
        return ContourPreview(model=_MODEL, notice=_WORK_LIMIT)

    lines = []
    segments = 0
    for level in range(first, last + 1):
        _check(cancelled)
        elevation = level * interval
        z = (elevation - datum) * vertical_factor
        selected = triangles[(low < z - tolerance) & (high >= z - tolerance)]
        following = np.roll(selected, -1, axis=1)
        # The half-open test assigns a level on a shared edge to the lower triangle.
        crosses = (selected[:, :, 2] < z - tolerance) != (following[:, :, 2] < z - tolerance)
        start, end = selected[crosses], following[crosses]
        reverse = start[:, 2] > end[:, 2]
        start[reverse], end[reverse] = end[reverse], start[reverse]
        fraction = np.clip((z - start[:, 2]) / (end[:, 2] - start[:, 2]), 0., 1.)
        hits = start[:, :2] + fraction[:, None] * (end[:, :2] - start[:, :2])
        begin, finish, _ = clip_pairs(hits[::2], hits[1::2], bounds)
        segments += len(begin)
        if segments > _MAX_SEGMENTS:
            return ContourPreview(model=_MODEL, notice=_WORK_LIMIT)
        for path in _connected_paths(np.stack((begin, finish), axis=1), _XY_TOLERANCE_M):
            _check(cancelled)
            xyz = frame.from_local(np.column_stack((path, np.full(len(path), z))))
            xyz[:, 2] = elevation
            lines.append((elevation, xyz))
    _check(cancelled)
    note = "" if lines else "No contour level crosses the double-grid TIN at this interval."
    return ContourPreview(lines=tuple(lines), model=_MODEL, notice=note)
