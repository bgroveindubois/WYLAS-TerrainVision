"""Terrain deliverables traced through measured or modeled grid cells."""

from collections import defaultdict
from operator import index

import numpy as np

from project_data import Feature
from terrain_contour_spacing import spaced_contour_paths, validate_min_contour_spacing
from terrain_engine import ExtractionCancelled


DEFAULT_MIN_CONTOUR_VERTICES = 2
DEFAULT_RASTER_CONTOUR_MIN_VERTICES = 3
DEFAULT_CONTOUR_ISLAND_AREA_M2 = (6.75 * .3048) ** 2


def validate_min_contour_vertices(value):
    try:
        count = index(value)
    except TypeError as error:
        raise ValueError("Minimum contour vertices must be a whole number of at least 2.") from error
    if count < DEFAULT_MIN_CONTOUR_VERTICES:
        raise ValueError("Minimum contour vertices must be a whole number of at least 2.")
    return count


def contour_vertex_count(path):
    """Count the stitched vertices, counting a closed path's first vertex once."""
    return len(path) - (len(path) > 1 and np.array_equal(path[0], path[-1]))


def validate_min_island_area(value):
    try:
        area = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Minimum closed contour area must be finite and nonnegative.") from error
    if not np.isfinite(area) or area < 0.:
        raise ValueError("Minimum closed contour area must be finite and nonnegative.")
    return area


def validate_min_open_contour_length(value):
    try:
        length = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Minimum open contour length must be finite and nonnegative.") from error
    if not np.isfinite(length) or length < 0.:
        raise ValueError("Minimum open contour length must be finite and nonnegative.")
    return length


def keep_contour(path, min_vertices, min_island_area_m2, *, min_open_contour_length_m=None):
    """Test loops by vertex count and area, and optionally test open paths by plan length."""
    count = contour_vertex_count(path)
    if count == len(path) and min_open_contour_length_m is not None:
        if count < 2:
            return False
        if not min_open_contour_length_m:
            return True
        delta = np.diff(path[:, :2], axis=0)
        return np.hypot(delta[:, 0], delta[:, 1]).sum() >= min_open_contour_length_m
    if count < min_vertices:
        return False
    if not min_island_area_m2 or count == len(path):
        return True
    # Subtract a nearby origin to retain precision on survey-grid coordinates.
    x, y = (path[:, :2] - path[0, :2]).T
    twice_area = abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))
    return twice_area >= 2. * min_island_area_m2


def model_points(model):
    row, column = np.nonzero(model.valid)
    return np.column_stack((model.origin[0] + column * model.resolution,
                            model.origin[1] + row * model.resolution, model.elevation[row, column]))


def _connected_paths(edges, tolerance):
    """Trace unused edges between junctions, adapted from the Virtual Road Surveyor contour writer."""
    adjacent, first_occurrence = defaultdict(set), {}
    coordinates = edges.reshape(-1, 2)
    quantized = np.rint(edges / tolerance).astype(np.int64).reshape(-1, 4)
    # Read Python integer keys in batches and defer all NumPy indexing until
    # a path is complete. Keep the first physical coordinate at each junction.
    for start in range(0, len(quantized), 65_536):
        for row, (ax, ay, bx, by) in enumerate(quantized[start:start + 65_536].tolist(), start):
            a, b = (ax, ay), (bx, by)
            if a != b:
                adjacent[a].add(b)
                adjacent[b].add(a)
                first_occurrence.setdefault(a, 2 * row)
                first_occurrence.setdefault(b, 2 * row + 1)
    ends = {point for point, linked in adjacent.items() if len(linked) != 2}
    for start in sorted(adjacent, key=lambda point: (point not in ends, point)):
        while adjacent[start]:
            point = start
            path = [first_occurrence[point]]
            while adjacent[point]:
                following = min(adjacent[point])
                adjacent[point].remove(following)
                adjacent[following].remove(point)
                path.append(first_occurrence[following])
                point = following
                if point == start or point in ends:
                    break
            yield coordinates[path]


def _eligible_contour_paths(paths, origin, z, min_vertices, min_island_area_m2, check_cancel):
    for path in paths:
        check_cancel()
        if keep_contour(path, min_vertices, min_island_area_m2):
            yield np.column_stack((path + origin, np.full(len(path), z)))


def _contour_features(paths, model, frame, source, min_spacing_m, check_cancel):
    for xyz in spaced_contour_paths(paths, min_spacing_m, check_cancel=check_cancel):
        yield Feature(kind="Contour", xyz=frame.from_metric(xyz).tolist(),
                      algorithms=[f"{model.name} ground model contours"], source=source, profile=model.name)


def model_contours(model, frame, interval, progress, cancelled, source, *,
                   min_vertices=DEFAULT_RASTER_CONTOUR_MIN_VERTICES, min_island_area_m2=0., min_spacing_m=0.):
    """Contour the valid raster triangulation while preserving the public Z interval."""
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Contour interval must be a positive distance.")
    min_vertices = validate_min_contour_vertices(min_vertices)
    min_island_area_m2 = validate_min_island_area(min_island_area_m2)
    min_spacing_m = validate_min_contour_spacing(min_spacing_m)
    cells = model.elevation
    rows, cols = np.nonzero(model.valid[:-1, :-1] & model.valid[1:, :-1] & model.valid[:-1, 1:] & model.valid[1:, 1:])
    if not len(rows):
        return []
    level_step = interval * frame.vertical_factor
    offsets = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]])
    xy = np.stack((cols, rows), axis=1)[:, None, :] + offsets
    vertices = np.concatenate((xy * model.resolution, cells[xy[:, :, 1], xy[:, :, 0]][:, :, None]), axis=2)
    triangles = np.concatenate((vertices[:, (0, 1, 2)], vertices[:, (0, 2, 3)]))
    low, high = triangles[:, :, 2].min(axis=1), triangles[:, :, 2].max(axis=1)
    datum = frame.origin_m[2]
    first, last = int(np.floor((low.min() + datum) / level_step)) + 1, int(np.floor((high.max() + datum) / level_step))
    if last - first >= 10_000:
        raise ValueError("The contour interval generates more than 10,000 levels. Use a larger interval.")

    def check_cancel():
        if cancelled():
            raise ExtractionCancelled("Contour generation cancelled.")

    def traces():
        for level in range(first, last + 1):
            check_cancel()
            z = level * level_step - datum
            selected = triangles[(low < z) & (high >= z)]
            following = np.roll(selected, -1, axis=1)
            crosses = (selected[:, :, 2] < z) != (following[:, :, 2] < z)
            start, end = selected[crosses], following[crosses]
            fraction = (z - start[:, 2]) / (end[:, 2] - start[:, 2])
            hits = start[:, :2] + fraction[:, None] * (end[:, :2] - start[:, :2])
            paths = _connected_paths(hits.reshape(-1, 2, 2), model.resolution * 1e-8)
            yield from _eligible_contour_paths(paths, model.origin, z, min_vertices, min_island_area_m2, check_cancel)
            progress(.94 * (level - first + 1) / (last - first + 1), f"Tracing contour level {level * interval:,.3f}")
        if min_spacing_m > 0.:
            progress(.95, "Applying contour vertex spacing")

    return list(_contour_features(traces(), model, frame, source, min_spacing_m, check_cancel))
