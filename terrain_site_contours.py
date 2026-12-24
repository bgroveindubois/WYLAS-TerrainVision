"""Trace contours on a sampled, breakline-constrained site TIN."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from operator import index
from threading import Event

import numpy as np

from project_data import UNITS
from terrain_products import (DEFAULT_MIN_CONTOUR_VERTICES, _connected_paths, keep_contour,
                              validate_min_contour_vertices, validate_min_island_area, validate_min_open_contour_length)


DEFAULT_SITE_CONTOUR_INTERVAL_M = .25 * UNITS["foot"]
_FACE_BATCH = 65_536
_MAX_LEVELS = 10_000
_XY_TOLERANCE_M = 1e-8
_BYTES_PER_ACTIVE_FACE = 768
_MIN_PARALLEL_FACES = 16_384


def _level_segments(triangles, elevation, tolerance):
    offset = triangles[:, :, 2] - elevation
    below, above = offset < -tolerance, offset > tolerance
    on_level = ~(below | above)
    crosses = (below & np.roll(above, -1, axis=1)) | (above & np.roll(below, -1, axis=1))
    # Two hits define a segment. A lone level vertex and a fully flat face
    # have no segment; a flat edge adjoining a nonflat face does.
    valid = (on_level | crosses).sum(axis=1) == 2
    triangles, on_level, crosses = triangles[valid], on_level[valid], crosses[valid]
    hits = np.empty((len(triangles), 3, 2))
    hits[on_level] = triangles[:, :, :2][on_level]
    start, end = triangles[crosses], np.roll(triangles, -1, axis=1)[crosses]
    # Interpolate in the same direction on both faces sharing an edge.
    reverse = start[:, 2] > end[:, 2]
    start[reverse], end[reverse] = end[reverse], start[reverse]
    fraction = (elevation - start[:, 2]) / (end[:, 2] - start[:, 2])
    hits[crosses] = start[:, :2] + fraction[:, None] * (end[:, :2] - start[:, :2])
    return hits[on_level | crosses].reshape(-1, 2, 2)


def _active_levels(levels, face_rows, starts, stops, *, skip_levels):
    active = np.empty(0, dtype=np.intp)
    cursor = 0
    for level in levels:
        end = int(np.searchsorted(starts, level, side="right"))
        added = np.arange(cursor, end)
        if skip_levels:
            added = added[stops[added] >= level]
        active = np.concatenate((active[stops[active] >= level], added))
        cursor = end
        yield level, face_rows[active]


def _segment_workers(resources, levels, starts, stops, start, end):
    if resources is None or resources.cpu_workers <= 1 or len(levels) < 3:
        return 1
    # Count scheduled faces without storing a face assignment for each level.
    width = end - start + 1
    opened = np.bincount(starts - start, minlength=width)
    closed = np.bincount(stops - start + 1, minlength=width + 1)
    active = np.cumsum(opened - closed[:width])[np.asarray(levels) - start]
    if np.count_nonzero(active >= _MIN_PARALLEL_FACES) < 3:
        return 1
    each = _BYTES_PER_ACTIVE_FACE * int(active.max())
    # Reserve the other half for the mesh, path joining, and retained results.
    return max(1, min(resources.cpu_workers, 4, resources.memory_bytes // (2 * each)))


def _trace_levels(jobs, evaluate, workers, check):
    if workers == 1:
        for level, selected in jobs:
            check()
            yield level, evaluate(level, selected, check)
        return

    jobs = iter(jobs)
    pending = deque()
    stopped = Event()

    def interrupted():
        if stopped.is_set():
            raise InterruptedError("Contour calculation stopped.")

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="TIN contours") as pool:
        try:
            for _ in range(workers):
                check()
                job = next(jobs, None)
                if job is None:
                    break
                pending.append((job[0], pool.submit(evaluate, *job, interrupted)))
            while pending:
                level, future = pending.popleft()
                while not wait((future,), timeout=.05).done:
                    check()
                check()
                yield level, future.result()
                job = next(jobs, None)
                if job is not None:
                    pending.append((job[0], pool.submit(evaluate, *job, interrupted)))
        finally:
            stopped.set()
            for _, future in pending:
                future.cancel()


def contours_from_site_tin(mesh, interval_m, datum_m=0., *,
                           min_vertices=DEFAULT_MIN_CONTOUR_VERTICES, min_island_area_m2=0., filter_paths=True,
                           min_open_contour_length_m=None, resources=None, level_indices=None, progress=None,
                           check_cancel=None):
    """Yield continuous metric XYZ paths at levels on the public vertical datum.

    Public elevation in meters is the working vertex's Z plus `datum_m`.
    Each returned contour keeps the mesh's working coordinates.
    When supplied, `level_indices` restricts tracing to public-datum levels.
    An explicit open length, including zero, applies only to open paths.
    Omit it to keep the legacy vertex-count filter on all paths.
    """
    if not np.isfinite(interval_m) or interval_m <= 0. or not np.isfinite(datum_m):
        raise ValueError("Contours need a positive finite interval and a finite vertical datum.")
    min_vertices = validate_min_contour_vertices(min_vertices)
    min_island_area_m2 = validate_min_island_area(min_island_area_m2)
    if min_open_contour_length_m is not None:
        min_open_contour_length_m = validate_min_open_contour_length(min_open_contour_length_m)
    def check():
        if check_cancel is not None:
            check_cancel()

    check()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles)
    if not len(faces):
        return

    elevations = vertices[:, 2][faces]
    low, high = elevations.min(axis=1), elevations.max(axis=1)
    del elevations
    scale = max(1., abs(datum_m), abs(low.min() + datum_m), abs(high.max() + datum_m))
    tolerance = min(8 * np.spacing(scale), 1e-6 * interval_m)
    with np.errstate(over="ignore", invalid="ignore"):
        first = np.ceil((low + datum_m - tolerance) / interval_m)
        last = np.floor((high + datum_m + tolerance) / interval_m)
    face_rows = np.flatnonzero((first <= last) & (low < high))
    if not len(face_rows):
        return
    first, last = first[face_rows], last[face_rows]
    start, end = first.min(), last.max()
    if not np.isfinite([start, end]).all() or max(abs(start), abs(end)) >= 2 ** 52 or end - start >= _MAX_LEVELS:
        raise ValueError("The contour interval generates too many or unresolvable levels. Use a larger interval.")

    order = np.argsort(first, kind="stable")
    starts = first[order].astype(np.int64)
    stops = last[order].astype(np.int64)
    face_rows = face_rows[order]
    start, end = int(start), int(end)
    levels = range(start, end + 1)
    if level_indices is not None:
        levels = tuple(level for level in sorted({index(level) for level in level_indices}) if start <= level <= end)
    if not levels:
        return
    workers = _segment_workers(resources, levels, starts, stops, start, end)
    total = len(levels)
    update_interval = max(1, (total + 99) // 100)

    def compute(level, selected, checkpoint):
        z = level * interval_m - datum_m
        segments = []
        for first_row in range(0, len(selected), _FACE_BATCH):
            checkpoint()
            chunk = selected[first_row:first_row + _FACE_BATCH]
            segments.append(_level_segments(vertices[faces[chunk]], z, tolerance))
        return np.concatenate(segments) if segments else np.empty((0, 2, 2))

    jobs = _active_levels(levels, face_rows, starts, stops, skip_levels=level_indices is not None)
    with closing(_trace_levels(jobs, compute, workers, check)) as traced:
        for row, (level, segments) in enumerate(traced, 1):
            z = level * interval_m - datum_m
            for path in _connected_paths(segments, _XY_TOLERANCE_M):
                check()
                if not filter_paths or keep_contour(path, min_vertices, min_island_area_m2,
                                                    min_open_contour_length_m=min_open_contour_length_m):
                    yield np.column_stack((path, np.full(len(path), z)))
            if progress is not None and (row == total or row % update_interval == 0):
                progress(row / total, "Tracing contour levels")
