"""Remove isolated contour relief from a site TIN while keeping face coverage."""

from contextlib import closing
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
import shapely

from terrain_products import (DEFAULT_MIN_CONTOUR_VERTICES, keep_contour,
                              validate_min_contour_vertices, validate_min_island_area)
from terrain_site_contours import contours_from_site_tin
from topo_tin import TinMesh, _XY_EPSILON


_BARRIER_SEGMENTS = 64


@dataclass(frozen=True)
class IslandCleanupResult:
    mesh: TinMesh
    removed_islands: int = 0
    preserved_islands: int = 0
    adjusted_vertices: int = 0
    max_adjustment_m: float = 0.
    cached_paths: tuple[np.ndarray, ...] | None = None
    changed_levels: tuple[int, ...] | None = None
    contour_frame: tuple[float, float] | None = None


def _contour_level(path, interval, datum):
    return int(round((path[0, 2] + datum) / interval))


def _changed_contour_levels(faces, before, after, changes, interval, datum, check_cancel):
    if not changes.any():
        return ()
    referenced = np.bincount(faces.ravel(), minlength=len(before)) != 0
    ranges = []
    for z in (before, after):
        low = np.min(z, where=referenced, initial=np.inf) + datum
        high = np.max(z, where=referenced, initial=-np.inf) + datum
        tolerance = min(8 * np.spacing(max(1., abs(datum), abs(low), abs(high))), 1e-6 * interval)
        ranges.append((low, high, tolerance))
    if ranges[0][2] != ranges[1][2]:
        return None
    band_start = int(np.floor(min(r[0] for r in ranges) / interval)) - 1
    band_end = int(np.ceil(max(r[1] for r in ranges) / interval)) + 1
    if band_end - band_start > 10_003 or max(abs(band_start), abs(band_end)) >= 2 ** 52:
        return None
    tolerance = ranges[0][2]
    affected = np.zeros(band_end - band_start + 2, dtype=np.int64)
    for start in range(0, len(faces), 65_536):
        if check_cancel is not None:
            check_cancel()
        local = faces[start:start + 65_536]
        local = local[changes[local].any(axis=1)]
        if not len(local):
            continue
        old, new = before[local], after[local]
        low = np.minimum(old.min(axis=1), new.min(axis=1)) + datum
        high = np.maximum(old.max(axis=1), new.max(axis=1)) + datum
        first = np.ceil((low - tolerance) / interval).astype(np.int64)
        last = np.floor((high + tolerance) / interval).astype(np.int64)
        crosses = first <= last
        np.add.at(affected, first[crosses] - band_start, 1)
        np.add.at(affected, last[crosses] - band_start + 1, -1)
    return tuple(int(level + band_start) for level in np.flatnonzero(np.cumsum(affected)))


def contours_after_island_cleanup(result, interval_m, datum_m, *, resources=None, progress=None, check_cancel=None):
    """Reuse contour levels whose source faces and tracing tolerance stayed the same."""
    if result.cached_paths is None or result.changed_levels is None or result.contour_frame != (interval_m, datum_m):
        yield from contours_from_site_tin(result.mesh, interval_m, datum_m, resources=resources,
                                          progress=progress, check_cancel=check_cancel)
        return
    changed = set(result.changed_levels)
    if not changed:
        for path in result.cached_paths:
            if check_cancel is not None:
                check_cancel()
            yield path
        return
    with closing(contours_from_site_tin(result.mesh, interval_m, datum_m, level_indices=result.changed_levels,
                                       resources=resources, progress=progress, check_cancel=check_cancel)) as updated:
        next_path = next(updated, None)
        for path in result.cached_paths:
            if check_cancel is not None:
                check_cancel()
            level = _contour_level(path, interval_m, datum_m)
            while next_path is not None and _contour_level(next_path, interval_m, datum_m) < level:
                yield next_path
                next_path = next(updated, None)
            if level not in changed:
                yield path
        if next_path is not None:
            yield next_path
            yield from updated


def _mesh_support(vertices, faces, breaklines, fixed_xyz):
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    first, second = edges.T
    neighbors = csr_matrix((np.ones(2 * len(edges), dtype=bool), (np.r_[first, second], np.r_[second, first])),
                           shape=(len(vertices),) * 2)
    xy = vertices[:, :2]
    protection = list(shapely.linestrings(xy[edges[counts == 1]]))
    for path in breaklines:
        if len(path) >= 2:
            protection.extend(_barrier_sections(np.asarray(path)[:, :2]))
    if len(fixed_xyz):
        control = np.asarray(fixed_xyz, dtype=float)
        if control.ndim != 2 or control.shape[1] not in (2, 3) or not np.isfinite(control).all():
            raise ValueError("Protected TIN points require finite XY or XYZ coordinates.")
        protection.extend(shapely.points(control[:, :2]))
    return neighbors, protection


def _barrier_sections(xy):
    # Share the endpoint between sections. Their union protects exactly the
    # same edges, but a small island avoids testing an entire winding contour.
    for first in range(0, len(xy) - 1, _BARRIER_SEGMENTS):
        yield shapely.LineString(xy[first:first + _BARRIER_SEGMENTS + 1])


def _local_grade(xy, elevations, outside, inside, level, sense, interval, epsilon):
    """Extend the neighboring grade without crossing the adjacent contour level."""
    relative = sense * (level - elevations[outside])
    if (relative < -epsilon).any():
        return None
    if (relative <= epsilon).all():
        return np.full(len(inside), level)
    center = xy[outside].mean(axis=0)
    scale = np.ptp(xy[outside], axis=0).max()
    offsets = (xy[outside] - center) / scale
    design = np.column_stack((np.ones(len(outside)), offsets))
    fit, _, rank, _ = np.linalg.lstsq(design, relative, rcond=1e-6)
    if rank == 3:
        extended = fit[0] + ((xy[inside] - center) / scale) @ fit[1:]
    else:
        extended = np.full(len(inside), np.median(relative))
    return level - sense * np.clip(extended, epsilon, interval - epsilon)


def clean_tin_contour_islands(mesh, interval_m, datum_m=0., *, min_vertices=DEFAULT_MIN_CONTOUR_VERTICES,
                              min_island_area_m2=0., breaklines=(), fixed_xyz=(), resources=None, cache_contours=False,
                              high_only=False, eligible_vertices=None, max_adjustment_m=None,
                              progress=None, check_cancel=None):
    """Replace sub-threshold closed relief with a bounded extension of the surrounding TIN."""
    min_vertices = validate_min_contour_vertices(min_vertices)
    min_island_area_m2 = validate_min_island_area(min_island_area_m2)
    if not np.isfinite(interval_m) or interval_m <= 0. or not np.isfinite(datum_m):
        raise ValueError("Contours need a positive finite interval and a finite vertical datum.")
    if check_cancel is not None:
        check_cancel()
    if (min_vertices == DEFAULT_MIN_CONTOUR_VERTICES and min_island_area_m2 == 0.) or not len(mesh.triangles):
        return IslandCleanupResult(mesh)
    candidates, retained = [], []
    budget = min(256 * 1024**2, resources.memory_bytes // 16) if cache_contours and resources is not None else 0
    cached_paths = [] if budget else None
    skipped = 0
    trace_progress = None if progress is None else lambda fraction, text: progress(.8 * fraction, text)
    for path in contours_from_site_tin(mesh, interval_m, datum_m, resources=resources, progress=trace_progress,
                                       check_cancel=check_cancel):
        if cached_paths is not None:
            budget -= path.nbytes + 160
            if budget >= 0:
                cached_paths.append(path)
            else:
                cached_paths = None
        xy = path[:, :2]
        if len(path) >= 4 and np.array_equal(xy[0], xy[-1]) and not keep_contour(xy, min_vertices, min_island_area_m2):
            footprint = shapely.Polygon(xy)
            if footprint.is_valid and footprint.area > 0.:
                candidates.append((footprint, path[0, 2]))
                continue
            skipped += 1
        retained.extend(_barrier_sections(xy))
    cache = None if cached_paths is None else tuple(cached_paths)
    contour_frame = (interval_m, datum_m)
    if not candidates:
        return IslandCleanupResult(mesh, preserved_islands=skipped, cached_paths=cache, changed_levels=(),
                                   contour_frame=contour_frame)
    if check_cancel is not None:
        check_cancel()

    xy, z = mesh.vertices[:, :2], mesh.vertices[:, 2]
    epsilon = max(interval_m * 1e-7, 32 * np.spacing(max(1., abs(datum_m), np.max(np.abs(z + datum_m)))))
    if epsilon >= interval_m / 2.:
        return IslandCleanupResult(mesh, preserved_islands=skipped + len(candidates), cached_paths=cache,
                                   changed_levels=(), contour_frame=contour_frame)
    if progress is not None:
        progress(.8, "Indexing the contours and controls that protect terrain")
    neighbors, protected = _mesh_support(mesh.vertices, mesh.triangles, breaklines, fixed_xyz)
    barriers = shapely.STRtree((*retained, *protected))
    vertex_tree = shapely.STRtree(shapely.points(xy))
    elevations = z.copy()
    removed = 0
    # Tackle outer closed contours first so their already-removed nested events
    # do not force the surface back to elevations inside the original relief.
    candidates.sort(key=lambda item: item[0].area, reverse=True)
    total = len(candidates)
    milestone = max(128, (total + 15) // 16)
    for index, (footprint, level) in enumerate(candidates):
        if check_cancel is not None:
            check_cancel()
        if progress is not None and index % milestone == 0:
            progress(.82 + .17 * index / total, f"Regrading rejected contour islands ({index:,} of {total:,})")
        footprint = shapely.buffer(footprint, _XY_EPSILON)
        if len(barriers.query(footprint, predicate="intersects")):
            skipped += 1
            continue
        inside = vertex_tree.query(footprint, predicate="covers")
        if not len(inside):
            skipped += 1
            continue
        offsets = z[inside] - level
        sense = np.sign(offsets[np.argmax(np.abs(offsets))])
        if (high_only and sense <= 0.) or (eligible_vertices is not None and not eligible_vertices[inside].all()):
            skipped += 1
            continue
        if not np.any(sense * (elevations[inside] - level) > epsilon):
            if np.any(elevations[inside] != z[inside]):
                removed += 1
            else:
                skipped += 1
            continue
        if (sense * offsets < -epsilon).any() or np.any(elevations[inside] != z[inside]):
            skipped += 1
            continue
        connected = np.unique(neighbors[inside].indices)
        outside = connected[~np.isin(connected, inside)]
        if len(outside) < 2:
            skipped += 1
            continue
        regraded = _local_grade(xy, z, outside, inside, level, sense, interval_m, epsilon)
        if regraded is None:
            skipped += 1
            continue
        if max_adjustment_m is not None and (np.abs(regraded - z[inside]) > max_adjustment_m).any():
            skipped += 1
            continue
        elevations[inside] = regraded
        removed += 1
    changes = np.abs(elevations - z)
    count = int(np.count_nonzero(changes))
    replacement = (replace(mesh, vertices=np.column_stack((xy, elevations))) if count else mesh)
    dirty = (None if cache is None else
             _changed_contour_levels(mesh.triangles, z, elevations, changes != 0., interval_m, datum_m, check_cancel))
    if progress is not None:
        progress(1., f"Regraded {removed:,} of {total:,} rejected contour islands")
    return IslandCleanupResult(replacement, removed, skipped, count, float(changes.max()), cache, dirty, contour_frame)
