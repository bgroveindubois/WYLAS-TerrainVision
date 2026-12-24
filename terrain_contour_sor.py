"""Reject isolated provisional contour samples and reconstruct the affected TIN."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from site_profile_classification import TinElevationSampler
from terrain_local_retin import _boundary, _edge_keys, _inside, _lines_in_patch, _stitch_patch
from terrain_site_tin import build_site_tin, tin_coverage
from topo_tin import TinMesh, _XY_EPSILON


_NEIGHBORS = 15
_SIGMA = 2.5
_MIN_PATH_SAMPLES = 8
_BATCH = 32_768


@dataclass(frozen=True)
class ContourSorResult:
    mesh: TinMesh
    input_count: int = 0
    rejected_count: int = 0
    skipped_reason: str = ""
    removed_ground_count: int = 0
    inserted_contour_count: int = 0
    rebuilt_region_count: int = 0
    skipped_region_count: int = 0
    sor_count: int = 0
    deflection_count: int = 0


def _contour_points(contours, budget, check):
    paths, closed_paths, count = [], [], 0
    for path in contours:
        check()
        xyz = np.asarray(getattr(path, "xyz", path), dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Provisional contours require finite XYZ vertices.")
        closed = len(xyz) > 1 and np.linalg.norm(xyz[0] - xyz[-1]) <= _XY_EPSILON
        if closed:
            xyz = xyz[:-1]
        if len(xyz):
            count += len(xyz)
            if count * 160 > budget:
                raise ValueError("Provisional contour filtering exceeds the selected terrain RAM limit.")
            paths.append(xyz)
            closed_paths.append(closed)
    if not paths:
        return np.empty((0, 3)), np.array([0], dtype=np.intp), np.empty(0, dtype=bool)
    offsets = np.r_[0, np.cumsum([len(path) for path in paths], dtype=np.intp)]
    return np.concatenate(paths), offsets, np.array(closed_paths, dtype=bool)


def _contour_outliers(points, offsets, spacing, workers, batch, check):
    """Compute mean 3D neighbor distance and judge it on each parent contour."""
    rejected = np.zeros(len(points), dtype=bool)
    if len(points) <= _NEIGHBORS:
        return rejected
    index = cKDTree(points)
    means = np.empty(len(points), dtype=float)
    for first in range(0, len(points), batch):
        check()
        block = points[first:first + batch]
        distances, _ = index.query(block, k=_NEIGHBORS + 1, workers=workers)
        means[first:first + len(block)] = distances[:, 1:].mean(axis=1)
    for first, last in zip(offsets[:-1], offsets[1:], strict=True):
        check()
        distance = means[first:last]
        if len(distance) < _MIN_PATH_SAMPLES:
            continue
        median = np.median(distance)
        sigma = max(1.4826 * np.median(abs(distance - median)), spacing / 4.)
        # A naturally variable contour may cross several density zones. A
        # continuous change in spacing agrees with the surrounding arc, even
        # when it is statistically sparse compared with the rest of the path.
        local = median_filter(distance, size=9, mode="reflect")
        limit = np.maximum(max(median + _SIGMA * sigma, 1.35 * median),
                           np.maximum(1.35 * local, local + .5 * spacing))
        rejected[first:last] = distance > limit
    return rejected


def _near(xy, targets, radius, workers, batch, check):
    mask = np.zeros(len(xy), dtype=bool)
    if not len(targets):
        return mask
    index = cKDTree(targets)
    for first in range(0, len(xy), batch):
        check()
        block = xy[first:first + batch]
        distances, _ = index.query(block, distance_upper_bound=radius, workers=workers)
        mask[first:first + len(block)] = np.isfinite(distances)
    return mask


def _face_area(xy, faces, check):
    area = 0.
    for first in range(0, len(faces), _BATCH):
        check()
        triangles = xy[faces[first:first + _BATCH]]
        a, b = np.moveaxis(triangles[:, 1:] - triangles[:, :1], 1, 0)
        area += abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2.
    return area


def _coverage_regions(mesh, rows, footprint, check):
    regions = shapely.get_parts(footprint)
    if len(regions) == 1:
        yield footprint, rows
        return
    tree = shapely.STRtree(regions)
    parts = np.full(len(rows), -1, dtype=np.intp)
    for first in range(0, len(rows), _BATCH):
        check()
        faces = mesh.triangles[rows[first:first + _BATCH]]
        centers = mesh.vertices[faces, :2].mean(axis=1)
        indices, polygons = tree.query(shapely.points(centers), predicate="within")
        parts[first + indices] = polygons
    order = np.argsort(parts, kind="stable")
    ordered_parts = parts[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered_parts)) + 1, len(order)]
    for first, last in zip(boundaries[:-1], boundaries[1:], strict=True):
        region = ordered_parts[first]
        if region >= 0:
            yield regions[region], rows[order[first:last]]


def _seam_unchanged(original, seam, fitted):
    source_rows = np.unique(seam)
    edges = _edge_keys(original[source_rows], np.searchsorted(source_rows, seam))
    fitted_seam = _boundary(fitted.triangles)
    fitted_rows = np.unique(fitted_seam)
    candidates = fitted.vertices[fitted_rows]
    if not edges <= _edge_keys(candidates, np.searchsorted(fitted_rows, fitted_seam)):
        return False
    distances, indices = cKDTree(candidates[:, :2]).query(original[source_rows, :2])
    return (np.all(distances <= _XY_EPSILON) and
            np.allclose(original[source_rows, 2], candidates[indices, 2], atol=_XY_EPSILON, rtol=0.))


def rebuild_tin_from_filtered_contours(mesh, contours, *, breaklines=(), sample_spacing_m, cell_size_m,
                                      breakline_spacing_m=None, fixed_xyz=(), resources=None,
                                      check_cancel=None, progress=None, statistical=True,
                                      max_deflection_m=None, deflection_neighbors=2, contour_barriers=(),
                                      measured_xyz=()):
    """Filter a provisional contour set and replace the supported affected faces.

    Retain original ground where contour coverage is sparse. Match the old
    outer and hole edges, and put surveyed lines back as hard XYZ constraints.
    Control points retain the elevations from the provisional surface.
    """
    if any(not np.isfinite(value) or value <= 0 for value in (sample_spacing_m, cell_size_m)):
        raise ValueError("Contour filtering requires positive finite sample spacing and cell size.")
    if breakline_spacing_m is not None and (not np.isfinite(breakline_spacing_m) or breakline_spacing_m <= 0):
        raise ValueError("TIN breakline spacing must be a positive horizontal distance.")
    if not len(mesh.triangles):
        return ContourSorResult(mesh, skipped_reason="The provisional surface is empty.")

    def check():
        if check_cancel is not None:
            check_cancel()

    def cancelled():
        check()
        return False

    def update(fraction, message):
        check()
        if progress is not None:
            progress(fraction, message)

    workers = 1 if resources is None else resources.cpu_workers
    budget = np.iinfo(np.intp).max if resources is None else resources.memory_bytes // 3
    batch = max(1, min(_BATCH, budget // (32 * (_NEIGHBORS + 1))))
    update(0., "Indexing provisional contour vertices for outlier filtering")
    points, offsets, closed_paths = _contour_points(contours, budget, check)
    result = ContourSorResult(mesh, len(points))
    if not len(points):
        return replace(result, skipped_reason="The provisional surface has no contours.")
    paths = tuple(np.asarray(getattr(path, "xyz", path), dtype=float) for path in breaklines)
    paths = tuple(path for path in paths if len(path) >= 2)
    barriers = (*paths, *contour_barriers)
    fixed = np.asarray(fixed_xyz, dtype=float).reshape(-1, 3)
    fixed = fixed[np.isfinite(fixed[:, :2]).all(axis=1)]
    protected = _near(points[:, :2], fixed[:, :2], 2. * _XY_EPSILON, workers, batch, check)
    if barriers:
        barrier_index = shapely.STRtree([shapely.LineString(path[:, :2]) for path in barriers])
        for first in range(0, len(points), batch):
            check()
            rows, _ = barrier_index.query(shapely.points(points[first:first + batch, :2]), predicate="dwithin",
                                          distance=2. * _XY_EPSILON)
            protected[first + rows] = True
    rejected = (_contour_outliers(points, offsets, sample_spacing_m, workers, batch, check) & ~protected
                if statistical else np.zeros(len(points), dtype=bool))
    statistical_rejections = rejected.copy()
    score_count = int(rejected.sum())
    deflection_count = 0
    if max_deflection_m is not None:
        from terrain_contour_deflection import contour_deflection_outliers

        deflection = contour_deflection_outliers(points, offsets, max_deflection_m, deflection_neighbors,
                                                closed_paths=closed_paths, protected=protected, check_cancel=check)
        deflection_count = int(deflection.sum())
        rejected |= deflection
    result = replace(result, rejected_count=int(rejected.sum()), sor_count=score_count,
                     deflection_count=deflection_count)
    if not result.rejected_count:
        return replace(result, skipped_reason="No isolated provisional contour vertices found.")

    update(.25, "Finding TIN faces supported by retained contour samples")
    vertices, faces = mesh.vertices, mesh.triangles
    accepted = points[~rejected]
    nearby = np.flatnonzero(_near(vertices[:, :2], points[rejected, :2], cell_size_m, workers, batch, check))
    measured = np.asarray(measured_xyz, dtype=float).reshape(-1, 3)
    if deflection_count and len(measured):
        measured_hits = _near(vertices[nearby], measured, 2. * _XY_EPSILON, workers, batch, check)
        if measured_hits.any():
            score_hits = _near(vertices[nearby[measured_hits], :2], points[statistical_rejections, :2],
                               cell_size_m, workers, batch, check)
            measured_hits[measured_hits] = ~score_hits
            nearby = nearby[~measured_hits]
    supported = _near(vertices[nearby, :2], accepted[:, :2], 3. * max(cell_size_m, sample_spacing_m),
                      workers, batch, check)
    repair = np.zeros(len(vertices), dtype=bool)
    repair[nearby[supported]] = True
    if not repair.any():
        return replace(result, skipped_reason="Rejected vertices have no nearby retained contour support.")

    # Include one surrounding face ring so the original edge can remain fixed.
    seed = faces[np.any(repair[faces], axis=1)]
    halo = repair.copy()
    halo[seed] = True
    rows = np.flatnonzero(np.any(halo[faces], axis=1))
    footprint = tin_coverage(replace(mesh, triangles=faces[rows]), check_cancel=check)
    if footprint.is_empty or not footprint.is_valid:
        return replace(result, skipped_reason="The affected TIN boundary is invalid.")
    accepted = accepted[_inside(accepted, footprint, check)]
    contour_index = shapely.STRtree(shapely.points(accepted[:, :2]))
    path_index = shapely.STRtree([shapely.LineString(path[:, :2]) for path in paths])

    def fit_region(region, region_rows, phase):
        region_faces = faces[region_rows]
        seam = _boundary(region_faces)
        if not len(seam):
            raise ValueError("The affected TIN has no stable boundary.")
        # A contour sample on the seam could split a retained edge.
        boundary = region.boundary.buffer(2. * _XY_EPSILON)
        inside = accepted[np.sort(contour_index.query(region, predicate="covers"))]
        inside = inside[~_inside(inside, boundary, check)]
        if not len(inside):
            raise ValueError("No retained contour vertices fall inside the affected TIN.")
        kept = np.unique(region_faces)
        removed = repair[kept] & ~np.isin(kept, np.unique(seam))
        if not removed.any():
            raise ValueError("Rejected vertices are only supported by fixed TIN edges.")
        ground = np.concatenate((vertices[kept[~removed]], inside))
        control = fixed[_inside(fixed, region, check)]
        if len(control):
            sampler = TinElevationSampler(replace(mesh, triangles=region_faces))
            heights = sampler.elevations(control[:, :2], cancelled=cancelled)
            finite = np.isfinite(heights)
            control = np.column_stack((control[finite, :2], heights[finite]))
            interior = control[~_inside(control, boundary, check)]
            if len(interior):
                duplicate = _near(ground[:, :2], interior[:, :2], 2. * _XY_EPSILON, workers, batch, check)
                ground = np.concatenate((ground[~duplicate], interior))
        local_paths = tuple(paths[row] for row in np.sort(path_index.query(region, predicate="intersects")))
        station = sample_spacing_m if breakline_spacing_m is None else breakline_spacing_m
        lines = tuple(_lines_in_patch(local_paths, region, station, resources, check,
                                      prepared=breakline_spacing_m is None))
        bounds = np.asarray(region.bounds).reshape(2, 2)
        gap = max(cell_size_m, float(np.linalg.norm(bounds[1] - bounds[0])))
        fitted = build_site_tin(ground, (), cell_size_m, coverage=region, smooth=False,
                                prepared_breaklines=(*lines, *vertices[seam]), max_gap_m=gap,
                                resolve_crossings=False, resources=resources, check_cancel=check,
                                progress=phase).mesh
        area_error = abs(_face_area(fitted.vertices[:, :2], fitted.triangles, check) - region.area)
        if area_error > max(region.area * 1e-8, region.length * 4. * _XY_EPSILON):
            raise ValueError("The reconstructed TIN could not preserve supported coverage.")
        if not _seam_unchanged(vertices, seam, fitted):
            raise ValueError("The reconstructed TIN could not preserve its boundary.")
        if len(control):
            fitted_z = TinElevationSampler(fitted).elevations(control[:, :2], cancelled=cancelled)
            if not np.allclose(control[:, 2], fitted_z, atol=_XY_EPSILON, rtol=0.):
                raise ValueError("The reconstructed TIN could not preserve control elevations.")
        return fitted, int(removed.sum()), len(inside)

    update(.42, "Rebuilding affected TIN faces with fixed surveyed breaklines")
    failures = Counter()
    replacements, triangles, applied = [], [], []
    added = removed = vertex_offset = completed = 0
    for region, region_rows in _coverage_regions(mesh, rows, footprint, check):
        fraction = len(region_rows) / len(rows)

        def phase(part, message):
            update(.42 + .53 * (completed + fraction * part), message)

        try:
            fitted, count_removed, count_added = fit_region(region, region_rows, phase)
        except (ValueError, shapely.errors.GEOSException) as error:
            failures[str(error)] += 1
        else:
            replacements.append(fitted.vertices)
            triangles.append(fitted.triangles + vertex_offset)
            applied.append(region_rows)
            vertex_offset += len(fitted.vertices)
            removed += count_removed
            added += count_added
        completed += fraction
    failed_count = sum(failures.values())
    if not applied:
        reason = failures.most_common(1)[0][0] if failures else "No affected TIN regions could be rebuilt."
        return replace(result, skipped_reason=reason, skipped_region_count=failed_count)

    update(.97, "Stitching corrected TIN regions to the original surface")
    selected = np.zeros(len(faces), dtype=bool)
    selected[np.concatenate(applied)] = True
    replacement = TinMesh(np.concatenate(replacements), np.concatenate(triangles))
    updated = _stitch_patch(mesh, replacement, selected, _boundary(faces[selected]), check)
    if updated is None:
        return replace(result, skipped_reason="The reconstructed TIN regions could not be stitched.",
                       skipped_region_count=failed_count + len(applied))
    update(1., "Provisional contour outliers filtered and surveyed breaklines restored")
    return replace(result, mesh=updated, removed_ground_count=removed, inserted_contour_count=added,
                   rebuilt_region_count=len(applied), skipped_region_count=failed_count)
