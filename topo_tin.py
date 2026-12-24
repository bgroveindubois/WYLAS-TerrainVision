"""Build and display a temporary 2.5D TIN from TOPO ground profiles."""

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np
import shapely
from scipy.spatial import Delaunay, QhullError, cKDTree


_XY_EPSILON = 1e-7
_MAX_VERTICES = 45_000
_MAX_RASTER_WORK = 30_000_000
_RASTER_BATCH = 180_000


class TinVertexLimitError(ValueError):
    """The requested TIN exceeds its construction budget."""


@dataclass(frozen=True)
class TinMesh:
    """Triangle geometry in rotated, metric cube coordinates."""

    vertices: np.ndarray
    triangles: np.ndarray
    notice: str = ""


def _empty_mesh(notice):
    return TinMesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.intp), notice)


def _check(cancelled):
    if cancelled():
        from topo_render import TopoRenderCancelled

        raise TopoRenderCancelled("TOPO surface generation was canceled.")


def _densify(paths, spacing, cancelled, max_vertices, *, fixed_interval=False):
    """Keep the fitted vertices and add support along each straight segment."""
    dense = []
    size = 0
    for path in paths:
        _check(cancelled)
        points = np.asarray(getattr(path, "xyz", path), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("TIN paths need finite XYZ vertices.")
        if len(points) < 2:
            continue
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta[:, :2], axis=1)
        if fixed_interval:
            # Omit a regular station within XY roundoff of a surveyed end.
            spans = np.maximum(1., np.ceil((lengths - _XY_EPSILON) / spacing))
        else:
            spans = np.maximum(1., np.ceil(lengths / spacing - 1e-9))
        size += spans.sum() + 1
        if size > max_vertices:
            raise TinVertexLimitError(f"The TIN exceeds {max_vertices:,} source vertices. Reduce the area or increase section spacing.")
        spans = spans.astype(np.intp)
        rows = np.repeat(np.arange(len(delta)), spans)
        first = np.r_[0, np.cumsum(spans[:-1])]
        steps = np.arange(len(rows)) - first[rows]
        if fixed_interval:
            fraction = steps * spacing / np.maximum(lengths[rows], spacing)
        else:
            fraction = steps / spans[rows]
        dense.append(np.vstack((points[rows] + fraction[:, None] * delta[rows], points[-1])))
    return dense


def _xy_unique(points):
    key = np.rint(points[:, :2] / _XY_EPSILON).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return points[first], inverse


def _surface_coverage(vertices, triangles, ground, spacing):
    xy = vertices[triangles, :2]
    lengths = np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=-1)
    coverage = cKDTree(ground[:, :2]).query(xy.mean(axis=1))[0]
    return (lengths.max(axis=1) <= 1.95 * spacing) & (coverage <= 1.25 * spacing)


def _elevations(points, vertices, original, constraints, affected_vertices):
    z = np.full(len(points), np.nan)
    edges = shapely.linestrings(constraints[:, :, :2])
    pts, segs = shapely.STRtree(edges).query(shapely.points(points), predicate="dwithin", distance=_XY_EPSILON * 2)
    conflicts = 0
    if len(pts):
        order = np.lexsort((segs, pts))
        pts, segs = pts[order], segs[order]
        start, end = constraints[segs, 0], constraints[segs, 1]
        delta = end - start
        fraction = np.einsum("ij,ij->i", points[pts] - start[:, :2], delta[:, :2])
        fraction /= np.einsum("ij,ij->i", delta[:, :2], delta[:, :2])
        exact_z = start[:, 2] + np.clip(fraction, 0, 1) * delta[:, 2]
        groups = np.r_[0, np.flatnonzero(pts[1:] != pts[:-1]) + 1]
        conflicts = int(np.count_nonzero(np.maximum.reduceat(exact_z, groups) - np.minimum.reduceat(exact_z, groups) > 1e-4))
        z[pts[groups]] = exact_z[groups]
    remaining = np.flatnonzero(np.isnan(z))
    if len(remaining):
        # Polygon noding returns either an original face corner or a surveyed
        # edge intersection. Resolve both exactly, without initializing all
        # of Qhull's barycentric transforms for a short local breakline.
        corners = vertices[affected_vertices]
        keys, rows = _xy_unique(np.vstack((corners[:, :2], points[remaining])))
        original_z = np.full(len(keys), np.nan)
        original_z[rows[:len(corners)]] = corners[:, 2]
        z[remaining] = original_z[rows[len(corners):]]
    unresolved = np.flatnonzero(np.isnan(z))
    if len(unresolved):
        # Handle a GEOS coordinate outside the XY tolerance of its input.
        query = points[unresolved]
        index = original.find_simplex(query, tol=1e-7)
        inside = index >= 0
        if inside.any():
            support = index[inside]
            transform = original.transform[support]
            weight = np.einsum("ijk,ik->ij", transform[:, :2], query[inside] - transform[:, 2])
            weight = np.column_stack((weight, 1 - weight.sum(axis=1)))
            z[unresolved[inside]] = np.einsum("ij,ij->i", weight, vertices[original.simplices[support], 2])
        if (~inside).any():
            z[unresolved[~inside]] = vertices[cKDTree(vertices[:, :2]).query(query[~inside])[1], 2]
    return np.column_stack((points, z)), conflicts


def _constrain(vertices, triangles, original, paths, cancelled, *, max_vertices=2 * _MAX_VERTICES,
               face_batch=None, progress=None, keep_altered=None):
    spans = np.concatenate([np.stack((path[:-1], path[1:]), axis=1) for path in paths])
    nonvertical = np.linalg.norm(spans[:, 0, :2] - spans[:, 1, :2], axis=1) > _XY_EPSILON
    constraints = spans[nonvertical]
    if not len(constraints):
        return TinMesh(vertices, triangles, "Coincident XY breakline vertices have one elevation in the TIN.")
    proposed = shapely.linestrings(constraints[:, :, :2])
    if face_batch is None:
        source_faces = shapely.polygons(vertices[triangles, :2])
        _, intersected = shapely.STRtree(source_faces).query(proposed, predicate="intersects")
        affected = np.unique(intersected)
        source_faces = source_faces[affected]
    else:
        # Index the smaller set of line segments and build only one batch of
        # face polygons at a time. Most site triangles miss every breakline.
        line_index = shapely.STRtree(proposed)
        portions = []
        for start in range(0, len(triangles), face_batch):
            _check(cancelled)
            faces = shapely.polygons(vertices[triangles[start:start + face_batch], :2])
            hit, _ = line_index.query(faces, predicate="intersects")
            if len(hit):
                portions.append(np.unique(hit) + start)
            if progress is not None:
                progress(.5 * (start + len(faces)) / len(triangles), "Locating faces crossed by surveyed breaklines")
        affected = np.concatenate(portions) if portions else np.empty(0, dtype=np.intp)
        source_faces = shapely.polygons(vertices[triangles[affected], :2])
    if not len(affected):
        return TinMesh(vertices, triangles, "Grade breaks lie beyond the ground-profile coverage.")
    _check(cancelled)
    if progress is not None:
        progress(.5, "Noding surveyed breakline intersections")
    support = shapely.coverage_union_all(source_faces)
    unsurfaced = np.any(shapely.length(shapely.difference(proposed, support)) > _XY_EPSILON)
    edges = np.sort(triangles[affected][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    sides = vertices[np.unique(edges, axis=0), :2]
    segments = shapely.linestrings(np.concatenate((sides, constraints[:, :, :2])))
    _check(cancelled)
    lines = shapely.node(shapely.multilinestrings(segments, indices=np.zeros(len(segments), dtype=np.intp))[0])
    pieces = shapely.get_parts(shapely.polygonize([lines]))
    # Keep only pieces supported by the original profile coverage. GEOS may
    # also close a polygon outside it when a grade-break path spans a gap.
    retained, _ = shapely.STRtree(source_faces).query(shapely.point_on_surface(pieces), predicate="within")
    _check(cancelled)
    pieces = pieces[np.unique(retained)]
    if progress is not None:
        progress(.72, "Triangulating the breakline faces")
    faces = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
    planar = shapely.get_coordinates(shapely.get_exterior_ring(faces)).reshape(-1, 4, 2)[:, :3]
    altered_xy, altered_ids = _xy_unique(planar.reshape(-1, 2))
    if max_vertices is not None and len(altered_xy) + len(vertices) > max_vertices:
        return _empty_mesh("Crossing constraints exceed the TIN preview limit. Reduce the cube size.")
    _check(cancelled)
    if progress is not None:
        progress(.88, "Assigning surveyed elevations to breakline vertices")
    altered, conflicts = _elevations(altered_xy, vertices, original, constraints, np.unique(triangles[affected]))
    points, ids = _xy_unique(np.concatenate((altered, vertices)))
    unchanged = np.ones(len(triangles), dtype=bool)
    unchanged[affected] = False
    altered_faces = ids[altered_ids].reshape(-1, 3)
    if keep_altered is not None:
        altered_faces = altered_faces[keep_altered(points, altered_faces)]
    triangles = np.concatenate((ids[len(altered):][triangles[unchanged]], altered_faces))
    xy = points[triangles, :2]
    first, second = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    triangles = triangles[area > _XY_EPSILON**2]
    notices = []
    if conflicts or (~nonvertical).any():
        notices.append("Breaklines share XY with different elevations. The TIN uses the first breakline elevation at each crossing.")
    if unsurfaced:
        notices.append("Some grade-break segments extend beyond the ground-profile coverage.")
    _check(cancelled)
    return TinMesh(points, triangles, " ".join(notices))


def build_tin(profiles, breaklines=(), *, interval_m=.6096, cancelled=lambda: False, max_vertices=None):
    """Triangulate supported profile sections and enforce measured grade breaks as edges."""
    spacing = float(interval_m)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("TIN section spacing must be positive.")
    limit = _MAX_VERTICES if max_vertices is None else max_vertices
    try:
        profile_paths = _densify(profiles, spacing, cancelled, limit)
        if not profile_paths:
            return _empty_mesh("No supported ground profiles in the cube.")
        ground = np.concatenate(profile_paths)
        constraints = _densify(breaklines, spacing, cancelled, limit)
        points = np.concatenate((*constraints, ground)) if constraints else ground
        vertices, aliases = _xy_unique(points)
        if len(vertices) > limit:
            raise TinVertexLimitError(f"The TIN exceeds {limit:,} source vertices. Reduce the area or increase section spacing.")
        if len(vertices) < 3:
            return _empty_mesh("At least two supported ground sections are needed to form a surface.")
        coincident = len(vertices) < len(points) and np.any(np.abs(vertices[aliases, 2] - points[:, 2]) > .03048)
        notice = "Coincident profile coordinates have one elevation in the TIN." if coincident else ""
        original = Delaunay(vertices[:, :2])
        _check(cancelled)
        triangles = original.simplices[_surface_coverage(vertices, original.simplices, ground, spacing)]
        if not len(triangles):
            return _empty_mesh("The cube has no neighboring ground sections to form a surface.")
        if constraints:
            return _constrain(vertices, triangles, original, constraints, cancelled)
        return TinMesh(vertices, triangles, notice)
    except (ValueError, QhullError) as error:
        if isinstance(error, TinVertexLimitError) and max_vertices is not None:
            raise
        if isinstance(error, QhullError):
            return _empty_mesh("At least two supported ground sections are needed to form a surface.")
        return _empty_mesh(str(error))
    except shapely.errors.GEOSException:
        return _empty_mesh("Breakline constraints could not be triangulated in this cube.")


def _normal_vectors(mesh, rotation_deg):
    xyz = mesh.vertices[mesh.triangles]
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normal *= np.where(normal[:, 2:3] < 0, -1., 1.)
    if rotation_deg:
        angle = radians(rotation_deg)
        x, y = normal[:, 0].copy(), normal[:, 1].copy()
        normal[:, 0] = x * cos(angle) - y * sin(angle)
        normal[:, 1] = x * sin(angle) + y * cos(angle)
    return normal


def aspect_colors(directions, dip):
    """Return compass hue in clockwise degrees from north and saturation by measured dip."""
    hue, dip = np.broadcast_arrays(np.asarray(directions, dtype=float) / 360., np.asarray(dip, dtype=float))
    saturation = np.sqrt(np.clip((dip - .15) / 35., 0., 1.))
    phase = (6. * hue[..., None] + np.array([0., 4., 2.])) % 6.
    saturated = np.clip(np.abs(phase - 3.) - 1., 0., 1.)
    shade = .76 * (1. - saturation[..., None] * (1. - saturated))
    return np.rint(shade * 255).astype(np.uint8)


def shade_triangles(mesh, *, rotation_deg=0., mode="hillshade", azimuth=315., altitude=45., z_factor=1.,
                    multidirectional=False):
    """Color mesh normals by light or by measured downslope bearing and dip."""
    normal = _normal_vectors(mesh, rotation_deg)
    if mode == "slope":
        aspect = np.degrees(np.arctan2(normal[:, 0], normal[:, 1]))
        dip = np.degrees(np.arctan2(np.hypot(normal[:, 0], normal[:, 1]), normal[:, 2]))
        return aspect_colors(aspect, dip)
    elif mode == "hillshade":
        normal[:, :2] *= float(z_factor)
        lengths = np.linalg.norm(normal, axis=1)
        enough = lengths > 0
        normal[enough] /= lengths[enough, None]
        azimuths = np.radians(np.asarray([azimuth] if not multidirectional else np.arange(4) * 90. + azimuth))
        elevation = radians(altitude)
        light = np.column_stack((np.sin(azimuths) * cos(elevation), np.cos(azimuths) * cos(elevation),
                                 np.full(len(azimuths), sin(elevation))))
        luminance = .18 + .82 * np.clip(normal @ light.T, 0., 1.).mean(axis=1)
        shade = np.repeat(luminance[:, None], 3, axis=1)
    else:
        raise ValueError("Choose hillshade or slope for the TIN display.")
    return np.rint(shade * 255).astype(np.uint8)


def _perspective_clip(projected, depth, colors, width, height, distance, cancelled):
    """Clip crossing triangles to the viewport camera's supported near plane."""
    near = distance * .85
    in_front = depth <= near
    whole = in_front.all(axis=1)
    crossing = np.flatnonzero(in_front.any(axis=1) & ~whole)
    if not len(crossing):
        return projected[whole], depth[whole], colors[whole]
    result_xy, result_depth, result_colors = [projected[whole]], [depth[whole]], [colors[whole]]
    center = np.array([width, height]) * .5
    for ordinal, index in enumerate(crossing):
        if ordinal % 256 == 0:
            _check(cancelled)
        zs, xy = depth[index], projected[index]
        plane = (xy - center) * np.maximum(distance - zs, distance * .15)[:, None]
        clipped_xy, clipped_z = [], []
        for left, right in ((2, 0), (0, 1), (1, 2)):
            if in_front[index, left] != in_front[index, right]:
                fraction = (near - zs[left]) / (zs[right] - zs[left])
                location = plane[left] + fraction * (plane[right] - plane[left])
                clipped_xy.append(center + location / (distance - near))
                clipped_z.append(near)
            if in_front[index, right]:
                clipped_xy.append(xy[right])
                clipped_z.append(zs[right])
        for index_p in range(1, len(clipped_xy) - 1):
            take = [0, index_p, index_p + 1]
            result_xy.append(np.asarray(clipped_xy)[take][None, :, :])
            result_depth.append(np.asarray(clipped_z)[take][None, :])
            result_colors.append(colors[index:index + 1])
    return np.concatenate(result_xy), np.concatenate(result_depth), np.concatenate(result_colors)


def rasterize_tin(triangles, pixels, depths, size, colors, *, perspective_distance=None, cancelled=lambda: False):
    """Depth-test flat-shaded triangles to an RGBA image in the supplied viewport."""
    width, height = map(int, size)
    if width < 1 or height < 1:
        raise ValueError("The TIN image dimensions must be positive.")
    image = np.zeros((height, width, 4), dtype=np.uint8)
    if not len(triangles):
        return image
    all_colors = np.asarray(colors)
    triangle_pixels, triangle_depth = np.asarray(pixels)[triangles], np.asarray(depths)[triangles]
    finite = np.isfinite(triangle_pixels).all(axis=(1, 2)) & np.isfinite(triangle_depth).all(axis=1)
    projected, depth, colors = triangle_pixels[finite], triangle_depth[finite], all_colors[finite]
    if perspective_distance is not None:
        if not np.isfinite(perspective_distance) or perspective_distance <= 0:
            raise ValueError("The TIN camera distance must be positive.")
        projected, depth, colors = _perspective_clip(projected, depth, colors, width, height, perspective_distance, cancelled)
        depth = 1. / (perspective_distance - depth)
    origin, ab, ac = projected[:, 0], projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0]
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    minimum = np.maximum(0, np.floor(np.clip(projected.min(axis=1), [-1, -1], [width, height]))).astype(np.intp)
    maximum = np.ceil(np.clip(projected.max(axis=1), [-1, -1], [width - 1, height - 1])).astype(np.intp)
    lengths = maximum - minimum + 1
    valid = (np.abs(area) > 1e-10) & (lengths > 0).all(axis=1)
    left, stride = minimum[valid], lengths[valid, 0]
    depth, colors, area, origin, ab, ac = (data[valid] for data in (depth, colors, area, origin, ab, ac))
    offsets = np.r_[0, np.cumsum(lengths[valid, 0] * lengths[valid, 1])]
    if offsets[-1] > _MAX_RASTER_WORK:
        # Reduce display pixels at extreme magnification. Keep geometry and
        # depth ordering, then expand to the requested dimensions.
        if width <= 2 and height <= 2:
            return image
        reduced = max(1, width // 2), max(1, height // 2)
        reduced_xy = np.asarray(pixels) * (np.asarray(reduced) / (width, height))
        small = rasterize_tin(triangles, reduced_xy, depths, reduced, all_colors, perspective_distance=perspective_distance,
                              cancelled=cancelled)
        return small[(np.arange(height) * reduced[1] // height)[:, None], np.arange(width) * reduced[0] // width]
    surface_depth = np.full(width * height, -np.inf)
    surface_faces = np.full(width * height, -1, dtype=np.intp)
    for start in range(0, offsets[-1], _RASTER_BATCH):
        _check(cancelled)
        steps = np.arange(start, min(start + _RASTER_BATCH, offsets[-1]))
        faces = np.searchsorted(offsets, steps, side="right") - 1
        travel = steps - offsets[faces]
        x, y = (left[faces] + np.column_stack((travel % stride[faces], travel // stride[faces]))).T
        d = np.column_stack((x + .5, y + .5)) - origin[faces]
        b = (d[:, 0] * ac[faces, 1] - d[:, 1] * ac[faces, 0]) / area[faces]
        c = (ab[faces, 0] * d[:, 1] - ab[faces, 1] * d[:, 0]) / area[faces]
        a = 1. - b - c
        inside = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
        rows, faces = (y * width + x)[inside], faces[inside]
        z = a[inside] * depth[faces, 0] + b[inside] * depth[faces, 1] + c[inside] * depth[faces, 2]
        np.maximum.at(surface_depth, rows, z)
        near = z == surface_depth[rows]
        np.maximum.at(surface_faces, rows[near], faces[near])
    filled = surface_faces >= 0
    rgba = image.reshape(-1, 4)
    rgba[filled, :3] = colors[surface_faces[filled]]
    rgba[filled, 3] = 255
    return image


def render_tin_frame(mesh, frame, settings, cancelled=lambda: False, colors=None, *, project_vertices=None):
    """Apply the TOPO face geometry and lighting to a reusable local TIN."""
    from topo_render import VIEWS

    width, height = frame.pixels.shape[1::-1]
    depth_axis = 3 - sum(frame.axes)
    depth = mesh.vertices[:, depth_axis] * VIEWS[frame._view][-1]
    if colors is None:
        colors = shade_triangles(mesh, rotation_deg=frame.rotation_deg, mode=settings.get("mode", "hillshade"),
                                 azimuth=settings.get("azimuth", 315.), altitude=settings.get("altitude", 45.),
                                 z_factor=settings.get("z_factor", 1.), multidirectional=settings.get("multidirectional", False))
    if project_vertices is None:
        project_vertices = frame.from_local(mesh.vertices)
    return rasterize_tin(mesh.triangles, frame.project(project_vertices), depth, (width, height), colors,
                         cancelled=cancelled)


def render_isometric_tin(frame, camera, cancelled=lambda: False):
    """Reproject the linked TIN and its assigned hillshade or slope colors."""
    surface = frame.terrain_surface
    if surface is None or surface.geometry is None or surface.mesh_colors is None:
        width, height = camera.size
        return np.zeros((height, width, 4), dtype=np.uint8)
    vertices, triangles = surface.geometry
    pixels, depths = camera.project(frame.to_local(vertices))
    return rasterize_tin(triangles, pixels, depths, camera.size, surface.mesh_colors, cancelled=cancelled)
