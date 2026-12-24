"""Build the temporary survey surface from measured returns in the current TOPO cube."""

from dataclasses import dataclass

import numpy as np
import psutil

from topo_profiles import (DEFAULT_SECTION_INTERVAL_M, DEFAULT_SECTION_THICKNESS_M, DEFAULT_SECTION_TOLERANCE_M,
                           fit_cube_profiles, section_return_mask)
from topo_render import _check, _draw_faces


SURFACE_REFIT_DISTANCE_M = .3048


@dataclass
class SurfaceCache:
    profile_key: tuple | None = None
    anchor: np.ndarray | None = None
    profiles: tuple = ()
    paths: tuple = ()
    cleaned_profiles: tuple | None = None
    profile_returns: int = 0
    mesh_key: tuple | None = None
    mesh: object | None = None
    mesh_xyz: np.ndarray | None = None
    shade_key: tuple | None = None
    shaded_mesh: tuple | None = None

    def needs_refit(self, point, factors):
        """Compare to the last fitted XYZ in physical units."""
        if self.anchor is None:
            return True
        distance = np.linalg.norm((np.asarray(point) - self.anchor) * factors)
        # Allow for rounding when a 1 ft offset is added to a large project coordinate.
        return distance > SURFACE_REFIT_DISTANCE_M + 1e-8


@dataclass(frozen=True)
class CubeSurface:
    paths: tuple
    viewport_mesh: tuple | None
    notice: str
    point_count: int
    triangle_count: int
    geometry: tuple | None = None
    ground_xyz: np.ndarray | None = None
    mesh_colors: np.ndarray | None = None
    removed_outliers: int | None = None


def clip_pairs(start, end, bounds):
    """Clip 3D segments to an axis-aligned box, preserving their interpolated Z."""
    if bounds is None:
        return start, end, np.arange(len(start))
    lower, upper = bounds
    delta = end - start
    parallel = delta == 0.
    outside = (parallel & ((start < lower) | (start > upper))).any(axis=1)
    denominator = np.where(parallel, 1., delta)
    t_lower = (lower - start) / denominator
    t_upper = (upper - start) / denominator
    entry = np.maximum(0., np.where(parallel, -np.inf, np.minimum(t_lower, t_upper)).max(axis=1))
    exit_ = np.minimum(1., np.where(parallel, np.inf, np.maximum(t_lower, t_upper)).min(axis=1))
    keep = ~outside & (entry < exit_)
    return (start[keep] + entry[keep, None] * delta[keep],
            start[keep] + exit_[keep, None] * delta[keep], np.flatnonzero(keep))


def _section_points(batches, interval, thickness, double, cancelled):
    pieces = []
    size = 0
    memory_budget = psutil.virtual_memory().available // 12
    for points in batches:
        _check(cancelled)
        nearby = points[section_return_mask(points, interval, thickness, double)]
        if len(nearby):
            pieces.append(nearby)
            size += nearby.nbytes
            if size > memory_budget:
                raise ValueError("Reduce the cube width or section thickness to fit the available surface memory.")
    if not pieces:
        return np.empty((0, 3))
    return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


def _mesh_breaklines(breaklines, anchor, rotation, factors, radius, cancelled):
    bounds = np.full(3, -radius), np.full(3, radius)
    segments = []
    for line in breaklines:
        _check(cancelled)
        local = rotation.apply((np.asarray(line, dtype=float) - anchor) * factors)
        start, end, _ = clip_pairs(local[:-1], local[1:], bounds)
        segments.extend(np.stack((start, end), axis=1))
    return segments


def install_surface(frames, cloud, local, source, center, rotation, radius, settings, cache,
                    breaklines, breakline_revision, cancelled, *, surface_center=None, surface_radius=None):
    """Fit the physical cube at the picked point and project it into the active faces."""
    from topo_tin import build_tin, render_tin_frame, shade_triangles

    cache = SurfaceCache() if cache is None else cache
    surface_center = center if surface_center is None else np.asarray(surface_center, dtype=float).reshape(3)
    surface_radius = radius if surface_radius is None else float(surface_radius)
    if not np.isfinite(surface_center).all() or not np.isfinite(surface_radius) or surface_radius <= 0:
        raise ValueError("The terrain cube needs a finite center and a positive physical radius.")
    interval = float(settings.get("section_interval_m", DEFAULT_SECTION_INTERVAL_M))
    thickness = float(settings.get("section_thickness_m", DEFAULT_SECTION_THICKNESS_M))
    tolerance = float(settings.get("section_tolerance_m", DEFAULT_SECTION_TOLERANCE_M))
    show_double = bool(settings.get("section_double"))
    contours = bool(settings.get("contours"))
    cleanup = bool(settings.get("remove_profile_outliers"))
    double = show_double or contours or cleanup
    preset = settings.get("section_preset", "standard") if double else "standard"
    if not np.isfinite((interval, thickness, tolerance)).all() or min(interval, thickness, tolerance) <= 0:
        raise ValueError("Section interval, thickness, and accuracy must be positive distances.")
    # A zoomed-in preview may never visit a tile whose returns are in the fitted cube.
    stats = (member.dataset.path.stat() for member in getattr(source, "sources", (source,)))
    stamps = tuple((stat.st_size, stat.st_mtime_ns) for stat in stats)
    key = source, stamps, surface_radius, rotation.degrees, interval, thickness, tolerance, double, preset
    factors = source.factors
    if cache.profile_key != key or cache.needs_refit(surface_center, factors):
        complete = cloud.count == len(local) and radius == surface_radius and np.array_equal(center, surface_center)
        batches = (local,) if complete else source.iter_cube_points(surface_center, surface_radius, rotation, cancelled)
        measured = _section_points(batches, interval, thickness, double, cancelled)
        options = dict(interval_m=interval, thickness_m=thickness, tolerance_m=tolerance, double=double, preset=preset)
        fitted = fit_cube_profiles(measured, radius_m=surface_radius, cancelled=cancelled, **options)
        paths = tuple(surface_center + rotation.apply(profile.xyz, inverse=True) / factors for profile in fitted)
        _check(cancelled)
        cache.profile_key = key
        cache.anchor = surface_center.copy()
        cache.profiles = fitted
        cache.paths = paths
        cache.cleaned_profiles = None
        cache.profile_returns = len(measured)
        cache.mesh_key = None
        cache.mesh = None
        cache.mesh_xyz = None
        cache.shade_key = None
        cache.shaded_mesh = None

    profiles, paths = cache.profiles, cache.paths
    removed_outliers = None
    if cleanup:
        if cache.cleaned_profiles is None:
            from topo_profile_cleanup import clean_profile_outliers

            cleaned, removed = clean_profile_outliers(profiles, interval_m=interval, tolerance_m=tolerance, cancelled=cancelled)
            paths = (tuple(cache.anchor + rotation.apply(profile.xyz, inverse=True) / factors for profile in cleaned)
                     if removed else cache.paths)
            cache.cleaned_profiles = cleaned, paths, removed
        profiles, paths, removed_outliers = cache.cleaned_profiles
    notice = "" if paths else "No supported ground profiles in this cube."
    mode = settings.get("mode")
    display_tin = mode in {"hillshade", "slope"}
    viewport_mesh = None
    triangle_count = 0
    geometry = ground_xyz = mesh_colors = None
    brush = bool(settings.get("ground_brush"))
    if display_tin or settings.get("main_surface") or brush or contours:
        mesh_key = key, breakline_revision, cleanup
        if cache.mesh_key != mesh_key:
            constraints = _mesh_breaklines(breaklines, cache.anchor, rotation, factors, surface_radius, cancelled)
            mesh = build_tin(profiles, constraints, interval_m=interval, cancelled=cancelled)
            mesh_xyz = cache.anchor + rotation.apply(mesh.vertices, inverse=True) / factors
            _check(cancelled)
            cache.mesh_key, cache.mesh = mesh_key, mesh
            cache.mesh_xyz = mesh_xyz
            cache.shade_key = None
            cache.shaded_mesh = None
        mesh = cache.mesh
        triangle_count = len(mesh.triangles)
        notice = mesh.notice or notice
        if triangle_count:
            geometry = cache.mesh_xyz, mesh.triangles
            if (target := settings.get("ground_target_xy")) is not None:
                from site_profile_classification import TinElevationSampler

                query = np.r_[target, cache.anchor[2]]
                local_xy = rotation.apply((query - cache.anchor) * factors)[:2]
                height, = TinElevationSampler(mesh).elevations([local_xy], cancelled=cancelled)
                if np.isfinite(height):
                    ground_xyz = np.r_[target, cache.anchor[2] + height / factors[2]]
            shade = {"mode": mode if display_tin else "hillshade", "rotation_deg": rotation.degrees,
                     "azimuth": settings.get("azimuth", 315.), "altitude": settings.get("altitude", 45.),
                     "z_factor": settings.get("z_factor", 1.), "multidirectional": settings.get("multidirectional", False)}
            shade_key = tuple(shade.values())
            if cache.shade_key != shade_key:
                colors = shade_triangles(mesh, **shade)
                cache.shaded_mesh = cache.mesh_xyz, mesh.triangles, colors
                cache.shade_key = shade_key
            colors = cache.shaded_mesh[2]
            if display_tin:
                mesh_colors = colors
            if settings.get("main_surface"):
                viewport_mesh = cache.shaded_mesh
            views = frames.values() if display_tin else [frames["top"]] if brush and "top" in frames else ()
            if views:
                def draw(frame):
                    return render_tin_frame(mesh, frame, settings, cancelled=cancelled, colors=colors,
                                            project_vertices=cache.mesh_xyz)

                pixels = max(frame.pixels.shape[0] * frame.pixels.shape[1] for frame in views)
                overlays = _draw_faces(draw, views, point_count=triangle_count, raster_cells=pixels,
                                       cancelled=cancelled)
                for frame, overlay in zip(views, overlays, strict=True):
                    frame.mesh_base_pixels = frame.pixels
                    frame.pixels = overlay
                    frame.point_mask = overlay[..., 3] != 0
    if double and not show_double:
        paths = tuple(path for profile, path in zip(profiles, paths, strict=True) if profile.axis == 1)
    result = CubeSurface(paths, viewport_mesh, notice, cache.profile_returns, triangle_count, geometry, ground_xyz,
                         mesh_colors, removed_outliers)
    for frame in frames.values():
        frame.terrain_surface = result
