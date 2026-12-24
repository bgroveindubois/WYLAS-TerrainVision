"""Build local Gaussian previews directly from a clipped TOPO point cloud."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from topo_render import TopoRenderCancelled, VIEWS, _draw_faces, observation_colors


_MAX_RETURNS = 32_000
_MAX_EDGE = 720


@dataclass(frozen=True)
class LocalSplatScene:
    """Surface samples shared by every enabled face of the current cube."""

    centers: np.ndarray
    colors: np.ndarray
    sigma_m: float


def _check(cancelled):
    if cancelled():
        raise TopoRenderCancelled("Local Gaussian preview was canceled.")


def local_splat_scene(frame, cancelled=lambda: False):
    """Build one compact metric scene from the returns the ordinary TOPO views already loaded."""
    _check(cancelled)
    cloud = frame.observations.limited(_MAX_RETURNS)
    if not len(cloud.xyz):
        return None
    centers = frame.to_local(cloud.xyz)
    rgb = cloud.channels.get("rgb")
    intensity = cloud.channels.get("intensity")
    if rgb is not None and rgb.any():
        mode = "rgb"
    elif intensity is not None and intensity.min() < intensity.max():
        mode = "intensity"
    else:
        mode = "elevation"
    colors = observation_colors(cloud, mode)
    sigma = 0.
    if len(centers) > 1:
        sample = centers[::ceil(len(centers) / 2_048)]
        distances, _ = cKDTree(centers).query(sample, k=2)
        separations = distances[:, 1]
        separations = separations[separations > 0]
        if len(separations):
            sigma = .55 * float(np.median(separations))
    _check(cancelled)
    return LocalSplatScene(centers, colors, sigma)


def _footprint_pixels(projected, size, sigma, cancelled):
    """Yield the supported pixels for one screen-space Gaussian kernel offset at a time."""
    x, y = np.floor(projected).astype(np.intp).T.copy()
    fraction_x = x.astype(np.float32) + .5 - projected[:, 0].astype(np.float32)
    fraction_y = y.astype(np.float32) + .5 - projected[:, 1].astype(np.float32)
    radius = ceil(2.5 * sigma)
    cutoff = (2.5 * sigma) ** 2
    offsets = np.arange(-radius, radius + 1, dtype=np.intp)
    horizontal_distance = np.square(fraction_x + offsets[:, None].astype(np.float32))
    vertical_distance = np.square(fraction_y + offsets[:, None].astype(np.float32))
    width, height = size
    xs, ys = x + offsets[:, None], y + offsets[:, None]
    horizontal_inside, vertical_inside = (xs >= 0) & (xs < width), (ys >= 0) & (ys < height)
    for row, eligible_y, squared_dy in zip(ys, vertical_inside, vertical_distance, strict=True):
        for col, eligible_x, squared_dx in zip(xs, horizontal_inside, horizontal_distance, strict=True):
            _check(cancelled)
            distance = squared_dx + squared_dy
            rows = np.flatnonzero((distance <= cutoff) & eligible_x & eligible_y)
            if len(rows):
                yield row[rows] * width + col[rows], rows, distance[rows]


def render_local_splats(scene, frame, cancelled=lambda: False):
    """Render the camera-facing surface with depth-tested Gaussian footprints."""
    _check(cancelled)
    if scene is None:
        return None
    width, height = frame.pixels.shape[1::-1]
    ratio = min(1., _MAX_EDGE / max(width, height))
    size = np.maximum(1, np.rint(np.array([width, height]) * ratio)).astype(np.intp)
    raster_scale = size / [width, height]
    mpp = frame.stats["meters_per_pixel"]
    x, y, x_sign, y_sign, facing = VIEWS[frame._view]
    normal = 3 - x - y
    projected = (scene.centers[:, (x, y)] * (np.array([x_sign, y_sign]) / mpp)
                 + frame.origin_pixels) * raster_scale
    depth = scene.centers[:, normal] * facing
    sigma = float(np.clip(scene.sigma_m * ratio / mpp, .6, 1.35))

    count = int(size.prod())
    near = np.full(count, -np.inf)
    for cells, rows, _ in _footprint_pixels(projected, size, sigma, cancelled):
        np.maximum.at(near, cells, depth[rows])

    # Mix overlapping samples only within the same visible surface layer.
    depth_tolerance = .85 * mpp / ratio
    total = np.zeros(count, dtype=np.float32)
    colors = np.zeros((count, 3), dtype=np.float32)
    for cells, rows, distance in _footprint_pixels(projected, size, sigma, cancelled):
        visible = near[cells] - depth[rows] <= depth_tolerance
        cells, rows = cells[visible], rows[visible]
        weights = np.exp(-distance[visible] / (2. * sigma**2)).astype(np.float32)
        np.add.at(total, cells, weights)
        np.add.at(colors, cells, weights[:, None] * scene.colors[rows])

    coverage = total > 0
    if not coverage.any():
        return None
    overlay = np.zeros((count, 4), dtype=np.uint8)
    overlay[coverage, :3] = np.rint(colors[coverage] / total[coverage, None]).astype(np.uint8)
    overlay[coverage, 3] = np.rint(255. * -np.expm1(-2.3 * total[coverage])).astype(np.uint8)
    return overlay.reshape(size[1], size[0], 4)


def render_local_splat_frames(base_render, keys, *, cancelled=lambda: False):
    """Add the local Gaussian overlay to the enabled TOPO faces only."""
    frames = base_render(cancelled=cancelled)
    enabled = [frame for key, frame in frames.items() if key in keys]
    if enabled:
        scene = local_splat_scene(enabled[0], cancelled)
        if scene is not None:
            def draw(frame):
                return render_local_splats(scene, frame, cancelled)

            cells = max(min(_MAX_EDGE, frame.pixels.shape[0]) * min(_MAX_EDGE, frame.pixels.shape[1])
                        for frame in enabled)
            overlays = _draw_faces(draw, enabled, point_count=len(scene.centers), raster_cells=cells, cancelled=cancelled)
            for frame, pixels in zip(enabled, overlays, strict=True):
                frame.splat_pixels = pixels
    return frames
