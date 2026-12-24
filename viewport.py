"""Survey viewport with double-precision world coordinates and a Qt paint surface."""

from dataclasses import dataclass
from functools import cached_property
from math import cos, radians, sin
from weakref import ref

import numpy as np
from cad_annotations import draw_bearing_labels
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QContextMenuEvent, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QToolButton, QWidget

from cloud_detail import allocate_point_budget, sample_display_points
from point_budget import DEFAULT_POINT_BUDGET
from point_styles import DEFAULT_BAND_M, POINT_STYLES, classification_visibility, point_colors, style_for_channels


COLORS = {"Ridge": "#f2b665", "Valley": "#61b4ff", "Ditch Flowline": "#62ccff",
          "Top of Slope": "#eaba6c", "Toe of Slope": "#75bdf4", "Road Centerline": "#f3d167",
          "Left Edge of Traveled Way": "#5ad6c0", "Right Edge of Traveled Way": "#5ad6c0"}
DEFAULT_POINT_SIZE = 2
MAX_TEMPORARY_POINT_SIZE = 8
_LOD_CORNERS = np.indices((2, 2, 2)).reshape(3, 8).T.astype(bool)
_COVERAGE_CELL_SIZE = 16
_TERRAIN_BRUSH_COLORS = {"delete": "#ff6269", "smooth": "#52aaff", "restore": "#66df9b", "recover": "#e867c7",
                         "drainage": "#c5a2ff", "thin": "#efc870"}
_TERRAIN_BRUSH_CLOUD = "_terrain_brush_class7"


def feature_color(feature, confidence=False):
    if feature.status == "Rejected":
        return QColor("#bb6676")
    if confidence:
        return QColor.fromHsv(int(120 * np.clip(feature.confidence, 0, 1)), 161, 247)
    return QColor(COLORS.get(feature.kind, "#61e4bc"))


_ELEVATION_RGB = np.array([(76, 130, 151), (86, 151, 159), (90, 169, 155), (113, 182, 153),
                           (144, 195, 157), (171, 205, 160), (204, 208, 162), (238, 214, 173)], dtype=np.uint8)


def _screen_point_batches(pixels, size, padding):
    """Return measurement indices and padded screen cells in bounded batches."""
    page = 262_144
    for start in range(0, len(pixels), page):
        points = pixels[start:start + page]
        inside = np.flatnonzero(((points >= -padding) & (points < size)).all(axis=1))
        if len(inside):
            x, y = np.rint(points[inside]).astype(np.intp).T
            yield (y + padding, x + padding), inside + start


def paint_cloud_pixels(painter, size, pixels, colors, depth=None, point_size=DEFAULT_POINT_SIZE):
    """Composite nearest returns in screen cells without sorting the point cloud."""
    width, height = size
    if not len(pixels) or not width or not height or point_size < 1:
        return 0
    colors = np.asarray(colors)
    shape = (height + point_size + 1, width + point_size + 1)
    center_rows = np.full(shape, -1, dtype=np.intp)
    center_depth = None
    drawn = 0
    if depth is not None and colors.ndim == 2:
        depth = np.asarray(depth)
        center_depth = np.full(shape, -np.inf)
        for target, rows in _screen_point_batches(pixels, size, point_size):
            np.maximum.at(center_depth, target, depth[rows])
        for target, rows in _screen_point_batches(pixels, size, point_size):
            nearest = depth[rows] == center_depth[target]
            np.maximum.at(center_rows, tuple(axis[nearest] for axis in target), rows[nearest])
            drawn += len(rows)
    else:
        for target, rows in _screen_point_batches(pixels, size, point_size):
            np.maximum.at(center_rows, target, rows)
            drawn += len(rows)
    if not drawn:
        return 0

    # Expand the footprint only after identifying the winning return at each center pixel.
    front_rows = np.full((height, width), -1, dtype=np.intp)
    front_depth = np.full((height, width), -np.inf) if center_depth is not None else None
    for dy in range(point_size):
        for dx in range(point_size):
            row, col = point_size - dy, point_size - dx
            window = np.s_[row:row + height, col:col + width]
            candidates = center_rows[window]
            occupied = candidates >= 0
            if front_depth is not None:
                candidates_depth = center_depth[window]
                occupied &= (candidates_depth > front_depth) | (
                    (candidates_depth == front_depth) & (candidates > front_rows)
                )
                front_depth[occupied] = candidates_depth[occupied]
            front_rows[occupied] = candidates[occupied]
    occupied = front_rows >= 0
    rgb = np.asarray(colors[front_rows[occupied]] if colors.ndim == 2 else colors, dtype=np.uint32)
    rgba = 0xFF000000 | (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    canvas = np.zeros((height, width), dtype=np.uint32)
    canvas[occupied] = rgba
    image = QImage(canvas.data, width, height, canvas.strides[0], QImage.Format.Format_ARGB32)
    painter.drawImage(0, 0, image)
    return drawn


@dataclass(frozen=True)
class _CloudCamera:
    size: tuple[int, int]
    mode: str
    center: tuple[float, float, float]
    scale: float
    heading: float
    pitch: float
    z_ratio: float

    @cached_property
    def _rotation(self):
        h, p = radians(self.heading), radians(self.pitch)
        return cos(h), sin(h), cos(p), sin(p)

    def _camera_coordinates(self, points):
        offset = np.asarray(points, dtype=float) - self.center
        easting, northing, elevation = offset.T
        elevation = elevation * self.z_ratio
        if self.mode == "Top":
            return easting, northing, elevation
        cos_h, sin_h, cos_p, sin_p = self._rotation
        cross = easting * cos_h - northing * sin_h
        forward = easting * sin_h + northing * cos_h
        return cross, forward * sin_p + elevation * cos_p, elevation * sin_p - forward * cos_p

    def world_offset(self, coordinates):
        """Convert camera X, Y and depth to a survey offset from its center."""
        cross, up, depth = coordinates
        cos_h, sin_h, cos_p, sin_p = self._rotation
        forward = up * sin_p - depth * cos_p
        elevation = (up * cos_p + depth * sin_p) / self.z_ratio
        return np.array([cross * cos_h + forward * sin_h, -cross * sin_h + forward * cos_h, elevation])

    @property
    def _distance(self):
        return max(self.size) / self.scale * 1.15

    def project(self, points):
        x, y, depth = self._camera_coordinates(points)
        return self._screen_coordinates(x, y, depth), depth

    def screen_ray(self, x, y):
        """Return a survey-space ray parameterized by camera depth."""
        width, height = self.size
        cross, up = (x - width / 2) / self.scale, (height / 2 - y) / self.scale
        if self.mode == "Top":
            return np.asarray(self.center) + [cross, up, 0.], np.asarray([0., 0., 1. / self.z_ratio]), np.inf
        origin = np.asarray(self.center) + self.world_offset((cross, up, 0.))
        if self.mode == "Perspective":
            distance = self._distance
            direction = self.world_offset((-cross / distance, -up / distance, 1.))
            return origin, direction, .85 * distance
        return origin, self.world_offset((0., 0., 1.)), np.inf

    def _screen_coordinates(self, x, y, depth):
        if self.mode == "Perspective":
            distance = self._distance
            ratio = distance / np.maximum(distance * 0.15, distance - depth)
            x, y = x * ratio, y * ratio
        width, height = self.size
        return np.column_stack((width / 2 + x * self.scale, height / 2 - y * self.scale))

    def contains_pixels(self, pixels, depth):
        screen = np.rint(pixels)
        visible = ((screen >= 0) & (screen < self.size)).all(axis=1)
        if self.mode == "Perspective":
            visible &= depth <= self._distance * .85
        return visible

    def contains_points(self, points):
        if self.mode == "Top":
            width, height = self.size
            x = np.rint(width / 2 + (points[:, 0] - self.center[0]) * self.scale)
            y = np.rint(height / 2 - (points[:, 1] - self.center[1]) * self.scale)
            return (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return self.contains_pixels(*self.project(points))

    def _lod_weights(self, pixels, depth):
        half = np.asarray(self.size) / 2.
        radial = np.square((pixels - half) / np.maximum(half, 1.)).sum(axis=-1)
        weight = 1. / (1. + np.minimum(radial, 2.))
        if self.mode == "Perspective":
            distance = self._distance
            weight *= np.clip(distance / np.maximum(.15 * distance, distance - depth), .5, 2.)
        return weight

    def node_priorities(self, bounds):
        """Score project XYZ envelopes by visible footprint, center and perspective depth."""
        bounds = np.asarray(bounds, dtype=float).reshape(-1, 6)
        priorities = np.empty(len(bounds))
        screen = np.asarray(self.size, dtype=float)
        # Bound scratch space even for files with many record envelopes.
        for first in range(0, len(bounds), 8192):
            batch = bounds[first:first + 8192]
            corners = np.where(_LOD_CORNERS, batch[:, None, 3:], batch[:, None, :3])
            x, y, depths = self._camera_coordinates(corners.reshape(-1, 3))
            pixels = self._screen_coordinates(x, y, depths).reshape(-1, 8, 2)
            depth = depths.reshape(-1, 8)
            low, high = pixels.min(axis=1), pixels.max(axis=1)
            if self.mode == "Perspective":
                # Frustum planes stay linear even if the projected box crosses the near plane.
                distance = self._distance
                visible = depth.min(axis=1) <= distance * .85
                factor = 1. - depth / distance
                half = (screen / 2 + .5) / self.scale
                for axis, span in zip((x, y), half):
                    axis = axis.reshape(-1, 8)
                    visible &= ~((axis > span * factor).all(axis=1) | (-axis > span * factor).all(axis=1))
            else:
                visible = ((high >= -.5) & (low <= screen - .5)).all(axis=1)
            low, high = np.clip(low, 0., screen), np.clip(high, 0., screen)
            footprint = np.maximum(1., high - low).prod(axis=1)
            center = (low + high) / 2.
            priorities[first:first + len(batch)] = np.where(
                visible, np.sqrt(footprint) * self._lod_weights(center, depth.mean(axis=1)), 0.)
        return priorities

    def select_points(self, points, limit, *, cancelled=None):
        """Select unique, reproducible rows, favoring detail near the camera and view center."""
        if limit <= 0 or len(points) <= limit:
            return sample_display_points(points, limit)
        ranks = np.empty(len(points), dtype=np.float32)
        for first in range(0, len(points), 262_144):
            if cancelled is not None and cancelled():
                raise InterruptedError("Point display selection canceled.")
            batch = np.asarray(points[first:first + 262_144], dtype=np.float64)
            pixels, depth = self.project(batch)
            weights = self._lod_weights(pixels, depth)
            # Hash the coordinates so a retained return keeps its rank when another block is added.
            x, y, z = batch.view(np.uint64).T
            bits = (x * np.uint64(0x9E3779B97F4A7C15)) ^ (y * np.uint64(0xBF58476D1CE4E5B9)) ^ z
            bits ^= bits >> 30
            bits *= np.uint64(0x94D049BB133111EB)
            bits ^= bits >> 31
            uniform = ((bits >> 40).astype(np.float32) + 1.) * (1. / (1 << 24))
            ranks[first:first + len(batch)] = np.log(uniform) / weights
        if cancelled is not None and cancelled():
            raise InterruptedError("Point display selection canceled.")
        return np.argpartition(ranks, -limit)[-limit:]

    def visible_bounds(self, extent):
        """Enclose view-frustum intersections with a source's surveyed Z range in XY."""
        extent = np.asarray(extent, dtype=float)
        if not len(extent) or not np.isfinite(extent).all():
            return None
        low, high = extent.min(axis=0), extent.max(axis=0)
        # Half a pixel includes every point whose rounded center can land on-screen.
        half_width, half_height = (np.asarray(self.size, dtype=float) / 2. + .5) / self.scale
        x, y, z = self.center
        if self.mode == "Top":
            minimum = [x - half_width, y - half_height]
            maximum = [x + half_width, y + half_height]
        else:
            corners = np.array([[e, n, h] for e in (low[0], high[0]) for n in (low[1], high[1])
                                for h in (low[2], high[2])])
            cross, up, depth = self._camera_coordinates(corners)
            if self.mode == "Perspective":
                distance = self._distance
                if (depth > distance * .85).all():
                    return None
                # Each frustum plane is linear in camera coordinates. If all box vertices
                # are beyond one plane, no point in the source box can be seen.
                factor = 1 - depth / distance
            else:
                factor = np.ones(len(corners))
            if any(np.all(value > half_span * factor) for value, half_span in
                   ((cross, half_width), (-cross, half_width), (up, half_height), (-up, half_height))):
                return None
            farthest = max(0.15, float(factor.max()))
            half_width *= farthest
            half_height *= farthest
            cos_h, sin_h, cos_p, sin_p = self._rotation
            relief = (np.array([low[2], high[2]]) - z) * self.z_ratio * cos_p
            forward_low = (-half_height - relief.max()) / sin_p
            forward_high = (half_height - relief.min()) / sin_p
            rectangle = np.array([[x + cross * cos_h + forward * sin_h, y - cross * sin_h + forward * cos_h]
                                  for cross in (-half_width, half_width) for forward in (forward_low, forward_high)])
            minimum, maximum = rectangle.min(axis=0), rectangle.max(axis=0)
        minimum, maximum = np.maximum(minimum, low[:2]), np.minimum(maximum, high[:2])
        return np.r_[minimum, maximum] if (maximum >= minimum).all() else None


@dataclass
class _VisibleCloud:
    points: np.ndarray
    color: object
    channels: dict | None
    rows: object
    pixels: np.ndarray
    depth: np.ndarray

    @cached_property
    def xyz(self):
        return self.points if isinstance(self.rows, slice) else self.points[self.rows]

    @cached_property
    def point_color(self):
        if isinstance(self.rows, slice) or not isinstance(self.color, np.ndarray):
            return self.color
        return self.color[self.rows]

    @cached_property
    def point_channels(self):
        if isinstance(self.rows, slice) or self.channels is None:
            return self.channels
        return {name: values[self.rows] for name, values in self.channels.items()}

    @classmethod
    def with_overview(cls, detail, overview):
        points = np.concatenate((overview.xyz, detail.xyz))
        color = detail.point_color
        if isinstance(color, np.ndarray):
            color = np.concatenate((overview.point_color, color))
        detail_channels, overview_channels = detail.point_channels or {}, overview.point_channels or {}
        channels = {name: np.concatenate((overview_channels[name], detail_channels[name]))
                    for name in detail_channels.keys() & overview_channels.keys()}
        return cls(points, color, channels, slice(None), np.concatenate((overview.pixels, detail.pixels)),
                   np.concatenate((overview.depth, detail.depth)))


@dataclass
class _CloudWindow:
    points: np.ndarray
    color: object
    channels: dict | None
    rows: np.ndarray | None
    pixels: np.ndarray | None
    depth: np.ndarray | None

    @classmethod
    def in_view(cls, points, color, channels, camera, classes=None):
        if not len(points):
            return None
        if camera.mode == "Top":
            pixels, depth = None, None
            visible = camera.contains_points(points)
        else:
            pixels, depth = camera.project(points)
            visible = camera.contains_pixels(pixels, depth)
        if classes is not None and channels is not None and "classification" in channels:
            visible &= classes[channels["classification"]]
        count = np.count_nonzero(visible)
        if not count:
            return None
        rows = None if count == len(points) else np.flatnonzero(visible)
        return cls(points, color, channels, rows, pixels, depth)

    def __len__(self):
        return len(self.points) if self.rows is None else len(self.rows)

    def point_rows(self, selector):
        return selector if self.rows is None else self.rows[selector]

    def project_rows(self, camera, rows):
        if self.pixels is None:
            return camera.project(self.points[rows])
        return self.pixels[rows], self.depth[rows]

    def sample(self, camera, limit):
        sample = self.points if self.rows is None else self.rows
        rows = self.point_rows(sample_display_points(sample, limit))
        pixels, depth = self.project_rows(camera, rows)
        return _VisibleCloud(self.points, self.color, self.channels, rows, pixels, depth)

    def fill_gaps(self, detail, camera):
        """Keep coarse points in screen cells where fine measured returns have yet to arrive."""
        pages = 262_144
        width, height = camera.size
        cols, rows = (np.asarray(camera.size) + _COVERAGE_CELL_SIZE - 1) // _COVERAGE_CELL_SIZE

        def cells(window, part):
            select = window.point_rows(part)
            if window.pixels is None:
                # Top view only needs XY for coverage. Leave full projection until the quota is known.
                x = width / 2 + (window.points[select, 0] - camera.center[0]) * camera.scale
                y = height / 2 - (window.points[select, 1] - camera.center[1]) * camera.scale
            else:
                x, y = window.pixels[select].T
            return (np.rint(y).astype(np.intp) // _COVERAGE_CELL_SIZE) * cols + (
                np.rint(x).astype(np.intp) // _COVERAGE_CELL_SIZE)

        overview_cells = np.empty(len(self), dtype=np.intp)
        for start in range(0, len(self), pages):
            part = slice(start, start + pages)
            overview_cells[part] = cells(self, part)
        missing = np.zeros(rows * cols, dtype=bool)
        missing[overview_cells] = True
        for start in range(0, len(detail), pages):
            missing[cells(detail, slice(start, start + pages))] = False
            if not missing.any():
                self.rows = np.empty(0, dtype=np.intp)
                return
        keep = missing[overview_cells]
        if self.rows is None:
            self.rows = np.flatnonzero(keep)
        else:
            self.rows = self.rows[keep]


@dataclass
class _SiteTinMesh:
    vertices: np.ndarray
    triangles: np.ndarray | None
    _shading: tuple[float, np.ndarray] | None = None

    @cached_property
    def bounds(self):
        return np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])

    @cached_property
    def brush_picker(self):
        from viewport_tin_pick import TinBrushPicker

        if self.triangles is not None and len(self.triangles):
            return TinBrushPicker(self.vertices, self.triangles, self.bounds)
        return None

    @cached_property
    def xy_index(self):
        from scipy.spatial import cKDTree

        return cKDTree(self.vertices[:, :2])

    @cached_property
    def edges(self):
        if self.triangles is None or not len(self.triangles):
            return np.empty((0, 2), dtype=np.intp)
        start = np.asarray(self.triangles, dtype=np.int64)
        end = np.roll(start, -1, axis=1)
        size = len(self.vertices)
        keys = np.unique(np.minimum(start, end) * size + np.maximum(start, end))
        return np.column_stack(divmod(keys, size))

    def colors(self, z_ratio):
        from topo_tin import TinMesh, shade_triangles

        if self._shading is None or self._shading[0] != z_ratio:
            physical = self.vertices * (1., 1., z_ratio)
            shade = shade_triangles(TinMesh(physical, self.triangles))
            self._shading = z_ratio, shade
        return self._shading[1]


@dataclass
class _SiteTinContours:
    paths: tuple

    @cached_property
    def graph(self):
        vertices = np.concatenate(self.paths)
        starts = np.ones(len(vertices), dtype=bool)
        starts[np.cumsum([len(path) for path in self.paths]) - 1] = False
        rows = np.flatnonzero(starts)
        return vertices, np.column_stack((rows, rows + 1))


def _site_screen_segments(camera, vertices, edges, pixels, depth):
    """Clip native line segments to the perspective near plane and visible screen."""
    from topo_surface import clip_pairs

    bounds = np.array([-.49, -.49]), np.asarray(camera.size) - .51
    near = camera._distance * .85 if camera.mode == "Perspective" else None
    for first in range(0, len(edges), 16_384):
        batch = edges[first:first + 16_384]
        if near is not None:
            view = (depth[batch] <= near).any(axis=1)
            batch = batch[view]
        screen = pixels[batch]
        if near is not None:
            rows, side = np.nonzero(depth[batch] > near)
            if len(rows):
                hidden = batch[rows, side]
                visible = batch[rows, 1 - side]
                weight = (near - depth[visible]) / (depth[hidden] - depth[visible])
                crossing = vertices[visible] + (vertices[hidden] - vertices[visible]) * weight[:, None]
                screen[rows, side] = camera.project(crossing)[0]
        start, end, _ = clip_pairs(screen[:, 0], screen[:, 1], bounds)
        if len(start):
            yield start, end


def _paint_tin_edges(painter, camera, vertices, edges, pixels, depth, color):
    """Rasterize thin lines in batches without allocating Qt objects per edge."""
    width, height = camera.size
    if not width or not height or not len(edges):
        return
    canvas = np.zeros((height, width), dtype=np.uint32)
    for start, end in _site_screen_segments(camera, vertices, edges, pixels, depth):
        delta = end - start
        length = np.maximum(1, np.ceil(np.abs(delta).max(axis=1)).astype(np.intp))
        bounds = np.r_[0, np.cumsum(length + 1)]
        for first in range(0, bounds[-1], 262_144):
            pixel_rows = np.arange(first, min(first + 262_144, bounds[-1]))
            rows = np.searchsorted(bounds, pixel_rows, side="right") - 1
            fraction = (pixel_rows - bounds[rows]) / length[rows]
            x, y = np.rint(start[rows] + fraction[:, None] * delta[rows]).astype(np.intp).T
            canvas[y, x] = color.rgba()
    image = QImage(canvas.data, width, height, canvas.strides[0], QImage.Format.Format_ARGB32)
    painter.drawImage(0, 0, image)


def _tin_fill_image(camera, vertices, faces, colors):
    from topo_tin import rasterize_tin

    pixels, depth = camera.project(vertices)
    ratio = min(1., 1200 / max(camera.size))
    size = tuple(max(1, round(extent * ratio)) for extent in camera.size)
    distance = camera._distance if camera.mode == "Perspective" else None
    rgba = rasterize_tin(faces, pixels * (np.asarray(size) / camera.size), depth, size, colors,
                         perspective_distance=distance)
    return QImage(rgba.data, *size, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()


class SurveyViewport(QWidget):
    featurePicked = Signal(str)
    cursorMoved = Signal(float, float)
    positionPicked = Signal(float, float)
    screenPicked = Signal(float, float)
    contextRequested = Signal(object, object)
    navigationChanged = Signal()
    orbitFeedback = Signal(str)
    terrainBrushStroke = Signal(str, object, float)
    terrainBrushCancel = Signal()
    terrainBrushContextRequested = Signal(object, object)

    def __init__(self, *, point_size_controls=False):
        super().__init__()
        self.setMinimumSize(420, 310)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Middle-drag to orbit. Scroll to zoom. Left-drag to pan. "
                        "Ctrl+right-click a point to set or move the local orbit point. Ctrl+right-click its marker to clear it.")
        self.clouds = {}
        self.cloud_channels = {}
        self.point_budget = DEFAULT_POINT_BUDGET
        self.terrain_preview = False
        self.terrain_preview_points = 100_000
        self.detail_clouds = {}
        self.detail_channels = {}
        self.streaming_clouds = set()
        self.point_style = "elevation"
        self.classification_hidden = {}
        self.elevation_band = DEFAULT_BAND_M
        self._cloud_colors = {}
        self._cloud_frame = {}
        self._cloud_frame_state = None
        self._cloud_layer = None
        self._temporary_profiles = ()
        self._temporary_surface = None
        self._surface_opacity = 1.
        self._surface_layer = None
        self._site_tin_mesh = None
        self._tin_edit_marker = None
        self._site_tin_contours = None
        self._site_tin_layers = (False, False, False)
        self._site_tin_layer = None
        self._site_tin_surface_layer = None
        self._terrain_brush_mode = None
        self._terrain_brush_radius = 0.
        self._terrain_brush_points_only = False
        self._terrain_brush_points = None
        self._terrain_brush_extent = None
        self._terrain_brush_pending = ()
        self._terrain_brush_path = None
        self._terrain_brush_hover = None
        self._terrain_brush_view = None
        self._terrain_brush_capture = "stroke"
        self._terrain_brush_outlet = None
        self._terrain_brush_changes = None
        self._terrain_brush_routes = ()
        self.source_extents = {}
        self.images = {}
        self.references = {}
        self.visible = set()
        self.features = []
        self.line_colors = {}
        self.bearing_feature_ids = set()
        self.show_bearing_labels = True
        self.horizontal_factor = 1.0
        self.draft_points = []
        self.draft_point_colors = {}
        self.control_points = []
        self.selected_shots = set()
        self.selected_controls = set()
        self.draft_preview = None
        self.draft_candidate = None
        self.selected = ""
        self.confidence = False
        self.show_points = True
        self.show_features = True
        self.show_rejected = False
        self.mode = "Top"
        self.top_locked = False
        self.heading = -38.0
        self.pitch = 36.0
        self.center = np.zeros(3, dtype=float)
        self.scale = 13.0
        self.z_ratio = 1.0
        self.grid = True
        self.pick_mode = False
        self.pick_cloud_3d = False
        self.orbit_pivot = None
        self._orbit_pivot_click = False
        self._drag_button = Qt.MouseButton.NoButton
        self._last = None
        self._moved = False
        self._skip_context = False
        self.preview_active = False
        self.point_size = DEFAULT_POINT_SIZE
        self._temporary_point_size = None
        self._point_size_buttons = ()
        if point_size_controls:
            buttons = []
            for index, (text, name, direction) in enumerate((("−", "Decrease", -1), ("+", "Increase", 1))):
                button = QToolButton(self, objectName=f"cloudPointSize{name}")
                button.setText(text)
                button.setAccessibleName(f"{name} point size")
                button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                button.setGeometry(15 + index * 26, 12, 23, 22)
                button.setStyleSheet("""
                    QToolButton { color: #dbe7ed; background: #203440; border: 1px solid #3a5665;
                                  border-radius: 4px; padding: 0; font-size: 15px; font-weight: 600; }
                    QToolButton:hover, QToolButton:focus { background: #355465; border-color: #81b5c7; }
                    QToolButton:disabled { color: #7492a1; background: #1a2b35; border-color: #334751; }
                """)
                button.clicked.connect(lambda _checked=False, step=direction: self._adjust_point_size(step))
                buttons.append(button)
            self._point_size_buttons = tuple(buttons)
            self._sync_point_size_buttons()

    @property
    def display_point_size(self):
        return self._temporary_point_size or self.point_size

    def _sync_point_size_buttons(self):
        decrease, increase = self._point_size_buttons
        size = self.display_point_size
        decrease.setEnabled(size > 1)
        increase.setEnabled(size < MAX_TEMPORARY_POINT_SIZE)
        for button in self._point_size_buttons:
            button.setToolTip(f"{button.accessibleName()} ({size} px). Resets after zooming or orbiting.")

    def _adjust_point_size(self, step):
        self._temporary_point_size = max(1, min(MAX_TEMPORARY_POINT_SIZE, self.display_point_size + step))
        self._sync_point_size_buttons()
        self.update()

    def _reset_point_size(self):
        if self._temporary_point_size is not None:
            self._temporary_point_size = None
            self._sync_point_size_buttons()

    def set_scene(self, features, visible):
        self.features, self.visible = features, set(visible)
        self._cloud_colors = {key: value for key, value in self._cloud_colors.items() if key in self.visible}
        self.update()

    def set_temporary_profiles(self, paths):
        self._temporary_profiles = tuple(paths)
        self.update()

    def set_temporary_surface(self, surface):
        """Set temporary (project XYZ, triangles, RGB) without changing map display preferences."""
        self._temporary_surface = surface
        self._surface_layer = None
        self.update()

    def set_temporary_surface_opacity(self, opacity):
        self._surface_opacity = float(opacity)
        self.update()

    def set_site_tin_display(self, vertices=None, triangles=None, contours=(), *,
                             show_edges=False, show_points=False, show_surface=False):
        """Set project XYZ surface overlays without changing CAD or cloud visibility."""
        mesh = self._site_tin_mesh
        if vertices is not None:
            vertices = np.asarray(vertices, dtype=float)
        if triangles is not None:
            triangles = np.asarray(triangles)
        if vertices is None or not len(vertices):
            mesh = None
        elif mesh is None or mesh.vertices is not vertices or mesh.triangles is not triangles:
            previous = mesh
            mesh = _SiteTinMesh(vertices, triangles)
            if previous is not None and previous.vertices.shape == vertices.shape and previous.triangles is not None:
                if "edges" in previous.__dict__ and np.array_equal(previous.triangles, triangles):
                    mesh.__dict__["edges"] = previous.edges
                if "xy_index" in previous.__dict__ and np.array_equal(previous.vertices[:, :2], vertices[:, :2]):
                    mesh.__dict__["xy_index"] = previous.xy_index
        lines = self._site_tin_contours
        paths = tuple(path for path in contours if len(path) > 1)
        if not paths:
            lines = None
        elif lines is None or len(paths) != len(lines.paths) or any(a is not b for a, b in zip(paths, lines.paths)):
            lines = _SiteTinContours(paths)
        have_faces = mesh is not None and mesh.triangles is not None and len(mesh.triangles) > 0
        layers = have_faces and bool(show_edges), mesh is not None and bool(show_points), have_faces and bool(show_surface)
        if mesh is self._site_tin_mesh and lines is self._site_tin_contours and layers == self._site_tin_layers:
            return
        if mesh is not self._site_tin_mesh:
            self._site_tin_surface_layer = None
        self._site_tin_mesh = mesh
        self._site_tin_contours = lines
        self._site_tin_layers = layers
        self._site_tin_layer = None
        self.update()

    def clear_site_tin_display(self):
        self.set_site_tin_display()

    def set_tin_edit_marker(self, xyz=None):
        self._tin_edit_marker = xyz
        self.update()

    def nearest_site_tin_vertex(self, screen, radius=8.):
        mesh = self._site_tin_mesh
        if mesh is None:
            return None
        if self.mode == "Top":
            distance, row = mesh.xy_index.query(self.world(*screen), distance_upper_bound=radius / self.scale)
            return int(row) if np.isfinite(distance) else None
        camera = self._cloud_camera()
        best, selected = (radius, np.inf), None
        for first in range(0, len(mesh.vertices), 65_536):
            pixels, depth = camera.project(mesh.vertices[first:first + 65_536])
            distances = np.linalg.norm(pixels - screen, axis=1)
            rows = np.flatnonzero((distances <= radius) & camera.contains_pixels(pixels, depth))
            if len(rows):
                row = rows[np.lexsort((-depth[rows], distances[rows]))[0]]
                priority = (distances[row], -depth[row])
                if priority < best:
                    best, selected = priority, first + int(row)
        return selected

    def site_tin_pick_location(self, screen):
        if self.mode == "Top":
            return (*self.world(*screen), self.center[2])
        mesh = self._site_tin_mesh
        if mesh is None or mesh.brush_picker is None:
            return None
        return mesh.brush_picker.pick(*self._cloud_camera().screen_ray(*screen))

    def set_terrain_brush(self, mode=None, radius=0., *, points_only=False, points=None, strokes=(),
                          capture="stroke", outlet=None, changes=None, routes=(), preserve_view=False):
        """Enable main-view terrain painting or request a temporary Top capture."""
        if mode is not None and (mode not in _TERRAIN_BRUSH_COLORS or not np.isfinite(radius) or radius <= 0.):
            raise ValueError("Choose a terrain brush and a positive radius.")
        if capture not in {"stroke", "point", "none"}:
            raise ValueError("Choose a terrain map capture mode.")
        was_active = self._terrain_brush_mode is not None
        if (mode, radius, capture) != (self._terrain_brush_mode, self._terrain_brush_radius, self._terrain_brush_capture):
            self._terrain_brush_path = None
        self._terrain_brush_mode = mode
        self._terrain_brush_radius = radius
        self._terrain_brush_capture = capture
        self._terrain_brush_outlet = outlet if mode is not None else None
        self._terrain_brush_changes = changes if mode is not None else None
        self._terrain_brush_routes = tuple(routes) if mode is not None else ()
        self._terrain_brush_points_only = mode is not None and points_only
        self._terrain_brush_pending = tuple(strokes) if mode is not None else ()
        points = None if mode is None or points is None else np.asarray(points, dtype=float)
        if points is not self._terrain_brush_points:
            if points is not None and (points.ndim != 2 or points.shape[1] != 3):
                raise ValueError("Terrain brush points need project XYZ coordinates.")
            self._terrain_brush_points = points
            self._terrain_brush_extent = None if points is None or not len(points) else np.vstack(
                (points.min(axis=0), points.max(axis=0)))

        if mode is not None and not was_active:
            if not preserve_view:
                self._terrain_brush_view = self.mode, self.heading, self.pitch
                self._reset_point_size()
                self.mode = "Top"
                self.navigationChanged.emit()
        elif mode is None and was_active:
            if self._terrain_brush_view is not None:
                self.mode, self.heading, self.pitch = self._terrain_brush_view
                self.navigationChanged.emit()
            self._terrain_brush_view = None
            self._terrain_brush_hover = None
            self.unsetCursor()
        if mode is not None:
            self.setCursor(Qt.CursorShape.ArrowCursor if capture == "none" else Qt.CursorShape.CrossCursor)
        self.update()

    def set_view(self, mode):
        if (self.top_locked or self._terrain_brush_view is not None) and mode != "Top":
            return
        previous = self.mode, self.heading, self.pitch
        self.mode = mode
        if mode == "Isometric":
            self.heading, self.pitch = -45.0, 35.264
        if previous != (self.mode, self.heading, self.pitch):
            self._reset_point_size()
        self.update()
        self.navigationChanged.emit()

    def _visible_lines(self):
        if not self.show_features:
            return []
        return [f for f in self.features if len(f.xyz) >= 2 and (f.status != "Rejected" or self.show_rejected)]

    def fit(self, selected=None):
        sets = []
        if selected is not None and len(selected.xyz):
            sets.append(np.asarray(selected.xyz, dtype=float))
        elif self._terrain_brush_points_only:
            if self._terrain_brush_extent is not None:
                sets.append(self._terrain_brush_extent)
        else:
            if self.show_points:
                sets.extend(self.source_extents.get(key, points) for key, (points, _color) in self.clouds.items()
                            if key in self.visible and len(self.source_extents.get(key, points)))
            sets.extend(line for key, lines in self.references.items() if key in self.visible for line in lines if len(line))
            sets.extend(np.asarray(f.xyz, dtype=float) for f in self._visible_lines())
            sets.extend(np.asarray([point.xyz]) for point in self.draft_points)
            if self.control_points:
                sets.append(np.asarray([point["xyz"] for point in self.control_points]))
            if any(self._site_tin_layers):
                sets.append(self._site_tin_mesh.bounds)
            if self._site_tin_contours is not None:
                sets.append(self._site_tin_contours.graph[0])
            if self.mode == "Top" and (self.top_locked or not self.show_points):
                for key, (_, corners) in self.images.items():
                    if key in self.visible:
                        sets.append(np.column_stack((corners, np.full(len(corners), self.center[2]))))
            if self._terrain_brush_extent is not None:
                sets.append(self._terrain_brush_extent)
        if not sets:
            return
        low = np.min([points.min(axis=0) for points in sets], axis=0)
        high = np.max([points.max(axis=0) for points in sets], axis=0)
        self.fit_xyz([low, high])

    def fit_xyz(self, points, minimum_span=0.5):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(points):
            return
        low, high = points.min(axis=0), points.max(axis=0)
        self.center = (low + high) / 2
        extent = np.maximum(high - low, minimum_span)
        zoom = min(self.width() / extent[0], self.height() / extent[1])
        if self.mode != "Top":
            span = np.maximum((high - low) * [1., 1., self.z_ratio], minimum_span)
            zoom = min(self.width(), self.height()) / np.linalg.norm(span)
        scale = float(np.clip(zoom * 0.83, .00001, 1e6))
        if scale != self.scale:
            self._reset_point_size()
        self.scale = scale
        self.update()
        self.navigationChanged.emit()

    def project(self, points):
        return self.project_with_depth(points)[0]

    def project_with_depth(self, points):
        return self._cloud_camera().project(points)

    def _cloud_camera(self):
        return _CloudCamera((self.width(), self.height()), self.mode, tuple(self.center), self.scale,
                            self.heading, self.pitch, self.z_ratio)

    def cloud_stream_camera(self):
        """Capture the projection and LOD rules without sharing the Qt widget with a worker."""
        return self._cloud_camera()

    def cloud_visibility_predicate(self):
        """Capture a worker-safe camera predicate without retaining the Qt widget."""
        return self._cloud_camera().contains_points

    def cloud_visible_bounds(self, extent):
        return self._cloud_camera().visible_bounds(extent)

    def _display_limits(self):
        return {key: len(cloud.pixels) for key, cloud in self._visible_clouds().items()}

    def display_cloud(self, key, limits=None):
        cloud = self._visible_clouds().get(key)
        if cloud is None:
            return np.empty((0, 3)), None
        if limits is None:
            return cloud.xyz, cloud.point_color
        rows = sample_display_points(cloud.xyz, limits.get(key, 0))
        color = cloud.point_color
        return cloud.xyz[rows], color[rows] if isinstance(color, np.ndarray) else color

    def set_terrain_preview(self, enabled, point_limit=100_000):
        point_limit = min(2_000_000, max(1_000, int(point_limit)))
        if (enabled, point_limit) != (self.terrain_preview, self.terrain_preview_points):
            self.terrain_preview = enabled
            self.terrain_preview_points = point_limit
            self.update()

    def _visible_clouds(self):
        camera = self._cloud_camera()
        budget = min(self.point_budget, self.terrain_preview_points) if self.terrain_preview else self.point_budget
        candidates = {}
        if self.show_points and not self._terrain_brush_points_only:
            for key, (overview, color) in self.clouds.items():
                if key not in self.visible:
                    continue
                points = self.detail_clouds.get(key)
                if points is None:
                    candidates[key] = (overview, color, self.cloud_channels.get(key), None, None,
                                       self.source_extents.get(key))
                else:
                    use_fallback = key in self.streaming_clouds
                    candidates[key] = (points, color, self.detail_channels.get(key), overview if use_fallback else None,
                                       self.cloud_channels.get(key) if use_fallback else None,
                                       self.source_extents.get(key))
        if self._terrain_brush_extent is not None:
            candidates[_TERRAIN_BRUSH_CLOUD] = (self._terrain_brush_points, "#edc779", None, None, None,
                                                self._terrain_brush_extent)
        hidden = self.classification_hidden if self.point_style == "classification" else {}
        state = camera, budget, self.terrain_preview, hidden, tuple((key, *(id(item) for item in sample))
                                                           for key, sample in candidates.items())
        if state == self._cloud_frame_state:
            return self._cloud_frame
        preview_limits = (allocate_point_budget({key: len(sample[0]) for key, sample in candidates.items()}, budget)
                          if self.terrain_preview else None)
        prepared = {}
        capacities = {}
        for key, (points, color, channels, overview, overview_channels, extent) in candidates.items():
            if len(hidden.get(key, ())) == 256:
                continue
            if extent is not None and camera.visible_bounds(extent) is None:
                continue
            classes = classification_visibility(hidden[key]) if key in hidden else None
            if preview_limits is not None:
                rows = sample_display_points(points, preview_limits[key])
                points = points[rows]
                if isinstance(color, np.ndarray):
                    color = color[rows]
                if channels is not None:
                    channels = {name: values[rows] for name, values in channels.items()}
                overview = None
            detail = _CloudWindow.in_view(points, color, channels, camera, classes)
            coarse = None if overview is None else _CloudWindow.in_view(overview, color, overview_channels, camera, classes)
            if coarse and detail:
                coarse.fill_gaps(detail, camera)
            capacities[key] = (len(detail) if detail else 0) + (len(coarse) if coarse else 0)
            prepared[key] = detail, coarse
        limits = allocate_point_budget(capacities, budget)
        frame = {}
        for key, (detail, coarse) in prepared.items():
            keep = limits[key]
            if not keep:
                continue
            detail_count = len(detail) if detail else 0
            # Preserve a small peripheral overview while detail loads, using any unused fine quota first.
            coarse_limit = min(len(coarse), max(keep // 8, keep - detail_count)) if coarse else 0
            fine = detail.sample(camera, keep - coarse_limit) if keep > coarse_limit else None
            fallback = coarse.sample(camera, coarse_limit) if coarse_limit else None
            frame[key] = (_VisibleCloud.with_overview(fine, fallback) if fine and fallback else fine or fallback)
        self._cloud_frame_state, self._cloud_frame = state, frame
        return frame

    def _styled_colors(self, key, points, channels):
        style = style_for_channels(self.point_style, channels)
        extent = self.source_extents.get(key)
        elevation = None if extent is None else (extent[:, 2].min(), extent[:, 2].max())
        settings = style, self.elevation_band, elevation, id(channels)
        entry = self._cloud_colors.get(key)
        if entry is None or entry[0]() is not points or entry[1] != settings:
            colors = point_colors(points, channels, style, band_size=self.elevation_band, elevation_limits=elevation)
            entry = (ref(points), settings, colors)
            self._cloud_colors[key] = entry
        return entry[2]

    def nearest_cloud_point(self, key, screen, limit=12):
        cloud = self._visible_clouds().get(key)
        if cloud is None:
            return None
        pick = self._cloud_pick(cloud, screen, limit)
        return None if pick is None else cloud.xyz[pick[1]].copy()

    @staticmethod
    def _cloud_pick(cloud, screen, limit):
        distance = np.square(cloud.pixels - screen).sum(axis=1)
        closest, limit_squared = distance.min(), limit ** 2
        if closest > limit_squared:
            return None
        indices = np.flatnonzero(distance <= min(closest + 0.25, limit_squared))
        index = indices[np.argmax(cloud.depth[indices])]
        return (closest, -cloud.depth[index]), index

    def nearest_visible_point(self, screen, limit=12, *, keys=None):
        """Return (cloud key, measured XYZ) from the currently displayed cloud samples."""
        best = None
        for key, cloud in self._visible_clouds().items():
            if keys is not None and key not in keys:
                continue
            pick = self._cloud_pick(cloud, screen, limit)
            if pick is not None and (best is None or pick[0] < best[0]):
                score, index = pick
                best = score, key, cloud, index
        if best is None:
            return None
        _, key, cloud, index = best
        return key, cloud.xyz[index].copy()

    def _orbit_point_at(self, position):
        pick = self.nearest_visible_point((position.x(), position.y()))
        return None if pick is None else pick[1]

    def _toggle_orbit_pivot(self, position):
        if self.top_locked:
            return
        point = self._orbit_point_at(position)
        if self.orbit_pivot is not None:
            pixel, depth = self.project_with_depth([self.orbit_pivot])
            on_marker = self._cloud_camera().contains_pixels(pixel, depth)[0] and (
                np.linalg.norm(pixel[0] - [position.x(), position.y()]) <= 9.)
            if point is None or on_marker:
                self.clear_orbit_pivot()
                return
        if point is None:
            self.orbitFeedback.emit("Ctrl+right-click near a displayed point to set the local orbit point.")
            return
        self._set_orbit_pivot(point)

    def _set_orbit_pivot(self, point):
        action = "moved" if self.orbit_pivot is not None else "set"
        self.orbit_pivot = point
        self.update()
        self.orbitFeedback.emit(f"Local orbit point {action}. Ctrl+right-click another return to move it or the marker to clear it.")

    def clear_orbit_pivot(self, *, notify=True):
        if self.orbit_pivot is None:
            return
        self.orbit_pivot = None
        self.update()
        if notify:
            self.orbitFeedback.emit("Local orbit point cleared. Current view kept.")

    def add_orbit_actions(self, menu, position):
        point = None if self.top_locked else self._orbit_point_at(position)
        pinned = self.orbit_pivot is not None
        if point is None and not pinned:
            return
        if menu.actions():
            menu.addSeparator()
        if point is not None:
            label = "Move orbit point here" if pinned else "Set orbit point here"
            menu.addAction(label, lambda: self._set_orbit_pivot(point))
        if pinned:
            menu.addAction("Clear orbit point", self.clear_orbit_pivot)

    def _paint_orbit_pivot(self, painter):
        if self.orbit_pivot is None:
            return
        pixels, depth = self.project_with_depth([self.orbit_pivot])
        highlight = QColor("#ffd372")
        if self._cloud_camera().contains_pixels(pixels, depth)[0]:
            point = QPointF(*pixels[0])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for color, width in ((QColor("#101820"), 4.5), (highlight, 2.0)):
                painter.setPen(QPen(color, width))
                painter.drawEllipse(point, 9.0, 9.0)
        painter.setPen(highlight)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(self.rect().adjusted(12, 12, -14, 0),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, "Local orbit point")

    def world(self, x, y):
        east, north = (x - self.width() / 2) / self.scale, (self.height() / 2 - y) / self.scale
        if self.mode != "Top":
            p, h = radians(self.pitch), radians(self.heading)
            north /= sin(p)
            east, north = east * cos(h) + north * sin(h), -east * sin(h) + north * cos(h)
        return self.center[0] + east, self.center[1] + north

    def bounds(self):
        if self.mode != "Top":
            raise ValueError("Switch to Top view before using the viewport as the processing area.")
        return (*self.world(0, self.height()), *self.world(self.width(), 0))

    def _draw_grid(self, painter):
        from math import ceil, floor, log10

        magnitude = 10 ** floor(log10(100 / self.scale))
        step = next(factor * magnitude for factor in (1, 2, 5, 10) if factor * magnitude * self.scale >= 66)
        if self.grid and self.mode == "Top":
            x0, y0, x1, y1 = self.bounds()
            painter.setPen(QPen(QColor("#203440"), 0))
            for value in np.arange(ceil(x0 / step), floor(x1 / step) + 1) * step:
                screen = (value - self.center[0]) * self.scale + self.width() / 2
                painter.drawLine(QPointF(screen, 0), QPointF(screen, self.height()))
            for value in np.arange(ceil(y0 / step), floor(y1 / step) + 1) * step:
                screen = self.height() / 2 - (value - self.center[1]) * self.scale
                painter.drawLine(QPointF(0, screen), QPointF(self.width(), screen))
        return step

    def _paint_cloud_layer(self, painter):
        clouds = self._visible_clouds()
        if not clouds:
            self._cloud_layer = None
            return 0
        size = self.width(), self.height()
        state = self._cloud_frame_state, self.point_style, self.elevation_band, self.display_point_size
        if self._cloud_layer is None or state != self._cloud_layer[0]:
            image = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)
            layer = QPainter(image)
            drawn = 0
            try:
                for key, cloud in clouds.items():
                    color = cloud.point_color
                    if isinstance(color, np.ndarray):
                        colors = _ELEVATION_RGB[np.clip(color, 0, 7).astype(int)]
                    elif color is None or cloud.channels is not None:
                        style = style_for_channels(self.point_style, cloud.channels)
                        if style in {"rgb", "intensity", "intensity_color"} or (style == "elevation" and key not in self.source_extents):
                            # Keep bit depth and intensity stretch consistent while panning this sample.
                            colors = self._styled_colors(key, cloud.points, cloud.channels)[cloud.rows]
                        else:
                            colors = self._styled_colors(key, cloud.xyz, cloud.point_channels)
                    else:
                        colors = QColor(color).getRgb()[:3]
                    drawn += paint_cloud_pixels(layer, size, cloud.pixels, colors, cloud.depth if self.mode != "Top" else None,
                                                point_size=self.display_point_size)
            finally:
                layer.end()
            self._cloud_layer = state, image, drawn
        _, image, drawn = self._cloud_layer
        painter.drawImage(0, 0, image)
        return drawn

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101e28"))
        step = self._draw_grid(painter)
        if self._terrain_brush_points_only:
            drawn = self._paint_cloud_layer(painter)
            if self._site_tin_contours is not None:
                self._paint_site_tin(painter, contours_only=True)
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            painter.setPen(QColor("#b3c9d4"))
            painter.drawText(74 if self._point_size_buttons else 18, 27, f"{self.mode.upper()}  /  CLASS 7  ·  {drawn:,} pts")
            self._paint_terrain_brush(painter)
            painter.end()
            return
        if self.mode == "Top" and (self.top_locked or not self.show_points or self._terrain_brush_mode is not None):
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            for key, (image, corners) in self.images.items():
                if key not in self.visible:
                    continue
                origin, right, bottom = self.project(np.column_stack((corners[:3], np.zeros(3))))
                u, v = (right - origin) / image.width(), (bottom - origin) / image.height()
                painter.save()
                painter.setTransform(QTransform(*u, *v, *origin))
                painter.drawImage(QPointF(0, 0), image)
                painter.restore()
        if not self.terrain_preview and self._temporary_surface is not None and self._surface_opacity > 0.:
            self._paint_temporary_surface(painter)
        if not self.terrain_preview and self._site_tin_layers[2]:
            self._paint_site_tin_surface(painter)
        drawn = self._paint_cloud_layer(painter)
        if not self.terrain_preview and (any(self._site_tin_layers[:2]) or self._site_tin_contours is not None):
            self._paint_site_tin(painter)
        elif self._terrain_brush_mode is not None and self._site_tin_contours is not None:
            self._paint_site_tin(painter, contours_only=True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._temporary_profiles:
            painter.setPen(QPen(QColor("#65e3bd"), 1.4))
            for path in self._temporary_profiles:
                painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self.project(path)]))
        painter.setPen(QPen(QColor("#adbad2"), 1.5, Qt.PenStyle.DotLine))
        for key, lines in self.references.items():
            if key in self.visible:
                for line in lines:
                    painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self.project(line)]))
        lines = self._visible_lines()
        for feature in lines:
            selected = feature.id == self.selected
            color = QColor("#ffffff") if selected else self.line_colors.get(feature.id, feature_color(feature, self.confidence))
            style = Qt.PenStyle.DashLine if feature.status == "Rejected" else Qt.PenStyle.SolidLine
            painter.setPen(QPen(color, 2.8 if selected else 1.65, style))
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self.project(feature.xyz)]))
        draw_bearing_labels(painter, self, lines)
        if self.draft_preview is not None:
            view = [QPointF(x, y) for x, y in self.project(self.draft_preview)]
            painter.setPen(QPen(QColor("#e86724"), 2.5))
            if len(view) > 1:
                painter.drawPolyline(QPolygonF(view))
            else:
                painter.drawEllipse(view[0], 3.0, 3.0)
        if self.draft_candidate is not None:
            x, y = self.project([self.draft_candidate])[0]
            painter.setPen(QPen(QColor("#ed6119"), 2))
            painter.drawLine(QPointF(x - 8, y), QPointF(x + 8, y))
            painter.drawLine(QPointF(x, y - 8), QPointF(x, y + 8))
        if self.draft_points:
            anchors = self.project([point.xyz for point in self.draft_points])
            control_ids = {point["id"] for point in self.control_points}
            painter.setFont(QFont("Segoe UI", 8))
            for point, (x, y) in zip(self.draft_points, anchors):
                if point.id not in control_ids and 0 <= x <= self.width() and 0 <= y <= self.height():
                    selected = point.id in self.selected_shots
                    color = QColor("#ffd372") if selected else self.draft_point_colors.get(point.code, QColor("#68cef1"))
                    painter.setPen(QPen(color, 2 if selected else 1.5))
                    radius = 6.0 if selected else 3.0
                    painter.drawEllipse(QPointF(x, y), radius, radius)
                    if selected or len(self.draft_points) < 200:
                        name = point.source_point_name
                        label = ("  ".join(filter(None, (str(point.point_number), name, point.code)))
                                 if selected else name or point.code)
                        painter.drawText(QPointF(x + 8, y - 6), label)
        if self.control_points:
            self._paint_survey_control(painter)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.setPen(QColor("#b3c9d4"))
        painter.drawText(74 if self._point_size_buttons else 18, 27,
                         f"{self.mode.upper()}  /  {'NORTH UP' if self.mode == 'Top' else 'SURVEY XYZ'}")
        if self.mode == "Top":
            y = self.height() - 22
            width = step * self.scale
            painter.drawLine(QPointF(20, y), QPointF(20 + width, y))
            painter.drawLine(20, y - 4, 20, y + 4)
            painter.drawLine(QPointF(20 + width, y - 4), QPointF(20 + width, y + 4))
            painter.drawText(QPointF(26 + width, y + 4), f"{step:g} {getattr(self, 'unit', '')}")
        if (not self.clouds and not self.images and not self.references and not self.features and not self.draft_points
                and not self.control_points and self._site_tin_mesh is None and self._site_tin_contours is None):
            painter.setFont(QFont("Segoe UI", 17, QFont.Weight.DemiBold))
            painter.setPen(QColor("#dbe7ed"))
            painter.drawText(self.rect().adjusted(0, -37, 0, 0), Qt.AlignmentFlag.AlignCenter, "Open a survey dataset")
            painter.setFont(QFont("Segoe UI", 10))
            painter.setPen(QColor("#96afbd"))
            painter.drawText(self.rect().adjusted(0, 30, 0, 0), Qt.AlignmentFlag.AlignCenter,
                             "Drop LAS, LAZ, GeoTIFF, CSV, DXF or GeoPackage files here")
        if self.preview_active and self.show_points:
            painter.setPen(QColor("#65e3bd"))
            source = "Local cloud detail" if self.detail_clouds else "Cloud overview"
            budget = min(self.point_budget, self.terrain_preview_points) if self.terrain_preview else self.point_budget
            status = "  ·  Terrain build preview" if self.terrain_preview else ""
            painter.drawText(18, 48, f"{source}  ·  {drawn:,} / {budget:,} pts  ·  {POINT_STYLES[self.point_style]}{status}")
        self._paint_orbit_pivot(painter)
        if self._tin_edit_marker is not None:
            points = [QPointF(*point) for point in self.project(self._tin_edit_marker)]
            painter.setPen(QPen(QColor("#ffbe62"), 3.))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if len(points) == 1:
                painter.drawEllipse(points[0], 7., 7.)
            else:
                painter.drawPolyline(QPolygonF(points))
        if self._terrain_brush_mode is not None:
            self._paint_terrain_brush(painter)
        painter.end()

    def _paint_terrain_brush(self, painter):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for mode, points, radius in self._terrain_brush_pending:
            self._paint_terrain_stroke(painter, mode, points, radius)
        if self._terrain_brush_path and self._terrain_brush_capture == "stroke":
            self._paint_terrain_stroke(painter, self._terrain_brush_mode, self._terrain_brush_path,
                                       self._terrain_brush_radius)
        if self._terrain_brush_outlet is not None or self._terrain_brush_changes is not None or self._terrain_brush_routes:
            self._paint_drainage_review(painter)
        if self._terrain_brush_hover is not None and self._terrain_brush_capture != "none":
            color = QColor(_TERRAIN_BRUSH_COLORS[self._terrain_brush_mode])
            if self.mode == "Top" or self._terrain_brush_capture == "point":
                painter.setPen(QPen(color, 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                radius = (7. if self._terrain_brush_capture == "point"
                          else max(1., self._terrain_brush_radius * self.scale))
                painter.drawEllipse(self._terrain_brush_hover, radius, radius)
            elif (xy := self._terrain_brush_xy(self._terrain_brush_hover)) is not None:
                self._paint_terrain_stroke(painter, self._terrain_brush_mode, [xy], self._terrain_brush_radius, outline=True)
        painter.restore()

    def _paint_drainage_review(self, painter):
        def project_xy(xy):
            return (xy - self.center[:2]) * (self.scale, -self.scale) + (self.width() / 2, self.height() / 2)

        if self._terrain_brush_changes is not None and len(self._terrain_brush_changes):
            pixels = project_xy(self._terrain_brush_changes[:, :2])
            pixels = pixels[((pixels >= -2) & (pixels < (self.width() + 2, self.height() + 2))).all(axis=1)]
            painter.setPen(QPen(QColor(255, 204, 105, 205), 3.))
            painter.drawPoints(QPolygonF([QPointF(*point) for point in pixels]))
        if self._terrain_brush_routes:
            painter.setPen(QPen(QColor("#6ce6f2"), 2.))
            for route in self._terrain_brush_routes:
                painter.drawPolyline(QPolygonF([QPointF(*point) for point in project_xy(route[:, :2])]))
        if self._terrain_brush_outlet is not None:
            position = QPointF(*project_xy(np.asarray(self._terrain_brush_outlet)[:2]))
            if self.rect().contains(position.toPoint()):
                painter.setPen(QPen(QColor("#101e28"), 2.))
                painter.setBrush(QColor("#6ce6f2"))
                painter.drawEllipse(position, 6., 6.)
                painter.setPen(QColor("#6ce6f2"))
                painter.drawText(position + QPointF(10., -8.), "Outlet")

    def _paint_terrain_stroke(self, painter, mode, points, radius, *, outline=False):
        color = QColor(_TERRAIN_BRUSH_COLORS[mode])
        if self.mode != "Top":
            from terrain_brush import TerrainBrushStroke, brush_footprint

            mesh = self._site_tin_mesh
            if mesh is not None and mesh.brush_picker is not None:
                shape = brush_footprint(TerrainBrushStroke(mode, np.asarray(points), radius))
                center_z = mesh.brush_picker.drape(np.asarray(points[:1]), self.center[2])[0, 2]
                path = QPainterPath()
                for ring in (shape.exterior, *shape.interiors):
                    xyz = mesh.brush_picker.drape(np.asarray(ring.coords), center_z)
                    polygon = QPolygonF([QPointF(*point) for point in self.project(xyz)])
                    path.addPolygon(polygon)
                    path.closeSubpath()
                if outline:
                    painter.setPen(QPen(color, 1.5))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                else:
                    color.setAlpha(76)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(color)
                painter.drawPath(path)
            return
        color.setAlpha(76)
        pixels = (np.asarray(points) - self.center[:2]) * (self.scale, -self.scale)
        pixels += (self.width() / 2, self.height() / 2)
        radius = max(.5, radius * self.scale)
        if len(pixels) == 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(*pixels[0]), radius, radius)
        elif len(pixels):
            path = QPainterPath(QPointF(*pixels[0]))
            for point in pixels[1:]:
                path.lineTo(QPointF(*point))
            painter.setPen(QPen(color, 2. * radius, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

    def _paint_site_tin(self, painter, *, contours_only=False):
        camera = self._cloud_camera()
        key = camera, contours_only
        if self._site_tin_layer is None or self._site_tin_layer[0] != key:
            image = QImage(*camera.size, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)
            layer = QPainter(image)
            try:
                edges, points = self._site_tin_layers[:2]
                if not contours_only and (edges or points):
                    mesh = self._site_tin_mesh
                    pixels, depth = camera.project(mesh.vertices)
                    if edges:
                        _paint_tin_edges(layer, camera, mesh.vertices, mesh.edges, pixels, depth, QColor(92, 186, 210, 190))
                    if points:
                        keep = camera.contains_pixels(pixels, depth)
                        paint_cloud_pixels(layer, camera.size, pixels[keep], (255, 196, 97), point_size=3)
                if self._site_tin_contours is not None:
                    # Contours stay legible over the point cloud and wireframe.
                    vertices, edges = self._site_tin_contours.graph
                    pixels, depth = camera.project(vertices)
                    _paint_tin_edges(layer, camera, vertices, edges, pixels, depth, QColor("#d1f694"))
            finally:
                layer.end()
            self._site_tin_layer = key, image
        painter.drawImage(0, 0, self._site_tin_layer[1])

    def _paint_site_tin_surface(self, painter):
        camera = self._cloud_camera()
        if self._site_tin_surface_layer is None or self._site_tin_surface_layer[0] != camera:
            mesh = self._site_tin_mesh
            image = _tin_fill_image(camera, mesh.vertices, mesh.triangles, mesh.colors(camera.z_ratio))
            self._site_tin_surface_layer = camera, image
        painter.save()
        painter.setOpacity(.52)
        painter.drawImage(QRectF(self.rect()), self._site_tin_surface_layer[1])
        painter.restore()

    def _paint_temporary_surface(self, painter):
        camera = self._cloud_camera()
        if self._surface_layer is None or camera != self._surface_layer[0]:
            world, faces, colors = self._temporary_surface
            self._surface_layer = camera, _tin_fill_image(camera, world, faces, colors)
        painter.save()
        painter.setOpacity(self._surface_opacity)
        painter.drawImage(QRectF(self.rect()), self._surface_layer[1])
        painter.restore()

    def _paint_survey_control(self, painter):
        camera = self._cloud_camera()
        anchors, depth = camera.project([point["xyz"] for point in self.control_points])
        pixels = camera.contains_pixels(anchors, depth)
        base_radius = float(np.clip(4 + 2.2 * np.sqrt(self.scale), 5, 17))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        selected_ids = self.selected_controls | self.selected_shots
        selected_index = {index for index, point in enumerate(self.control_points) if point["id"] in selected_ids}
        by_pixel = {}
        for index in np.flatnonzero(pixels):
            position = tuple(np.rint(anchors[index]))
            if index in selected_index or position not in by_pixel:
                by_pixel[position] = index
        for index in sorted(by_pixel.values(), key=lambda index: index in selected_index):
            point, (x, y) = self.control_points[index], anchors[index]
            selected = index in selected_index
            radius = base_radius + (3 if selected else 0)
            check = point["use"] == "holdout"
            color = QColor("#79d5f0" if check else "#ffcc66")
            painter.setPen(QPen(QColor("#ffffff" if selected else "#172c38"), 2.5 if selected else 1.5))
            painter.setBrush(color)
            painter.drawPolygon(QPolygonF([QPointF(x, y - radius), QPointF(x - radius, y + radius * .72),
                                           QPointF(x + radius, y + radius * .72)]))
            if selected or len(self.control_points) <= 120 or self.scale >= 30:
                painter.setPen(color)
                code = point.get("feature_code")
                label = f"{point['label']} {code}" if code else point["label"]
                painter.drawText(QPointF(x + radius + 3, y + 2), label)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def mousePressEvent(self, event):
        button = event.button()
        if button not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            super().mousePressEvent(event)
            return
        if (event.buttons() & ~button) & self._drag_button:
            return
        painting = self._terrain_brush_mode is not None
        if painting and ((button == Qt.MouseButton.LeftButton and self._terrain_brush_capture != "none")
                         or self._terrain_brush_path is not None):
            if button == Qt.MouseButton.LeftButton:
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                self._terrain_brush_hover = event.position()
                point = self._terrain_brush_xy(event.position())
                if point is not None:
                    self._terrain_brush_path = [point]
                self.update()
            event.accept()
            return
        self._drag_button = button
        self._last = event.position()
        self._moved = False
        if button == Qt.MouseButton.RightButton:
            self._skip_context = False
        self._orbit_pivot_click = (not painting and button == Qt.MouseButton.RightButton and
                                  bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))
        if self._orbit_pivot_click:
            event.accept()

    def mouseMoveEvent(self, event):
        position = event.position()
        painting = self._terrain_brush_mode is not None
        if painting:
            self._terrain_brush_hover = position
            self.update()
            if self._terrain_brush_path is not None:
                self._extend_terrain_stroke(position)
                self.cursorMoved.emit(*self.world(position.x(), position.y()))
                event.accept()
                return
        if self._last is not None and event.buttons() & self._drag_button:
            delta = position - self._last
            if self._moved or delta.manhattanLength() > 4:
                self._moved = True
                if self._orbit_pivot_click:
                    event.accept()
                    return
                can_orbit = not self.top_locked and (not self.pick_mode or self.pick_cloud_3d)
                if self._drag_button == Qt.MouseButton.MiddleButton and not painting:
                    if can_orbit:
                        self._orbit(delta)
                elif (not painting and self._drag_button == Qt.MouseButton.RightButton and
                      (self.mode != "Top" or (self.orbit_pivot is not None and can_orbit))):
                    self._orbit(delta)
                else:
                    old = np.asarray(self.world(self._last.x(), self._last.y()))
                    current = np.asarray(self.world(position.x(), position.y()))
                    self.center[:2] += old - current
                self._last = position
                self.update()
                self.navigationChanged.emit()
        self.cursorMoved.emit(*self.world(position.x(), position.y()))

    def _orbit(self, delta):
        if self.top_locked:
            return
        previous = self.mode, self.heading, self.pitch
        anchor = None if self.orbit_pivot is None else self._cloud_camera()._camera_coordinates(self.orbit_pivot)
        if self.mode == "Top":
            self.heading, self.pitch = 0.0, 90.0
        if self.mode in {"Top", "Isometric"}:
            self.mode = "Orbit"
        self.heading = (self.heading + delta.x() * 0.45) % 360
        # Tilting to either side of a top-down view keeps both drag directions usable.
        self.pitch = float(np.clip(self.pitch + delta.y() * 0.4, 8, 172))
        if previous != (self.mode, self.heading, self.pitch):
            self._reset_point_size()
        if anchor is not None:
            # Preserve the pinned pixel and its depth through the camera rotation.
            self.center = self.orbit_pivot - self._cloud_camera().world_offset(anchor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._terrain_brush_path is not None:
            self._extend_terrain_stroke(event.position())
            stroke = np.asarray(self._terrain_brush_path, dtype=float)
            self._terrain_brush_path = None
            self.update()
            event.accept()
            self.terrainBrushStroke.emit(self._terrain_brush_mode, stroke, self._terrain_brush_radius)
            return
        if event.button() != self._drag_button:
            return
        moved = self._moved
        if event.button() == Qt.MouseButton.RightButton:
            self._skip_context = moved or self._orbit_pivot_click
        self._drag_button = Qt.MouseButton.NoButton
        self._last = None
        self._moved = False
        if self._orbit_pivot_click:
            self._orbit_pivot_click = False
            if not moved:
                self._toggle_orbit_pivot(event.position())
            event.accept()
            return
        if moved or event.button() != Qt.MouseButton.LeftButton:
            return
        if self._terrain_brush_mode is not None:
            event.accept()
            return
        point = np.array([event.position().x(), event.position().y()])
        if self.pick_mode:
            if self.pick_cloud_3d and self.mode != "Top":
                self.screenPicked.emit(*point)
            else:
                self.positionPicked.emit(*self.world(*point))
            return
        best, hit = 10.0, ""
        for feature in self._visible_lines():
            vertices = self.project(feature.xyz)
            start = vertices[:-1]
            change = np.diff(vertices, axis=0)
            fraction = np.clip(((point - start) * change).sum(axis=1) / np.maximum((change ** 2).sum(axis=1), 1e-12), 0, 1)
            distance = np.linalg.norm(point - start - change * fraction[:, None], axis=1).min()
            if distance < best:
                best, hit = distance, feature.id
        self.featurePicked.emit(hit)

    def contextMenuEvent(self, event):
        if self._moved or self._skip_context or event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._skip_context = False
            event.accept()
            return
        position = event.pos()
        if self._terrain_brush_mode is None:
            self.contextRequested.emit(np.array([position.x(), position.y()]), event.globalPos())
        elif self._terrain_brush_path is None:
            picked = (self._terrain_brush_xy(QPointF(position))
                      if event.reason() == QContextMenuEvent.Reason.Mouse else None)
            self.terrainBrushContextRequested.emit(picked, event.globalPos())
        event.accept()

    def _extend_terrain_stroke(self, position):
        # Mouse capture extends beyond the viewport until release.
        x = min(max(0., position.x()), self.width() - 1.)
        y = min(max(0., position.y()), self.height() - 1.)
        point = self._terrain_brush_xy(QPointF(x, y))
        if point is None:
            return
        if self._terrain_brush_capture == "point":
            self._terrain_brush_path[-1] = point
        elif point != self._terrain_brush_path[-1]:
            self._terrain_brush_path.append(point)

    def _terrain_brush_xy(self, position):
        if self.mode == "Top":
            return self.world(position.x(), position.y())
        mesh = self._site_tin_mesh
        if mesh is None or mesh.brush_picker is None:
            return None
        camera = self._cloud_camera()
        picked = mesh.brush_picker.pick(*camera.screen_ray(position.x(), position.y()))
        return None if picked is None else tuple(picked[:2])

    def leaveEvent(self, event):
        if self._terrain_brush_hover is not None:
            self._terrain_brush_hover = None
            self.update()
        super().leaveEvent(event)

    def event(self, event):
        if (event.type() == QEvent.Type.ShortcutOverride and self._terrain_brush_mode is not None
                and event.key() == Qt.Key.Key_Escape):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if self._terrain_brush_mode is not None and event.key() == Qt.Key.Key_Escape:
            if self._terrain_brush_path is not None:
                self._terrain_brush_path = None
                self.update()
            else:
                self.terrainBrushCancel.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        scale = float(np.clip(self.scale * 1.18 ** (event.angleDelta().y() / 120), 1e-6, 1e7))
        if scale == self.scale:
            event.ignore()
            return
        point = event.position()
        old = np.asarray(self.world(point.x(), point.y()))
        self._reset_point_size()
        self.scale = scale
        self.center[:2] += old - np.asarray(self.world(point.x(), point.y()))
        self.update()
        self.navigationChanged.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.navigationChanged.emit()
