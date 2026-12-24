"""Floating synchronized drafting views for a measured or manually adjusted shot."""

from dataclasses import replace
from functools import partial
from itertools import product
from math import atan2, degrees
from pathlib import Path
from threading import Event
from time import perf_counter
from xml.etree.ElementTree import ParseError

import numpy as np
from ezdxf.colors import aci2rgb
from PySide6.QtCore import QEvent, QLineF, QObject, QPointF, QRectF, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QColor, QCursor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (QApplication, QBoxLayout, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QStyle, QToolBar, QToolButton, QVBoxLayout, QWidget)

from point_budget import PointBudgetControl
from point_styles import DEFAULT_BAND_M, POINT_STYLES
from survey_numbering import MAX_POINT_NUMBER
from topo_codes_dialog import ShotCodesPopup
from topo_contours import ProjectContourOverlay
from topo_ground_brush import GroundBrush
from topo_imagery import PlanImageryControls, paint_orthophoto, transparent_point_layer
from topo_low_pick import estimate_low_pick, low_pick_seed_bounds
from topo_low_pick import LOW_PICK_PROFILE_WIDTH_M, LOW_PICK_RADII_M, LOW_PICK_SLICE_WIDTH_M, low_pick_radii
from topo_ortho_detail import OrthoDetail
from topo_orbit import TopoOrbitView
from topo_overlay import paint_candidate
from topo_profile_tools import ProfileTools
from topo_profiles import (DEFAULT_SECTION_INTERVAL_M, DEFAULT_SECTION_THICKNESS_M, DEFAULT_SECTION_TOLERANCE_M,
                           SECTION_PRESETS)
from topo_render import VIEWS, render_views
from topo_standards import DraftCode, read_description_key_file, read_description_keys, read_feature_code_table, read_standards
from topo_surface import SURFACE_REFIT_DISTANCE_M, SurfaceCache, clip_pairs as _clip_pairs


TOPO_LAYOUT_STATE_VERSION = 2
MAX_FACE_EDGE = 900
MAIN_FACES = ("left", "top", "front")
EXTRA_FACES = ("right", "bottom", "back")
VIEW_LABELS = {"left": "Left", "top": "Top", "front": "Front", "right": "Right", "bottom": "Bottom", "back": "Back"}
OPPOSITE_FACES = {"left": "right", "right": "left", "front": "back", "back": "front"}
VIEW_AXES = {key: view[:2] for key, view in VIEWS.items()}
VIEW_ORIENTATION = {key: f"{'ENZ'[horizontal]} {'→' if right > 0 else '←'}   {'ENZ'[vertical]} {'↓' if down > 0 else '↑'}"
                    for key, (horizontal, vertical, right, down, _) in VIEWS.items()}
RENDER_LABELS = {"density": "Point density", "hillshade": "TIN hillshade", "slope": "TIN slope · dip direction", **POINT_STYLES}
SPLAT_HINT = "Draw a local Gaussian preview from measured returns in this cube."
DEFAULT_LOW_PICK_TRANSPARENCY = 40


def _constrain_axes(frame, prior, target, axes):
    if frame is not None and getattr(frame, "rotation_deg", 0.):
        point = frame.to_local(prior)
        point[axes] = frame.to_local(target)[axes]
        return frame.from_local(point)
    point = np.asarray(prior, dtype=float).copy()
    point[axes] = np.asarray(target, dtype=float)[axes]
    return point


def draft_color(standards, code):
    style = standards.code_for(code)
    return QColor.fromRgb(style.true_color) if style.true_color is not None else QColor(*aci2rgb(style.color))


def _number(value, low, high, digits=3):
    control = QDoubleSpinBox()
    control.setDecimals(digits)
    control.setRange(low, high)
    control.setValue(value)
    control.setKeyboardTracking(False)
    return control


def _clip_segments(vertices, bounds):
    starts, ends, _ = _clip_pairs(vertices[:-1], vertices[1:], bounds)
    return np.stack((starts, ends), axis=1)


class _RenderSignals(QObject):
    baseReady = Signal(int, object, float)
    finished = Signal(int, object, str, float)


class _RenderJob(QRunnable):
    def __init__(self, revision, render, invalidate=None, *, overlay=None, surface_center=None):
        super().__init__()
        self.revision = revision
        self.render = render
        self.invalidate = invalidate
        self.overlay = overlay
        self.surface_center = surface_center
        self.cancelled = Event()
        self.signals = _RenderSignals()

    @Slot()
    def run(self):
        frames, error = None, ""
        started = perf_counter()
        try:
            if self.invalidate is not None:
                self.invalidate()
            frames = self.render(cancelled=self.cancelled.is_set)
            if frames and self.overlay is not None and not self.cancelled.is_set():
                self.signals.baseReady.emit(self.revision, frames, perf_counter() - started)
                # The GUI can use the measured frames while the worker attaches Gaussian pixels.
                overlay_frames = {key: replace(frame) for key, frame in frames.items()}
                frames = self.overlay(lambda *, cancelled: overlay_frames, cancelled=self.cancelled.is_set)
        except Exception as problem:
            if not self.cancelled.is_set():
                error = str(problem)
        self.signals.finished.emit(self.revision, frames, error, perf_counter() - started)


class _LowPickSignals(QObject):
    finished = Signal(object, object, str)


class _LowPickJob(QRunnable):
    def __init__(self, source, seed, radii):
        super().__init__()
        self.source, self.seed, self.radii = source, seed, radii
        self.cancelled = Event()
        self.signals = _LowPickSignals()

    def run(self):
        fit, error = None, ""
        try:
            bounds = low_pick_seed_bounds(self.seed, self.source.factors[0], radii_m=self.radii)
            points = self.source.read_xy_exact(bounds, self.cancelled.is_set)
            fit = estimate_low_pick(points, self.seed, self.source.factors, radii_m=self.radii,
                                   cancelled=self.cancelled.is_set)
        except Exception as problem:
            if not self.cancelled.is_set():
                error = str(problem)
        self.signals.finished.emit(self, fit, error)


class _DirectionalDockHeader(QWidget):
    switchRequested = Signal()

    def __init__(self, dock):
        super().__init__(dock)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 1, 3, 1)
        layout.setSpacing(2)
        title = QLabel(dock.windowTitle())
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        dock.windowTitleChanged.connect(title.setText)
        layout.addWidget(title, stretch=1)
        standard = QStyle.StandardPixmap
        for label, icon, handler in (
            ("Float or dock the view", standard.SP_TitleBarNormalButton, lambda: dock.setFloating(not dock.isFloating())),
            ("Close the view", standard.SP_DockWidgetCloseButton, dock.close),
        ):
            button = QToolButton(self)
            button.setAutoRaise(True)
            button.setIcon(self.style().standardIcon(icon))
            button.setToolTip(label)
            button.setAccessibleName(label)
            button.clicked.connect(handler)
            layout.addWidget(button)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.switchRequested.emit()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        # The header right-click changes direction. The plot's own context menu still handles CAD edits.
        event.accept()


class TopoPlot(QWidget):
    """Present one rendered plane with a crosshair and draft linework overlays."""

    editRequested = Signal(str, object, bool)
    cursorMoved = Signal(str, object)
    zoomRequested = Signal(float)
    sizeChanged = Signal()
    saveRequested = Signal(str)

    def __init__(self, key):
        super().__init__()
        self.key = key
        self.setObjectName(f"topoPlot_{key}")
        self.setMinimumSize(135, 95)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.image = QImage()
        self.mesh_background = QImage()
        self.mesh_transparency = 0.
        self.splat_image = QImage()
        self.project = self.unproject = None
        self.nearest = None
        self.reference_xyz = None
        self.frame = None
        self.linework = ()
        self.survey_nodes = ()
        self.context_opener = None
        self.contour_style = (False, .3048, 5, False)
        self.project_contours = None
        self._project_contour_path = None
        self.profile_paths = ()
        self.low_pick_paths = ()
        self.low_pick_transparency = DEFAULT_LOW_PICK_TRANSPARENCY
        self.profile_window = ()
        self.ground_brush = None
        self.ground_preview = ()
        self.ground_brush_centers = ()
        self.ground_brush_radii = ()
        self.ground_brush_hover = None
        self.ground_brush_radius = 0.
        self.circle_picks = ()
        self.overlay_style = (False, 1., 1.6)
        self.candidate = None
        self.dragging = False
        self._press = None
        self._press_mapping = None
        self._display_scale = None
        self.plan_imagery = None
        self._imagery_foreground = None

    def set_frame(self, image, project=None, unproject=None, nearest=None, reference_xyz=None, *,
                  display_scale=None, frame=None, mesh_background=None):
        self.image, self.project, self.unproject = image, project, unproject
        self.mesh_background = QImage() if mesh_background is None else mesh_background
        self.splat_image = QImage()
        self.nearest, self.reference_xyz = nearest, reference_xyz
        self.frame = frame
        self._project_contour_path = None
        self._display_scale = display_scale
        self._imagery_foreground = None
        if image.isNull():
            self._press = self._press_mapping = None
            self.dragging = False
        self.update()

    def set_low_pick_paths(self, paths):
        self.low_pick_paths = tuple(paths)
        self.update()

    def set_project_contours(self, segments):
        if segments is not self.project_contours:
            self.project_contours = segments
            self._project_contour_path = None
            self.update()

    def set_low_pick_transparency(self, percent):
        if percent != self.low_pick_transparency:
            self.low_pick_transparency = percent
            self.update()

    def _target(self):
        if self.image.isNull():
            return QRectF()
        if self._display_scale is None:
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            width, height = size.width(), size.height()
        else:
            width, height = self.image.width() * self._display_scale, self.image.height() * self._display_scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def _widget_positions(self, xyz, target):
        pixels = np.asarray(self.project(xyz), dtype=float).reshape(-1, 2)
        scale = [target.width() / self.image.width(), target.height() / self.image.height()]
        return pixels * scale + [target.x(), target.y()]

    def _render_position(self, position, *, drag=False):
        if drag and self._press_mapping is not None:
            target, width, height, _, _ = self._press_mapping
        else:
            target, width, height = self._target(), self.image.width(), self.image.height()
        if not target.contains(position):
            return None
        return np.array([(position.x() - target.x()) * width / target.width(),
                         (position.y() - target.y()) * height / target.height()], dtype=float)

    @property
    def drag_unproject(self):
        return self.unproject if self._press_mapping is None else self._press_mapping[3]

    @property
    def drag_frame(self):
        return self.frame if self._press_mapping is None else self._press_mapping[4]

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101d27"))
        target = self._target()
        if target.isEmpty():
            painter.setPen(QColor("#b6c9d5"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No preview")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._paint_preview(painter, target)
        painter.save()
        self._paint_annotations(painter, target)
        painter.restore()
        self._paint_orientation(painter)

    def _paint_preview(self, painter, target):
        blend_mesh = self.mesh_transparency > 0. and not self.mesh_background.isNull()
        self._paint_base_preview(painter, target, blend_mesh)
        if blend_mesh and self.mesh_transparency < 1.:
            painter.save()
            painter.setOpacity(1. - self.mesh_transparency)
            painter.drawImage(target, self.image)
            painter.restore()
        if not self.splat_image.isNull():
            painter.drawImage(target, self.splat_image)

    def _paint_base_preview(self, painter, target, blend_mesh):
        base = self.mesh_background if blend_mesh else self.image
        painter.drawImage(target, base)
        if self.plan_imagery is None or self.frame is None or (overlay := self.plan_imagery.overlays()) is None:
            return
        rasters, opacity, interval = overlay
        height = np.full(3, self.reference_xyz[2])
        tiles = [(image, self._widget_positions(np.column_stack((np.asarray(corners)[:3], height)), target))
                 for image, corners in rasters]
        density = (blend_mesh or self.frame.point_mask is None
                   or (self.mesh_background.isNull() and self.frame.stats["mode"] == "density"))
        if not density and self._imagery_foreground is None:
            self._imagery_foreground = transparent_point_layer(self.image, self.frame.point_mask)
        foreground = base if density else self._imagery_foreground
        paint_orthophoto(painter, target, tiles, opacity, interval, foreground, density=density)

    def _paint_orientation(self, painter):
        label = VIEW_ORIENTATION[self.key]
        if self.frame is not None and getattr(self.frame, "rotation_deg", 0.):
            label = label.replace("E", "X").replace("N", "Y")
        width = painter.fontMetrics().horizontalAdvance(label) + 14
        rect = QRectF(8, 8, width, painter.fontMetrics().height() + 6)
        painter.fillRect(rect, QColor(16, 29, 39, 225))
        painter.setPen(QColor("#e0e9ee"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
        if self.key == "top" and self.frame is not None and self.frame.stats["mode"] == "slope":
            from topo_tin import aspect_colors

            swatches = aspect_colors(np.arange(4) * 90., np.full(4, 35.))
            width = min(112., self.width() - 16.)
            row = QRectF(8, rect.bottom() + 4., width, rect.height())
            painter.fillRect(row, QColor(16, 29, 39, 225))
            for index, (color, label) in enumerate(zip(swatches, "NESW", strict=True)):
                left = row.left() + index * width / 4.
                painter.fillRect(QRectF(left + 3, row.center().y() - 3, 6, 6), QColor(*map(int, color)))
                painter.drawText(QRectF(left + 10, row.top(), width / 4. - 10, row.height()),
                                 Qt.AlignmentFlag.AlignCenter, label)

    def _paint_annotations(self, painter, target):
        painter.setClipRect(target)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.project_contours is not None:
            self._paint_project_contours(painter, target)
        if self.key == "top":
            if self.project_contours is None:
                self._paint_contours(painter, target)
            self._paint_ground_brush(painter, target)
        if (self.low_pick_paths and self.low_pick_transparency < 100 and self.frame is not None
                and self.frame.stats["mode"] == "density"):
            alpha = round(255 * (100 - self.low_pick_transparency) / 100)
            painter.setPen(QPen(QColor(0, 165, 71, alpha), 2.))
            for path in self.low_pick_paths:
                points = self._widget_positions(path, target)
                painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
        if self.profile_paths:
            painter.setPen(QPen(QColor("#f38d37"), 1.45))
            for path in self.profile_paths:
                points = self._widget_positions(path, target)
                painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
        if self.profile_window:
            polygon = QPolygonF([QPointF(x, y) for x, y in self._widget_positions(self.profile_window, target)])
            painter.setPen(QPen(QColor("#40c4f0"), 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(64, 196, 240, 35))
            painter.drawPolygon(polygon)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        extended, crosshair_width, line_width = self.overlay_style
        for segments, color in self.linework:
            coordinates = self._widget_positions(segments.reshape(-1, 3), target).reshape(-1, 2, 2)
            painter.setPen(QPen(color, line_width))
            painter.drawLines([QLineF(x1, y1, x2, y2) for (x1, y1), (x2, y2) in coordinates])
        if self.survey_nodes:
            painter.setPen(QPen(QColor("#087f9b"), 1.5))
            for x, y in self._widget_positions(self.survey_nodes, target):
                painter.drawEllipse(QPointF(x, y), 3, 3)
        if self.circle_picks:
            painter.setPen(QPen(QColor("#d65d35"), 2))
            for index, (x, y) in enumerate(self._widget_positions(self.circle_picks, target), 1):
                painter.drawEllipse(QPointF(x, y), 5, 5)
                painter.drawText(QPointF(x + 7, y - 5), str(index))
        if self.candidate is not None:
            x, y = self._widget_positions([self.candidate], target)[0]
            paint_candidate(painter, target, x, y, extended=extended, width=crosshair_width)

    def _paint_ground_brush(self, painter, target):
        if len(self.ground_brush_centers):
            centers = np.asarray(self.ground_brush_centers)
            rims = centers + np.column_stack((self.ground_brush_radii, np.zeros((len(centers), 2))))
            positions = self._widget_positions(centers, target)
            radii = np.linalg.norm(self._widget_positions(rims, target) - positions, axis=1)
            region = QPainterPath()
            region.setFillRule(Qt.FillRule.WindingFill)
            for (x, y), radius in zip(positions, radii, strict=True):
                region.addEllipse(QPointF(x, y), radius, radius)
            painter.fillPath(region, QColor(80, 202, 133, 60))
        if len(self.ground_preview):
            points = self._widget_positions(self.ground_preview, target)
            pen = QPen(QColor("#9df38d"), 5.)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(QPolygonF([QPointF(x, y) for x, y in points]))
        if self.ground_brush_hover is not None:
            center = np.asarray(self.ground_brush_hover)
            positions = self._widget_positions([center, center + [self.ground_brush_radius, 0., 0.]], target)
            x, y = positions[0]
            radius = np.linalg.norm(positions[1] - positions[0])
            painter.setPen(QPen(QColor("#a5f6ae"), 1.3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(x, y), radius, radius)

    def _paint_project_contours(self, painter, target):
        if not len(self.project_contours) or self.project is None:
            return
        if self._project_contour_path is None:
            path = QPainterPath()
            pixels = self.project(self.project_contours.reshape(-1, 3)).reshape(-1, 2, 2)
            for start, end in pixels:
                path.moveTo(*start)
                path.lineTo(*end)
            self._project_contour_path = path
        painter.save()
        painter.translate(target.left(), target.top())
        painter.scale(target.width() / self.image.width(), target.height() / self.image.height())
        light_preview = self.frame is not None and self.frame.stats["mode"] == "density"
        pen = QPen(QColor("#678d32" if light_preview else "#d1f694"), 1.2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPath(self._project_contour_path)
        painter.restore()

    def _paint_contours(self, painter, target):
        enabled, interval, every, labels = self.contour_style
        lines = getattr(self.frame, "contours", ()) if enabled else ()
        occupied = []
        for elevation, xyz in lines:
            pixels = self._widget_positions(xyz, target)
            index = round(elevation / interval) % every == 0
            painter.setPen(QPen(QColor("#d09847" if index else "#839b88"), 1.65 if index else .85))
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pixels]))
            if not labels or not index or len(pixels) < 2:
                continue
            length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pixels, axis=0), axis=1))]
            if length[-1] < 55:
                continue
            x, y = [np.interp(length[-1] / 2, length, pixels[:, axis]) for axis in (0, 1)]
            text = f"{elevation:,.4f}".rstrip("0").rstrip(".")
            width = painter.fontMetrics().horizontalAdvance(text) + 10
            height = painter.fontMetrics().height() + 3
            zone = QRectF(x - width / 2, y - height / 2, width, height)
            if not target.contains(zone) or any(zone.intersects(other) for other in occupied):
                continue
            occupied.append(zone.adjusted(-8, -4, 8, 4))
            painter.fillRect(zone, QColor("#e9e2d6"))
            painter.setPen(QColor("#3f2c19"))
            painter.drawText(zone, Qt.AlignmentFlag.AlignCenter, text)

    def save_png(self, path):
        if self.image.isNull():
            return False
        canvas = QImage(self.image.size(), QImage.Format.Format_ARGB32)
        canvas.fill(Qt.GlobalColor.transparent)
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = QRectF(canvas.rect())
        self._paint_preview(painter, target)
        self._paint_annotations(painter, target)
        painter.end()
        return canvas.save(str(path), "PNG")

    def _context_menu(self, position):
        pixel = self._render_position(QPointF(position))
        if self.context_opener is not None and self.context_opener(self.key, pixel, self.mapToGlobal(position)):
            return
        if self.image.isNull():
            return
        menu = QMenu(self)
        menu.addAction("Save plot PNG…", lambda: self.saveRequested.emit(self.key))
        menu.exec(self.mapToGlobal(position))

    def mousePressEvent(self, event):
        if self.ground_brush is not None and self.ground_brush.active and event.button() == Qt.MouseButton.LeftButton:
            if (position := self._render_position(event.position())) is not None:
                self.ground_brush.pointer(position, event.modifiers())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._render_position(event.position()) is not None:
            self._press = event.position()
            self._press_mapping = (self._target(), self.image.width(), self.image.height(), self.unproject, self.frame)
            self.dragging = False
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        position = self._render_position(event.position())
        if self.ground_brush is not None and self.ground_brush.active:
            self.ground_brush.hover(position)
            if position is not None:
                if event.buttons() & Qt.MouseButton.LeftButton:
                    self.ground_brush.pointer(position, event.modifiers(), dragging=True)
            return
        if position is not None:
            self.cursorMoved.emit(self.key, position)
        if self._press is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.dragging = self.dragging or (event.position() - self._press).manhattanLength() > 3.0
            if self.dragging and (position := self._render_position(event.position(), drag=True)) is not None:
                self.editRequested.emit(self.key, position, True)

    def mouseReleaseEvent(self, event):
        if self.ground_brush is not None and self.ground_brush.active and event.button() == Qt.MouseButton.LeftButton:
            self.ground_brush.release()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None:
            was_dragging = self.dragging
            position = self._render_position(event.position(), drag=was_dragging)
            if position is not None:
                self.editRequested.emit(self.key, position, was_dragging)
            self._press = self._press_mapping = None
            self.dragging = False
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if steps:
            self.zoomRequested.emit(1.25 ** -steps)
            event.accept()

    def leaveEvent(self, event):
        if self.ground_brush is not None and self.ground_brush.active:
            self.ground_brush.hover(None)
        super().leaveEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.sizeChanged.emit()


class _CodeSettings(QDialog):
    def __init__(self, parent, standards, *, allow_rename=False):
        super().__init__(parent)
        self.setWindowTitle("TOPO codes and linework mappings")
        self.standards = standards
        self.codes = dict(standards.codes)
        self.allow_rename = allow_rename
        self.renamed_codes = {}
        self.result_standards = None
        self.slots = [QComboBox() for _index in range(9)]
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        for index, combo in enumerate(self.slots):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            cell = QHBoxLayout()
            label = QLabel(str(index + 1))
            label.setBuddy(combo)
            cell.addWidget(label)
            cell.addWidget(combo, stretch=1)
            grid.addLayout(cell, index // 3, index % 3)
        layout.addLayout(grid)
        tools = QHBoxLayout()
        add = QPushButton("Add code…", objectName="topoAddCode")
        add.clicked.connect(lambda: self._edit_definition())
        tools.addWidget(add)
        edit = QPushButton("Edit code…", objectName="topoEditCode")
        edit.clicked.connect(self._edit_code)
        tools.addWidget(edit)
        mappings = QPushButton("Linework mappings…", objectName="topoLineworkMappings")
        mappings.clicked.connect(self._edit_mappings)
        tools.addWidget(mappings)
        tools.addStretch(1)
        layout.addLayout(tools)

        imports = QHBoxLayout()
        fxl = QPushButton("Load FXL…", objectName="topoLoadFxl")
        fxl.clicked.connect(self._load_fxl)
        imports.addWidget(fxl)
        tbc = QPushButton("Load TBC codes…", objectName="topoLoadTbcCodes")
        tbc.setToolTip("Load a Trimble Business Center feature definition CSV.")
        tbc.clicked.connect(self._load_tbc_codes)
        imports.addWidget(tbc)
        description = QToolButton(objectName="topoDescriptionKeys")
        description.setText("Civil 3D description keys")
        description.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        description_menu = QMenu(description)
        description_menu.addAction("Paste from clipboard", self._paste_description_keys)
        description_menu.addAction("Open description-key table…", self._load_description_keys)
        description.setMenu(description_menu)
        imports.addWidget(description)
        imports.addStretch(1)
        layout.addLayout(imports)
        hint = QLabel("The shot palette’s Points tab lists standalone features. Choose Lines and areas for survey figures.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._set_slots(standards.palette)

    def _set_slots(self, values):
        standards = replace(self.standards, codes=self.codes)
        catalog = [(key, standards.code_for(key)) for key in sorted(standards.catalog_codes())]
        for index, combo in enumerate(self.slots):
            token = values[index] if index < len(values) else ""
            combo.clear()
            combo.addItem("Empty", "")
            for key, code in catalog:
                combo.addItem(f"{key} · {code.name}", key)
            combo.setCurrentIndex(max(0, combo.findData(token)))

    def _edit_code(self):
        standards = replace(self.standards, codes=self.codes)
        tokens = sorted(standards.catalog_codes())
        if not tokens:
            return
        selected, ok = QInputDialog.getItem(self, "Edit code definition", "Code", tokens, editable=False)
        if ok:
            self._edit_definition(standards.code_for(selected))

    def _edit_definition(self, code=None):
        editing = code is not None
        defaults = code if editing else DraftCode("NEW", "", "WYLAS-TOPO", geometry="point")
        old_values = [combo.currentData() for combo in self.slots]
        box = QDialog(self)
        box.setWindowTitle(f"Edit {code.code}" if editing else "Add a TOPO code")
        form = QFormLayout(box)
        token = QLineEdit(code.code if editing else "", objectName="topoDefinitionCode")
        token.setReadOnly(editing and (not self.allow_rename or defaults.code == "GCP"))
        name, layer = QLineEdit(defaults.name), QLineEdit(defaults.layer)
        point_layer = QLineEdit(defaults.point_layer)
        point_layer.setPlaceholderText("Use the default CAD layer")
        geometry = QComboBox()
        for key in ("point", "line", "area"):
            geometry.addItem(key.capitalize(), key)
        geometry.setCurrentIndex(geometry.findData(defaults.geometry))
        geometry.setEnabled(defaults.code != "GCP")
        color = QSpinBox()
        color.setRange(1, 255)
        color.setValue(defaults.color)
        form.addRow("Code", token)
        form.addRow("Name", name)
        form.addRow("Default CAD layer", layer)
        form.addRow("Point layer override", point_layer)
        form.addRow("Geometry", geometry)
        form.addRow("CAD color", color)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(box.reject)
        form.addRow(buttons)

        def accept_definition():
            try:
                key = token.text().strip().upper()
                if key in self.standards.controls.values() and geometry.currentData() != "point":
                    raise ValueError("Choose Point geometry or a code that differs from the linework control tokens.")
                if (not editing or key != defaults.code) and (key in self.codes or key in self.standards.catalog_codes()):
                    raise ValueError("That code already exists. Choose Edit code to change it.")
                point_override = point_layer.text().strip()
                definition = replace(defaults, code=key, name=name.text().strip() or key,
                                     layer=layer.text().strip() or defaults.layer, point_layer=point_override,
                                     geometry=geometry.currentData(), color=color.value(),
                                     true_color=defaults.true_color if color.value() == defaults.color else None)
                desc_key = self.standards.description_key_for(definition.code)
                if desc_key is not None and point_override != defaults.point_layer:
                    keys = {**self.standards.description_keys, definition.code: replace(desc_key, layer=point_override)}
                    self.standards = replace(self.standards, description_keys=keys)
                if editing and definition.code != defaults.code:
                    self.codes.pop(defaults.code, None)
                    aliases = {defaults.code: definition.code, f"{defaults.code}*": f"{definition.code}*"}
                    keys = {aliases.get(key, key): value for key, value in self.standards.description_keys.items()}
                    prefixes = {aliases.get(key, key): value for key, value in self.standards.prefixes.items()}
                    self.standards = replace(self.standards, prefixes=prefixes, description_keys=keys)
                    for origin, current in list(self.renamed_codes.items()):
                        if current == defaults.code:
                            self.renamed_codes[origin] = definition.code
                    self.renamed_codes[defaults.code] = definition.code
                    for index, value in enumerate(old_values):
                        if value == defaults.code:
                            old_values[index] = definition.code
                self.codes[definition.code] = definition
            except ValueError as problem:
                QMessageBox.warning(box, "Code definition", str(problem))
                return
            box.accept()

        buttons.accepted.connect(accept_definition)
        if box.exec() == QDialog.DialogCode.Accepted:
            self._set_slots(old_values)

    def _edit_mappings(self):
        from topo_linework_dialog import edit_linework_mappings

        updated = edit_linework_mappings(self, replace(self.standards, codes=self.codes))
        if updated is not None:
            self.standards = updated

    def _load_fxl(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Trimble FXL", "", "Trimble feature library (*.fxl)")
        if path:
            self._merge_standards(lambda base: read_standards(fxl=path, base=base))

    def _load_tbc_codes(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Trimble Business Center feature definitions", "",
                                              "Trimble feature definition table (*.csv)")
        if path:
            self._merge_standards(lambda base: read_feature_code_table(path, base=base))

    def _load_description_keys(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Civil 3D description-key table", "",
                                              "Description-key tables (*.csv *.tsv *.txt)")
        if path:
            self._merge_standards(lambda base: read_description_key_file(path, base=base))

    def _paste_description_keys(self):
        text = QApplication.clipboard().text()
        self._merge_standards(lambda base: read_description_keys(text, base=base))

    def _merge_standards(self, load):
        try:
            updated = load(replace(self.standards, codes=self.codes))
        except (OSError, ValueError, ParseError) as problem:
            QMessageBox.warning(self, "Survey standards", str(problem))
            return
        values = [combo.currentData() for combo in self.slots]
        self.standards = updated
        self.codes = dict(updated.codes)
        self._set_slots(values)

    def _accept(self):
        values = tuple(combo.currentData() for combo in self.slots if combo.currentData())
        if len(set(values)) != len(values):
            QMessageBox.warning(self, "Shot code shortcuts", "Choose a different code for each shortcut position.")
            return
        self.result_standards = replace(self.standards, palette=values, codes=self.codes)
        self.accept()


class _LowPickQuickSettings(QDialog):
    def __init__(self, controls):
        super().__init__(controls, Qt.WindowType.Tool, objectName="topoLowPickQuickSettings")
        self.setWindowTitle("TOPO pick and profile settings")
        self._sources = (controls.low_pick_radius, controls.low_pick_transparency, controls.low_pick_slice_width)
        form = QFormLayout(self)
        self._spins = []
        for label, source in zip(("Initial radius", "Cross-section transparency", "Green line slice width"),
                                 self._sources, strict=True):
            spin = type(source)(self, objectName=source.objectName().replace("topo", "quickTopo", 1))
            spin.setToolTip(source.toolTip())
            spin.setKeyboardTracking(False)
            if isinstance(spin, QDoubleSpinBox):
                spin.setDecimals(source.decimals())
            spin.valueChanged.connect(source.setValue)
            source.valueChanged.connect(spin.setValue)
            self._spins.append(spin)
            form.addRow(label, spin)
        self._mode_source = controls.low_pick_mode
        self._mode = QComboBox(objectName="quickTopoLowPickMode")
        self._mode.setModel(self._mode_source.model())
        self._mode.currentIndexChanged.connect(self._mode_source.setCurrentIndex)
        self._mode_source.currentIndexChanged.connect(self._mode.setCurrentIndex)
        form.addRow("Green profile", self._mode)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        form.addRow(buttons)

    def sync(self):
        for source, spin in zip(self._sources, self._spins, strict=True):
            with QSignalBlocker(spin):
                spin.setRange(source.minimum(), source.maximum())
                spin.setSuffix(source.suffix())
                spin.setSingleStep(source.singleStep())
                spin.setValue(source.value())
        with QSignalBlocker(self._mode):
            self._mode.setCurrentIndex(self._mode_source.currentIndex())


class _RenderControls(QWidget):
    changed = Signal()
    elevationBandChanged = Signal(float)
    contourStyleChanged = Signal()
    contourVisibilityChanged = Signal()
    profileDisplayChanged = Signal()
    meshTransparencyChanged = Signal(int)
    overlayStyleChanged = Signal()
    lowPickChanged = Signal()
    lowPickDisplayChanged = Signal()

    def __init__(self):
        super().__init__()
        self._temporary_mesh_light = False
        self._temporary_double_grid = False
        self._project_contours_available = False
        self._low_pick_quick = None
        self._forms = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self._forms.setContentsMargins(0, 0, 0, 0)
        form, density_form, lighting_form = (self._form() for _ in range(3))
        self.point_budget = PointBudgetControl()
        self.point_budget.setObjectName("topoPointBudget")
        form.addRow("Point budget", self.point_budget)
        self.mode = QComboBox(objectName="topoRenderMode")
        for key, label in RENDER_LABELS.items():
            self.mode.addItem(label, key)
        self.elevation_band = _number(DEFAULT_BAND_M, .000001, 1000, 6)
        self.elevation_band.setObjectName("topoElevationBand")
        self.elevation_band.setToolTip("Height interval between successive colors in the project elevation units.")
        self.band_label = QLabel()
        self.band_label.setBuddy(self.elevation_band)
        self.elevation_band_m = DEFAULT_BAND_M
        self.vertical_factor = 1.0
        self.top_contours = QCheckBox("Contours in TOPO views", objectName="topoContours")
        self.top_contours.setToolTip("Show the selected project TIN contours in the linked views. "
                                     "Without a project contour layer, draw temporary contours in Top.")
        self.profile_lines = QCheckBox("Cross sections", objectName="topoCrossSections")
        self.profile_lines.setToolTip("Draw temporary low-return profiles in the linked TOPO views.")
        self.map_profiles = QCheckBox("Main map profiles", objectName="topoMainProfiles")
        self.map_profiles.setEnabled(False)
        self.main_surface = QCheckBox("Main map surface", objectName="topoMainSurface")
        self.main_surface.setToolTip("Show the temporary terrain mesh in the main map.")
        self.section_interval = _number(DEFAULT_SECTION_INTERVAL_M, .03048, 50., 6)
        self.section_interval.setObjectName("topoSectionInterval")
        self.section_thickness = _number(DEFAULT_SECTION_THICKNESS_M, .006096, 25., 6)
        self.section_thickness.setObjectName("topoSectionThickness")
        self.section_thickness.setToolTip("Total swath width. Low returns from both halves are interpolated to the section centerline.")
        self.section_tolerance = _number(DEFAULT_SECTION_TOLERANCE_M, .003048, 1., 6)
        self.section_tolerance.setObjectName("topoSectionAccuracy")
        self.section_double = QCheckBox("Fit both cube directions", objectName="topoDoubleSections")
        self.section_double.setToolTip("Add cross sections parallel to cube X as well as the default cube Y.")
        self.section_preset = QComboBox(objectName="topoSectionPreset")
        for key, (name, widths) in SECTION_PRESETS.items():
            self.section_preset.addItem(name, key)
            self.section_preset.setItemData(
                self.section_preset.count() - 1, "Low-return passes in feet · " + ", ".join(f"{value:g}" for value in widths),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.section_preset.setEnabled(False)
        self.remove_profile_outliers = QCheckBox("Remove isolated profile outliers", objectName="topoRemoveProfileOutliers")
        self.remove_profile_outliers.setToolTip("Fit both grid directions and check fitted peaks and dips against crossing profiles. "
                                                "Uses the fit accuracy as the vertical limit.")
        self.refine_pick = QCheckBox("Use local elevation for picks", objectName="topoRefinePick")
        self.refine_pick.setChecked(True)
        self.refine_pick.setToolTip("Keep the picked XY and estimate Z from nearby measured returns.")
        self.refine_pick.toggled.connect(lambda _checked: self.lowPickChanged.emit())
        self.low_pick_profile = QCheckBox("Show green profile in density views", objectName="topoLowPickProfile")
        self.low_pick_profile.setChecked(True)
        self.low_pick_profile.toggled.connect(lambda _checked: self.lowPickDisplayChanged.emit())
        self.low_pick_transparency = QSpinBox(objectName="topoLowPickTransparency")
        self.low_pick_transparency.setRange(0, 100)
        self.low_pick_transparency.setSuffix("%")
        self.low_pick_transparency.setValue(DEFAULT_LOW_PICK_TRANSPARENCY)
        self.low_pick_transparency.setToolTip("Amount of density shading visible through the green cross section.")
        self.low_pick_transparency.setKeyboardTracking(False)
        self.low_pick_transparency.valueChanged.connect(lambda _value: self.lowPickDisplayChanged.emit())
        self.low_pick_mode = QComboBox(objectName="topoLowPickMode")
        self.low_pick_mode.addItem("Mid average", "mid_average")
        self.low_pick_mode.addItem("Last low", "last_low")
        self.low_pick_mode.setItemData(0, "Show the middle-stage average of local low returns.", Qt.ItemDataRole.ToolTipRole)
        self.low_pick_mode.setItemData(1, "Show the lowest return in each final-radius neighborhood.", Qt.ItemDataRole.ToolTipRole)
        self.low_pick_mode.currentIndexChanged.connect(lambda _index: self.lowPickChanged.emit())
        self.low_pick_profile_width = _number(LOW_PICK_PROFILE_WIDTH_M, .0003048, 25., 6)
        self.low_pick_profile_width.setObjectName("topoLowPickProfileWidth")
        self.low_pick_profile_width.setToolTip("Total length of the green profile along the rotated cube axis.")
        self.low_pick_slice_width = _number(LOW_PICK_SLICE_WIDTH_M, .0003048, 25., 6)
        self.low_pick_slice_width.setObjectName("topoLowPickSliceWidth")
        self.low_pick_slice_width.setToolTip("Total width of the measured-point swath across the green profile.")
        self.low_pick_radius = _number(LOW_PICK_RADII_M[0], .0003048, 25., 6)
        self.low_pick_radius.setObjectName("topoLowPickMinRadius")
        self.low_pick_radius.setToolTip("Find the local low return within this radius. Each later radius triples.")
        self.low_pick_stages = QLabel(objectName="topoLowPickDerivedRadii")
        self.low_pick_stages.setToolTip("The middle radius averages the local minima. The final radius averages those results.")
        self.low_pick_radius.valueChanged.connect(self._update_low_pick_stages)
        for control in (self.low_pick_radius, self.low_pick_profile_width, self.low_pick_slice_width):
            control.valueChanged.connect(lambda _value: self.lowPickChanged.emit())
        self.contour_interval = _number(.3048, .0001, 100, 6)
        self.interval_label = QLabel()
        self.interval_label.setBuddy(self.contour_interval)
        self.contour_index = QSpinBox(objectName="topoContourIndex")
        self.contour_index.setRange(2, 100)
        self.contour_index.setValue(5)
        self.contour_index.setSuffix(" intervals")
        self.contour_labels = QCheckBox("Label index contours")
        self.contour_labels.setChecked(True)
        self.full_crosshair = QCheckBox("Extend crosshair", objectName="topoFullCrosshair")
        self.full_crosshair.setToolTip("Project red horizontal and vertical guides to the preview edges.")
        self.crosshair_width = _number(1., .5, 8., 1)
        self.crosshair_width.setObjectName("topoCrosshairWidth")
        self.crosshair_width.setSuffix(" px")
        self.crosshair_width.setSingleStep(.1)
        self.linework_width = _number(1.6, .5, 12., 1)
        self.linework_width.setObjectName("topoLineworkWidth")
        self.linework_width.setSuffix(" px")
        self.linework_width.setSingleStep(.1)
        self.minimum = _number(0, 0, 1e9)
        self.maximum = _number(15, 0, 1e9)
        self.auto_maximum = QCheckBox("Auto maximum for each face", objectName="topoDensityAutoMaximum")
        self.auto_maximum.setChecked(True)
        self.auto_maximum.setToolTip("Stretch each face using its own maximum visible return count.")
        self.gamma = _number(.25, .01, 10)
        self.cube = _number(30.48, .1, 5_000, 6)
        self.rotation = _number(0., -180., 180., 6)
        self.rotation.setObjectName("topoCubeRotation")
        self.rotation.setToolTip("Rotate the cube about project elevation. Positive angles turn cube X toward north.")
        self.align_cube = QToolButton(objectName="topoAlignCube")
        self.align_cube.setText("Align from Top")
        self.align_cube.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.align_menu = QMenu(self.align_cube)
        self.align_cube.setMenu(self.align_menu)
        self.cell = _number(0, 0, 500, 6)
        self.cell.setSpecialValueText("Automatic")
        self.cube_label = QLabel()
        self.cell_label = QLabel()
        self.point_size = QSpinBox(objectName="topoPointSize")
        self.point_size.setRange(1, 5)
        self.point_size.setValue(2)
        self.point_size.setSuffix(" px")
        self.point_size.setToolTip("Screen size for each displayed return in point and 3D views.")
        self._orbit_visible = False
        self.factor = 1.0
        self.set_units(1.0, "m")
        self.set_vertical_units(1.0, "m")
        self.resampling = QComboBox()
        for key in ("nearest", "bilinear", "cubic"):
            self.resampling.addItem(key.capitalize(), key)
        self.resampling.setCurrentIndex(self.resampling.findData("cubic"))
        self.oversampling = QSpinBox()
        self.oversampling.setRange(1, 32)
        self.oversampling.setValue(16)
        self.azimuth = _number(315, 0, 360, 1)
        self.altitude = _number(45, 1, 90, 1)
        self.z_factor = _number(1.0, .001, 100, 3)
        self.multidirectional = QCheckBox()
        form.addRow("Color by", self.mode)
        orientation = QWidget()
        orientation_layout = QHBoxLayout(orientation)
        orientation_layout.setContentsMargins(0, 0, 0, 0)
        orientation_layout.addWidget(self.rotation, stretch=1)
        orientation_layout.addWidget(self.align_cube)
        form.addRow("Cube rotation (°)", orientation)
        form.addRow(self.full_crosshair)
        form.addRow("Crosshair width", self.crosshair_width)
        form.addRow("Linework width", self.linework_width)
        for signal in (self.full_crosshair.toggled, self.crosshair_width.valueChanged, self.linework_width.valueChanged):
            signal.connect(lambda _value: self.overlayStyleChanged.emit())
        self.full_crosshair.toggled.connect(self.crosshair_width.setEnabled)
        self.crosshair_width.setEnabled(False)
        form.addRow(self.band_label, self.elevation_band)
        density_form.addRow(self.auto_maximum)
        self.auto_maximum.toggled.connect(self._changed)
        self.mode.currentIndexChanged.connect(self._changed)
        self.rotation.valueChanged.connect(self._changed)
        groups = (
            (form, (("Point size", self.point_size), (self.cube_label, self.cube), (self.cell_label, self.cell))),
            (density_form, (("Density minimum", self.minimum), ("Manual maximum", self.maximum),
                            ("Density gamma", self.gamma), ("Resampling", self.resampling), ("Oversampling", self.oversampling))),
        )
        for control in (self.azimuth, self.altitude, self.z_factor):
            control.valueChanged.connect(self._changed)
        self.multidirectional.toggled.connect(self._changed)
        for section, controls in groups:
            for label, control in controls:
                section.addRow(label, control)
                if isinstance(control, QComboBox):
                    signal = control.currentIndexChanged
                elif isinstance(control, QCheckBox):
                    signal = control.toggled
                else:
                    signal = control.valueChanged
                signal.connect(self._changed)
        self.elevation_band.valueChanged.connect(self._band_changed)
        self.top_contours.toggled.connect(self._contour_visibility_changed)
        self.contour_interval.valueChanged.connect(self._changed)
        self.remove_profile_outliers.toggled.connect(self._changed)
        self.contour_index.valueChanged.connect(lambda _value: self.contourStyleChanged.emit())
        self.contour_labels.toggled.connect(lambda _value: self.contourStyleChanged.emit())
        self.profile_lines.toggled.connect(self._profile_toggled)
        self.map_profiles.toggled.connect(lambda _enabled: self.profileDisplayChanged.emit())
        self.main_surface.toggled.connect(self._changed)
        self.main_surface.toggled.connect(lambda _enabled: self.profileDisplayChanged.emit())
        for widget in (self.section_interval, self.section_thickness, self.section_tolerance):
            widget.valueChanged.connect(self._changed)
        self.section_double.toggled.connect(self._changed)
        self.section_preset.currentIndexChanged.connect(self._changed)
        lighting_form.addRow(self.top_contours)
        lighting_form.addRow(self.interval_label, self.contour_interval)
        lighting_form.addRow("Index every", self.contour_index)
        lighting_form.addRow(self.contour_labels)
        lighting_form.addRow(self.profile_lines, self.map_profiles)
        self.mesh_settings = self._build_mesh_settings()
        surface_settings = QPushButton("Mesh Settings…", objectName="topoMeshSettings")
        surface_settings.clicked.connect(self._show_mesh_settings)
        lighting_form.addRow(self.main_surface, surface_settings)
        self.set_available({"density"})

    def _form(self):
        panel = QWidget(self)
        form = QFormLayout(panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self._forms.addWidget(panel, 1, Qt.AlignmentFlag.AlignTop)
        return form

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QBoxLayout.Direction.LeftToRight if self.width() >= 780 else QBoxLayout.Direction.TopToBottom
        if self._forms.direction() != direction:
            self._forms.setDirection(direction)

    def set_units(self, factor, unit):
        if self.factor != factor:
            for control, low, high in ((self.cube, .1, 5000), (self.cell, 0, 500), *self._section_ranges()):
                meters = control.value() * self.factor
                with QSignalBlocker(control):
                    control.setRange(low / factor, high / factor)
                    control.setValue(meters / factor)
        self.factor = factor
        for control, _, _ in self._section_ranges():
            control.setSuffix(f" {unit}")
        for control in (self.low_pick_radius, self.low_pick_profile_width, self.low_pick_slice_width):
            control.setSingleStep(.03048 / factor)
        self._update_low_pick_stages()
        self._sync_low_pick_quick()
        self.cube_label.setText(f"Cube width ({unit})")
        self.cube_label.setBuddy(self.cube)
        self.cell_label.setText(f"Raster cell size ({unit})")
        self.cell_label.setBuddy(self.cell)

    def set_vertical_units(self, factor, unit):
        spacing = self.contour_interval.value() * self.vertical_factor
        self.vertical_factor = factor
        self.band_label.setText(f"Elevation band ({unit})")
        with QSignalBlocker(self.elevation_band):
            self.elevation_band.setRange(.000001 / factor, 1000 / factor)
            self.elevation_band.setSingleStep(DEFAULT_BAND_M / factor)
            self.elevation_band.setValue(self.elevation_band_m / factor)
        self.interval_label.setText(f"Contour interval ({unit})")
        with QSignalBlocker(self.contour_interval):
            self.contour_interval.setRange(.0001 / factor, 100 / factor)
            self.contour_interval.setSingleStep(.3048 / factor)
            self.contour_interval.setValue(spacing / factor)

    def set_elevation_band_m(self, meters):
        self.elevation_band_m = meters
        with QSignalBlocker(self.elevation_band):
            self.elevation_band.setValue(meters / self.vertical_factor)

    def _section_ranges(self):
        return ((self.section_interval, .03048, 50.), (self.section_thickness, .006096, 25.),
                (self.section_tolerance, .003048, 1.), (self.low_pick_radius, .0003048, 25.),
                (self.low_pick_profile_width, .0003048, 25.), (self.low_pick_slice_width, .0003048, 25.))

    def low_pick_settings_m(self):
        radii = low_pick_radii(self.low_pick_radius.value() * self.factor)
        return radii, self.low_pick_profile_width.value() * self.factor, self.low_pick_slice_width.value() * self.factor

    def set_low_pick_settings_m(self, initial_radius, profile_width, slice_width):
        for control, meters in ((self.low_pick_radius, initial_radius), (self.low_pick_profile_width, profile_width),
                                (self.low_pick_slice_width, slice_width)):
            with QSignalBlocker(control):
                control.setValue(meters / self.factor)
        self._update_low_pick_stages()
        self._sync_low_pick_quick()

    def set_low_pick_style(self, mode, transparency):
        with QSignalBlocker(self.low_pick_mode), QSignalBlocker(self.low_pick_transparency):
            self.low_pick_mode.setCurrentIndex(max(0, self.low_pick_mode.findData(mode)))
            self.low_pick_transparency.setValue(transparency)
        self._sync_low_pick_quick()

    def _sync_low_pick_quick(self):
        if self._low_pick_quick is not None:
            self._low_pick_quick.sync()

    def open_low_pick_settings(self, view):
        if self._low_pick_quick is None:
            self._low_pick_quick = _LowPickQuickSettings(self)
        self._sync_low_pick_quick()
        box = self._low_pick_quick
        box.adjustSize()
        bounds = view.screen().availableGeometry()
        cursor = QCursor.pos()
        box.move(max(bounds.left(), min(cursor.x() + 12, bounds.right() - box.width() + 1)),
                 max(bounds.top(), min(cursor.y() + 12, bounds.bottom() - box.height() + 1)))
        box.show()
        box.raise_()
        box.activateWindow()
        return box

    def _update_low_pick_stages(self, _value=None):
        _, middle, final = low_pick_radii(self.low_pick_radius.value())
        units = self.low_pick_radius.suffix()
        self.low_pick_stages.setText(f"{middle:.6g}{units} and {final:.6g}{units}")
        with QSignalBlocker(self.low_pick_mode):
            self.low_pick_mode.setItemText(0, f"{middle:.6g}{units} ave")
            self.low_pick_mode.setItemText(1, f"{final:.6g}{units} low")

    def _profile_toggled(self, enabled):
        with QSignalBlocker(self.map_profiles):
            self.map_profiles.setChecked(enabled)
            self.map_profiles.setEnabled(enabled)
        self.profileDisplayChanged.emit()

    def _build_mesh_settings(self):
        box = QDialog(self, objectName="topoMeshOptions")
        box.setWindowTitle("TOPO Mesh Settings")
        layout = QVBoxLayout(box)
        display = QGroupBox("Display")
        form = QFormLayout(display)
        self.mesh_transparency = QSpinBox(objectName="topoMeshTransparency")
        self.mesh_transparency.setRange(0, 100)
        self.mesh_transparency.setSuffix("%")
        slider = QSlider(Qt.Orientation.Horizontal, objectName="topoMeshTransparencySlider")
        slider.setRange(0, 100)
        self.mesh_transparency.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(self.mesh_transparency.setValue)
        self.mesh_transparency.valueChanged.connect(self.meshTransparencyChanged.emit)
        transparency = QHBoxLayout()
        transparency.addWidget(slider, 1)
        transparency.addWidget(self.mesh_transparency)
        form.addRow("Mesh transparency", transparency)
        description = QLabel("Increase transparency to see measured points and imagery through the mesh.")
        description.setWordWrap(True)
        form.addRow(description)
        for toggle in (self.profile_lines, self.map_profiles, self.main_surface):
            mirror = QCheckBox(toggle.text())
            mirror.setChecked(toggle.isChecked())
            mirror.setEnabled(toggle.isEnabled())
            mirror.toggled.connect(toggle.setChecked)
            toggle.toggled.connect(mirror.setChecked)
            form.addRow(mirror)
            if toggle is self.map_profiles:
                self.profile_lines.toggled.connect(mirror.setEnabled)
                self.profile_lines.toggled.connect(lambda enabled, checkbox=mirror: checkbox.setChecked(enabled))
        layout.addWidget(display)
        lighting = QGroupBox("Hillshade lighting")
        form = QFormLayout(lighting)
        form.addRow("Azimuth (°)", self.azimuth)
        form.addRow("Altitude (°)", self.altitude)
        form.addRow("Z factor", self.z_factor)
        form.addRow(self.multidirectional)
        layout.addWidget(lighting)
        sections = QGroupBox("Cross sections")
        form = QFormLayout(sections)
        for label, control in (("Section interval", self.section_interval), ("Section thickness", self.section_thickness),
                               ("Fit accuracy", self.section_tolerance), ("", self.section_double),
                               ("Double-grid preset", self.section_preset), ("", self.remove_profile_outliers)):
            form.addRow(label, control)
        layout.addWidget(sections)
        picked_point = QGroupBox("Picked-point elevation")
        form = QFormLayout(picked_point)
        form.addRow(self.refine_pick)
        form.addRow("Initial radius", self.low_pick_radius)
        form.addRow("Average and final radii", self.low_pick_stages)
        form.addRow("Visible profile span", self.low_pick_profile_width)
        form.addRow("Green average line slice width", self.low_pick_slice_width)
        form.addRow("Green profile", self.low_pick_mode)
        form.addRow("Cross-section transparency", self.low_pick_transparency)
        form.addRow(self.low_pick_profile)
        layout.addWidget(picked_point)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.mesh_refresh = buttons.addButton("Refresh Mesh", QDialogButtonBox.ButtonRole.ActionRole)
        self.mesh_refresh.setObjectName("topoRefreshMesh")
        self.mesh_refresh.setToolTip("Refit from the current point and full cube without moving the view.")
        self.mesh_refresh.setEnabled(False)
        buttons.rejected.connect(box.reject)
        layout.addWidget(buttons)
        return box

    def _show_mesh_settings(self):
        self.mesh_settings.show()
        self.mesh_settings.raise_()
        self.mesh_settings.activateWindow()

    def _band_changed(self, value):
        self.elevation_band_m = min(1000., max(.000001, value * self.vertical_factor))
        self.elevationBandChanged.emit(self.elevation_band_m)
        self.changed.emit()

    def set_available(self, modes):
        with QSignalBlocker(self.mode):
            model = self.mode.model()
            for index in range(self.mode.count()):
                model.item(index).setEnabled(self.mode.itemData(index) in modes)
            if self.mode.currentData() not in modes:
                self.mode.setCurrentIndex(self.mode.findData("density"))
        self._control_availability()

    def _changed(self, _value):
        self._control_availability()
        self.changed.emit()

    def set_orbit_visible(self, visible):
        self._orbit_visible = visible
        self._control_availability()

    def set_temporary_mesh_controls(self, *, light, double):
        self._temporary_mesh_light = light
        self._temporary_double_grid = double
        self._control_availability()

    @property
    def temporary_contours(self):
        return self.top_contours.isChecked() and not self._project_contours_available

    def set_project_contours_available(self, available):
        self._project_contours_available = available
        self._control_availability()

    def _contour_visibility_changed(self, _enabled):
        self._control_availability()
        self.contourVisibilityChanged.emit()

    def _control_availability(self):
        mode = self.mode.currentData()
        for control in (self.minimum, self.auto_maximum, self.gamma):
            control.setEnabled(mode == "density")
        self.maximum.setEnabled(mode == "density" and not self.auto_maximum.isChecked())
        light = mode == "hillshade" or ((self.main_surface.isChecked() or self._temporary_mesh_light) and mode != "slope")
        for control in (self.azimuth, self.altitude, self.z_factor, self.multidirectional):
            control.setEnabled(light)
        self.section_preset.setEnabled(self._temporary_double_grid or self.section_double.isChecked()
                                       or self.temporary_contours or self.remove_profile_outliers.isChecked())
        interpolate = mode == "density"
        self.elevation_band.setEnabled(mode == "elevation_bands")
        self.band_label.setEnabled(mode == "elevation_bands")
        self.point_size.setEnabled(self._orbit_visible or mode in POINT_STYLES)
        self.cell.setEnabled(interpolate)
        self.cell_label.setEnabled(interpolate)
        self.resampling.setEnabled(interpolate)
        self.oversampling.setEnabled(interpolate and self.resampling.currentData() != "nearest")
        for control in (self.contour_interval, self.interval_label, self.contour_index, self.contour_labels):
            control.setEnabled(self.temporary_contours)


class TopoWorkspace(QMainWindow):
    """Keep the linked orthographic and optional 3D views in one movable window."""

    shotAccepted = Signal(dict)
    candidateChanged = Signal(object)
    codesChanged = Signal(dict)
    pointBudgetChanged = Signal(int)
    mainProfilesChanged = Signal(object)
    mainSurfaceChanged = Signal(object)
    mainSurfaceOpacityChanged = Signal(float)
    promoteProfilesRequested = Signal(object)
    promoteGroundRequested = Signal(object)
    elevationBandChanged = Signal(float)
    mapAlignmentPrompt = Signal(str)
    mapAlignmentEnded = Signal(str)
    endFigureRequested = Signal(str)
    cloudMatchAccepted = Signal(object)
    geometryPointAccepted = Signal(object)
    pointAdjustmentCancelled = Signal()
    pointLineControlsRequested = Signal()
    pointFeatureCodeRequested = Signal()
    featureLearningRequested = Signal()
    keymapImportRequested = Signal()
    referenceHelpRequested = Signal(str)
    codeFavoriteChanged = Signal(str, bool)
    codeRemarkRequested = Signal(str)
    overlaySettingsChanged = Signal(bool, float, float)
    layoutReset = Signal()
    renderBusyChanged = Signal(bool)
    abandonShotRequested = Signal()
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("topoWorkspace")
        self.setWindowTitle("TOPO LAS")
        self.resize(1320, 900)
        self.setDockOptions(QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AllowTabbedDocks |
                            QMainWindow.DockOption.AnimatedDocks)
        self.standards = None
        self._shot_popup = None
        self._keymap_context = ()
        self.suggested_shot_code = None
        self.forward_command_text = None
        self._pending_record = False
        self.recent_code = ""
        self.recent_point_only = False
        self._next_point_number = 1
        self._active_figures = self._used_figures = ()
        self._multiple_codes_allowed = True
        self.editing = False
        self._point_edit_number = None
        self._cloud_match = False
        self._geometry_pick = None
        self.cad_controller = None
        self.flight_tools = None
        self.profile_tools = ProfileTools(self)
        self._low_pick_seed = None
        self._low_pick_radii = None
        self._low_pick_origin = {}
        self._low_pick_apply = False
        self._low_pick_pending = False
        self._low_pick_record = None
        self._low_pick_fit = None
        self._low_pick_job = None
        self._low_pick_notice = ""
        self._low_pick_timer = QTimer(self, interval=35, singleShot=True)
        self._low_pick_timer.timeout.connect(self._start_low_pick)
        self._surface_cache = SurfaceCache()
        self._profile_constraints = ()
        self._profile_constraint_revision = 0
        self.splat_boxes = {}
        self._trained_splats = False
        self.survey_shots = ()
        self.visible_survey_shots = ()
        self.sample = None
        self.candidate = None
        self.candidate_provenance = {}
        self.initial_pick = None
        self.learning_capture_enabled = lambda: False
        self.render_results = {}
        self.isometric_popup = None
        self.linework = ()
        self._linework_bounds = np.empty((0, 2, 3))
        self._clip_bounds = None
        self._project_contour_overlay = None
        self._project_contour_clip = None
        self._active_job = None
        self._busy_previews = set()
        self._render_scale = 1.0
        self._visible_faces = set()
        self._slot_faces = {key: key for key in VIEW_LABELS}
        self._face_panels = {}
        self._revision = 0
        self._needs_render = False
        self._render_paused = False
        self._reload_cloud = False
        self._plot_scale = 1.0
        self._alignment = None
        self.use_main_map_alignment = False
        self._view_center = None
        self._initial_center = None
        self._units = ("", "")
        self._shown_coordinates = [0.0, 0.0, 0.0]

        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(65)
        self.render_timer.timeout.connect(self._start_render)
        self._build_toolbar()
        from survey_targets import RenderTargets

        self.render_targets = RenderTargets()
        self.render_targets.refreshRequested.connect(self.refresh_cloud)
        targets = QToolBar("Rendering targets", self, objectName="topoRenderTargets")
        self.reset_layout_action = QAction("Reset to 3 views", self, objectName="topoResetLayout")
        self.reset_layout_action.setToolTip("Restore Left, Top, and Front side by side, with Rendering above.")
        self.reset_layout_action.triggered.connect(self._reset_layout)
        targets.addAction(self.reset_layout_action)
        targets.addSeparator()
        targets.addWidget(self.render_targets)
        self.addToolBarBreak()
        self.addToolBar(targets)
        self.plots, self.docks, self.stats = {}, {}, {}
        self.plan_imagery = PlanImageryControls()
        self.ortho_detail = OrthoDetail(self)
        self._build_views()
        self.plan_imagery.changed.connect(self.plots["top"].update)
        self._build_orbit_view()
        self.ground_brush = GroundBrush(self)
        self.plots["top"].ground_brush = self.ground_brush
        self._build_render_dock()
        self._view_layout = self.saveState(TOPO_LAYOUT_STATE_VERSION)
        self.point_budget_status = QLabel()
        self.statusBar().addPermanentWidget(self.point_budget_status)
        self.statusBar().showMessage("Select a location in the CAD view to load a TOPO LAS preview.")

    def _build_toolbar(self):
        toolbar = self.shot_toolbar = QToolBar("Survey editing", self)
        toolbar.setObjectName("topoShotToolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self.coordinate_controls = []
        self.coordinate_labels = []
        for index, axis in enumerate(("E", "N", "Z")):
            label = QLabel(axis)
            toolbar.addWidget(label)
            self.coordinate_labels.append(label)
            control = _number(0, -1e12, 1e12, 6)
            control.setObjectName(f"topoCandidate{axis}")
            control.setMaximumWidth(126)
            control.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            control.setEnabled(False)
            control.editingFinished.connect(lambda position=index: self._coordinate_edited(position))
            label.setBuddy(control)
            toolbar.addWidget(control)
            self.coordinate_controls.append(control)
        toolbar.addSeparator()
        lock = QLabel("Move")
        toolbar.addWidget(lock)
        self.axes = QComboBox(objectName="topoAxisLock")
        for key, name in ((-1, "Visible axes"), (0, "Easting only"), (1, "Northing only"), (2, "Elevation only")):
            self.axes.addItem(name, key)
        lock.setBuddy(self.axes)
        toolbar.addWidget(self.axes)
        self.snap = QCheckBox("Snap clicks")
        self.snap.setChecked(True)
        self.snap.setToolTip("In orthographic views, snap clicks to the enabled axes of a return. Drag to place the candidate between returns.")
        toolbar.addWidget(self.snap)
        toolbar.addSeparator()
        self.record_action = QAction("Record shot…", self)
        self.record_action.setEnabled(False)
        self.record_action.triggered.connect(self.accept_shot)
        toolbar.addAction(self.record_action)
        self.point_line_controls_action = QAction("Edit line controls…", self, objectName="topoPointLineControls")
        self.point_line_controls_action.setVisible(False)
        self.point_line_controls_action.triggered.connect(self.pointLineControlsRequested.emit)
        toolbar.addAction(self.point_line_controls_action)
        self.point_feature_code_action = QAction("Edit feature code…", self, objectName="topoPointFeatureCode")
        self.point_feature_code_action.setVisible(False)
        self.point_feature_code_action.triggered.connect(self.pointFeatureCodeRequested.emit)
        toolbar.addAction(self.point_feature_code_action)
        self.codes_action = QAction("Configure codes…", self)
        self.codes_action.setEnabled(False)
        self.codes_action.triggered.connect(self._edit_codes)
        toolbar.addAction(self.codes_action)
        action = toolbar.addAction("Object snaps…")
        action.triggered.connect(lambda: self.cad_controller.settings() if self.cad_controller is not None else None)
        view = self.menuBar().addMenu("Survey")
        self.survey_menu = view
        view.addAction(self.point_line_controls_action)
        view.addAction(self.point_feature_code_action)
        learning = view.addAction("Feature learning…")
        learning.triggered.connect(self.featureLearningRequested.emit)

    def _build_views(self):
        for key, label in VIEW_LABELS.items():
            plot = TopoPlot(key)
            plot.editRequested.connect(self._plot_edit)
            plot.cursorMoved.connect(self._plot_cursor)
            plot.zoomRequested.connect(self._zoom)
            plot.sizeChanged.connect(lambda: self._queue_render(keep_surface=True))
            plot.saveRequested.connect(self._save_png)
            plot.context_opener = self._plot_context
            plot.installEventFilter(self)
            self._add_record_shortcuts(plot)
            stats = QLabel()
            stats.setObjectName(f"topoStats_{key}")
            stats.setTextFormat(Qt.TextFormat.PlainText)
            stats.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            stats.setToolTip("Statistics for the rendered points and raster cells.")
            panel = QWidget()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(3, 3, 3, 3)
            layout.setSpacing(3)
            layout.addWidget(plot, stretch=1)
            if key == "top":
                plot.plan_imagery = self.plan_imagery
                layout.addWidget(self.plan_imagery)
            splats = QCheckBox("Gaussian splats", objectName=f"topoSplat_{key}")
            splats.setToolTip(SPLAT_HINT)
            splats.toggled.connect(lambda checked, face=key: self._toggle_splat(face, checked))
            footer = QHBoxLayout()
            footer.addWidget(stats, stretch=1)
            footer.addWidget(splats)
            layout.addLayout(footer)
            if key == "bottom":
                splats.hide()
            self.splat_boxes[key] = splats
            dock = QDockWidget(label, self, objectName=f"topoView_{key}")
            dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
            slot = QWidget()
            slot_layout = QVBoxLayout(slot)
            slot_layout.setContentsMargins(0, 0, 0, 0)
            slot_layout.addWidget(panel)
            dock.setWidget(slot)
            self._face_panels[key] = panel
            if key in OPPOSITE_FACES:
                header = _DirectionalDockHeader(dock)
                header.setToolTip(f"Right-click to switch to {VIEW_LABELS[OPPOSITE_FACES[key]]}.")
                header.switchRequested.connect(partial(self._switch_face, key))
                dock.setTitleBarWidget(header)
            self.plots[key], self.docks[key], self.stats[key] = plot, dock, stats
            dock.visibilityChanged.connect(lambda visible, face=key: self._face_visibility(face, visible))
        area = Qt.DockWidgetArea
        self.addDockWidget(area.LeftDockWidgetArea, self.docks["left"])
        self.splitDockWidget(self.docks["left"], self.docks["top"], Qt.Orientation.Horizontal)
        self.splitDockWidget(self.docks["top"], self.docks["front"], Qt.Orientation.Horizontal)
        self.addDockWidget(area.BottomDockWidgetArea, self.docks["right"])
        self.splitDockWidget(self.docks["right"], self.docks["bottom"], Qt.Orientation.Horizontal)
        self.splitDockWidget(self.docks["bottom"], self.docks["back"], Qt.Orientation.Horizontal)
        for key in EXTRA_FACES:
            self.docks[key].hide()
        for corner in (Qt.Corner.TopLeftCorner, Qt.Corner.TopRightCorner):
            self.setCorner(corner, area.TopDockWidgetArea)
        for corner in (Qt.Corner.BottomLeftCorner, Qt.Corner.BottomRightCorner):
            self.setCorner(corner, area.BottomDockWidgetArea)

    def _toggle_splat(self, key, enabled):
        if enabled and self.sample is None:
            with QSignalBlocker(self.splat_boxes[key]):
                self.splat_boxes[key].setChecked(False)
            self.statusBar().showMessage("Select a location in the cloud to prepare a Gaussian preview.", 4500)
            return
        if not enabled:
            self.plots[key].splat_image = QImage()
            self.plots[key].update()
        self._queue_render()

    def enable_gaussian_preview(self, *, trained=False):
        """Show one local scene through the enabled orthographic faces."""
        self._trained_splats = trained
        if not self._visible_faces - {"bottom"}:
            self.docks["top"].show()
        for key in self._visible_faces - {"bottom"}:
            with QSignalBlocker(self.splat_boxes[key]):
                self.splat_boxes[key].setChecked(True)
        self._queue_render()

    def _switch_face(self, slot):
        opposite = OPPOSITE_FACES[slot]
        current, other = self._slot_faces[slot], self._slot_faces[opposite]
        visible_slots = [key for key in (slot, opposite) if self._slot_faces[key] in self._visible_faces]
        self._slot_faces[slot], self._slot_faces[opposite] = other, current
        self._visible_faces.difference_update((current, other))
        self._visible_faces.update(self._slot_faces[key] for key in visible_slots)
        first_box, second_box = self.splat_boxes.get(current), self.splat_boxes.get(other)
        if first_box is not None and second_box is not None:
            with QSignalBlocker(first_box), QSignalBlocker(second_box):
                first_checked, second_checked = first_box.isChecked(), second_box.isChecked()
                first_box.setChecked(second_checked)
                second_box.setChecked(first_checked)
        for key in (slot, opposite):
            direction = self._slot_faces[key]
            dock = self.docks[key]
            panel = self._face_panels[direction]
            dock.widget().layout().addWidget(panel)
            panel.show()
            dock.setWindowTitle(VIEW_LABELS[direction])
            dock.titleBarWidget().setToolTip(f"Right-click to switch to {VIEW_LABELS[OPPOSITE_FACES[direction]]}.")
            self.plots[direction].set_frame(QImage())
            self.stats[direction].clear()
        self._queue_render(keep_surface=True)

    def _face_visibility(self, key, visible):
        face = self._slot_faces[key]
        if visible:
            self._visible_faces.add(face)
        else:
            self._visible_faces.discard(face)
        if key in EXTRA_FACES and hasattr(self, "cube_views_action"):
            with QSignalBlocker(self.cube_views_action):
                self.cube_views_action.setChecked(any(not self.docks[face].isHidden() for face in EXTRA_FACES))
        self._queue_render(keep_surface=True)

    def _set_cube_views(self, enabled):
        if enabled:
            for key in MAIN_FACES:
                self.docks[key].show()
        for key in EXTRA_FACES:
            self.docks[key].setVisible(enabled)
        QTimer.singleShot(0, self, self._balance_face_rows)

    def _balance_face_rows(self):
        docks, heights = [], []
        if self.render_dock.isVisible() and self.dockWidgetArea(self.render_dock) == Qt.DockWidgetArea.TopDockWidgetArea:
            docks.append(self.render_dock)
            heights.append(230)
        rows = [self.docks[key] for key in ("top", "bottom") if self.docks[key].isVisible()]
        if rows:
            row_height = max(120, (self.height() - sum(heights) - 85) // len(rows))
            docks.extend(rows)
            heights.extend([row_height] * len(rows))
        if docks:
            self.resizeDocks(docks, heights, Qt.Orientation.Vertical)
        if all(self.docks[key].isVisible() for key in EXTRA_FACES):
            self.resizeDocks([self.docks[key] for key in EXTRA_FACES], [self.docks[key].width() for key in MAIN_FACES],
                             Qt.Orientation.Horizontal)

    def _build_orbit_view(self):
        self.orbit_view = TopoOrbitView()
        self.orbit_view.installEventFilter(self)
        self._add_record_shortcuts(self.orbit_view)
        self.orbit_view.contextRequested.connect(lambda pixel, position: self._plot_context("orbit", pixel, position))
        self.orbit_view.cad_pick = self._orbit_cad_pick
        self.orbit_view.observationPicked.connect(self._orbit_pick)
        self.orbit_view.zoomRequested.connect(self._zoom)
        self.orbit_status = QLabel("Middle-drag to orbit · Click a point to snap")
        self.orbit_view.orbitFeedback.connect(lambda message: self.statusBar().showMessage(message, 4500))
        self.orbit_status.setToolTip("Middle-drag to orbit, scroll to zoom the linked cube, and left-drag to pan. Click a return to snap the candidate in 3D.")
        self.orbit_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        layout.addWidget(self.orbit_view, stretch=1)
        layout.addWidget(self.orbit_status)
        record_row = QHBoxLayout()
        record_row.addStretch(1)
        self.orbit_point_number = QSpinBox(objectName="topoOrbitPointNumber")
        self.orbit_point_number.setRange(0, MAX_POINT_NUMBER)
        self.orbit_point_number.setPrefix("#")
        self.orbit_point_number.setKeyboardTracking(False)
        self.orbit_point_number.setValue(self._next_point_number)
        self.orbit_point_number.setAccessibleName("Point number")
        self.orbit_point_number.setToolTip("Set the number for this shot. Subsequent shots continue from it.")
        self.orbit_code = QLineEdit(objectName="topoOrbitCode")
        self.orbit_code.setPlaceholderText("Code")
        self.orbit_code.setAccessibleName("Survey code")
        self.orbit_code.setMaximumWidth(100)
        self.orbit_point_only = QCheckBox("Point", objectName="topoOrbitStandalonePoint")
        self.orbit_point_only.setAccessibleName("Standalone point")
        self.orbit_point_only.setToolTip("Record the point form of this code without starting or continuing a figure.")
        self.orbit_point_only.hide()
        self.orbit_code.textChanged.connect(self._set_orbit_point_role)
        self.orbit_record = QPushButton("Record", objectName="topoOrbitRecord")
        self.orbit_record.setToolTip("Record the adjusted point with this number and code. Enter also records.")
        self.orbit_record.clicked.connect(self.quick_record)
        self.orbit_code.returnPressed.connect(self.quick_record)
        self._add_record_shortcuts(self.orbit_point_number)
        self._add_record_shortcuts(self.orbit_record)
        for widget in (self.orbit_point_number, self.orbit_code, self.orbit_point_only, self.orbit_record):
            widget.setEnabled(False)
            record_row.addWidget(widget)
        layout.addLayout(record_row)
        self.orbit_dock = QDockWidget("3D view", self, objectName="topoView_orbit")
        self.orbit_dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.orbit_dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.orbit_dock)
        self.orbit_dock.hide()
        self.orbit_dock.visibilityChanged.connect(lambda _visible: self._queue_render(keep_surface=True))
        action = self.orbit_dock.toggleViewAction()
        action.setToolTip("Show an orbit view of the same clipped cloud")
        self.shot_toolbar.addSeparator()
        self.cube_views_action = QAction("Cube views", self, objectName="topoCubeViews")
        self.cube_views_action.setCheckable(True)
        self.cube_views_action.setToolTip("Show all six cube faces, including Right, Bottom, and Back.")
        self.cube_views_action.toggled.connect(self._set_cube_views)
        self.shot_toolbar.addAction(self.cube_views_action)
        self.shot_toolbar.addAction(action)

    def _build_render_dock(self):
        self.render_controls = _RenderControls()
        self.render_controls.changed.connect(self._queue_render)
        self.render_controls.changed.connect(self._update_mesh_refresh)
        self.render_controls.changed.connect(self._update_contour_style)
        self.render_controls.contourStyleChanged.connect(self._update_contour_style)
        self.render_controls.contourVisibilityChanged.connect(self._update_contour_visibility)
        self.render_controls.profileDisplayChanged.connect(self.profile_tools.display)
        self.render_controls.meshTransparencyChanged.connect(self._set_mesh_transparency)
        self.render_controls.mesh_refresh.clicked.connect(self.refresh_mesh)
        self.render_controls.profile_lines.toggled.connect(self._profile_visibility_changed)
        self.render_controls.overlayStyleChanged.connect(self._update_overlay_style)
        self.render_controls.rotation.valueChanged.connect(self._update_axis_labels)
        self.render_controls.lowPickChanged.connect(self._low_pick_settings_changed)
        self.render_controls.lowPickDisplayChanged.connect(self._show_low_pick_profiles)
        self.render_controls.low_pick_profile.toggled.connect(lambda _checked: self._queue_render(keep_surface=True))
        self.render_controls.align_menu.addAction("Align cube X from two points", lambda: self._start_alignment("X"))
        self.render_controls.align_menu.addAction("Align cube Y from two points", lambda: self._start_alignment("Y"))
        self._cancel_alignment_action = QAction("Cancel cube alignment", self)
        self._cancel_alignment_action.setShortcut(QKeySequence("Escape"))
        self._cancel_alignment_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._cancel_alignment_action.setEnabled(False)
        self._cancel_alignment_action.triggered.connect(lambda: self._cancel_alignment())
        self.addAction(self._cancel_alignment_action)
        self._cancel_geometry_action = QAction("Cancel CAD geometry edit", self)
        self._cancel_geometry_action.setShortcut(QKeySequence("Escape"))
        self._cancel_geometry_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._cancel_geometry_action.setEnabled(False)
        self._cancel_geometry_action.triggered.connect(lambda: self.cad_controller.cancel() if self.cad_controller else None)
        self.addAction(self._cancel_geometry_action)
        self._cancel_point_edit_action = QAction("Cancel point adjustment", self)
        self._cancel_point_edit_action.setShortcut(QKeySequence("Escape"))
        self._cancel_point_edit_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._cancel_point_edit_action.setEnabled(False)
        self._cancel_point_edit_action.triggered.connect(lambda: self.pointAdjustmentCancelled.emit())
        self.addAction(self._cancel_point_edit_action)
        self._cancel_profile_action = QAction("Cancel cross section selection", self)
        self._cancel_profile_action.setShortcut(QKeySequence("Escape"))
        self._cancel_profile_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._cancel_profile_action.setEnabled(False)
        self._cancel_profile_action.triggered.connect(lambda: self.profile_tools.cancel(announce=True))
        self.addAction(self._cancel_profile_action)
        self.ground_brush_action = self.survey_menu.addAction("Paint ground points…", self.ground_brush.begin)
        self.ground_brush_action.setObjectName("topoPaintGround")
        self.ground_brush_action.setEnabled(False)
        mesh_actions = self.render_controls.mesh_settings.findChild(QDialogButtonBox)
        paint = mesh_actions.addButton("Paint ground points…", QDialogButtonBox.ButtonRole.ActionRole)
        paint.clicked.connect(self.ground_brush.begin)
        self.ground_brush_action.changed.connect(lambda: paint.setEnabled(self.ground_brush_action.isEnabled()))
        paint.setEnabled(False)
        self._cancel_ground_brush = QAction("Cancel ground brush", self)
        self._cancel_ground_brush.setShortcut(QKeySequence("Escape"))
        self._cancel_ground_brush.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._cancel_ground_brush.setEnabled(False)
        self._cancel_ground_brush.triggered.connect(lambda: self.ground_brush.cancel(announce=True))
        self.ground_brush.activeChanged.connect(self._cancel_ground_brush.setEnabled)
        self.ground_brush.activeChanged.connect(lambda _active: self._update_temporary_mesh_controls())
        self.addAction(self._cancel_ground_brush)
        self.render_controls.point_budget.budgetChanged.connect(self._point_budget_changed)
        self.render_controls.elevationBandChanged.connect(self.elevationBandChanged.emit)
        self.orbit_dock.visibilityChanged.connect(self.render_controls.set_orbit_visible)
        self.render_dock = QDockWidget("Rendering", self, objectName="topoRendering")
        for dock in (*self.docks.values(), self.orbit_dock, self.render_dock):
            dock.addAction(self._cancel_alignment_action)
            dock.addAction(self._cancel_geometry_action)
            dock.addAction(self._cancel_point_edit_action)
            dock.addAction(self._cancel_profile_action)
            dock.addAction(self._cancel_ground_brush)
        self.render_dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.render_controls)
        self.render_dock.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, self.render_dock)
        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self.reset_layout_action)
        view_menu.addSeparator()
        guides = view_menu.addAction("Extend crosshair")
        guides.setCheckable(True)
        guides.toggled.connect(self.render_controls.full_crosshair.setChecked)
        self.render_controls.full_crosshair.toggled.connect(guides.setChecked)
        self._guide_action = guides
        view_menu.addAction(self.cube_views_action)
        for key in VIEW_LABELS:
            view_menu.addAction(self.docks[key].toggleViewAction())
        view_menu.addAction(self.orbit_dock.toggleViewAction())
        self.isometric_action = QAction("Isometric preview", self, objectName="topoIsometricPreview")
        self.isometric_action.setCheckable(True)
        self.isometric_action.setToolTip("Open a floating preview of the same cube from four isometric directions.")
        self.isometric_action.toggled.connect(self._toggle_isometric)
        view_menu.addAction(self.isometric_action)
        view_menu.addAction(self.render_dock.toggleViewAction())
        view_menu.addSeparator()
        self.refresh_cloud_action = QAction("Refresh cloud", self)
        self.refresh_cloud_action.setShortcut(QKeySequence("F5"))
        self.refresh_cloud_action.triggered.connect(self.refresh_cloud)
        self.refresh_cloud_action.setEnabled(False)
        view_menu.addAction(self.refresh_cloud_action)
        view_menu.addAction("Fit survey preview", self._fit_preview)
        view_menu.addAction("Center on candidate", self._center_on_candidate)
        self.profile_tools.add_menu(view_menu)
        view_menu.addSeparator()
        view_menu.addAction("Calibrated flight photos…", lambda: self.flight_tools and self.flight_tools.show_photos())
        view_menu.addAction("PIX4D verification…", lambda: self.flight_tools and self.flight_tools.verify())
        save_menu = view_menu.addMenu("Save plot PNG")
        for key, label in VIEW_LABELS.items():
            save_menu.addAction(f"{label}…", lambda _checked, view=key: self._save_png(view))

    def _toggle_isometric(self, visible):
        if not visible:
            if self.isometric_popup is not None:
                self.isometric_popup.hide()
            return
        if self.isometric_popup is None:
            from topo_isometric import TopoIsometricPopup

            self.isometric_popup = TopoIsometricPopup(self)
            self.isometric_popup.visibilityChanged.connect(self._isometric_visibility_changed)
        self.isometric_popup.show()
        self.isometric_popup.raise_()
        self.isometric_popup.activateWindow()

    def _isometric_visibility_changed(self, visible):
        with QSignalBlocker(self.isometric_action):
            self.isometric_action.setChecked(visible)
        if visible:
            self._update_isometric_overlays()
            frame = None if self._render_paused else self.orbit_view.frame
            self.isometric_popup.set_frame(frame, settings=self._read_settings())
            if frame is None:
                self._queue_render(keep_surface=True)
        else:
            self.isometric_popup.set_frame(None)

    def _update_isometric_overlays(self):
        if self.isometric_popup is None or not self.isometric_popup.isVisible():
            return
        view = self.isometric_popup.view
        view.candidate = self.orbit_view.candidate
        view.linework = self.plots["top"].linework
        view.survey_nodes = self.orbit_view.survey_nodes
        view.overlay_style = self.orbit_view.overlay_style
        view.update()

    def _reset_layout(self):
        if not self.restoreState(self._view_layout, TOPO_LAYOUT_STATE_VERSION):
            self.statusBar().showMessage("Could not restore the TOPO layout.", 4500)
            return
        for key in ("left", "front"):
            if self._slot_faces[key] != key:
                self._switch_face(key)
        with QSignalBlocker(self.cube_views_action):
            self.cube_views_action.setChecked(False)
        self.isometric_action.setChecked(False)
        self._size_default_views()
        self._queue_render()
        self.layoutReset.emit()
        self.statusBar().showMessage("Restored Left, Top, and Front views.", 4500)

    def _size_default_views(self):
        self.resizeDocks([self.docks[key] for key in MAIN_FACES], [1, 1, 1], Qt.Orientation.Horizontal)
        self._balance_face_rows()

    def _update_axis_labels(self, angle):
        self.axes.setItemText(self.axes.findData(0), "Cube X only" if angle else "Easting only")
        self.axes.setItemText(self.axes.findData(1), "Cube Y only" if angle else "Northing only")

    def _start_alignment(self, axis):
        if self.sample is None:
            self.statusBar().showMessage("Load a survey point before aligning the cube.")
            return
        self._alignment = (axis, None)
        self._cancel_alignment_action.setEnabled(True)
        self._update_shot_action()
        if self.use_main_map_alignment:
            message = self._alignment_prompt()
            self.statusBar().showMessage(message)
            self.mapAlignmentPrompt.emit(message)
            return
        self.docks["top"].show()
        self.docks["top"].raise_()
        self.plots["top"].setFocus()
        self.statusBar().showMessage(self._alignment_prompt())

    def _alignment_prompt(self):
        axis, first = self._alignment
        step = "first" if first is None else "second"
        location = "the main map’s Top view or the TOPO Top view" if self.use_main_map_alignment else "Top"
        return f"Align cube {axis} · Pick the {step} point in {location}. Esc cancels."

    def _cancel_alignment(self, *, announce=True, result=""):
        was_active = self._alignment is not None
        self._alignment = None
        self._cancel_alignment_action.setEnabled(False)
        self._update_shot_action()
        message = "Cube alignment cancelled." if announce else result
        if was_active:
            if message:
                self.statusBar().showMessage(message)
            if self.use_main_map_alignment:
                self.mapAlignmentEnded.emit(message)

    def _align_pick(self, key, pixel):
        if key != "top":
            self.statusBar().showMessage("Pick both alignment points in Top.")
            return
        plot = self.plots[key]
        if plot.unproject is None or plot.reference_xyz is None:
            self.statusBar().showMessage("Wait for the Top preview to finish before picking an alignment.")
            return
        snap = self.use_main_map_alignment or self.snap.isChecked()
        measured = plot.nearest(pixel) if snap and plot.nearest is not None else None
        if self.use_main_map_alignment and measured is None:
            self.statusBar().showMessage("Pick a visible cloud return in Top to align the cube.")
            return
        prior = self.candidate if self.candidate is not None else plot.reference_xyz
        self.align_to_observation(measured[0] if measured is not None else plot.unproject(pixel, prior))

    def align_to_observation(self, coordinate):
        if self._alignment is None:
            return ""
        xy = np.asarray(coordinate)[:2].copy()
        axis, first = self._alignment
        if first is None:
            self._alignment = (axis, xy)
            message = self._alignment_prompt()
        elif np.linalg.norm(xy - first) < 1e-9:
            message = "Pick a different second point in Top. Esc cancels."
        else:
            delta = xy - first
            angle = degrees(atan2(delta[1], delta[0])) - (90 if axis == "Y" else 0)
            angle = (angle + 180.) % 360. - 180.
            self.render_controls.rotation.setValue(angle)
            message = f"Cube {axis} aligned · Rotation {angle:.3f}°"
            self._cancel_alignment(announce=False, result=message)
            return message
        self.statusBar().showMessage(message)
        if self.use_main_map_alignment:
            self.mapAlignmentPrompt.emit(message)
        return message

    def set_standards(self, standards):
        changed = standards != self.standards
        if self._shot_popup is not None and changed:
            if standards is None:
                self._close_shot_popup()
            else:
                self._shot_popup.set_standards(standards)
                self._shot_popup.reset_selection()
        self.standards = standards
        self.codes_action.setEnabled(standards is not None and bool(standards.codes))
        if changed:
            code = self.orbit_code.text()
            self._set_orbit_point_role(code)
            if code == self.recent_code:
                self.orbit_point_only.setChecked(self._orbit_dual_code(code) and self.recent_point_only)
        self._update_shot_action()

    def set_keymap_context(self, layout, library, favorites, frequent):
        self._keymap_context = (layout, library, favorites, frequent)
        if self._shot_popup is not None:
            self._shot_popup.set_keymap(*self._keymap_context)

    def set_plan_imagery(self, images):
        """Provide visible project rasters as (label, QImage, XY corners) or named tile groups."""
        self.ortho_detail.set_overviews(images)

    def set_plan_sources(self, project, datasets):
        self.ortho_detail.set_sources(project, datasets)

    def set_point_budget(self, budget):
        control = self.render_controls.point_budget
        previous = control.budget()
        with QSignalBlocker(control):
            control.set_budget(budget)
        if previous != control.budget():
            self._queue_render()

    def _point_budget_changed(self, budget):
        self._queue_render()
        self.pointBudgetChanged.emit(budget)

    def set_elevation_band_m(self, meters):
        meters = float(meters)
        if not np.isfinite(meters) or not .000001 <= meters <= 1000.:
            raise ValueError("Elevation band size must be between 0.000001 and 1,000 meters.")
        if meters != self.render_controls.elevation_band_m:
            self.render_controls.set_elevation_band_m(meters)
            self._queue_render()

    def set_editing(self, editing, *, point_number=None, line_controls=False, feature_codes=False):
        self.editing = bool(editing)
        self._point_edit_number = point_number if self.editing else None
        self.point_line_controls_action.setVisible(self._point_edit_number is not None and line_controls)
        self.point_feature_code_action.setVisible(self._point_edit_number is not None and feature_codes)
        self._update_edit_label()

    def _update_edit_label(self):
        if self.editing:
            self._close_shot_popup()
        edit_label = "Apply point edit" if self._point_edit_number is not None else "Apply vertex edit"
        self.record_action.setText(self._geometry_pick or ("Use cloud point" if self._cloud_match else
                                   edit_label if self.editing else "Record shot…"))
        self._update_shot_action()
        if self.editing or self._cloud_match or self.geometry_pick_active:
            self.ground_brush.cancel(rerender=False)

    def set_cloud_match_mode(self, enabled):
        self._cloud_match = bool(enabled)
        if enabled:
            self._close_shot_popup()
        self._update_edit_label()

    @property
    def geometry_pick_active(self):
        return self._geometry_pick is not None

    def set_geometry_pick_mode(self, label):
        self._geometry_pick = label
        if label is not None:
            self._close_shot_popup()
        self._update_edit_label()

    def set_geometry_cancel_enabled(self, enabled):
        self._cancel_geometry_action.setEnabled(enabled)

    def _plot_context(self, view, pixel, position):
        if self.ground_brush.active:
            return True
        if self.profile_tools.active:
            if view == "top":
                self.profile_tools.finish()
            return True
        if pixel is None or self.cad_controller is None or (view == "orbit" and self.orbit_view.frame is None):
            menu = QMenu(self)
            self.add_low_pick_context_action(menu, view)
            if view in self.plots and not self.plots[view].image.isNull():
                menu.addAction("Save plot PNG…", lambda: self._save_png(view))
            menu.exec(position)
            return True
        self.cad_controller.viewport_menu(pixel, position, view, self)
        return True

    def add_low_pick_context_action(self, menu, view):
        panel = self.plots.get(view, self.orbit_view)
        if view == "isometric" and self.isometric_popup is not None:
            panel = self.isometric_popup.view
        menu.addAction("Green average line settings…", lambda: self.render_controls.open_low_pick_settings(panel))

    def _orbit_cad_pick(self, pixel):
        return (not self.ground_brush.active and self.cad_controller is not None
                and not self._cloud_match and self._alignment is None and
                self.orbit_view.frame is not None and self.cad_controller.plot_pick("orbit", pixel, self))

    def _edit_codes(self):
        if self.standards is None:
            return
        box = _CodeSettings(self, self.standards)
        if box.exec() == QDialog.DialogCode.Accepted:
            self.set_standards(box.result_standards)
            self.codesChanged.emit(self.standards.to_dict())

    def _add_record_shortcuts(self, widget):
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), widget)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(self.quick_record)

    def quick_record(self):
        if self.ground_brush.active:
            return True
        if self.profile_tools.active:
            return self.profile_tools.finish()
        if not self.isVisible() or not self.record_action.isEnabled():
            return False
        if not (self._pending_record or self.editing or self._cloud_match or self.geometry_pick_active):
            return False
        if self._alignment is not None:
            self.accept_shot(compact=True)
        elif self._shot_popup is not None and self._shot_popup.isVisible():
            self._shot_popup.confirm_shot()
        elif self.orbit_dock.isVisible() and self.orbit_record.isEnabled():
            self._record_orbit_shot()
        else:
            self.accept_shot(compact=True)
        return True

    @property
    def candidate_record_pending(self):
        return self._pending_record

    @property
    def keyboard_shot_ready(self):
        return (self._pending_record and self.candidate is not None and self.standards is not None
                and not (self.editing or self._cloud_match or self.geometry_pick_active or self._alignment is not None
                         or self.ground_brush.active or self.profile_tools.active))

    @property
    def active_figures(self):
        return self._active_figures

    def abandon_candidate(self):
        self._close_shot_popup()
        self.initial_pick = None
        self._cancel_low_pick(clear=True)
        self.set_candidate(None, refresh=False)
        if self.flight_tools is not None:
            self.flight_tools.set_candidate(None)
        self.candidateChanged.emit(None)
        self.statusBar().showMessage("Shot abandoned. Pick the next point in the main view.", 4500)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.keyboard_shot_ready:
            self.abandonShotRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and self.keyboard_shot_ready:
            if event.key() == Qt.Key.Key_Escape:
                self.abandonShotRequested.emit()
                return True
            modifiers = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier
            if self.forward_command_text and event.text().isprintable() and not (event.modifiers() & modifiers):
                return self.forward_command_text(event.text())
        return super().eventFilter(watched, event)

    def set_candidate_record_pending(self, pending):
        self._pending_record = bool(pending) and self.candidate is not None
        self._update_shot_action()

    def _record_orbit_shot(self):
        self.orbit_point_number.interpretText()
        if not self.orbit_point_number.value():
            self.orbit_point_number.setFocus()
            self.statusBar().showMessage("Enter a point number to record this shot.", 4500)
            return
        if not self.orbit_code.text().strip():
            self.orbit_code.setFocus()
            self.statusBar().showMessage("Enter a survey code to record this shot.", 4500)
            return
        popup = self._ensure_shot_popup()
        self._copy_orbit_shot_fields(popup)
        self._sync_shot_popup()
        popup.confirm_shot()
        if self._pending_record and popup.status.text():
            self.statusBar().showMessage(popup.status.text(), 4500)

    def _copy_orbit_shot_fields(self, popup):
        popup.point_number.setValue(self.orbit_point_number.value())
        popup.set_code(self.orbit_code.text(), point_only=self.orbit_point_only.isChecked())

    def _ensure_shot_popup(self):
        if self._shot_popup is None:
            popup = self._shot_popup = ShotCodesPopup(self, self.standards, recent_code=self.recent_code,
                                                      recent_point_only=self.recent_point_only)
            popup.shotRequested.connect(self._record_coded_shot)
            popup.rejected.connect(self._cancel_low_pick_popup_record)
            popup.endFigureRequested.connect(self.endFigureRequested.emit)
            popup.importRequested.connect(self.keymapImportRequested.emit)
            popup.helpRequested.connect(self.referenceHelpRequested.emit)
            popup.favoriteChanged.connect(self.codeFavoriteChanged.emit)
            popup.remarkRequested.connect(self.codeRemarkRequested.emit)
            if self._keymap_context:
                popup.set_keymap(*self._keymap_context)
            popup.set_active_figures(self._active_figures, self._used_figures)
            popup.set_multiple_codes_allowed(self._multiple_codes_allowed)
            popup.set_point_number(self._next_point_number)
        return self._shot_popup

    def accept_shot(self, *, compact=False):
        if self._alignment is not None:
            self.statusBar().showMessage(self._alignment_prompt())
            return
        if self.candidate is None:
            return
        if self._geometry_pick:
            self.geometryPointAccepted.emit(self.candidate.tolist())
            return
        if self._cloud_match:
            self.cloudMatchAccepted.emit(self.candidate.tolist())
            return
        position = {"xyz": self.candidate.tolist(), "provenance": dict(self.candidate_provenance)}
        if self.editing:
            self.shotAccepted.emit(position)
            return
        if self.standards is None or not self.standards.codes:
            return
        popup = self._ensure_shot_popup()
        if self.orbit_record.isVisible() and self.orbit_record.isEnabled() and not popup.isVisible():
            self.orbit_point_number.interpretText()
            self._copy_orbit_shot_fields(popup)
        if compact:
            suggested = self.suggested_shot_code() if self.suggested_shot_code is not None else None
            popup.set_suggested_code(suggested, prefer_recent=self._multiple_codes_allowed)
        popup.set_compact(compact)
        self._sync_shot_popup()
        popup.show()
        popup.raise_()
        popup.activateWindow()

    def _sync_shot_popup(self):
        if self._shot_popup is not None:
            self._shot_popup.set_position(self.candidate, self._units)

    def set_next_point_number(self, number):
        if number != self._next_point_number:
            self._next_point_number = number
            self.orbit_point_number.setValue(number or 0)
            if self._shot_popup is not None:
                self._shot_popup.set_point_number(number)

    def _close_shot_popup(self):
        if self._shot_popup is not None and self._shot_popup.isVisible():
            self._shot_popup.reject()

    def stage_open_figure(self, code):
        if code not in self._active_figures or self.candidate is None:
            return
        self._pending_record = True
        self.orbit_code.setText(code)
        self.orbit_point_only.setChecked(False)
        self._update_shot_action()
        if not self.orbit_dock.isVisible() or (self._shot_popup is not None and self._shot_popup.isVisible()):
            popup = self._ensure_shot_popup()
            popup.select_active_figure(code)
            if not popup.isVisible():
                self.accept_shot(compact=True)
        else:
            self.orbit_view.setFocus()
        self.statusBar().showMessage(f"Continue {code} · Adjust the point if needed, then press Enter to record.", 4500)

    def set_active_figures(self, codes, used_codes=()):
        state = tuple(codes), tuple(used_codes)
        if state != (self._active_figures, self._used_figures):
            self._active_figures, self._used_figures = state
            if self._shot_popup is not None:
                self._shot_popup.set_active_figures(*state)

    def set_multiple_codes_allowed(self, allowed):
        if self._multiple_codes_allowed != bool(allowed):
            self._multiple_codes_allowed = bool(allowed)
            self._set_orbit_code()
        if self._shot_popup is not None:
            self._shot_popup.set_multiple_codes_allowed(allowed)

    def record_keyboard_shot(self, assignments, description):
        self._record_coded_shot(assignments, description, keyboard_input=True)

    def _record_coded_shot(self, assignments, description, *, keyboard_input=False):
        if self.candidate is not None and not self.editing:
            shot = {"assignments": assignments, "description": description}
            if keyboard_input:
                self.orbit_point_number.interpretText()
                number = self.orbit_point_number.value()
                if number and number != self._next_point_number:
                    shot["point_number"] = number
                shot["keyboard_input"] = True
            elif self._shot_popup is not None:
                if self._shot_popup.use_as_control.isChecked():
                    shot["use_as_control"] = True
                if (number := self._shot_popup.point_number_override()) is not None:
                    shot["point_number"] = number
            if self._low_pick_pending and self._low_pick_apply:
                self._low_pick_record = shot
                self.show_shot_status("Estimating elevation before recording. Esc abandons the shot.")
            else:
                self._emit_coded_shot(shot)

    def _emit_coded_shot(self, shot):
        self.shotAccepted.emit({**shot, "xyz": self.candidate.tolist(), "provenance": dict(self.candidate_provenance)})

    def _cancel_low_pick_popup_record(self):
        if self._low_pick_record is not None and not self._low_pick_record.get("keyboard_input"):
            self._low_pick_record = None

    def _record_after_low_pick(self):
        shot, self._low_pick_record = self._low_pick_record, None
        if shot is not None and self._pending_record and self.candidate is not None:
            self._emit_coded_shot(shot)

    def shot_committed(self, *, recent=None):
        self._pending_record = False
        if recent is not None:
            self.recent_code, self.recent_point_only = recent.code, recent.point_only
            if self._shot_popup is not None:
                self._shot_popup.recent_code = self.recent_code
                self._shot_popup.recent_point_only = self.recent_point_only
                if self._shot_popup.isVisible():
                    self._shot_popup.reject()
                else:
                    self._shot_popup.reset_selection()
        elif self._shot_popup is not None:
            self._shot_popup.shot_committed()
            self.recent_code = self._shot_popup.recent_code
            self.recent_point_only = self._shot_popup.recent_point_only
        self.orbit_point_number.setValue(self._next_point_number or 0)
        self._set_orbit_code()
        self._update_shot_action()
        return self.recent_code

    def shot_rejected(self, message):
        if self._shot_popup is not None:
            self._shot_popup.shot_rejected(message)

    def show_shot_status(self, message):
        self.statusBar().showMessage(message, 4500)
        if self._shot_popup is not None:
            self._shot_popup.status.setText(message)

    def _update_shot_action(self):
        has_codes = self.standards is not None and bool(self.standards.codes)
        special = self.editing or self._cloud_match or self.geometry_pick_active
        self.record_action.setEnabled(self.candidate is not None and (special or has_codes))
        can_record = self.candidate is not None and self._pending_record and has_codes and not special and self._alignment is None
        for widget in (self.orbit_point_number, self.orbit_code, self.orbit_point_only, self.orbit_record):
            widget.setEnabled(can_record)
        self._cancel_point_edit_action.setEnabled(self._point_edit_number is not None and self._alignment is None
                                                 and not (self._cloud_match or self.geometry_pick_active))

    def _set_orbit_code(self):
        recent = self.recent_code if self._multiple_codes_allowed else ""
        suggested = self.suggested_shot_code() if not recent and self.suggested_shot_code is not None else ""
        self.orbit_code.setText(recent or suggested or "")
        self._set_orbit_point_role(self.orbit_code.text())
        if recent:
            self.orbit_point_only.setChecked(self._orbit_dual_code(recent) and self.recent_point_only)

    def select_map_shot_code(self, code):
        """Apply the code chosen explicitly in the main CAD view."""
        self.orbit_code.setText(code)
        if self._shot_popup is not None and self._shot_popup.isVisible():
            self._shot_popup.set_code(code)

    def _update_temporary_mesh_controls(self):
        self.render_controls.set_temporary_mesh_controls(light=self.ground_brush.active, double=False)
        self._update_mesh_refresh()

    def _show_low_pick_profiles(self, *_):
        controls = self.render_controls
        visible = self._low_pick_seed is not None and controls.refine_pick.isChecked() and controls.low_pick_profile.isChecked()
        for plot in self.plots.values():
            plot.set_low_pick_paths(plot.frame.low_pick_paths if visible and plot.frame is not None else ())
            plot.set_low_pick_transparency(controls.low_pick_transparency.value())

    def _low_pick_settings_changed(self):
        self._queue_low_pick()
        self._show_low_pick_profiles()
        self._queue_render(keep_surface=True)

    def _cancel_low_pick(self, *, clear=False):
        self._low_pick_pending = False
        self._low_pick_timer.stop()
        if self._low_pick_job is not None:
            self._low_pick_job.cancelled.set()
        if clear:
            self._low_pick_seed = None
            self._low_pick_radii = None
            self._low_pick_record = None
            self._low_pick_origin = {}
            self._low_pick_apply = False
            self._low_pick_fit = None
            self._low_pick_notice = ""
            self._show_low_pick_profiles()

    def _queue_low_pick(self):
        if self._low_pick_seed is None or not self._low_pick_apply or not self._pending_record:
            return
        controls = self.render_controls
        radii = controls.low_pick_settings_m()[0] if controls.refine_pick.isChecked() else None
        if radii == self._low_pick_radii:
            return
        self._low_pick_radii = radii
        self._cancel_low_pick()
        self._low_pick_fit = None
        self._low_pick_notice = ""
        if radii is None:
            self._install_low_pick_candidate(self._low_pick_seed, self._low_pick_origin)
            self._record_after_low_pick()
            if self._needs_render and not self.render_timer.isActive():
                self.render_timer.start()
        elif not self._render_paused:
            self._low_pick_pending = True
            self._low_pick_timer.start()

    def _start_low_pick(self):
        if not self._low_pick_pending or self._low_pick_job is not None:
            return
        job = self._low_pick_job = _LowPickJob(self.sample, self._low_pick_seed, self._low_pick_radii)
        job.signals.finished.connect(self._finish_low_pick)
        self.set_preview_busy("low pick", True)
        self.statusBar().showMessage("Estimating elevation from local returns…")
        QThreadPool.globalInstance().start(job)

    def _install_low_pick_candidate(self, xyz, provenance):
        old = self.candidate
        if old is None:
            return
        shift = xyz - old
        self.set_candidate(xyz, provenance=provenance, refresh=False)
        if self._initial_center is not None:
            self._initial_center = xyz.copy()
        if np.any(shift):
            if self._view_center is not None:
                self._view_center += shift
            if self.flight_tools is not None:
                self.flight_tools.set_candidate(xyz)
            self.candidateChanged.emit(xyz.tolist())
            self._queue_render(keep_surface=True)

    @Slot(object, object, str)
    def _finish_low_pick(self, job, fit, error):
        if self._low_pick_job is not job:
            return
        self._low_pick_job = None
        self.set_preview_busy("low pick", False)
        if job.cancelled.is_set():
            if not self._low_pick_timer.isActive():
                self._start_low_pick()
            return
        self._low_pick_pending = False
        self._low_pick_fit = fit
        if fit is None:
            self._low_pick_notice = "No local elevation estimate. Using the picked elevation."
            if error:
                self._low_pick_notice += f" {error}"
        else:
            self._low_pick_notice = f"Local low-elevation estimate · {fit.support_count:,} returns"
        if self._low_pick_apply and self._pending_record:
            provenance = self._low_pick_origin
            if fit is not None:
                provenance = {**provenance, "method": "TOPO local low-elevation estimate",
                              "low_pick": {"seed_xyz": job.seed.tolist(), "radii_m": list(job.radii),
                                           "fitted_xyz": fit.xyz.tolist(), "support_count": fit.support_count}}
            self._install_low_pick_candidate(job.seed if fit is None else fit.xyz, provenance)
        self.statusBar().showMessage(self._low_pick_notice, 4500)
        self._record_after_low_pick()
        if self._needs_render and not self.render_timer.isActive():
            self.render_timer.start()

    def _orbit_dual_code(self, code):
        if self.standards is None or not self._multiple_codes_allowed or not code.strip():
            return False
        try:
            definition = self.standards.code_for(code)
            return definition.geometry != "point" and definition.also_point
        except ValueError:
            return False

    def _set_orbit_point_role(self, code):
        dual = self._orbit_dual_code(code)
        self.orbit_point_only.setVisible(dual)
        self.orbit_point_only.setChecked(dual and code.strip().upper() in self.standards.codes)

    def preview_feature_suggestion(self, xyz, code, provenance, *, point_only=False):
        """Fill a candidate and code for review without committing a survey shot."""
        if self.editing or self._cloud_match or self.geometry_pick_active or self._alignment is not None or not self._multiple_codes_allowed:
            return False
        popup = self._ensure_shot_popup()
        if popup.pending:
            return False
        self.set_initial_pick(xyz, provenance)
        self.set_candidate(xyz, provenance=provenance)
        self.set_candidate_record_pending(True)
        popup.set_code(code, point_only=point_only)
        self.orbit_code.setText(code)
        self.orbit_point_only.setChecked(self._orbit_dual_code(code) and point_only)
        self.candidateChanged.emit(self.candidate.tolist())
        self.show()
        self.raise_()
        self.statusBar().showMessage(f"Review suggested {code} · Adjust the point or change the code before recording.")
        return True

    def set_initial_pick(self, xyz, provenance, *, camera=None):
        if not self.learning_capture_enabled():
            self.initial_pick = None
            return
        from training_capture import point_context

        self.initial_pick = point_context(xyz, provenance, camera=camera)
        if self.initial_pick is not None:
            self.initial_pick.update(plot_zoom_scale=self._plot_scale, rotation_deg=self.render_controls.rotation.value())

    def learning_view_context(self):
        from training_capture import camera_context

        imagery = self.plan_imagery
        frames = {}
        for face, item in self.render_results.items():
            frames[face] = dict(center=item.reference_xyz.tolist(), rotation_deg=item.rotation_deg,
                                cube_width_m=float(item.stats["cube_width_m"]), mode=item.stats["mode"],
                                density_range=[int(item.stats.get("density_min", 0)), int(item.stats["density_max"])],
                                measured_points=int(item.stats["clip_points"]), sampled_points=int(item.stats["sampled"]),
                                meters_per_pixel=float(item.stats["meters_per_pixel"]), raster_px=list(item.pixels.shape[:2][::-1]))
        extended, crosshair_width, linework_width = self.orbit_view.overlay_style
        splat_faces = sorted(key for key in self._visible_faces if not self.plots[key].splat_image.isNull())
        return dict(render_settings=self._read_settings(), shown_frames=frames, gaussian_preview_faces=splat_faces,
                    render_pending=bool(self._active_job is not None or self._needs_render),
                    visible_faces=sorted(self._visible_faces), plot_zoom_scale=self._plot_scale,
                    plot_center=self._view_center.tolist() if self._view_center is not None else None,
                    orbit_view_visible=self.orbit_dock.isVisible(), orbit=camera_context(self.orbit_view, coordinate_space="cube meters"),
                    crosshair=dict(extended=extended, width_px=crosshair_width, linework_width_px=linework_width,
                                   locked_axis=self.axes.currentData(), snap_clicks=self.snap.isChecked()),
                    ortho=dict(enabled=imagery.enabled.isChecked(), available=imagery.source.currentIndex() >= 0,
                               visible="top" in self._visible_faces and imagery.overlays() is not None,
                               selected_target=self.render_targets.selection()[1],
                               source_ids=[item.id for item in self.ortho_detail.sources],
                               transparency_percent=imagery.transparency.value(), swipe=list(imagery.swipe.visible_range),
                               image_detail="native tile" if isinstance(self.ortho_detail.applied, tuple) else "overview"))

    def set_survey(self, preview, candidate=None, linework=None, *, units="", vertical_units=None, provenance=None,
                   refine_pick=False):
        """Replace the survey sample serving the linked views and queue a render."""
        self._cancel_low_pick(clear=True)
        same_source = preview is not None and self.sample is preview
        if self.ground_brush.active:
            self.ground_brush.cancel(rerender=False)
        retain_frames = False
        if same_source and self.render_results and self._clip_bounds is not None and candidate is not None:
            first = next(iter(self.render_results.values()))
            xyz = first.to_local(candidate) if first.rotation_deg else np.asarray(candidate)
            low, high = self._clip_bounds
            retain_frames = bool(((xyz >= low) & (xyz <= high)).all())
        self.sample = preview
        if not same_source:
            self._reload_cloud = False
            self._surface_cache = SurfaceCache()
            self.profile_tools.install(None)
        self.refresh_cloud_action.setEnabled(preview is not None and not self._render_paused)
        self._cancel_alignment(announce=False)
        self._plot_scale = 1.0
        self.set_initial_pick(candidate, provenance)
        if not retain_frames:
            self._clip_bounds = None
        self._units = (units, units if vertical_units is None else vertical_units)
        horizontal, vertical = self._units
        for axis, unit, label in zip(("E", "N", "Z"), (horizontal, horizontal, vertical), self.coordinate_labels, strict=True):
            label.setText(f"{axis} ({unit})" if unit else axis)
        self.set_candidate(candidate, provenance=provenance, refresh=False)
        if self.flight_tools is not None:
            self.flight_tools.set_candidate(self.candidate, new_point=True)
        self._pending_record = self.candidate is not None
        self._update_shot_action()
        self._initial_center = self.candidate.copy() if self.candidate is not None else None
        self._view_center = self._initial_center
        if linework is not None:
            self.set_linework(linework)
        self._revision += 1
        self._needs_render = False
        self.render_timer.stop()
        if self._active_job and (not same_source or self.sample is None or not self._can_finish_surface()):
            self._active_job.cancelled.set()
        if not retain_frames:
            self.render_results = {}
            self.point_budget_status.clear()
            self.orbit_view.set_frame(None)
            if self.isometric_popup is not None and self.isometric_popup.isVisible():
                self.isometric_popup.set_frame(None)
            self.orbit_status.setText("Middle-drag to orbit · Click a point to snap")
            for key, plot in self.plots.items():
                plot.set_frame(QImage())
                self.stats[key].clear()
        modes = preview.available_modes if preview is not None else {"density"}
        self.render_controls.set_available(modes)
        self._update_mesh_refresh()
        self.render_controls.set_units(float(preview.factors[0]) if preview is not None else 1.0, horizontal or "m")
        self.render_controls.set_vertical_units(float(preview.factors[2]) if preview is not None else 1.0, vertical or "m")
        if refine_pick and preview is not None and self.candidate is not None:
            self._low_pick_seed = self.candidate.copy()
            self._low_pick_origin = dict(provenance or {})
            self._low_pick_apply = True
            self._queue_low_pick()
        self.ground_brush_action.setEnabled(preview is not None and not self._render_paused)
        self._update_mesh_refresh()
        if preview is None:
            self.statusBar().showMessage("Select a location in the CAD view to load a TOPO LAS preview.")
        else:
            self._queue_render(keep_surface=same_source)

    def set_linework(self, lines):
        overlays = []
        for line in lines:
            vertices = np.asarray(getattr(line, "xyz", line), dtype=float)
            if vertices.ndim == 2 and vertices.shape[1] == 3 and len(vertices) >= 2 and np.isfinite(vertices).all():
                code = getattr(line, "draft_code", "")
                style = self.standards.code_for(code) if self.standards is not None and code else None
                color = draft_color(self.standards, code) if style is not None else QColor("#efce73")
                adaptive = style is not None and style.color == 7 and style.true_color is None
                overlays.append((vertices, color, adaptive))
        self.linework = tuple(overlays)
        self._linework_bounds = np.array([(vertices.min(axis=0), vertices.max(axis=0))
                                          for vertices, _, _ in self.linework]).reshape(-1, 2, 3)
        self._apply_linework_clip()

    def set_profile_constraints(self, paths):
        valid = tuple(np.asarray(path, dtype=float) for path in paths)
        if (len(valid) == len(self._profile_constraints)
                and all(np.array_equal(current, prior) for current, prior in zip(valid, self._profile_constraints))):
            return
        self._profile_constraints = valid
        self._profile_constraint_revision += 1
        controls = self.render_controls
        if (controls.mode.currentData() in {"hillshade", "slope"} or controls.main_surface.isChecked()
                or controls.temporary_contours):
            self._queue_render()

    def _apply_linework_clip(self):
        overlays, orbit_overlays = [], []
        first = next(iter(self.render_results.values()), None)
        white_background = first is not None and first.stats["mode"] == "density"
        rotated = first is not None and getattr(first, "rotation_deg", 0.) and self._clip_bounds is not None
        rows = range(len(self.linework))
        if self._clip_bounds is not None:
            low, high = self._clip_bounds
            if rotated:
                world = first.from_local(np.asarray(list(product(*zip(low, high)))))
                low, high = world.min(axis=0), world.max(axis=0)
            rows = np.flatnonzero(((self._linework_bounds[:, 0] <= high) & (self._linework_bounds[:, 1] >= low)).all(axis=1))
        for row in rows:
            vertices, color, adaptive = self.linework[row]
            segments = _clip_segments(first.to_local(vertices) if rotated else vertices, self._clip_bounds)
            if len(segments):
                if rotated:
                    segments = first.from_local(segments)
                overlays.append((segments, QColor("#101820") if white_background and adaptive else color))
                orbit_overlays.append((segments, color))
        clipped = tuple(overlays)
        for plot in self.plots.values():
            plot.linework = clipped
            plot.update()
        self.orbit_view.linework = tuple(orbit_overlays)
        self._clip_survey_shots(first, rotated)
        self.orbit_view.update()

    def set_survey_shots(self, points):
        self.survey_shots = tuple(points)
        first = next(iter(self.render_results.values()), None)
        self._clip_survey_shots(first, first is not None and bool(first.rotation_deg))

    def _clip_survey_shots(self, frame, rotated):
        points = ()
        if self.survey_shots and self._clip_bounds is not None:
            xyz = np.asarray([shot.xyz for shot in self.survey_shots])
            local = frame.to_local(xyz) if rotated and frame is not None else xyz
            low, high = self._clip_bounds
            points = tuple(shot for shot, inside in zip(self.survey_shots, ((local >= low) & (local <= high)).all(axis=1)) if inside)
        self.visible_survey_shots = points
        nodes = tuple(shot.xyz for shot in points)
        for plot in self.plots.values():
            plot.survey_nodes = nodes
            plot.update()
        self.orbit_view.survey_nodes = nodes
        self.orbit_view.update()
        self._update_isometric_overlays()

    def set_candidate(self, xyz, *, provenance=None, refresh=True):
        value = None if xyz is None else np.asarray(xyz, dtype=float).reshape(3).copy()
        if value is not None and not np.isfinite(value).all():
            raise ValueError("Enter finite easting, northing, and elevation coordinates.")
        moved = not np.array_equal(self.candidate, value)
        if moved and refresh:
            self._cancel_low_pick()
            self._low_pick_apply = False
            self._low_pick_record = None
            if (fit := self.candidate_provenance.get("low_pick")) is not None:
                provenance = {**(provenance or {}), "low_pick": fit}
        if moved:
            self._pending_record = value is not None
            if value is not None and not self.orbit_code.text().strip():
                self._set_orbit_code()
        self.candidate = value
        self.candidate_provenance = dict(provenance or {})
        if self.flight_tools is not None and moved and refresh:
            self.flight_tools.set_candidate(value)
        for index, control in enumerate(self.coordinate_controls):
            with QSignalBlocker(control):
                control.setEnabled(value is not None)
                control.setValue(value[index] if value is not None else 0)
                self._shown_coordinates[index] = control.value()
        for plot in self.plots.values():
            plot.candidate = value
            plot.update()
        self.orbit_view.candidate = value
        self.orbit_view.update()
        self._update_isometric_overlays()
        self._update_shot_action()
        self._sync_shot_popup()
        if refresh and moved and self.sample is not None:
            self._view_center = value.copy() if value is not None else self._initial_center
            self._queue_render(keep_surface=True)

    def _coordinate_edited(self, position):
        if self.candidate is None:
            return
        if self._alignment is not None:
            control = self.coordinate_controls[position]
            with QSignalBlocker(control):
                control.setValue(self._shown_coordinates[position])
            return
        value = self.coordinate_controls[position].value()
        if value == self._shown_coordinates[position]:
            return
        candidate = self.candidate.copy()
        candidate[position] = value
        self._change_candidate(candidate, {"method": "manual coordinate entry"})

    def _change_candidate(self, xyz, provenance):
        if self.candidate is not None and np.array_equal(self.candidate, xyz) and self.candidate_provenance == provenance:
            return
        if not self._pending_record:
            self.set_initial_pick(xyz, provenance)
        self.set_candidate(xyz, provenance=provenance)
        self.candidateChanged.emit(self.candidate.tolist())

    def _plot_edit(self, key, pixel, dragging):
        if self.ground_brush.active:
            return True
        if self.profile_tools.active:
            if key == "top" and not dragging:
                self.profile_tools.pick(pixel)
            return True
        if self._alignment is not None:
            if not dragging:
                self._align_pick(key, pixel)
            return
        if self.cad_controller is not None and not dragging and not self._cloud_match and self.cad_controller.plot_pick(key, pixel, self):
            return True
        plot = self.plots[key]
        unproject = plot.drag_unproject if dragging else plot.unproject
        if unproject is None:
            return
        axes = VIEW_AXES[key]
        selected_axis = self.axes.currentData()
        if selected_axis >= 0 and selected_axis not in axes:
            self.statusBar().showMessage(f"The locked axis is perpendicular to the {VIEW_LABELS[key]} view.")
            return
        previous = self.candidate if self.candidate is not None else plot.reference_xyz
        if previous is None:
            return
        frame = plot.drag_frame if dragging else plot.frame
        if not dragging and self.snap.isChecked() and plot.nearest is not None:
            nearest = plot.nearest(pixel)
            if nearest is None:
                self.statusBar().showMessage("No sampled point near the click. Drag or clear Snap clicks to place a candidate.")
                return
            observation, provenance = nearest
            indices = list(axes) if selected_axis < 0 else [selected_axis]
            target = _constrain_axes(frame, previous, observation, indices)
            provenance = {**provenance, "sample_xyz": observation.tolist()}
            if not np.array_equal(target, observation):
                provenance.update(method="axis-constrained placement", edited_axes=indices)
            self.statusBar().showMessage(f"Measured sample · E {observation[0]:,.3f}  N {observation[1]:,.3f}  Z {observation[2]:,.3f}")
        else:
            target = unproject(pixel, previous)
            provenance = {"method": "manual placement", "view": key}
            if selected_axis >= 0:
                target = _constrain_axes(frame, previous, target, [selected_axis])
                provenance.update(method="axis-constrained placement", edited_axes=[selected_axis])
        if frame is not None and getattr(frame, "rotation_deg", 0.):
            provenance["cube_rotation_deg"] = frame.rotation_deg
        if self.learning_capture_enabled():
            provenance["preview_pixel"] = np.asarray(pixel, dtype=float).tolist()
        self._change_candidate(target, provenance)
        return True

    def _plot_cursor(self, key, pixel):
        if self.ground_brush.active:
            return
        if self.profile_tools.active:
            if key == "top":
                self.profile_tools.cursor(pixel)
            return
        plot = self.plots[key]
        previous = self.candidate if self.candidate is not None else plot.reference_xyz
        if plot.unproject is None or previous is None or self._active_job is not None or self._alignment is not None:
            return
        xyz = plot.unproject(pixel, previous)
        axes = (0, 1, 2) if getattr(plot.frame, "rotation_deg", 0.) else VIEW_AXES[key]
        parts = [f"{('E', 'N', 'Z')[axis]} {xyz[axis]:,.3f}" for axis in axes]
        self.statusBar().showMessage(f"{VIEW_LABELS[key]} · {'   '.join(parts)}")

    def _orbit_pick(self, measured):
        if self.profile_tools.active or self.ground_brush.active:
            return
        if self._alignment is not None:
            self.statusBar().showMessage(self._alignment_prompt())
            return
        if measured is None:
            self.statusBar().showMessage("No visible point near the 3D click. Use an orthographic view to place the candidate between points.")
            return
        observation, provenance = measured
        provenance = {**provenance, "sample_xyz": observation.tolist()}
        target = observation.copy()
        selected_axis = self.axes.currentData()
        if selected_axis >= 0 and self.candidate is not None:
            frame = self.orbit_view.frame
            target = _constrain_axes(frame, self.candidate, observation, [selected_axis])
            provenance.update(method="axis-constrained placement", edited_axes=[selected_axis])
            if getattr(frame, "rotation_deg", 0.):
                provenance["cube_rotation_deg"] = frame.rotation_deg
        self._change_candidate(target, provenance)
        self.statusBar().showMessage(f"3D source point · E {observation[0]:,.3f}  N {observation[1]:,.3f}  Z {observation[2]:,.3f}")
        return True

    def _fit_preview(self):
        self._plot_scale = 1.0
        self._view_center = self.candidate.copy() if self.candidate is not None else self._initial_center
        self.orbit_view.fit_cube()
        self._queue_render(keep_surface=True)

    def _center_on_candidate(self):
        if self.candidate is not None:
            self._view_center = self.candidate.copy()
            self._queue_render(keep_surface=True)

    def _zoom(self, factor, focus=None):
        zoom = float(np.clip(self._plot_scale * factor, .035, 12.0))
        if focus is not None and self._view_center is not None:
            focus = np.asarray(focus, dtype=float)
            self._view_center = focus + (self._view_center - focus) * (zoom / self._plot_scale)
        self._plot_scale = zoom
        self._queue_render(keep_surface=True)

    def _save_png(self, key):
        plot = self.plots[key]
        if plot.image.isNull():
            self.statusBar().showMessage("Render this plot before saving its PNG.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save TOPO LAS plot", f"topo-{key}.png", "PNG image (*.png)")
        if path:
            target = Path(path)
            if target.suffix.casefold() != ".png":
                target = Path(f"{target}.png")
            if plot.save_png(target):
                self.statusBar().showMessage(f"Saved {target.name}")
            else:
                QMessageBox.warning(self, "Save TOPO LAS plot", f"Could not write {target.name}.")

    @staticmethod
    def _make_image(pixels):
        array = np.ascontiguousarray(pixels, dtype=np.uint8)
        height, width = array.shape[:2]
        if array.ndim == 2:
            format_ = QImage.Format.Format_Grayscale8
        elif array.shape[2] == 4:
            format_ = QImage.Format.Format_RGBA8888
        else:
            format_ = QImage.Format.Format_RGB888
        return QImage(array.data, width, height, array.strides[0], format_).copy()

    def _can_finish_surface(self):
        start = self._active_job.surface_center
        pick = self.candidate
        return (start is not None and pick is not None
                and np.linalg.norm((pick - start) * self.sample.factors) <= SURFACE_REFIT_DISTANCE_M + 1e-8)

    def _queue_render(self, *, keep_surface=False):
        if self.sample is None or self._render_paused:
            return
        self._revision += 1
        self._needs_render = True
        if self._active_job and (not keep_surface or not self._can_finish_surface()):
            self._active_job.cancelled.set()
        self.render_timer.start()

    def refresh_cloud(self):
        """Reread the current cube while preserving the candidate and the view."""
        if self.sample is not None and not self._render_paused:
            self._reload_cloud = True
            self._surface_cache = SurfaceCache()
            self._queue_render()

    def refresh_mesh(self):
        """Force a new surface fit at the current point and preserve navigation."""
        if self.render_controls.mesh_refresh.isEnabled():
            self._surface_cache = SurfaceCache()
            self._queue_render()

    def _update_mesh_refresh(self):
        controls = self.render_controls
        active = (controls.mode.currentData() in {"hillshade", "slope"} or controls.profile_lines.isChecked()
                  or controls.main_surface.isChecked() or controls.temporary_contours
                  or self.ground_brush.active)
        controls.mesh_refresh.setEnabled(active and self.sample is not None and not self._render_paused)

    def set_render_paused(self, paused):
        paused = bool(paused)
        if paused == self._render_paused:
            return
        self._render_paused = paused
        self.ground_brush_action.setEnabled(self.sample is not None and not paused)
        self._update_mesh_refresh()
        self.refresh_cloud_action.setEnabled(self.sample is not None and not paused)
        self.ortho_detail.set_paused(paused)
        if paused:
            self._cancel_low_pick(clear=True)
            self.ground_brush.cancel(rerender=False)
            self._revision += 1
            self._needs_render = False
            self.render_timer.stop()
            if self._active_job is not None:
                self._active_job.cancelled.set()
            self._close_shot_popup()
            self.profile_tools.install(None)
            if self.isometric_popup is not None and self.isometric_popup.isVisible():
                self.isometric_popup.set_frame(None)
        else:
            self._queue_render()

    def _read_settings(self):
        controls = self.render_controls
        return dict(mode=controls.mode.currentData(), density_min=controls.minimum.value(), density_max=controls.maximum.value(),
                    density_auto_max=controls.auto_maximum.isChecked(),
                    gamma=controls.gamma.value(), resampling=controls.resampling.currentData(),
                    oversampling=controls.oversampling.value(), azimuth=controls.azimuth.value(), altitude=controls.altitude.value(),
                    cube_width_m=controls.cube.value() * controls.factor, cell_size_m=controls.cell.value() * controls.factor,
                    z_factor=controls.z_factor.value(), multidirectional=controls.multidirectional.isChecked(),
                    point_size=controls.point_size.value(), point_budget=controls.point_budget.budget(),
                    elevation_band_m=controls.elevation_band_m, rotation_deg=controls.rotation.value(),
                    profile_lines=controls.profile_lines.isChecked(), main_surface=controls.main_surface.isChecked(),
                    mesh_transparency=controls.mesh_transparency.value(),
                    section_interval_m=controls.section_interval.value() * controls.factor,
                    section_thickness_m=controls.section_thickness.value() * controls.factor,
                    section_tolerance_m=controls.section_tolerance.value() * controls.factor,
                    section_double=controls.section_double.isChecked(),
                    section_preset=controls.section_preset.currentData(),
                    remove_profile_outliers=controls.remove_profile_outliers.isChecked(),
                    contours=controls.temporary_contours, contour_interval=controls.contour_interval.value())

    def _profile_visibility_changed(self, enabled):
        if not enabled:
            self.profile_tools.cancel()
        self._update_mesh_refresh()
        self._queue_render()

    def _update_contour_style(self):
        controls = self.render_controls
        plot = self.plots["top"]
        plot.contour_style = (controls.temporary_contours, controls.contour_interval.value(),
                              controls.contour_index.value(), controls.contour_labels.isChecked())
        plot.update()

    def _update_contour_visibility(self):
        self._update_contour_style()
        self._apply_project_contours()
        self._update_mesh_refresh()
        if self._project_contour_overlay is None:
            self._queue_render()

    def set_project_contours(self, paths=()):
        """Supply the selected project TIN contours independently of map visibility."""
        paths = tuple(path for path in paths if len(path) > 1)
        prior = self._project_contour_overlay
        if prior is None and not paths:
            return
        if prior is not None and len(prior.paths) == len(paths) and all(a is b for a, b in zip(prior.paths, paths)):
            return
        self._project_contour_overlay = ProjectContourOverlay(paths) if paths else None
        self._project_contour_clip = None
        self.render_controls.set_project_contours_available(bool(paths))
        self._update_contour_visibility()

    def _apply_project_contours(self):
        overlay = self._project_contour_overlay
        segments = None
        frame = next(iter(self.render_results.values()), None)
        if overlay is not None and self.render_controls.top_contours.isChecked() and frame is not None:
            key = (tuple(frame.reference_xyz), tuple(frame._source.factors), frame.rotation_deg,
                   frame.stats["cube_width_m"])
            if self._project_contour_clip is None or self._project_contour_clip[0] != key:
                self._project_contour_clip = key, overlay.clip(frame)
            segments = self._project_contour_clip[1]
        for plot in self.plots.values():
            plot.set_project_contours(segments)

    def _set_mesh_transparency(self, percent):
        transparency = percent / 100.
        for plot in self.plots.values():
            plot.mesh_transparency = transparency
            plot.update()
        if self.isometric_popup is not None and self.isometric_popup.isVisible():
            frame = self.isometric_popup.view.frame
            if frame is not None and frame.stats["mode"] in {"hillshade", "slope"}:
                self.isometric_popup.set_frame(frame, settings=self._read_settings())
        self.mainSurfaceOpacityChanged.emit(1. - transparency)

    def set_overlay_style(self, extended, crosshair_width, linework_width):
        controls = self.render_controls
        with QSignalBlocker(controls.full_crosshair), QSignalBlocker(controls.crosshair_width), QSignalBlocker(controls.linework_width):
            controls.full_crosshair.setChecked(extended)
            controls.crosshair_width.setValue(crosshair_width)
            controls.crosshair_width.setEnabled(extended)
            controls.linework_width.setValue(linework_width)
        with QSignalBlocker(self._guide_action):
            self._guide_action.setChecked(extended)
        self._update_overlay_style()

    def _update_overlay_style(self):
        controls = self.render_controls
        style = (controls.full_crosshair.isChecked(), controls.crosshair_width.value(), controls.linework_width.value())
        for view in (*self.plots.values(), self.orbit_view):
            view.overlay_style = style
            view.update()
        self._update_isometric_overlays()
        self.overlaySettingsChanged.emit(*style)

    def _start_render(self):
        if self._render_paused or self._active_job is not None or not self._needs_render or self.sample is None or not self.isVisible():
            return
        if self._low_pick_pending and self._low_pick_apply and self._pending_record:
            return
        settings = self._read_settings()
        settings["ground_brush"] = self.ground_brush.active
        self._needs_render = False
        if (settings["mode"] == "density" and not settings["density_auto_max"]
                and settings["density_min"] >= settings["density_max"]):
            self.statusBar().showMessage("Set the density maximum above the minimum.")
            return
        plots = {key: plot for key, plot in self.plots.items() if key in self._visible_faces}
        if not plots:
            if self.orbit_dock.isVisible():
                plots = {"top": self.orbit_view}
            elif self.isometric_popup is not None and self.isometric_popup.isVisible():
                plots = {"top": self.isometric_popup.view}
            else:
                return
            settings["contours"] = False
        # Fit a square of the same size into every face. Enlarged docks leave
        # margins so even capped raster images share the same screen scale.
        display_edge = max(2, min(min(plot.width(), plot.height()) for plot in plots.values()))
        raster_edge = min(display_edge, MAX_FACE_EDGE)
        self._render_scale = display_edge / raster_edge
        sizes = dict.fromkeys(plots, (raster_edge, raster_edge))

        fit_surface = (settings["mode"] in {"hillshade", "slope"} or settings["profile_lines"]
                       or settings["main_surface"] or settings["ground_brush"]
                       or (settings["contours"] and "top" in sizes))
        pick = self.candidate
        controls = self.render_controls
        if (pick is not None and self._low_pick_seed is not None and settings["mode"] == "density"
                and controls.refine_pick.isChecked() and controls.low_pick_profile.isChecked()):
            radii, span, swath = controls.low_pick_settings_m()
            settings["low_pick_profile"] = dict(anchor=pick.copy(), radii_m=radii, profile_width_m=span,
                                                 slice_width_m=swath, profile_mode=controls.low_pick_mode.currentData())
        surface_center = pick.copy() if fit_surface and pick is not None else None
        render = partial(render_views, self.sample, settings, sizes, center=self._view_center, scale=self._plot_scale,
                         surface_center=surface_center, surface_cache=self._surface_cache, breaklines=self._profile_constraints,
                         breakline_revision=self._profile_constraint_revision)
        splats = {key for key in self._visible_faces & plots.keys() if self.splat_boxes[key].isChecked()}
        overlay = None
        if splats:
            config = self.flight_tools.active_splat() if self._trained_splats and self.flight_tools is not None else None
            if config is not None:
                from pix4d_splats import render_splat_frames

                path, frame, manifest, alignment = config
                overlay = partial(render_splat_frames, path=path, keys=splats, coordinates=frame, manifest=manifest,
                                  alignment=alignment)
            else:
                from topo_splats import render_local_splat_frames

                overlay = partial(render_local_splat_frames, keys=splats)
        invalidate = self.sample.invalidate_cache if self._reload_cloud else None
        self._reload_cloud = False
        job = _RenderJob(self._revision, render, invalidate, overlay=overlay, surface_center=surface_center)
        self._active_job = job
        job.signals.baseReady.connect(self._base_frames_ready)
        job.signals.finished.connect(self._render_finished)
        self.statusBar().showMessage("Rendering the TOPO LAS views…")
        self.set_preview_busy(self, True)
        QThreadPool.globalInstance().start(job)

    def set_preview_busy(self, owner, busy):
        """Keep main-view background reads paused across overlapping preview jobs."""
        was_busy = bool(self._busy_previews)
        if busy:
            self._busy_previews.add(owner)
        else:
            self._busy_previews.discard(owner)
        if was_busy != bool(self._busy_previews):
            self.renderBusyChanged.emit(not was_busy)

    @Slot(int, object, float)
    def _base_frames_ready(self, revision, frames, elapsed):
        if revision == self._revision and self.isVisible():
            self._install_frames(frames, elapsed=elapsed)

    @Slot(int, object, str, float)
    def _render_finished(self, revision, frames, error, elapsed):
        job = self._active_job
        self._active_job = None
        self.set_preview_busy(self, False)
        if revision == self._revision and self.isVisible():
            if error:
                self.statusBar().showMessage(error)
            elif frames:
                if job is not None and job.overlay is not None:
                    self._install_splat_frames(frames)
                else:
                    self._install_frames(frames, elapsed=elapsed)
        if self._needs_render and not self.render_timer.isActive():
            self.render_timer.start()

    def _install_frames(self, frames, *, elapsed=None):
        self.render_results = frames
        first = frames.get("top", next(iter(frames.values())))
        self.profile_tools.install(first)
        radius_m = first.stats["cube_width_m"] / 2.
        if getattr(first, "rotation_deg", 0.):
            self._clip_bounds = (np.full(3, -radius_m), np.full(3, radius_m))
        else:
            radius = radius_m / self.sample.factors
            self._clip_bounds = (first.reference_xyz - radius, first.reference_xyz + radius)
        self.point_budget_status.setText(f"{first.stats['sampled']:,} / {first.stats['point_budget']:,} points")
        detail = f"{first.stats['clip_points']:,} measured returns in the cube"
        if elapsed is not None:
            detail += f"\nLast cloud render {elapsed:.2f} s"
        self.point_budget_status.setToolTip(detail)
        self._apply_linework_clip()
        self.orbit_view.set_frame(first, point_size=self.render_controls.point_size.value())
        if self.isometric_popup is not None and self.isometric_popup.isVisible():
            self.isometric_popup.set_frame(first, settings=self._read_settings())
        orbit_mode = POINT_STYLES[self.orbit_view.color_mode]
        self.orbit_status.setText(f"{orbit_mode} · {len(first.observations.xyz):,} points · Middle-drag to orbit")
        for key in self.plots.keys() - frames.keys():
            self.plots[key].set_frame(QImage())
            self.stats[key].clear()
        for key, result in frames.items():
            plot = self.plots[key]
            background = None if result.mesh_base_pixels is None else self._make_image(result.mesh_base_pixels)
            plot.set_frame(self._make_image(result.pixels), result.project, result.unproject, result.nearest, result.reference_xyz,
                           display_scale=self._render_scale, frame=result, mesh_background=background)
            info = result.stats
            density = f"Density {info.get('density_min', 0):,}–{info['density_max']:,}"
            count = f"{info['points']:,} pts"
            surface = result.terrain_surface
            if info["mode"] in {"hillshade", "slope"} and surface is not None:
                caption = f"{surface.triangle_count:,} triangles · {len(surface.paths):,} sections"
            elif info["mode"] == "density":
                caption = f"{density} · {count}"
            else:
                caption = f"{count} · {info['occupied_pixels']:,} pixels"
            self.stats[key].setText(caption)
            details = [density, RENDER_LABELS[info["mode"]]]
            if surface is not None:
                details.append(f"{surface.point_count:,} measured returns in the section slabs")
                if surface.removed_outliers is not None:
                    details.append(f"{surface.removed_outliers:,} isolated profile vertices removed")
                if surface.notice:
                    details.append(surface.notice)
            if info["mode"] == "slope":
                details.append("Downslope hue · North red · East lime · South cyan · West purple · Flat gray")
            contour = getattr(result, "contour_preview", None)
            if contour is not None:
                details.append(contour.notice or f"{len(contour.lines)} contour paths from {contour.model}")
            for field, value in info.items():
                if field == "meters_per_pixel":
                    details.extend((f"Meters per screen pixel {value / self._render_scale:,.4g}",
                                    f"Meters per raster pixel {value:,.4g}"))
                elif field not in {"density_min", "density_max", "mode"}:
                    number = f"{value:,}" if isinstance(value, (int, np.integer)) else f"{value:,.4g}"
                    details.append(f"{field.replace('_', ' ').capitalize()} {number}")
            self.stats[key].setToolTip("\n".join(details))
        self._apply_project_contours()
        self._show_low_pick_profiles()
        self.ortho_detail.set_frame(frames.get("top") if "top" in self._visible_faces else None)
        self.ground_brush.install(frames.get("top"))
        if self.ground_brush.active:
            return
        if self._alignment is not None:
            self.statusBar().showMessage(self._alignment_prompt())
        elif self._point_edit_number is not None:
            self.statusBar().showMessage(f"Adjust point {self._point_edit_number}, then choose Apply point edit. Esc cancels.")
        elif not len(first.observations.xyz) and any(self.splat_boxes[key].isChecked() for key in frames):
            self.statusBar().showMessage("No returns in this cube. Pick a location in the cloud or widen the cube.")
        elif first.terrain_surface is not None and first.terrain_surface.notice:
            self.statusBar().showMessage(first.terrain_surface.notice)
        elif self._low_pick_notice and self._pending_record:
            self.statusBar().showMessage(self._low_pick_notice)
        else:
            self.statusBar().showMessage("Click to snap or drag to adjust the candidate.")

    def _install_splat_frames(self, frames):
        self.render_results.update(frames)
        for key, result in frames.items():
            if self.splat_boxes[key].isChecked():
                splat = getattr(result, "splat_pixels", None)
                if splat is not None:
                    plot = self.plots[key]
                    plot.splat_image = self._make_image(splat)
                    plot.update()
                self.splat_boxes[key].setToolTip(getattr(result, "splat_error", None) or SPLAT_HINT)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_laid_out", False):
            self._laid_out = True
            self._size_default_views()
        self._queue_render()

    def closeEvent(self, event):
        self._cancel_low_pick(clear=True)
        if self.flight_tools is not None:
            self.flight_tools.close()
        if self.isometric_popup is not None:
            self.isometric_popup.close()
        self._revision += 1
        self._needs_render = False
        self.render_timer.stop()
        self.ortho_detail.set_paused(True)
        if self._active_job:
            self._active_job.cancelled.set()
        self._cancel_alignment(announce=False)
        self.ground_brush.cancel(rerender=False)
        if self._busy_previews:
            self._busy_previews.clear()
            self.renderBusyChanged.emit(False)
        self.profile_tools.install(None)
        self._close_shot_popup()
        super().closeEvent(event)
        self.closed.emit()
