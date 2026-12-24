"""Floating isometric views of the active TOPO LAS neighborhood."""

from dataclasses import replace
from threading import Event

from PySide6.QtCore import QObject, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from topo_orbit import TopoOrbitView
from topo_render import render_isometric_density
from topo_tin import render_isometric_tin


_CORNERS = (("Northeast", 45.), ("Southeast", 135.), ("Southwest", 225.), ("Northwest", 315.))
_RASTER_MODES = {"density", "hillshade", "slope"}
_MAX_RASTER_EDGE = 1200


class _RenderSignals(QObject):
    finished = Signal(int, object, str)


class _RenderJob(QRunnable):
    def __init__(self, revision, frame, camera, settings):
        super().__init__()
        self.revision = revision
        self.frame = frame
        self.camera = camera
        self.settings = settings
        self.cancelled = Event()
        self.signals = _RenderSignals()

    @Slot()
    def run(self):
        result, error = None, ""
        try:
            mode = self.settings["mode"]
            terrain = self.frame.terrain_surface
            mesh = mode in {"hillshade", "slope"} and terrain is not None and terrain.geometry is not None
            transparency = self.settings.get("mesh_transparency", 0) / 100 if mesh else 1.
            background, surface = None, None
            stats = None
            if transparency > 0:
                density_settings = (self.settings | {"cell_size_m": 0.}) if mode != "density" else self.settings
                background, stats = render_isometric_density(self.frame, self.camera, density_settings, self.cancelled.is_set)
            if mesh and transparency < 1:
                surface = render_isometric_tin(self.frame, self.camera, self.cancelled.is_set)
            result = background, surface, transparency, stats
        except Exception as problem:
            if not self.cancelled.is_set():
                error = str(problem)
        self.signals.finished.emit(self.revision, result, error)


class _IsometricView(TopoOrbitView):
    resized = Signal()

    def __init__(self):
        super().__init__()
        self.raster_mode = False
        self.raster = None
        self.render_status = ""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_cube()
        self.resized.emit()

    def paintEvent(self, event):
        if not self.raster_mode:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("white"))
        if self.raster is None:
            painter.setPen(QColor("#334554"))
            painter.drawText(self.rect().adjusted(12, 12, -12, -12),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.render_status)
        else:
            background, surface, transparency, _stats = self.raster
            target = QRectF(self.rect())
            if background is not None:
                painter.drawImage(target, background)
            if surface is not None:
                painter.setOpacity(1. - transparency)
                painter.drawImage(target, surface)
                painter.setOpacity(1.)
            self._paint_overlay(painter)
        painter.end()


class TopoIsometricPopup(QWidget):
    """Cycle through four orthographic cameras about the linked clip cube."""

    visibilityChanged = Signal(bool)

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Tool, objectName="topoIsometricWindow")
        self.workspace = parent
        self.setWindowTitle("TOPO LAS isometric views")
        self.resize(690, 510)
        self._corner = 0
        self._settings = {}
        self._images = {}
        self._job = None
        self._revision = 0
        self._timer = QTimer(self, singleShot=True, interval=65)
        self._timer.timeout.connect(self._start_render)
        self.caption = QLabel(objectName="topoIsometricDirection")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.view = _IsometricView()
        self.view.setObjectName("topoIsometricPlot")
        self.view.setAccessibleName("TOPO LAS isometric view")
        self.view.setToolTip("")
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.view.set_view("Isometric")
        self.view.resized.connect(self._invalidate_rasters)

        root = QVBoxLayout(self)
        root.addWidget(self.caption)
        row = QHBoxLayout()
        root.addLayout(row, 1)
        for delta, name, arrow, key, label in (
            (-1, "topoIsometricPrevious", Qt.ArrowType.LeftArrow, Qt.Key.Key_Left, "Previous isometric view"),
            (1, "topoIsometricNext", Qt.ArrowType.RightArrow, Qt.Key.Key_Right, "Next isometric view"),
        ):
            button = QToolButton(objectName=name)
            button.setArrowType(arrow)
            button.setAccessibleName(label)
            button.setToolTip(label)
            button.clicked.connect(lambda _checked=False, step=delta: self._step(step))
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda step=delta: self._step(step))
            row.addWidget(button)
        row.insertWidget(1, self.view, 1)
        self._update_direction()

    def contextMenuEvent(self, event):
        if self.view.rect().contains(self.view.mapFromGlobal(event.globalPos())):
            self.workspace._plot_context("isometric", None, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self.visibilityChanged.emit(True)
        self._queue_raster()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._invalidate_rasters()
        self.visibilityChanged.emit(False)

    def set_frame(self, frame, *, settings=None):
        current = dict(settings or {})
        mode = None if frame is None else frame.stats["mode"]
        current["mode"] = mode
        if self.view.frame is frame and self._settings == current:
            return
        self._settings = current
        self.view.raster_mode = mode in _RASTER_MODES
        self.view.set_frame(frame, point_size=current.get("point_size", 2))
        self._update_direction()
        self._invalidate_rasters()

    def _step(self, delta):
        self._corner = (self._corner + delta) % len(_CORNERS)
        self._update_direction()
        self._queue_raster()

    def _update_direction(self):
        name, bearing = _CORNERS[self._corner]
        self.caption.setText(f"{name} · {self._corner + 1} of {len(_CORNERS)}")
        rotation = self.view.frame.rotation_deg if self.view.frame is not None else 0.
        # The camera looks away from the corner bearing, measured in cube axes.
        self.view.heading = (bearing + 180. + rotation) % 360.
        self.view.update()

    def _invalidate_rasters(self):
        self._images.clear()
        self._queue_raster()

    def _queue_raster(self):
        self._revision += 1
        self._timer.stop()
        if self._job is not None:
            self._job.cancelled.set()
        self.view.raster = self._images.get(self._corner)
        if self._needs_render():
            self.view.render_status = "Rendering isometric view…"
            self._timer.start()
        self.view.update()

    def _needs_render(self):
        return self.isVisible() and self.view.raster_mode and self._corner not in self._images

    def _start_render(self):
        if self._job is not None or not self._needs_render():
            return
        self.view._fit_on_first_show()
        camera = self.view._cloud_camera()
        factor = min(1., _MAX_RASTER_EDGE / max(camera.size))
        if factor < 1:
            camera = replace(camera, size=tuple(round(edge * factor) for edge in camera.size), scale=camera.scale * factor)
        job = _RenderJob(self._revision, self.view.frame, camera, self._settings)
        job.signals.finished.connect(self._raster_ready)
        self._job = job
        self.workspace.set_preview_busy(self, True)
        QThreadPool.globalInstance().start(job)

    @Slot(int, object, str)
    def _raster_ready(self, revision, result, error):
        self._job = None
        self.workspace.set_preview_busy(self, False)
        if revision != self._revision:
            if self._needs_render() and not self._timer.isActive():
                self._timer.start()
            return
        if result is not None:
            background, surface, transparency, stats = result
            self.view.raster = raster = self._image(background), self._image(surface), transparency, stats
            self._images[self._corner] = raster
        else:
            self.view.render_status = error
        self.view.update()

    @staticmethod
    def _image(pixels):
        if pixels is None:
            return None
        height, width, channels = pixels.shape
        image_type = QImage.Format.Format_RGB888 if channels == 3 else QImage.Format.Format_RGBA8888
        return QImage(pixels.data, width, height, pixels.strides[0], image_type).copy()
