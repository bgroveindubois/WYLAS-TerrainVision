"""Orthophoto controls and georeferenced compositing for the TOPO LAS Top view."""

from math import ceil

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QTransform
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget


_DARK = QColor("#101d27")


class ImagerySwipe(QWidget):
    """Reveal the portion of the Top view between two independently movable grips."""

    changed = Signal()
    _MARGIN = 9
    _GAP = 18

    def __init__(self, parent=None):
        super().__init__(parent, objectName="topoImagerySwipe")
        self._values = [0, 100]
        self._active = 0
        self._drag_offset = None
        self.setFixedHeight(25)
        self.setMinimumWidth(85)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setAccessibleName("Orthophoto swipe")
        self.setToolTip("Drag either grip to reveal imagery between them. Bring the grips together to hide the image. "
                        "With keyboard focus, Up selects the left grip, Down selects the right, and Left or Right moves it.")

    @property
    def visible_range(self):
        return tuple(value / 100 for value in self._values)

    def _travel(self):
        return self.width() - 2 * self._MARGIN - self._GAP

    def _grip_position(self, index):
        # The grips retain this physical separation even at equal logical bounds.
        return self._MARGIN + index * self._GAP + self._travel() * self._values[index] / 100

    def _move_grip(self, value):
        low, high = self._values
        updated = min(high, max(0, value)) if self._active == 0 else max(low, min(100, value))
        if self._values[self._active] != updated:
            self._values[self._active] = updated
            self.changed.emit()
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = self.height() / 2
        palette = self.palette()
        pen = QPen(palette.mid().color(), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(self._MARGIN, y), QPointF(self.width() - self._MARGIN, y))
        left, right = self._grip_position(0), self._grip_position(1)
        if self._values[0] < self._values[1]:
            pen.setColor(palette.highlight().color())
            painter.setPen(pen)
            painter.drawLine(QPointF(left, y), QPointF(right, y))
        for index, x in enumerate((left, right)):
            active = self._active == index and (self.hasFocus() or self._drag_offset is not None)
            painter.setPen(QPen(palette.highlight().color() if active else palette.text().color(), 1.5))
            painter.setBrush(palette.button())
            painter.drawRoundedRect(QRectF(x - 5, y - 9, 10, 18), 2, 2)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        x = event.position().x()
        self._active = min(range(2), key=lambda index: abs(self._grip_position(index) - x))
        delta = x - self._grip_position(self._active)
        self._drag_offset = delta if abs(delta) <= 7 else 0
        self._drag(x)
        self.update()

    def _drag(self, x):
        position = x - self._drag_offset - self._MARGIN - self._active * self._GAP
        self._move_grip(round(100 * position / self._travel()))

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None:
            self._drag(event.position().x())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            self.update()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self._active = int(key == Qt.Key.Key_Down)
            self.update()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = 5 if key == Qt.Key.Key_Right else -5
            self._move_grip(self._values[self._active] + step)
        elif key in (Qt.Key.Key_Home, Qt.Key.Key_End):
            self._move_grip(100 if key == Qt.Key.Key_End else 0)
        else:
            super().keyPressEvent(event)


class PlanImageryControls(QWidget):
    """Manage a selectable image and live comparison controls beside the Top plot."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self._images = ()
        self.enabled = QCheckBox("Ortho", objectName="topoImageryEnabled")
        self.enabled.setChecked(True)
        self.enabled.setToolTip("Show georeferenced project imagery behind the Top preview.")
        self.source = QComboBox(objectName="topoImagerySource")
        self.source.setAccessibleName("Orthophoto source")
        self.source.setMinimumContentsLength(10)
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.transparency = QSpinBox(objectName="topoImageryTransparency")
        self.transparency.setRange(0, 100)
        self.transparency.setSuffix("%")
        self.transparency.setValue(80)
        self.transparency.setToolTip("Orthophoto transparency. At 80%, the image draws with 20% opacity.")
        self.swipe = ImagerySwipe()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 1, 2, 0)
        layout.setSpacing(0)
        row = QHBoxLayout()
        row.addWidget(self.enabled)
        row.addWidget(self.source, stretch=1)
        label = QLabel("Transparency")
        label.setBuddy(self.transparency)
        row.addWidget(label)
        row.addWidget(self.transparency)
        layout.addLayout(row)
        layout.addWidget(self.swipe)
        self.enabled.toggled.connect(self._enabled_changed)
        self.source.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.transparency.valueChanged.connect(lambda _: self.changed.emit())
        self.swipe.changed.connect(self.changed.emit)
        self.hide()

    def _enabled_changed(self, enabled):
        for widget in (self.source, self.transparency, self.swipe):
            widget.setEnabled(enabled)
        self.changed.emit()

    def set_images(self, images):
        label = self.source.currentText()
        groups = []
        for name, *parts in images:
            tiles = tuple((image, corners) for image, corners in (parts[0] if len(parts) == 1 else (parts,))
                          if not image.isNull())
            if tiles:
                groups.append((name, tiles))
        self._images = tuple(groups)
        with QSignalBlocker(self.source):
            self.source.clear()
            self.source.addItems([name for name, _ in self._images])
            index = self.source.findText(label)
            self.source.setCurrentIndex(index if index >= 0 else len(self._images) - 1)
        self.setVisible(bool(self._images))
        self.changed.emit()

    def overlay(self):
        overlay = self.overlays()
        if overlay is not None:
            tiles, opacity, interval = overlay
            image, corners = tiles[0]
            return image, corners, opacity, interval
        return None

    def overlays(self):
        left, right = self.swipe.visible_range
        index = self.source.currentIndex()
        if index < 0 or not self.enabled.isChecked() or self.transparency.value() == 100 or left == right:
            return None
        _, tiles = self._images[index]
        return tiles, 1 - self.transparency.value() / 100, (left, right)


def transparent_point_layer(image, point_mask):
    """Remove the dark empty-pixel background of hillshade and point color rasters."""
    layer = image.convertToFormat(QImage.Format.Format_RGBA8888)
    rgba = np.frombuffer(layer.bits(), dtype=np.uint8).reshape(layer.height(), layer.bytesPerLine())
    pixels = rgba[:, :layer.width() * 4].reshape(layer.height(), layer.width(), 4)
    if point_mask is None:
        background = np.array(_DARK.getRgb()[:3], dtype=np.uint8)
        point_mask = np.any(pixels[..., :3] != background, axis=2)
    pixels[~point_mask, 3] = 0
    return layer


def _draw_ortho_tile(painter, image, positions):
    origin, right, bottom = positions
    u, v = (right - origin) / image.width(), (bottom - origin) / image.height()
    transform = QTransform(*u, *v, *origin)
    if transform.isInvertible():
        painter.save()
        painter.setWorldTransform(transform, combine=True)
        painter.drawImage(QPointF(0, 0), image)
        painter.restore()


def paint_orthophoto(painter, target, tiles, opacity, interval, foreground, *, density):
    """Paint one clipped ortho or tile group beneath the cloud render in project XY."""
    left, right = interval
    clip = QRectF(target.x() + target.width() * left, target.y(), target.width() * (right - left), target.height())
    painter.save()
    painter.setClipRect(clip, Qt.ClipOperation.IntersectClip)
    painter.fillRect(clip, Qt.GlobalColor.white if density else _DARK)
    painter.save()
    painter.setOpacity(opacity)
    if len(tiles) == 1:
        _draw_ortho_tile(painter, *tiles[0])
    else:
        # Compose neighboring tiles first so overlapping pixels receive opacity only once.
        ratio = painter.device().devicePixelRatioF()
        mosaic = QImage(ceil(clip.width() * ratio), ceil(clip.height() * ratio), QImage.Format.Format_ARGB32_Premultiplied)
        mosaic.setDevicePixelRatio(ratio)
        mosaic.fill(Qt.GlobalColor.transparent)
        origin = np.array([clip.x(), clip.y()])
        with QPainter(mosaic) as staging:
            staging.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            for image, positions in tiles:
                _draw_ortho_tile(staging, image, positions - origin)
        painter.drawImage(clip.topLeft(), mosaic)
    painter.restore()
    if density:
        # White is neutral in Multiply, so all dark density detail stays visible over imagery.
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Multiply)
    painter.drawImage(target, foreground)
    painter.restore()
