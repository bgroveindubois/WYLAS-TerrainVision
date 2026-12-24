"""Read-only ortho placement checks for a calibrated flight."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPixmap, QTransform
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget)
from rasterio.windows import Window

from pix4d_ortho_alignment import estimate_ortho_shift, project_ortho_xy, read_ortho_pixels, read_ortho_placement
from project_data import UNIT_LABELS


ORTHO_INPUTS = "Ortho placement (*.tif *.tiff *.ecw *.tfw *.tifw *.tiffw *.eww *.ecww *.wld)"
IMAGE_INPUTS = "Orthophotos (*.tif *.tiff *.ecw)"
_UNIT_SYMBOLS = {"meter": "m", "foot": "ft", "us_survey_foot": "ft US"}


def _text(value):
    label = QLabel(value)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class OrthoShiftDialog(QDialog):
    def __init__(self, parent, frame, unit, initial=None):
        super().__init__(parent, objectName="pix4dOrthoShift")
        self.setWindowTitle("Compare before and after ortho placement")
        self.resize(690, 285)
        self.frame = frame
        self.unit = unit
        self.result_data = None
        initial = initial or {}
        root = QVBoxLayout(self)
        root.addWidget(_text("Choose the same ortho before and after its move. You can select raster headers "
                             "or companion world files. Applying the result sets an XY translation at factor 1."))
        form = QFormLayout()
        self.before = self._source_edit("Before / original", form, (initial.get("before") or {}).get("path"))
        self.after = self._source_edit("After / shifted", form, (initial.get("after") or {}).get("path"))
        root.addLayout(form)
        self.confirm = QCheckBox("I confirmed both files describe the same raster pixels before and after the shift.")
        self.grid = QCheckBox("Use the paired file’s grid or the project grid for any input without a CRS.")
        self.grid.setChecked(bool(initial.get("assume_project_crs")))
        root.addWidget(self.confirm)
        root.addWidget(self.grid)
        self.override_units = QCheckBox("Specify horizontal units for either file", objectName="pix4dOrthoOverrideUnits")
        root.addWidget(self.override_units)
        unit_fields = QWidget()
        unit_form = QFormLayout(unit_fields)
        self.before_unit = self._unit_edit("Before units", "before", initial, unit_form)
        self.after_unit = self._unit_edit("After units", "after", initial, unit_form)
        self.override_units.setChecked(any(combo.currentData() != "auto" for combo in (self.before_unit, self.after_unit)))
        unit_fields.setVisible(self.override_units.isChecked())
        self.override_units.toggled.connect(unit_fields.setVisible)
        root.addWidget(unit_fields)
        self.status = _text("")
        root.addWidget(self.status)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        compare = actions.addButton("Compare", QDialogButtonBox.ButtonRole.ActionRole)
        self.use = actions.addButton("Use XY translation", QDialogButtonBox.ButtonRole.AcceptRole)
        self.use.setEnabled(False)
        compare.clicked.connect(self._compare)
        self.use.clicked.connect(self.accept)
        actions.rejected.connect(self.reject)
        for field in (self.before, self.after):
            field.textChanged.connect(self._changed)
        self.confirm.toggled.connect(self._changed)
        self.grid.toggled.connect(self._changed)
        self.override_units.toggled.connect(self._changed)
        root.addWidget(actions)

    def _unit_edit(self, caption, side, initial, form):
        combo = QComboBox(objectName=f"pix4dOrthoUnit_{side}")
        combo.setToolTip("Interprets both the coordinate numbers and the pixel spacing in this file.")
        combo.addItem("Auto · raster header or project", "auto")
        for key in ("meter", "foot", "us_survey_foot"):
            combo.addItem(UNIT_LABELS[key], key)
        saved = (initial.get(side) or {}).get("unit_override", "auto")
        combo.setCurrentIndex(max(0, combo.findData(saved)))
        combo.currentIndexChanged.connect(self._changed)
        form.addRow(caption, combo)
        return combo

    def _source_edit(self, name, layout, value):
        group = QWidget()
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        field = QLineEdit(value or "")
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self._browse(name, field))
        row.addWidget(field, 1)
        row.addWidget(browse)
        layout.addRow(name, group)
        return field

    def _browse(self, name, field):
        source = field.text() or self.before.text() or self.after.text()
        path, _ = QFileDialog.getOpenFileName(self, name, str(Path(source).parent) if source else "", ORTHO_INPUTS)
        if path:
            field.setText(path)

    def _changed(self, *_):
        self.result_data = None
        self.use.setEnabled(False)
        self.status.clear()

    def _compare(self):
        self._changed()
        if not self.confirm.isChecked() or not (self.before.text().strip() and self.after.text().strip()):
            self.status.setText("Select both files and confirm that they show the same raster pixels.")
            return
        try:
            before_unit, after_unit = ((self.before_unit.currentData(), self.after_unit.currentData())
                                       if self.override_units.isChecked() else ("auto", "auto"))
            self.result_data = estimate_ortho_shift(self.before.text().strip(), self.after.text().strip(),
                                                   frame=self.frame, assume_project_crs=self.grid.isChecked(),
                                                   before_unit=before_unit, after_unit=after_unit)
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        east, north = self.result_data["shift"]
        output_unit = self.result_data["output_horizontal_unit"]
        symbol = self.unit if self.frame is not None else _UNIT_SYMBOLS.get(output_unit, self.unit)
        readings = []
        for side in ("before", "after"):
            item = self.result_data[side]
            unit = item["horizontal_unit"]
            readings.append(f"{side.title()} {item['georeference']} · {UNIT_LABELS.get(unit, unit)}")
        self.status.setText(f"E {east:+.4f} · N {north:+.4f} {symbol}   |   "
                            f"Horizontal {self.result_data['horizontal']:.4f} {symbol}\n" + "   |   ".join(readings))
        self.use.setEnabled(True)


class OrthoSourcePointDialog(QDialog):
    """Temporarily display a pre-shift ortho and return one point on its original grid."""

    def __init__(self, parent, raster_path, frame, unit, *, assume_project_crs=False):
        super().__init__(parent, objectName="pix4dBeforeOrthoPoint")
        from pix4d_alignment_dialog import _PhotoView

        self.setWindowTitle("Pick XY on the before ortho")
        self.resize(840, 650)
        self.raster_path = Path(raster_path)
        self.placement = read_ortho_placement(raster_path)
        if self.placement.crs is None and not assume_project_crs:
            raise ValueError("The ortho has no CRS. Confirm that its coordinates already use the project grid and units.")
        self.frame = frame
        self.unit = unit
        self.result_data = None
        self.pixel = None
        self.detail = None
        root = QVBoxLayout(self)
        root.addWidget(_text("Click the landmark on this temporary before ortho. Read native detail for a closer pick. "
                             "Scroll to zoom or drag with the middle mouse button."))
        self.view = _PhotoView()
        root.addWidget(self.view, 1)
        rgba, (self.width_pixels, self.height_pixels) = read_ortho_pixels(raster_path)
        self.view._image = self.view.scene().addPixmap(_pixmap(rgba))
        self.view._image.setTransform(QTransform.fromScale(self.width_pixels / rgba.shape[1], self.height_pixels / rgba.shape[0]))
        self.view.setSceneRect(QRectF(0., 0., self.width_pixels, self.height_pixels))
        self.view.fit_photo()
        self.view.pixelPicked.connect(self._mark)
        self.status = _text("")
        root.addWidget(self.status)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.refine_button = actions.addButton("Read native detail", QDialogButtonBox.ButtonRole.ActionRole)
        self.refine_button.setEnabled(False)
        self.refine_button.clicked.connect(self._refine)
        overview = actions.addButton("Fit ortho", QDialogButtonBox.ButtonRole.ActionRole)
        overview.clicked.connect(self.view.fit_photo)
        self.use = actions.addButton("Use source XY", QDialogButtonBox.ButtonRole.AcceptRole)
        self.use.setEnabled(False)
        self.use.clicked.connect(self.accept)
        actions.rejected.connect(self.reject)
        root.addWidget(actions)

    def _mark(self, point):
        try:
            x, y = project_ortho_xy([self.placement.transform * point], self.placement.crs, self.frame)[0]
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.pixel = list(point)
        self.view.set_crosshair(point)
        self.view._crosshair.setZValue(3.)
        self.result_data = {"xy": [float(x), float(y)], "pixel": self.pixel, "before": self.placement.describe()}
        self.status.setText(f"E {x:,.4f} · N {y:,.4f} {self.unit}")
        self.use.setEnabled(True)
        self.refine_button.setEnabled(True)

    def _refine(self):
        col, row = map(int, self.pixel)
        left, top = max(0, col - 256), max(0, row - 256)
        width, height = min(self.width_pixels - left, 512), min(self.height_pixels - top, 512)
        try:
            colors, _ = read_ortho_pixels(self.raster_path, window=Window(left, top, width, height))
        except ValueError as error:
            self.status.setText(str(error))
            return
        if self.detail is not None:
            self.view.scene().removeItem(self.detail)
        self.detail = self.view.scene().addPixmap(_pixmap(colors))
        self.detail.setPos(QPointF(left, top))
        self.detail.setZValue(1.)
        self.view.resetTransform()
        self.view.fitInView(QRectF(left, top, width, height), Qt.AspectRatioMode.KeepAspectRatio)
        self.view._fitted = False


def _pixmap(rgba):
    rgba = np.ascontiguousarray(rgba)
    height, width = rgba.shape[:2]
    return QPixmap.fromImage(QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888).copy())
