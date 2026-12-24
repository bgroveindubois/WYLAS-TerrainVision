"""Place calibrated PIX4D photos against an existing survey and verify check points."""

from copy import deepcopy
from math import hypot, isfinite
from pathlib import Path

import numpy as np
from pyproj import CRS
from pyproj.exceptions import ProjError
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QCompleter, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGraphicsItem,
    QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
    QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from dialogs import number
from pix4d_alignment import (
    fit_one_point, normalize_photo_adjustment, photo_check_residual, photo_point_at_elevation, triangulate_photo_point,
)
from pix4d_photo import project_raw_pixel
from project_data import GRID_GROUND


_COORDINATE_LIMIT = 1e12


def _plain_label(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class _PhotoView(QGraphicsView):
    pixelPicked = Signal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#25292d"))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(270, 250)
        self._image = None
        self._crosshair = None
        self._pan = None
        self._fitted = True

    def set_photo(self, path, width, height):
        self.scene().clear()
        self._image = None
        self._crosshair = None
        self._fitted = True
        self.setSceneRect(QRectF())
        if path is None:
            return
        reader = QImageReader(str(path))
        # The calibration refers to the encoded pixel axes, including when EXIF
        # requests image rotation for a general-purpose photo viewer.
        reader.setAutoTransform(False)
        image = reader.read()
        if image.isNull():
            raise ValueError(f"Cannot open {path.name}. {reader.errorString()}")
        if (image.width(), image.height()) != (width, height):
            raise ValueError(f"The dimensions of {path.name} differ from the calibrated image.")
        self._image = self.scene().addPixmap(QPixmap.fromImage(image))
        self.setSceneRect(self._image.boundingRect())
        self.fit_photo()

    def fit_photo(self):
        if self._image is not None:
            self.resetTransform()
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._fitted = True

    def set_crosshair(self, point):
        if self._crosshair is None:
            path = QPainterPath(QPointF(-9, 0))
            path.lineTo(9, 0)
            path.moveTo(0, -9)
            path.lineTo(0, 9)
            pen = QPen(QColor("#ff624c"), 2)
            self._crosshair = self.scene().addPath(path, pen)
            self._crosshair.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self._crosshair.setPos(QPointF(*point))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit_photo()

    def wheelEvent(self, event):
        if self._image is None or not event.angleDelta().y():
            return super().wheelEvent(event)
        multiplier = 1.22 ** (event.angleDelta().y() / 120)
        scale = self.transform().m11() * multiplier
        minimum = min(self.viewport().width() / self.sceneRect().width(),
                      self.viewport().height() / self.sceneRect().height()) * .75
        if scale < minimum:
            self.fit_photo()
        elif scale <= 12.:
            self.scale(multiplier, multiplier)
            self._fitted = False
        event.accept()

    def mousePressEvent(self, event):
        if self._image is not None and event.button() == Qt.MouseButton.MiddleButton:
            self._pan = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._image is not None and event.button() == Qt.MouseButton.LeftButton:
            position = self.mapToScene(event.position().toPoint())
            if (self.sceneRect().contains(position) and position.x() < self.sceneRect().width()
                    and position.y() < self.sceneRect().height()):
                self.pixelPicked.emit([position.x(), position.y()])
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan is None:
            return super().mouseMoveEvent(event)
        position = event.position().toPoint()
        delta = position - self._pan
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
        self._pan = position

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = None
            self.viewport().unsetCursor()
            return
        super().mouseReleaseEvent(event)


class _PhotoMarkDialog(QDialog):
    def __init__(self, parent, manifest, camera_to_project, *, camera_z_factor, camera_xy_factor=None, initial_cameras=None):
        super().__init__(parent, objectName="pix4dMarkPhotos")
        self.setWindowTitle("Mark the source point in PIX4D photos")
        self.resize(1080, 550)
        self._root = Path(manifest["flights_root"]).resolve()
        self._offset = manifest["offset"]
        self._rows = [row for row in manifest["images"] if row.get("path")]
        self._camera_to_project = camera_to_project
        self._xy_factor = (CRS.from_wkt(manifest["crs"]).axis_info[0].unit_conversion_factor
                           if camera_xy_factor is None else camera_xy_factor)
        self._z_factor = camera_z_factor
        self._picks = [None, None]
        self._current = [None, None]
        self.result_point = None

        layout = QVBoxLayout(self)
        self.guide = _plain_label()
        layout.addWidget(self.guide)
        methods = QHBoxLayout()
        self.method = QComboBox(objectName="pix4dPhotoMarkMethod")
        self.method.addItem("Two calibrated photos", "pair")
        self.method.addItem("One photo and a known PIX4D elevation", "elevation")
        self.method.model().item(0).setEnabled(len(self._rows) >= 2)
        if len(self._rows) == 1:
            self.method.setCurrentIndex(1)
        methods.addWidget(self.method)
        self.elevation = QLineEdit(objectName="pix4dKnownNativeZ")
        self.elevation.setPlaceholderText("Known elevation in native PIX4D Z units")
        self.elevation.setToolTip("Enter the point's independent elevation in the PIX4D export frame, including its vertical datum.")
        methods.addWidget(self.elevation, 1)
        layout.addLayout(methods)

        views = QHBoxLayout()
        self.panes, self.cameras, self.views, self.coordinates = [], [], [], []
        for index in range(2):
            pane = QWidget()
            column = QVBoxLayout(pane)
            column.setContentsMargins(0, 0, 0, 0)
            line = QHBoxLayout()
            camera = QComboBox(objectName=f"pix4dMarkCamera{index + 1}")
            camera.setAccessibleName(f"Calibrated photo {index + 1}")
            camera.setEditable(True)
            camera.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            camera.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            camera.setMinimumContentsLength(20)
            for row in self._rows:
                camera.addItem(row["name"])
            camera.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
            camera.completer().setFilterMode(Qt.MatchFlag.MatchContains)
            camera.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            camera.activated.connect(lambda _value, index=index: self._photo_changed(index))
            camera.lineEdit().editingFinished.connect(lambda index=index: self._finish_camera_edit(index))
            fit = QPushButton("Fit photo")
            view = _PhotoView()
            view.setAccessibleName(f"Mark feature in calibrated photo {index + 1}")
            fit.clicked.connect(view.fit_photo)
            view.pixelPicked.connect(lambda point, index=index: self._mark(index, point))
            line.addWidget(camera, 1)
            line.addWidget(fit)
            column.addLayout(line)
            column.addWidget(view, 1)
            coordinate = _plain_label("Mark the matching feature.")
            column.addWidget(coordinate)
            views.addWidget(pane, 1)
            self.panes.append(pane)
            self.cameras.append(camera)
            self.views.append(view)
            self.coordinates.append(coordinate)
        layout.addLayout(views, 1)

        self.status = _plain_label()
        layout.addWidget(self.status)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.use_point = actions.addButton("Use source point", QDialogButtonBox.ButtonRole.AcceptRole)
        actions.accepted.connect(self._use)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        if initial_cameras:
            for index, name in enumerate(initial_cameras[:2]):
                selected = self.cameras[index].findText(name)
                if selected >= 0:
                    self.cameras[index].setCurrentIndex(selected)
        elif len(self._rows) >= 2:
            self.cameras[1].setCurrentIndex(1)
        self.method.currentIndexChanged.connect(self._update_method)
        self.elevation.textChanged.connect(self._solve)
        self._photo_changed(0)
        if len(self._rows) >= 2:
            self._photo_changed(1)
        self._update_method()

    def _finish_camera_edit(self, index):
        camera = self.cameras[index]
        text = camera.currentText()
        match = camera.findText(text, Qt.MatchFlag.MatchFixedString)
        if match >= 0:
            camera.setCurrentIndex(match)
            self._photo_changed(index)
        elif self._current[index] is not None:
            camera.setEditText(self._current[index]["name"])

    def _photo_changed(self, index):
        if self.cameras[index].currentIndex() < 0:
            return
        row = self._rows[self.cameras[index].currentIndex()]
        if row is self._current[index]:
            return
        self._current[index], self._picks[index] = None, None
        self.coordinates[index].setText("Mark the matching feature.")
        self.views[index].set_photo(None, 0, 0)
        try:
            path = (self._root / row["path"]).resolve()
            if not path.is_relative_to(self._root):
                raise ValueError("The selected photo path is outside the raw flights folder.")
            self.views[index].set_photo(path, row["width"], row["height"])
        except (OSError, ValueError) as error:
            self.coordinates[index].setText(str(error))
        else:
            self._current[index] = row
        self._solve()

    def _mark(self, index, point):
        self._picks[index] = point
        self.views[index].set_crosshair(point)
        self.coordinates[index].setText(f"Pixel {point[0]:.2f}, {point[1]:.2f}")
        self._solve()

    def _update_method(self):
        single = self.method.currentData() == "elevation"
        detail = ("Mark the source feature and enter its independently known elevation in the PIX4D frame."
                  if single else "Choose the same feature in two separated original photos.")
        self.guide.setText(f"{detail} Scroll to zoom and middle-drag to pan. Left-click to mark the feature.")
        self.elevation.setVisible(single)
        self.panes[1].setVisible(not single)
        self._solve()

    def _solve(self, *_):
        self.result_point = None
        self.use_point.setEnabled(False)
        single = self.method.currentData() == "elevation"
        indices = (0,) if single else (0, 1)
        if any(self._current[index] is None or self._picks[index] is None for index in indices):
            self.status.setText("Mark the source feature in the selected photo." if single
                                else "Mark the same feature in both photos.")
            return
        proof = {"images": [self._current[index]["name"] for index in indices],
                 "pixels": [self._picks[index] for index in indices]}
        try:
            if single:
                if not self.elevation.text().strip():
                    self.status.setText("Enter the independently known elevation in native PIX4D units.")
                    return
                elevation = float(self.elevation.text())
                if not isfinite(elevation):
                    raise ValueError("Enter a finite known elevation.")
                centered = photo_point_at_elevation(self._current[0], self._picks[0], elevation - self._offset[2])
                proof.update(method="known_source_elevation", native_elevation=elevation)
                note = "Source depth comes from the entered PIX4D elevation."
            else:
                fit = triangulate_photo_point(self._current[0], self._picks[0], self._current[1], self._picks[1],
                                              horizontal_factor=self._xy_factor, vertical_factor=self._z_factor)
                centered = fit["xyz"]
                proof.update(method="two_photos", angle_deg=fit["angle_deg"], ray_gap_m=fit["ray_gap_m"],
                             reprojection_px=fit["reprojection_px"])
                note = (f"Ray angle {fit['angle_deg']:.2f}° · ray gap {fit['ray_gap_m']:.3f} m "
                        f"· maximum image residual {fit['reprojection_px']:.2f} px")
            source_xyz = _xyz(self._camera_to_project([value + offset for value, offset in zip(centered, self._offset)]))
        except (TypeError, ValueError, ProjError) as error:
            self.status.setText(str(error))
            return
        self.result_point = source_xyz, proof
        self.status.setText(note)
        self.use_point.setEnabled(True)

    def _use(self):
        if self.result_point is not None:
            self.accept()


def _xyz(values):
    xyz = [float(value) for value in values]
    if len(xyz) != 3 or not all(isfinite(value) and abs(value) <= _COORDINATE_LIMIT for value in xyz):
        raise ValueError("Enter finite Easting, Northing and Elevation values.")
    return xyz


class PhotoAlignmentDialog(QDialog):
    """Edit a grid-to-local placement without fitting the independent checks."""

    def __init__(self, parent, manifest, *, units, grid_ground=None, initial=None, camera_to_project=None,
                 project_to_camera=None, pick_target=None, camera_xy_factor=None, camera_z_factor=1.,
                 project_xy_factor=1., project_z_factor=1., project_frame=None, pick_horizontal_target=None):
        super().__init__(parent, objectName="pix4dPhotoAlignment")
        self.setWindowTitle("PIX4D photo alignment")
        self.resize(940, 700)
        self._manifest = manifest
        self._camera_to_project = camera_to_project
        self._project_to_camera = project_to_camera
        self._pick_target = pick_target
        self._pick_horizontal_target = pick_horizontal_target
        self._camera_xy_factor = camera_xy_factor
        self._camera_z_factor = camera_z_factor
        self._z_to_xy = project_z_factor / project_xy_factor
        self._xy_unit, self._z_unit = units
        self._grid_ground = grid_ground
        self._project_frame = project_frame
        self._pick_cancel = None
        self._picking = False
        self._source_proof = None
        self._source_proof_xyz = None
        initial = initial or {}
        self._checks = deepcopy(initial.get("checks") or [])
        self._control = deepcopy(initial.get("control"))
        self._horizontal_fit = deepcopy(initial.get("horizontal_fit"))
        self._vertical_fit = deepcopy(initial.get("vertical_fit"))
        self._ortho_pick = None
        self.result_settings = None

        layout = QVBoxLayout(self)
        layout.addWidget(_plain_label("Place the photos in the survey coordinate frame. Factor 1 keeps the original "
                                      "horizontal distances. Shifts are added after scaling around the origin."))
        placement = QGroupBox("Local placement")
        placement_layout = QFormLayout(placement)
        adjustment = normalize_photo_adjustment(initial.get("adjustment"))
        self.factor = self._spin("pix4dGridGroundFactor", adjustment["factor"], 1e-6, 1e6, digits=12)
        self.factor.setSingleStep(.00001)
        self.origin = [self._spin(f"pix4dScaleOrigin{axis}", value) for axis, value in zip("EN", adjustment["origin"])]
        self.shift = [self._spin(f"pix4dShift{axis}", value) for axis, value in zip("ENZ", adjustment["shift"])]
        placement_layout.addRow("Horizontal multiplier  ·  ground ÷ grid", self.factor)
        placement_layout.addRow(f"Scale origin E / N ({self._xy_unit})", self._row(self.origin))
        placement_layout.addRow(f"Shift E / N ({self._xy_unit}) / Z ({self._z_unit})", self._row(self.shift))
        project_scale = QPushButton("Copy project grid-to-ground setup", objectName="pix4dCopyGridGround")
        project_scale.setEnabled(grid_ground is not None)
        project_scale.setToolTip("Use this when the target coordinates still contain ground values. "
                                 "Ground-space imports normally use the project setup to convert back to grid.")
        project_scale.clicked.connect(self._copy_grid_ground)
        reset = QPushButton("Reset placement")
        reset.clicked.connect(self._reset)
        compare = QPushButton("Compare before/after orthos…", objectName="pix4dCompareOrthos")
        compare.setEnabled(project_frame is not None)
        compare.clicked.connect(self._compare_orthos)
        placement_layout.addRow(self._row([project_scale, compare, reset]))
        layout.addWidget(placement)

        points = QGroupBox("Match one feature")
        point_layout = QFormLayout(points)
        self.source = self._coordinate_fields("pix4dSource")
        self.target = self._coordinate_fields("pix4dDestination")
        self.mark = QPushButton("Mark in raw photos…", objectName="pix4dMarkSource")
        self.mark.setEnabled(camera_to_project is not None and any(row.get("path") for row in manifest["images"]))
        self.mark.setToolTip("Pick the target survey feature first to suggest nearby photos.")
        self.mark.clicked.connect(self._mark_source)
        self.pick = QPushButton("Pick on survey…", objectName="pix4dPickDestination")
        self.pick.setEnabled(pick_target is not None)
        self.pick.clicked.connect(lambda: self._pick_destination())
        point_layout.addRow(f"Source grid point E / N ({self._xy_unit}) / Z ({self._z_unit})", self._row([*self.source, self.mark]))
        point_layout.addRow(f"Target survey E / N ({self._xy_unit}) / Z ({self._z_unit})", self._row([*self.target, self.pick]))
        self.point_name = QLineEdit(objectName="pix4dReferencePointName")
        self.point_name.setPlaceholderText("Optional feature name")
        point_layout.addRow("Point name", self.point_name)
        set_control = QPushButton("Set control shift", objectName="pix4dSetControlShift")
        set_control.setToolTip("Fit the translation to this pair. The horizontal multiplier and scale origin stay fixed.")
        set_control.clicked.connect(self._fit_control)
        use_check = QPushButton("Add independent check", objectName="pix4dAddAlignmentCheck")
        use_check.clicked.connect(self._add_check)
        clear_pair = QPushButton("Clear point fields")
        clear_pair.clicked.connect(self._clear_pair)
        point_layout.addRow(self._row([set_control, use_check, clear_pair]))
        before_pick = QPushButton("Pick on before ortho…", objectName="pix4dPickBeforeOrtho")
        before_pick.setEnabled(project_frame is not None)
        before_pick.clicked.connect(self._pick_before_ortho)
        self.pick_xy = QPushButton("Pick survey XY…", objectName="pix4dPickDestinationXY")
        self.pick_xy.setEnabled(pick_horizontal_target is not None)
        self.pick_xy.clicked.connect(lambda: self._pick_destination(horizontal=True))
        set_xy = QPushButton("Set XY shift from tie", objectName="pix4dSetOrthoControlShift")
        set_xy.setToolTip("Fit only E and N at the current horizontal factor and pivot. Source and target Z are optional.")
        set_xy.clicked.connect(self._fit_horizontal_control)
        point_layout.addRow(self._row([before_pick, self.pick_xy, set_xy]))
        self.control_summary = _plain_label()
        point_layout.addRow(self.control_summary)
        layout.addWidget(points)

        check_row = QHBoxLayout()
        check_row.addWidget(_plain_label("Independent check residuals · survey point minus placed photo point"), 1)
        remove = QPushButton("Remove selected check")
        remove.clicked.connect(self._remove_check)
        check_row.addWidget(remove)
        layout.addLayout(check_row)
        self.table = QTableWidget(0, 6, objectName="pix4dCheckResiduals")
        self.table.setHorizontalHeaderLabels(["Check", f"Δ East ({self._xy_unit})", f"Δ North ({self._xy_unit})",
                                              f"Δ Z ({self._z_unit})", f"Horizontal ({self._xy_unit})",
                                              f"3D distance ({self._xy_unit})"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        self.status = _plain_label()
        layout.addWidget(self.status)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        actions.addButton("Use photo alignment", QDialogButtonBox.ButtonRole.AcceptRole)
        actions.accepted.connect(self._accept)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        for field in (self.factor, *self.origin, *self.shift):
            field.valueChanged.connect(self._refresh_residuals)
        self._initial_adjustment = self._adjustment()
        self._horizontal_adjustment = self._initial_adjustment
        self._refresh_residuals()

    @staticmethod
    def _spin(name, value, lower=-_COORDINATE_LIMIT, upper=_COORDINATE_LIMIT, *, digits=6):
        field = number(value, lower, upper, digits)
        field.setObjectName(name)
        return field

    @staticmethod
    def _coordinate_fields(prefix):
        return [QLineEdit(objectName=f"{prefix}{axis}", placeholderText=label) for axis, label in
                zip("ENZ", ("Easting", "Northing", "Elevation"))]

    @staticmethod
    def _row(fields):
        group = QWidget()
        layout = QHBoxLayout(group)
        layout.setContentsMargins(0, 0, 0, 0)
        for field in fields:
            layout.addWidget(field)
        return group

    @staticmethod
    def _write_xyz(fields, xyz):
        for field, value in zip(fields, xyz):
            field.setText(f"{value:.9f}".rstrip("0").rstrip("."))

    def _adjustment(self):
        return normalize_photo_adjustment({"factor": self.factor.value(), "origin": [field.value() for field in self.origin],
                                           "shift": [field.value() for field in self.shift]})

    def _set_adjustment(self, adjustment):
        self.factor.setValue(adjustment["factor"])
        for field, value in zip((*self.origin, *self.shift), (*adjustment["origin"], *adjustment["shift"])):
            field.setValue(value)

    def _record_horizontal_fit(self, proof):
        self._horizontal_fit = proof
        self._horizontal_adjustment = self._adjustment()

    def _copy_grid_ground(self):
        params = {**GRID_GROUND, **(self._grid_ground or {})}
        try:
            ground_to_grid = float(params["scale"])
            rotation = float(params["rotation"])
            if not isfinite(ground_to_grid) or ground_to_grid <= 0 or not isfinite(rotation):
                raise ValueError("The project grid-to-ground settings require a positive scale and a finite rotation.")
            if rotation != 0.:
                raise ValueError("The project setup includes a rotation. This photo placement supports scale and shifts.")
            adjustment = normalize_photo_adjustment({
                "factor": 1. / ground_to_grid, "origin": [params["base_e"], params["base_n"]],
                "shift": [-params["shift_e"] / ground_to_grid, -params["shift_n"] / ground_to_grid, -params["shift_z"]],
            })
            self._set_adjustment(adjustment)
            self._record_horizontal_fit({"method": "Project grid-to-ground setup", "shift": adjustment["shift"][:2]})
        except (TypeError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.status.setText("Copied the project grid-to-ground factor, origin and shifts.")

    def _reset(self):
        self._control = None
        self._horizontal_fit = None
        self._vertical_fit = None
        self._set_adjustment(normalize_photo_adjustment())
        self._refresh_residuals()
        self.status.setText("Placement reset. Existing check points remain available.")

    def _mark_source(self):
        cameras = (self._source_proof or {}).get("images") or self._suggest_cameras()
        dialog = _PhotoMarkDialog(self, self._manifest, self._camera_to_project, camera_xy_factor=self._camera_xy_factor,
                                  camera_z_factor=self._camera_z_factor, initial_cameras=cameras)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            xyz, self._source_proof = dialog.result_point
            self._ortho_pick = None
            self._source_proof_xyz = xyz
            self._write_xyz(self.source, xyz)
            self.status.setText(dialog.status.text())

    def _compare_orthos(self):
        from pix4d_ortho_dialog import OrthoShiftDialog

        dialog = OrthoShiftDialog(self, self._project_frame, self._xy_unit, self._horizontal_fit)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_data is None:
            return
        evidence = dialog.result_data
        adjustment = {"factor": 1., "origin": evidence["origin"], "shift": [*evidence["shift"], self.shift[2].value()]}
        self._set_adjustment(normalize_photo_adjustment(adjustment))
        self._record_horizontal_fit(evidence)
        self.status.setText(f"Applied ortho XY translation · E {evidence['shift'][0]:+.4f} · "
                            f"N {evidence['shift'][1]:+.4f} {self._xy_unit}.")

    def _pick_before_ortho(self):
        from pix4d_ortho_alignment import read_ortho_placement
        from pix4d_ortho_dialog import IMAGE_INPUTS, OrthoSourcePointDialog

        existing = ((self._horizontal_fit or {}).get("before") or {}).get("path")
        folder = str(Path(existing).parent) if existing else str(self._manifest.get("flights_root") or "")
        path, _ = QFileDialog.getOpenFileName(self, "Choose the before ortho", folder, IMAGE_INPUTS)
        if not path:
            return
        try:
            assume = False
            if read_ortho_placement(path).crs is None:
                assume = QMessageBox.question(
                    self, "Ortho has no coordinate system",
                    "Does this ortho already use the project grid and XY units?") == QMessageBox.StandardButton.Yes
                if not assume:
                    return
            dialog = OrthoSourcePointDialog(self, path, self._project_frame, self._xy_unit, assume_project_crs=assume)
        except (OSError, ValueError, ProjError) as error:
            self.status.setText(str(error))
            return
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_data is not None:
            self._write_xyz(self.source, dialog.result_data["xy"])
            self.source[2].clear()
            self._source_proof = self._source_proof_xyz = None
            self._ortho_pick = dialog.result_data
            self.status.setText("Before ortho XY selected. Pick the same feature on the survey and set the XY shift.")

    def _fit_horizontal_control(self):
        try:
            source = _xyz([self.source[0].text(), self.source[1].text(), 0.])
            target = _xyz([self.target[0].text(), self.target[1].text(), 0.])
        except ValueError:
            self.status.setText("Enter or pick eastings and northings for the same before and survey landmark.")
            return
        adjustment = self._adjustment()
        pivot = np.asarray(adjustment["origin"])
        predicted = pivot + adjustment["factor"] * (np.asarray(source[:2]) - pivot)
        shift = (np.asarray(target[:2]) - predicted).tolist()
        adjustment["shift"][:2] = shift
        proof = {"method": "XY landmark tie", "source_xy": source[:2], "target_xy": target[:2], "shift": shift,
                 "origin": adjustment["origin"], "factor": adjustment["factor"]}
        if self._ortho_pick and np.allclose(self._ortho_pick["xy"], source[:2], atol=1e-6, rtol=0):
            proof.update(before=self._ortho_pick["before"], pixel=self._ortho_pick["pixel"])
        self._set_adjustment(normalize_photo_adjustment(adjustment))
        self._record_horizontal_fit(proof)
        self.status.setText(f"Fitted XY landmark shift · E {shift[0]:+.4f} · N {shift[1]:+.4f} {self._xy_unit}.")

    def _suggest_cameras(self):
        if self._project_to_camera is None or not all(field.text().strip() for field in self.target):
            return None
        try:
            target = _xyz([field.text() for field in self.target])
            centered = np.asarray(self._project_to_camera(target, self._adjustment())) - self._manifest["offset"]
            xy_factor = self._camera_xy_factor
            if xy_factor is None:
                xy_factor = CRS.from_wkt(self._manifest["crs"]).axis_info[0].unit_conversion_factor
        except (TypeError, ValueError, ProjError):
            return None
        candidates = []
        for row in self._manifest["images"]:
            if row.get("path") and project_raw_pixel(row, centered) is not None:
                vector = (row["center"] - centered) * [xy_factor, xy_factor, self._camera_z_factor]
                distance = float(np.linalg.norm(vector))
                if distance > 0.:
                    candidates.append((distance, row["name"], vector / distance))
        if len(candidates) < 2:
            return None
        candidates.sort(key=lambda item: item[0])
        _, first, direction = candidates[0]
        # Prefer the nearest well-separated view. If all views are close in
        # angle, use the widest available baseline.
        _, second, _ = min(candidates[1:], key=lambda item: (max(.9945, abs(float(direction @ item[2]))), item[0]))
        return [first, second]

    def _pick_destination(self, *, horizontal=False):
        select = self._pick_horizontal_target if horizontal else self._pick_target
        if self._picking or select is None:
            return
        self._picking = True
        self.pick.setEnabled(False)
        self.pick_xy.setEnabled(False)

        def cancelled():
            self._picking = False
            self._pick_cancel = None
            self.pick.setEnabled(self._pick_target is not None)
            self.pick_xy.setEnabled(self._pick_horizontal_target is not None)

        def accepted(xyz):
            cancelled()
            try:
                if horizontal:
                    east, north, _ = _xyz([*xyz, 0.])
                    self._write_xyz(self.target, [east, north])
                    self.target[2].clear()
                else:
                    self._write_xyz(self.target, _xyz(xyz))
            except (TypeError, ValueError) as error:
                self.status.setText(str(error))

        try:
            cancel = select(accepted, cancelled)
        except (OSError, RuntimeError, ValueError) as error:
            cancelled()
            self.status.setText(str(error))
            return
        if self._picking:
            self._pick_cancel = cancel if callable(cancel) else getattr(cancel, "reject", None)

    def _clear_pair(self):
        for field in (*self.source, *self.target, self.point_name):
            field.clear()
        self._source_proof = self._source_proof_xyz = None
        self._ortho_pick = None

    def _current_pair(self, default_name):
        try:
            source = _xyz([field.text() for field in self.source])
            target = _xyz([field.text() for field in self.target])
        except ValueError as error:
            raise ValueError("Enter a complete source and target XYZ, or pick both points.") from error
        pair = {"name": self.point_name.text().strip() or default_name, "source": source, "target": target}
        if self._source_proof_xyz is not None and all(abs(first - second) < 1e-7 for first, second in
                                                     zip(source, self._source_proof_xyz)):
            pair["photo_mark"] = self._source_proof
        return pair

    def _fit_control(self):
        try:
            pair = self._current_pair("Control")
            adjustment = fit_one_point(pair["source"], pair["target"], self.factor.value())
            # Preserve the entered scale origin, and express the resulting translation
            # about that origin instead of the source control point.
            base = [field.value() for field in self.origin]
            adjustment["shift"][:2] = [shift + (adjustment["factor"] - 1.) * (origin - pivot)
                                       for shift, origin, pivot in zip(adjustment["shift"], base, adjustment["origin"])]
            adjustment["origin"] = base
            adjustment = normalize_photo_adjustment(adjustment)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self._control = pair
        self._vertical_fit = None
        self._set_adjustment(adjustment)
        self._record_horizontal_fit({"method": "XYZ control tie", "source_xy": pair["source"][:2],
                                     "target_xy": pair["target"][:2], "shift": adjustment["shift"][:2]})
        self._clear_pair()
        self._refresh_residuals()
        self.status.setText("Control shift fitted. Add check points at other features to evaluate the alignment.")

    def _add_check(self):
        try:
            pair = self._current_pair(f"Check {len(self._checks) + 1}")
            if self._control and all(abs(a - b) <= 1e-6 for a, b in zip(pair["target"], self._control["target"])):
                raise ValueError("Choose a different survey feature for an independent check.")
        except ValueError as error:
            self.status.setText(str(error))
            return
        self._checks.append(pair)
        self._clear_pair()
        self._refresh_residuals()
        self.status.setText("Independent check added. The placement was kept.")

    def _remove_check(self):
        row = self.table.currentRow()
        if row >= 0:
            del self._checks[row]
            self._refresh_residuals()

    def _refresh_residuals(self, *_):
        adjustment = self._adjustment()
        if self._control:
            result = photo_check_residual(adjustment, self._control["source"], self._control["target"])
            self.control_summary.setText(f"Control {self._control['name']} · horizontal residual {result['horizontal']:.4f} "
                                         f"{self._xy_unit} · vertical residual {result['vertical']:+.4f} {self._z_unit}")
        else:
            self.control_summary.setText("Set a control pair to calculate the shift, or enter the shifts above.")
        self.table.setRowCount(len(self._checks))
        for row, check in enumerate(self._checks):
            result = photo_check_residual(adjustment, check["source"], check["target"])
            e, n, z = result["delta"]
            distance = hypot(result["horizontal"], z * self._z_to_xy)
            values = [check["name"], f"{e:+.4f}", f"{n:+.4f}", f"{z:+.4f}", f"{result['horizontal']:.4f}", f"{distance:.4f}"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(f"Source {check['source']} · Target {check['target']}")
                self.table.setItem(row, column, item)

    def _accept(self):
        adjustment = self._adjustment()
        self.result_settings = {"adjustment": adjustment, "control": self._control, "checks": self._checks}
        horizontal = self._horizontal_adjustment
        if (self._horizontal_fit and adjustment["factor"] == horizontal["factor"] and
                adjustment["origin"] == horizontal["origin"] and adjustment["shift"][:2] == horizontal["shift"][:2]):
            self.result_settings["horizontal_fit"] = self._horizontal_fit
        if self._vertical_fit and adjustment == self._initial_adjustment:
            self.result_settings["vertical_fit"] = self._vertical_fit
        self.accept()

    def done(self, result):
        if self._pick_cancel is not None:
            cancel, self._pick_cancel = self._pick_cancel, None
            cancel()
        super().done(result)
