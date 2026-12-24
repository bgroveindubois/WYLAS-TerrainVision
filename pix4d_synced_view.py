"""Linked raw photos and calibrated marks for one survey feature."""

from math import atan2, degrees
from pathlib import Path

import numpy as np
from pyproj.exceptions import ProjError
from scipy.optimize import least_squares
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImageReader, QKeySequence, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QCheckBox, QDialog, QGraphicsItem, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

from pix4d_alignment import camera_ray, triangulate_photo_point
from pix4d_alignment_dialog import _PhotoView
from pix4d_photo import camera_horizontal_factor, project_raw_pixel
from project_data import UNITS


def _camera_units(manifest, camera_z_factor, camera_xy_factor=None):
    native_xy = camera_horizontal_factor(manifest, {})
    horizontal = native_xy if camera_xy_factor is None else camera_xy_factor
    vertical = camera_z_factor
    if vertical is None:
        alignment = manifest.get("alignment") or manifest.get("height_setup") or {}
        vertical = UNITS.get(alignment.get("z_unit"), native_xy)
    units = np.asarray([horizontal, horizontal, vertical], dtype=float)
    if not np.isfinite(units).all() or (units <= 0.).any():
        raise ValueError("Camera XY and elevation units must have positive finite factors.")
    return units


def _reprojection(camera, pixel, xyz):
    projected = project_raw_pixel(camera, xyz)
    return None if projected is None else np.subtract(projected[:2], pixel)


def fit_photo_marks(manifest, marks, candidate, project_to_camera, camera_to_project, *, mode="xyz",
                    camera_xy_factor=None, camera_z_factor=None, project_z_factor=1., threshold_px=6.,
                    minimum_marks=None):
    """Fit visible calibrated marks, with non-consensus views kept for review."""
    cameras = {camera["name"]: camera for camera in manifest.get("images", ())}
    records = [(name, cameras[name], pixel) for name, pixel in marks.items() if name in cameras]
    result = dict(xyz=None, residuals={}, review=[], message="Mark the same feature in two separated photos.")
    if mode == "z":
        result["message"] = "Mark the feature in an oblique photo to estimate elevation at this XY."
    required = max(1 if mode == "z" else 2, minimum_marks or 1)
    if minimum_marks is not None:
        result["message"] = f"Mark the same feature in {required} distinct photos ({len(records)} marked)."
    if (mode == "z" and candidate is None) or len(records) < required:
        return result

    units = _camera_units(manifest, camera_z_factor, camera_xy_factor)
    offset = np.asarray(manifest["offset"], dtype=float)
    if mode == "z":
        candidate = np.asarray(candidate, dtype=float)
        def centered(value):
            point = candidate.copy()
            point[2] += float(value[0]) / project_z_factor
            return np.asarray(project_to_camera(point)) - offset

        seeds = []
        reference = centered([0.]) * units
        vertical = centered([1.]) * units - reference
        for _, camera, pixel in records:
            try:
                origin, direction = camera_ray(camera, pixel)
            except ValueError:
                continue
            direction *= units
            direction /= np.linalg.norm(direction)
            angle = degrees(atan2(np.linalg.norm(np.cross(vertical, direction)), abs(vertical @ direction)))
            if angle >= 1.:
                axes = np.column_stack((vertical, -direction))
                dz, along = np.linalg.lstsq(axes, origin * units - reference, rcond=None)[0]
                if along > 0 and abs(dz) < 10000.:
                    seeds.append(np.array([dz]))

        def fitted(value):
            point = candidate.copy()
            point[2] += float(value[0]) / project_z_factor
            return point
    else:
        seeds = []
        for index, (_, first, first_pixel) in enumerate(records):
            for _, other, other_pixel in records[index + 1:]:
                try:
                    pair = triangulate_photo_point(first, first_pixel, other, other_pixel,
                                                   horizontal_factor=units[0], vertical_factor=units[2])
                except ValueError:
                    continue
                seeds.append(np.asarray(pair["xyz"]) * units)

        def centered(value):
            return value / units

        def fitted(value):
            return camera_to_project(centered(value) + offset)

    if not seeds:
        result.update(review=[name for name, _, _ in records], message="Choose clearer marks with a wider viewing angle.")
        return result

    def residuals(value):
        xyz = centered(value)
        return [_reprojection(camera, pixel, xyz) for _, camera, pixel in records]

    def consensus(errors):
        valid = [i for i, error in enumerate(errors) if error is not None and np.linalg.norm(error) <= threshold_px]
        return len(valid), -sum(np.linalg.norm(errors[i]) for i in valid), valid

    best = max(((value, consensus(residuals(value))) for value in seeds), key=lambda candidate: candidate[1][:2])
    value, (count, _, use) = best
    minimum = max(required, 2 if len(records) > 1 else 1, (len(records) + 1) // 2)
    if count >= minimum:
        def objective(value):
            errors = residuals(value)
            return np.concatenate([errors[i] if errors[i] is not None else [100., 100.] for i in use])

        optimized = least_squares(objective, value, loss="soft_l1", f_scale=2., max_nfev=25)
        if optimized.success and consensus(residuals(optimized.x))[:2] >= consensus(residuals(value))[:2]:
            value = optimized.x

    errors = residuals(value)
    count, _, used = consensus(errors)
    for (name, _, _), error in zip(records, errors, strict=True):
        magnitude = float(np.linalg.norm(error)) if error is not None else None
        result["residuals"][name] = magnitude
        if magnitude is None or magnitude > threshold_px:
            result["review"].append(name)
    if count < minimum:
        result["message"] = (f"{count} usable marks. {minimum} needed. Review the flagged marks or add another photo."
                             if minimum_marks is not None else "The photo marks disagree. Review or remove the flagged marks.")
        return result
    xyz = np.asarray(fitted(value), dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("The photo fit did not produce a finite survey position.")
    result["xyz"] = xyz.tolist()
    magnitudes = [result["residuals"][records[index][0]] for index in used]
    position_m = centered(value) * units
    ray_errors = []
    for index in used:
        _, camera, pixel = records[index]
        try:
            origin, direction = camera_ray(camera, pixel)
        except ValueError:
            continue
        direction = direction * units
        direction /= np.linalg.norm(direction)
        delta = position_m - origin * units
        ray_errors.append(np.linalg.norm(delta - (delta @ direction) * direction))
    result.update(reprojection_rmse_px=float(np.sqrt(np.mean(np.square(magnitudes)))),
                  ray_rmse_m=float(np.sqrt(np.mean(np.square(ray_errors)))) if ray_errors else None, used_mark_count=count)
    largest = max(error for name, error in result["residuals"].items() if name not in result["review"])
    count_message = f"{count} of {len(records)} marks used · {largest:.2f} px maximum residual"
    result["message"] = f"{count_message} · {len(result['review'])} for review" if result["review"] else count_message
    return result


def _photo_path(root, row):
    relative = Path(row["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Locate the original flight folder for this photo.")
    path = root / relative
    if not path.is_file():
        raise ValueError(f"Could not find {path.name} in the raw flight folder.")
    return path


def _label(value=""):
    label = QLabel(value)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class _LinkedPhoto(_PhotoView):
    def __init__(self):
        super().__init__()
        self._predicted = None

    def set_photo(self, path, width, height):
        self._predicted = None
        super().set_photo(path, width, height)

    def focus_feature(self, pixel):
        if self._image is None or pixel is None:
            return
        if max(self.sceneRect().width(), self.sceneRect().height()) <= 640.:
            self.fit_photo()
            return
        window = QRectF(pixel[0] - 240., pixel[1] - 240., 480., 480.)
        self.resetTransform()
        self.fitInView(window.intersected(self.sceneRect()), Qt.AspectRatioMode.KeepAspectRatio)
        self._fitted = False

    def set_overlays(self, predicted, marked):
        if self._image is None:
            return
        if self._predicted is None:
            path = QPainterPath()
            path.addEllipse(QPointF(0, 0), 6, 6)
            pen = QPen(QColor("#45c0f8"), 2)
            self._predicted = self.scene().addPath(path, pen)
            self._predicted.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self._predicted.setVisible(predicted is not None)
        if predicted is not None:
            self._predicted.setPos(QPointF(*predicted))
        if marked is not None:
            self.set_crosshair(marked)
        if self._crosshair is not None:
            self._crosshair.setVisible(marked is not None)


class Pix4DSyncedView(QDialog):
    """Float a photo rail beside the survey cube and propose position refinements."""

    candidateRefined = Signal(object)
    marksChanged = Signal(object)

    def __init__(self, parent, manifest, *, project_to_camera, camera_to_project, mode="xyz", records=None,
                 camera_xy_factor=None, camera_z_factor=None, project_z_factor=1., seed_from_two=False,
                 photo_only=False, minimum_marks=5, survey_unit="meter"):
        super().__init__(parent, Qt.WindowType.Tool, objectName="pix4dSyncedPhotoWindow")
        self.setWindowTitle("Calibrated flight photos")
        self.resize(1050, 650)
        if mode not in {"xyz", "z"}:
            raise ValueError("Select XYZ or elevation-only photo refinement.")
        self.mode = mode
        if photo_only and mode != "xyz":
            raise ValueError("Photo-only surveying requires an XYZ fit.")
        self.photo_only = bool(photo_only)
        self.seed_from_two = seed_from_two or self.photo_only
        self._survey_unit = survey_unit if survey_unit in UNITS else "meter"
        self.manifest = manifest
        self._project_to_camera, self._camera_to_project = project_to_camera, camera_to_project
        self._camera_xy_factor = camera_xy_factor
        self._camera_z_factor, self._project_z_factor = camera_z_factor, project_z_factor
        self._root = Path(manifest["flights_root"])
        self._cameras = {camera["name"]: camera for camera in manifest["images"] if camera.get("path")}
        self._icons = {}
        self._predictions = {}
        self._candidate = None
        self._selected = None
        self._marks = {}
        self._fit = None
        self._triangulated = None
        self._projection_error = ""
        self._applied = False
        self._restore_marks(records)

        layout = QVBoxLayout(self)
        if self.photo_only:
            self.setWindowTitle("Survey from flight photos")
            options = QHBoxLayout()
            options.addWidget(_label("Mark the same feature in multiple calibrated photos, then record the fitted point."), 1)
            minimum = QLabel("Minimum photos")
            self.minimum_marks = QSpinBox(objectName="pix4dMinimumSurveyPhotos")
            self.minimum_marks.setRange(2, 99)
            self.minimum_marks.setValue(minimum_marks)
            self.minimum_marks.setKeyboardTracking(False)
            minimum.setBuddy(self.minimum_marks)
            options.addWidget(minimum)
            options.addWidget(self.minimum_marks)
            layout.addLayout(options)
        else:
            directions = ("Mark the same feature in two photos to project it into the other views. "
                          "Only clicked marks contribute to the adjustment." if self.seed_from_two else
                          "Click to mark the feature. Scroll to zoom and middle-drag to pan.")
            layout.addWidget(_label(directions))
        body = QSplitter(Qt.Orientation.Horizontal)
        primary = QWidget()
        column = QVBoxLayout(primary)
        column.setContentsMargins(0, 0, 0, 0)
        self.photo_name = _label("No covering photo")
        column.addWidget(self.photo_name)
        strip = QHBoxLayout()
        self.previous = QToolButton(objectName="pix4dPreviousPhoto")
        self.previous.setArrowType(Qt.ArrowType.LeftArrow)
        self.previous.setAccessibleName("Previous photo")
        self.previous.clicked.connect(lambda: self._step(-1))
        strip.addWidget(self.previous)
        self.view = _LinkedPhoto()
        self.view.setAccessibleName("Selected calibrated photo")
        self.view.pixelPicked.connect(self._mark)
        strip.addWidget(self.view, 1)
        self.following = QToolButton(objectName="pix4dNextPhoto")
        self.following.setArrowType(Qt.ArrowType.RightArrow)
        self.following.setAccessibleName("Next photo")
        self.following.clicked.connect(lambda: self._step(1))
        strip.addWidget(self.following)
        column.addLayout(strip, 1)
        self.readout = _label()
        column.addWidget(self.readout)
        body.addWidget(primary)

        rail_panel = QWidget()
        rail_layout = QVBoxLayout(rail_panel)
        rail_layout.setContentsMargins(0, 0, 0, 0)
        self.show_all = QCheckBox("Show all matched photos", objectName="pix4dShowAllMatchedPhotos")
        self.show_all.toggled.connect(self._refresh_cameras)
        self.show_all.setVisible(self.seed_from_two)
        rail_layout.addWidget(self.show_all)
        self.rail = QListWidget(objectName="pix4dSyncedPhotoTiles")
        self.rail.setAccessibleName("Calibrated photos covering this point")
        self.rail.setIconSize(QSize(128, 86))
        self.rail.setMinimumWidth(200)
        self.rail.setMaximumWidth(305)
        self.rail.currentItemChanged.connect(self._show_photo)
        rail_layout.addWidget(self.rail, 1)
        body.addWidget(rail_panel)
        body.setStretchFactor(0, 1)
        layout.addWidget(body, 1)

        self.status = _label()
        layout.addWidget(self.status)
        self.accuracy = _label()
        self.accuracy.setObjectName("pix4dPhotoFitRmse")
        self.accuracy.setToolTip("Fit residuals in the photos and the perpendicular distances to their calibrated sight rays.")
        layout.addWidget(self.accuracy)
        actions = QHBoxLayout()
        fit_view = QPushButton("Fit photo")
        fit_view.clicked.connect(self.view.fit_photo)
        actions.addWidget(fit_view)
        self.focus_feature = QPushButton("Focus feature")
        self.focus_feature.clicked.connect(self._focus_feature)
        self.focus_feature.setVisible(self.seed_from_two)
        actions.addWidget(self.focus_feature)
        self.unmark = QPushButton("Unmark photo")
        self.unmark.clicked.connect(self._unmark)
        actions.addWidget(self.unmark)
        actions.addStretch()
        self.apply = QPushButton("Record photo point…" if self.photo_only else
                                 "Use refined elevation" if mode == "z" else "Use refined point",
                                 objectName="pix4dUsePhotoFit")
        self.apply.clicked.connect(self._apply)
        if self.photo_only:
            self.apply.setDefault(True)
        actions.addWidget(self.apply)
        if self.photo_only:
            start_over = QPushButton("Clear marks", objectName="pix4dClearSurveyMarks")
            start_over.clicked.connect(self.clear_survey_marks)
            actions.addWidget(start_over)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        actions.addWidget(close)
        layout.addLayout(actions)
        for key, direction in (("Left", -1), ("Right", 1)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda side=direction: self._step(side))

        self._delay = QTimer(self, interval=90, singleShot=True)
        self._delay.timeout.connect(self._refresh_cameras)
        self._thumb_delay = QTimer(self, interval=35, singleShot=True)
        self._thumb_delay.timeout.connect(self._load_visible_thumbnails)
        self.rail.verticalScrollBar().valueChanged.connect(lambda _value: self._thumb_delay.start())
        if self.photo_only:
            self.minimum_marks.valueChanged.connect(self._minimum_changed)
        self._refresh_cameras()

    def clear_survey_marks(self):
        self.set_candidate(None, new_point=True)
        self._refresh_cameras()
        self.marksChanged.emit(self.snapshot())

    def _minimum_changed(self):
        self._applied = False
        self._refresh_cameras()
        self.marksChanged.emit(self.snapshot())

    def _restore_marks(self, records):
        if isinstance(records, dict) and records.get("calibration_id") == self.manifest.get("calibration_id"):
            for entry in records.get("marks", ()):
                if entry.get("image") in self._cameras and entry.get("pixel") is not None:
                    self._marks[entry["image"]] = entry["pixel"]

    def set_candidate(self, xyz, *, new_point=False, records=None):
        if new_point:
            self._marks.clear()
            self._applied = False
            self._triangulated = None
            self._restore_marks(records)
            self.apply.setEnabled(False)
        self._candidate = None if xyz is None else np.asarray(xyz, dtype=float)
        if self._candidate is not None and (self._candidate.shape != (3,) or not np.isfinite(self._candidate).all()):
            self._candidate = None
        if self.isVisible():
            self._delay.start()

    def showEvent(self, event):
        super().showEvent(event)
        self._delay.start()

    def closeEvent(self, event):
        self._delay.stop()
        self._thumb_delay.stop()
        super().closeEvent(event)

    def _thumb(self, name):
        if name not in self._icons:
            icon = QIcon()
            try:
                path = _photo_path(self._root, self._cameras[name])
                reader = QImageReader(str(path))
                reader.setAutoTransform(False)
                reader.setScaledSize(reader.size().scaled(self.rail.iconSize(), Qt.AspectRatioMode.KeepAspectRatio))
                image = reader.read()
                if not image.isNull():
                    icon = QIcon(QPixmap.fromImage(image))
            except ValueError:
                pass
            if len(self._icons) >= 72:
                self._icons.pop(next(iter(self._icons)))
            self._icons[name] = icon
        return self._icons[name]

    def _load_visible_thumbnails(self):
        if not self.seed_from_two or not self.isVisible():
            return
        first = max(0, self.rail.indexAt(QPoint(6, 2)).row())
        height = self.rail.viewport().height()
        for index in range(first, self.rail.count()):
            item = self.rail.item(index)
            rect = self.rail.visualItemRect(item)
            if rect.top() > height:
                break
            if rect.bottom() >= 0 and item.icon().isNull():
                item.setIcon(self._thumb(item.data(Qt.ItemDataRole.UserRole)))

    def _refresh_cameras(self):
        self._fit_marks()
        self._predictions = {}
        self._projection_error = ""
        nearby = []
        position = self._triangulated if self._triangulated is not None else self._candidate
        if position is not None:
            try:
                center = np.asarray(self._project_to_camera(position)) - self.manifest["offset"]
                units = _camera_units(self.manifest, self._camera_z_factor, self._camera_xy_factor)
                for name, camera in self._cameras.items():
                    pixel = project_raw_pixel(camera, center)
                    if pixel is not None:
                        distance = np.linalg.norm((center - camera["center"]) * units)
                        nearby.append((distance, name))
                        self._predictions[name] = pixel[:2]
            except (OSError, TypeError, ValueError, ProjError) as error:
                self._projection_error = str(error)

        existing = [self.rail.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.rail.count())]
        ranked = [name for _, name in sorted(nearby)]
        browse_all = (self.photo_only or (self.seed_from_two and position is not None)) and (
            not ranked or self.show_all.isChecked())
        covering = ranked if self._triangulated is not None else ranked[:18]
        self.show_all.setEnabled(bool(ranked and len(covering) < len(self._cameras)))
        if browse_all:
            keep = dict.fromkeys((*ranked, *self._cameras, *self._marks))
        else:
            keep = dict.fromkeys((*covering, *self._marks))
        if self.seed_from_two and self._marks:
            keep = dict.fromkeys((*(name for name in existing if name in keep), *keep))
        current = self._selected if self._selected in keep else next(iter(keep), None)
        if existing != list(keep):
            with QSignalBlocker(self.rail):
                self.rail.clear()
                for name in keep:
                    item = QListWidgetItem(Path(name).name)
                    if self.seed_from_two:
                        item.setSizeHint(QSize(0, self.rail.iconSize().height() + 12))
                    else:
                        item.setIcon(self._thumb(name))
                    item.setData(Qt.ItemDataRole.UserRole, name)
                    self.rail.addItem(item)
                    if name == current:
                        self.rail.setCurrentItem(item)
        self._show_photo(self.rail.currentItem())
        self._update_fit_summary()
        if self.seed_from_two:
            self._thumb_delay.start()

    def _show_photo(self, item, _old=None):
        name = item.data(Qt.ItemDataRole.UserRole) if item else None
        if name != self._selected:
            self._selected = name
            self.view.set_photo(None, 0, 0)
            self.photo_name.setText(name or "No covering photo")
            if name:
                row = self._cameras[name]
                try:
                    self.view.set_photo(_photo_path(self._root, row), row["width"], row["height"])
                except (OSError, ValueError) as error:
                    self.photo_name.setText(str(error))
            if self._triangulated is not None:
                self._focus_feature()
        self._update_overlays()

    def _focus_feature(self):
        marked = self._marks.get(self._selected)
        self.view.focus_feature(self._predictions.get(self._selected) if marked is None else marked)

    def _step(self, direction):
        if self.rail.count():
            self.rail.setCurrentRow((self.rail.currentRow() + direction) % self.rail.count())

    def _update_overlays(self):
        predicted = self._predictions.get(self._selected)
        marked = self._marks.get(self._selected)
        self.view.set_overlays(predicted, marked)
        self.unmark.setEnabled(marked is not None)
        self.focus_feature.setEnabled(predicted is not None or marked is not None)
        rows = self.rail.count() > 1
        self.previous.setEnabled(rows)
        self.following.setEnabled(rows)
        values = []
        if predicted is not None:
            label = "Synced prediction" if self._triangulated is not None else "Projected pick"
            values.append(f"{label} {predicted[0]:.1f}, {predicted[1]:.1f}")
        if marked is not None:
            values.append(f"Photo mark {marked[0]:.1f}, {marked[1]:.1f}")
        self.readout.setText(" · ".join(values) or ("" if self.photo_only else "Select a survey point to locate its raw photos."))

    def _fit_marks(self):
        def fit(marks, mode):
            return fit_photo_marks(self.manifest, marks, self._candidate, self._project_to_camera,
                                   self._camera_to_project, mode=mode, camera_xy_factor=self._camera_xy_factor,
                                   camera_z_factor=self._camera_z_factor, project_z_factor=self._project_z_factor,
                                   minimum_marks=self.minimum_marks.value() if self.photo_only else None)

        self._triangulated = None
        try:
            self._fit = fit(self._marks, "xyz" if self.seed_from_two else self.mode)
            if self.seed_from_two and self._fit["xyz"] is not None:
                self._triangulated = self._fit["xyz"]
                if self.mode == "z":
                    seed = self._fit
                    flagged = seed["review"]
                    self._fit = fit({name: pixel for name, pixel in self._marks.items() if name not in flagged}, "z")
                    if self._fit["xyz"] is None:
                        self._fit["message"] = "The photos are synced. Review the flagged marks or check horizontal placement to fit elevation at the survey XY."
                    elif flagged:
                        self._fit["message"] += f" · {len(flagged)} excluded by the photo fit"
                    self._fit["residuals"] = {**seed["residuals"], **self._fit["residuals"]}
                    self._fit["review"] = [*flagged, *self._fit["review"]]
        except (OSError, TypeError, ValueError, ProjError) as error:
            self._fit = dict(xyz=None, residuals={}, review=list(self._marks), message=str(error))

    def _update_fit_summary(self):
        message = self._fit["message"]
        if self._projection_error:
            message = self._projection_error
        elif self._candidate is not None and not self._predictions:
            if self.seed_from_two and self._triangulated is None and len(self._marks) < 2:
                message = "The starting control falls outside the predicted photo coverage. Find the feature in two matched photos."
            elif not self._marks:
                message = "No calibrated raw photo projects to this pick. Check the flight alignment."
        self.status.setText(message)
        pixels = self._fit.get("reprojection_rmse_px")
        distance = self._fit.get("ray_rmse_m")
        unit = {"meter": "m", "foot": "ft", "us_survey_foot": "ft US"}[self._survey_unit]
        accuracy = "RMSE —"
        if pixels is not None:
            accuracy = f"Fit RMSE {pixels:.2f} px reprojection"
            if distance is not None:
                accuracy += f" · {distance / UNITS[self._survey_unit]:.4f} {unit} to the sight rays"
            accuracy += f" · {self._fit['used_mark_count']} photos"
        self.accuracy.setText(accuracy)
        self.apply.setEnabled(self._fit["xyz"] is not None)
        flagged = set(self._fit["review"])
        for index in range(self.rail.count()):
            item = self.rail.item(index)
            name = item.data(Qt.ItemDataRole.UserRole)
            marked = name in self._marks
            error = self._fit["residuals"].get(name)
            label = "Review" if name in flagged else "Marked" if marked else ""
            suffix = f" · {error:.1f} px" if error is not None else ""
            item.setText(f"{Path(name).name}\n{label}{suffix}" if label else Path(name).name)
            item.setBackground(QColor("#785529") if name in flagged else QColor("#27533b") if marked else QColor(Qt.GlobalColor.transparent))
            if marked:
                item.setForeground(QColor("#ffffff"))
            else:
                item.setForeground(self.rail.palette().text())
            item.setToolTip(name)
        self._update_overlays()

    def snapshot(self):
        result = {"calibration_id": self.manifest.get("calibration_id"), "mode": self.mode,
                "candidate": self._candidate.tolist() if self._candidate is not None else None,
                "fitted_xyz": self._fit["xyz"], "applied": self._applied,
                "marks": [{"image": name, "pixel": list(pixel), "residual_px": self._fit["residuals"].get(name),
                           "review": name in self._fit["review"]} for name, pixel in self._marks.items()]}
        if self.seed_from_two:
            result["triangulated_xyz"] = self._triangulated
        for name in ("reprojection_rmse_px", "ray_rmse_m", "used_mark_count"):
            if name in self._fit:
                result[name] = self._fit[name]
        if self.photo_only:
            result["minimum_marks"] = self.minimum_marks.value()
        return result

    def _mark(self, pixel):
        if self._selected and (self._candidate is not None or self.photo_only):
            self._marks[self._selected] = list(pixel)
            self._applied = False
            if self.seed_from_two:
                self._refresh_cameras()
            else:
                self._fit_marks()
                self._update_fit_summary()
            self.marksChanged.emit(self.snapshot())

    def _unmark(self):
        if self._selected in self._marks:
            del self._marks[self._selected]
            self._applied = False
            self._refresh_cameras()
            self.marksChanged.emit(self.snapshot())

    def _apply(self):
        if (xyz := self._fit["xyz"]) is not None:
            self._applied = True
            self.marksChanged.emit(self.snapshot())
            self.candidateRefined.emit(xyz)
