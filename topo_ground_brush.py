"""Paint ground sample areas on the TOPO surface and review the proposed shots."""

from math import ceil
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout

from topo_ground_sampling import DEFAULT_GROUND_ANGLE_DEG, MAX_GROUND_ANGLE_DEG, sample_ground_mesh


_FOOT_M = .3048
_EMPTY_POINTS = np.empty((0, 3))
_EMPTY_RADII = np.empty(0)


class _PreviewSignals(QObject):
    finished = Signal(int, object, str)


class _PreviewJob(QRunnable):
    def __init__(self, revision, geometry, origin, factors, centers, radii, spacing, angle):
        super().__init__()
        self.revision = revision
        self.geometry = geometry
        self.origin, self.factors = origin, factors
        self.centers, self.radii = centers, radii
        self.spacing, self.angle = spacing, angle
        self.cancelled = Event()
        self.signals = _PreviewSignals()

    @Slot()
    def run(self):
        points, error = _EMPTY_POINTS, ""
        try:
            vertices, triangles = self.geometry
            xyz = (vertices - self.origin) * self.factors
            centers = (self.centers[:, :2] - self.origin[:2]) * self.factors[:2]
            local = sample_ground_mesh(xyz, triangles, centers, self.radii * self.factors[0],
                                       spacing_m=self.spacing, max_angle_deg=self.angle,
                                       cancelled=self.cancelled.is_set)
            points = local / self.factors + self.origin
        except Exception as problem:
            if not self.cancelled.is_set():
                error = str(problem) or "There is insufficient memory for this selection. Increase the point spacing."
        self.signals.finished.emit(self.revision, points, error)


def _spin(name, minimum, maximum, value, decimals):
    control = QDoubleSpinBox(objectName=name)
    control.setDecimals(decimals)
    control.setRange(minimum, maximum)
    control.setValue(value)
    control.setKeyboardTracking(False)
    return control


class GroundBrush(QObject):
    """Manage paint strokes, editable sample previews, and the Store request."""

    activeChanged = Signal(bool)

    def __init__(self, workspace):
        super().__init__(workspace)
        self.workspace = workspace
        self.active = False
        self.frame = None
        self.geometry = None
        self._factors = np.ones(3)
        self._origin = np.zeros(3)
        self._centers = []
        self._radii = []
        self._removed = set()
        self._preview = _EMPTY_POINTS
        self._last_center = None
        self._ctrl_stroke = False
        self._hover = None
        self._job = None
        self._revision = 0
        self._needs_preview = False
        self._timer = QTimer(self)
        self._timer.setInterval(140)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start_preview)
        self.dialog = self._build_dialog()

    def _build_dialog(self):
        dialog = QDialog(self.workspace, Qt.WindowType.Tool, objectName="topoGroundBrush")
        dialog.setWindowTitle("Ground Point Brush")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        self.radius = _spin("topoGroundBrushRadius", .01, 5000., 5. * _FOOT_M, 4)
        self.radius.setToolTip("Set the radius for new brush strokes. Existing strokes keep the radius used to paint them.")
        self.spacing = _spin("topoGroundSampleSpacing", .01, 1000., 2. * _FOOT_M, 4)
        self.spacing.setToolTip("Set the horizontal grid spacing between ground shots.")
        self.angle = _spin("topoGroundMaximumAngle", 0., MAX_GROUND_ANGLE_DEG, DEFAULT_GROUND_ANGLE_DEG, 2)
        self.angle.setSuffix("°")
        self.angle.setSingleStep(.25)
        self.angle.setKeyboardTracking(True)
        self.angle.setToolTip("Limit the change in surface angle between a sampled triangle and its edge neighbors. "
                              "Valid angle edits refresh the painted preview.")
        form.addRow("Brush radius", self.radius)
        form.addRow("Point spacing", self.spacing)
        form.addRow("Maximum angle change", self.angle)
        layout.addLayout(form)
        instructions = QLabel("Paint in Top to select the TIN area. Ctrl+click a preview point to remove it.")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.status = QLabel(objectName="topoGroundBrushStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.preview_button = buttons.addButton("Preview", QDialogButtonBox.ButtonRole.ActionRole)
        self.preview_button.setObjectName("topoPreviewGroundPoints")
        self.clear_button = buttons.addButton("Clear", QDialogButtonBox.ButtonRole.ResetRole)
        self.clear_button.setObjectName("topoClearGroundBrush")
        self.store_button = buttons.addButton("Store Points…", QDialogButtonBox.ButtonRole.ActionRole)
        self.store_button.setObjectName("topoStoreGroundPoints")
        self.store_button.setToolTip("Choose the first point number and record the remaining preview points.")
        for button in buttons.buttons():
            button.setAutoDefault(False)
        self.preview_button.clicked.connect(self._schedule_preview)
        self.clear_button.clicked.connect(self.clear)
        self.store_button.clicked.connect(self._store)
        buttons.rejected.connect(dialog.reject)
        dialog.finished.connect(lambda: self.cancel(announce=True))
        layout.addWidget(buttons)
        self.radius.valueChanged.connect(self._update_overlay)
        self.spacing.valueChanged.connect(self._spacing_changed)
        self.angle.valueChanged.connect(self._schedule_preview)
        return dialog

    def begin(self):
        workspace = self.workspace
        if self.active:
            self.dialog.show()
            self.dialog.raise_()
            return True
        if workspace.sample is None or workspace.candidate is None or workspace._render_paused:
            workspace.statusBar().showMessage("Pick a point in the cloud to load a TIN for the brush.", 5000)
            return False
        if workspace.editing or workspace.geometry_pick_active or workspace._alignment is not None or workspace._cloud_match:
            workspace.statusBar().showMessage("Finish the active point or geometry edit first.", 5000)
            return False
        workspace.profile_tools.cancel()
        workspace._close_shot_popup()
        old_factor = self._factors[0]
        self._factors = np.asarray(workspace.sample.factors, dtype=float).copy()
        self._origin = workspace.candidate.copy()
        factor = self._factors[0]
        for control, maximum in ((self.radius, 5000.), (self.spacing, 1000.)):
            physical = control.value() * old_factor
            blocked = control.blockSignals(True)
            control.setRange(.01 / factor, maximum / factor)
            control.setValue(physical / factor)
            control.setSuffix(f" {workspace._units[0] or 'm'}")
            control.blockSignals(blocked)
        self.active = True
        self.activeChanged.emit(True)
        workspace.docks["top"].show()
        self.install(workspace.plots["top"].frame)
        self.dialog.show()
        workspace.plots["top"].setFocus()
        workspace._queue_render()
        return True

    def install(self, frame):
        if not self.active:
            return
        surface = frame.terrain_surface if frame is not None else None
        geometry = getattr(surface, "geometry", None)
        if geometry is not None and not len(geometry[1]):
            geometry = None
        changed = (geometry is None) != (self.geometry is None)
        if geometry is not None and self.geometry is not None:
            changed = any(current is not previous for current, previous in zip(geometry, self.geometry, strict=True))
        self.frame, self.geometry = frame, geometry
        if changed:
            self._preview = _EMPTY_POINTS
            self._schedule_preview()
        else:
            self._refresh_status()
        self._update_overlay()

    def _xyz_at(self, pixel):
        if pixel is None or self.frame is None:
            return None
        return self.frame.unproject(pixel, self.frame.reference_xyz)

    def hover(self, pixel):
        if self.active:
            self._hover = self._xyz_at(pixel)
            self._update_overlay()

    def pointer(self, pixel, modifiers=None, dragging=False):
        if not self.active:
            return False
        ctrl = modifiers is not None and bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        if ctrl or self._ctrl_stroke:
            if not self._ctrl_stroke:
                self._remove_nearest(pixel)
            self._ctrl_stroke = True
            return True
        if self.geometry is None:
            self._refresh_status()
            return True
        xyz = self._xyz_at(pixel)
        if xyz is None:
            return True
        self._hover = xyz
        radius = self.radius.value()
        if self._last_center is None:
            stamps = (xyz,)
        else:
            distance = np.linalg.norm(xyz[:2] - self._last_center[:2])
            if distance < radius / 3.:
                return True
            steps = max(1, ceil(distance / (radius / 2.)))
            stamps = np.linspace(self._last_center, xyz, steps + 1)[1:]
        self._centers.extend(stamps)
        self._radii.extend([radius] * len(stamps))
        self._last_center = xyz
        self._update_overlay()
        self._schedule_preview()
        return True

    def release(self):
        self._last_center = None
        self._ctrl_stroke = False

    def _spacing_changed(self):
        self._removed.clear()
        self._preview = _EMPTY_POINTS
        self._update_overlay()
        self._schedule_preview()

    def _grid_keys(self, points):
        return np.rint((points[:, :2] - self._origin[:2]) / self.spacing.value()).astype(np.int64)

    def _remove_nearest(self, pixel):
        if self.frame is None or not len(self._preview):
            return
        plotted = self.frame.project(self._preview)
        distance = np.linalg.norm(plotted - pixel, axis=1)
        closest = int(distance.argmin())
        if distance[closest] * self.workspace._render_scale > 10.:
            return
        self._removed.add(tuple(self._grid_keys(self._preview[closest:closest + 1])[0]))
        self._preview = np.delete(self._preview, closest, axis=0)
        self._update_overlay()
        self._refresh_status()

    def _schedule_preview(self):
        self._revision += 1
        self._needs_preview = self.active and self.geometry is not None and bool(self._centers)
        if self._job is not None:
            self._job.cancelled.set()
        if self._needs_preview:
            self._timer.start()
        self._refresh_status()

    def _start_preview(self):
        if not self._needs_preview or self._job is not None:
            return
        self._needs_preview = False
        self._job = _PreviewJob(self._revision, self.geometry, self._origin, self._factors,
                                np.asarray(self._centers), np.asarray(self._radii),
                                self.spacing.value() * self._factors[0], self.angle.value())
        self._job.signals.finished.connect(self._preview_finished)
        self.workspace.set_preview_busy(self, True)
        QThreadPool.globalInstance().start(self._job)
        self._refresh_status()

    @Slot(int, object, str)
    def _preview_finished(self, revision, points, error):
        self._job = None
        self.workspace.set_preview_busy(self, False)
        if self.active and revision == self._revision:
            if self._removed:
                keep = np.fromiter((tuple(key) not in self._removed for key in self._grid_keys(points)), dtype=bool,
                                   count=len(points))
                points = points[keep]
            self._preview = points
            self._update_overlay()
            self._refresh_status(error)
        if self._needs_preview and not self._timer.isActive():
            self._timer.start()

    def _update_overlay(self):
        top = self.workspace.plots["top"]
        top.ground_preview = self._preview
        top.ground_brush_centers = np.asarray(self._centers) if self._centers else _EMPTY_POINTS
        top.ground_brush_radii = np.asarray(self._radii) if self._radii else _EMPTY_RADII
        top.ground_brush_hover = self._hover
        top.ground_brush_radius = self.radius.value()
        top.update()

    def _refresh_status(self, error=""):
        can_preview = self.active and self.geometry is not None and bool(self._centers)
        busy = self._needs_preview or (self._job is not None and self._job.revision == self._revision)
        self.preview_button.setEnabled(can_preview)
        self.clear_button.setEnabled(bool(self._centers))
        self.store_button.setEnabled(can_preview and not busy and bool(len(self._preview)) and not error)
        if error:
            self.status.setText(error)
        elif self.geometry is None:
            self.status.setText("Waiting for supported TIN triangles in the Top view.")
        elif not self._centers:
            self.status.setText("Drag the brush over the surface to preview ground points.")
        elif busy:
            self.status.setText("Sampling the selected surface…")
        else:
            count = len(self._preview)
            self.status.setText(f"{count:,} ground points ready to store." if count else
                                "No eligible grid points in the painted area. Adjust the angle or spacing, or paint another area.")

    def _store(self):
        if self.store_button.isEnabled():
            self.workspace.promoteGroundRequested.emit(self._preview.copy())

    def training_settings(self):
        factor = float(self._factors[0])
        return {"spacing_m": self.spacing.value() * factor,
                "max_angle_deg": self.angle.value(),
                "brush_radius_m": self.radius.value() * factor,
                "painted_radii_m": sorted({radius * factor for radius in self._radii})}

    def stored(self):
        self.cancel()

    def clear(self):
        self.release()
        self._centers.clear()
        self._radii.clear()
        self._removed.clear()
        self._preview = _EMPTY_POINTS
        self._schedule_preview()
        self._update_overlay()

    def cancel(self, announce=False, rerender=True):
        if not self.active:
            return
        self.active = False
        self.geometry = self.frame = self._hover = None
        self.clear()
        self._timer.stop()
        self.dialog.close()
        self.activeChanged.emit(False)
        if rerender:
            self.workspace._queue_render()
        if announce:
            self.workspace.statusBar().showMessage("Ground point selection cancelled.", 5000)
