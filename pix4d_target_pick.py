"""Read-only WYLAS map and TOPO pickers for PIX4D alignment control."""

from dataclasses import replace
from math import isfinite

import numpy as np
from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout)

from cloud_detail import CloudDetail
from dialogs import UNIT_SUFFIX
from geo_io import CoordinateFrame
from survey_store import available_controls
from survey_targets import GroupedTopoSource, RenderTargets, grouped_targets
from topo_render import TopoSource
from topo_workspace import TopoWorkspace
from viewport import SurveyViewport


class PhotoTargetPicker(QDialog):
    """Pick an XYZ in the active project without modifying its sources or draft shots."""

    def __init__(self, host, parent, *, require_z=True):
        super().__init__(parent, objectName="pix4dTargetPicker")
        self.setWindowTitle("Pick survey target" if require_z else "Pick survey XY target")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(940, 680)
        self.project = host.project
        self.frame = CoordinateFrame(self.project)
        self.xy_unit = UNIT_SUFFIX[self.frame.horizontal_unit]
        self.z_unit = UNIT_SUFFIX[self.frame.vertical_unit]
        self.result_point = None
        self.require_z = require_z
        self._topo = None

        root = QVBoxLayout(self)
        self.targets = RenderTargets(self)
        self.targets.set_project(self.project)
        root.addWidget(self.targets)
        toolbar = QHBoxLayout()
        self.pick_mode = QComboBox(objectName="pix4dTargetMode")
        self.pick_mode.addItem("LAS return", "cloud")
        self.pick_mode.addItem("Orthophoto XY", "imagery")
        toolbar.addWidget(self.pick_mode)
        self.saved = QComboBox(objectName="pix4dSavedTarget")
        self.saved.addItem("Choose a saved survey point…", None)
        self._populate_saved()
        toolbar.addWidget(self.saved, 1)
        fit = QPushButton("Fit target")
        toolbar.addWidget(fit)
        root.addLayout(toolbar)

        self.view = SurveyViewport()
        self.view.setObjectName("pix4dTargetMap")
        self.view.top_locked = True
        self.view.pick_mode = True
        original = host.viewer
        self.view.clouds = dict(original.clouds)
        self.view.cloud_channels = dict(original.cloud_channels)
        self.view.source_extents = dict(original.source_extents)
        self.view.images = dict(original.images)
        self.view.center = original.center.copy()
        self.view.scale = original.scale
        self.view.z_ratio = self.frame.vertical_factor / self.frame.horizontal_factor
        self.view.horizontal_factor = self.frame.horizontal_factor
        self.view.unit = self.xy_unit
        self.view.point_style = original.point_style
        self.view.elevation_band = original.elevation_band
        self.view.point_budget = min(original.point_budget, 600_000)
        self.view.draft_points = list(self.project.draft_shots)
        self.view.control_points = [point for point in available_controls(self.project)
                                    if point.get("height_reference") != "ellipsoid"]
        root.addWidget(self.view, 1)

        coordinates = QHBoxLayout()
        self.fields = []
        for axis, unit in zip("ENZ", (self.xy_unit, self.xy_unit, self.z_unit), strict=True):
            label = QLabel(f"{axis} ({unit})")
            field = QLineEdit(objectName=f"pix4dTarget{axis}")
            label.setBuddy(field)
            field.textChanged.connect(self._update_actions)
            self.fields.append(field)
            coordinates.addWidget(label)
            coordinates.addWidget(field)
        self.refine = QPushButton("Refine in TOPO…", objectName="pix4dRefineTarget")
        self.refine.clicked.connect(self._open_refine)
        coordinates.addWidget(self.refine)
        root.addLayout(coordinates)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.use_point = buttons.addButton("Use target" if require_z else "Use target XY",
                                           QDialogButtonBox.ButtonRole.AcceptRole)
        self.use_point.setObjectName("pix4dUseTarget")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        sources = dict(host.cloud_detail.sources)
        self._sources = {item.id: sources[item.id] if item.id in sources else
                         TopoSource(replace(item, classification="all"), self.frame)
                         for item in self.project.datasets if item.kind in {"LAS", "LAZ"} and not item.missing}
        self.details = CloudDetail(self.view, budget=self.view.point_budget)
        self.details.warning.connect(self.status.setText)
        self.details.set_sources(self._sources)
        self.targets.changed.connect(self._update_targets)
        self.targets.refreshRequested.connect(self.details.refresh_display)
        self.pick_mode.currentIndexChanged.connect(self._update_targets)
        self.view.positionPicked.connect(self._map_pick)
        self.saved.currentIndexChanged.connect(self._saved_pick)
        fit.clicked.connect(self._fit)
        if not self.targets.selected_ids()[0] and self.targets.selected_ids()[1]:
            self.pick_mode.setCurrentIndex(self.pick_mode.findData("imagery"))
        self._update_targets()

    def _populate_saved(self):
        drafted = {shot.id: (shot.source_point_name or str(shot.point_number), shot.code, shot.xyz)
                   for shot in self.project.draft_shots}
        for item in available_controls(self.project):
            if item.get("height_reference") != "ellipsoid":
                drafted.setdefault(item["id"], (str(item["label"]), item.get("description", ""), item["xyz"]))
        for name, info, xyz in drafted.values():
            if len(xyz) == 3 and all(isfinite(value) for value in xyz):
                label = f"{name} · {xyz[2]:,.3f} {self.z_unit}"
                self.saved.addItem(f"{label} · {info}" if info else label, list(xyz))

    def _update_targets(self, *_):
        cloud, images = self.targets.selected_ids()
        self.view.show_points = self.pick_mode.currentData() == "cloud" and bool(cloud)
        self.view.set_scene(self.project.features, {*cloud, *images})
        self.details.set_suspended(not self.view.show_points)
        if self.view.show_points:
            tip = "Click near a displayed LAS return. Use Refine in TOPO for the linked detail views."
        elif images:
            tip = ("Click the orthophoto for XY. Enter the survey Z or refine it against the selected cloud."
                   if self.require_z else "Click the orthophoto for the survey XY.")
        else:
            tip = "Choose a point cloud or orthophoto, select a saved survey point, or enter ENZ."
        self.status.setText(tip)
        self._update_actions()

    def _fit(self):
        old = self.view.show_points
        if self.pick_mode.currentData() == "imagery" and self.targets.selected_ids()[1]:
            image_ids = self.targets.selected_ids()[1]
            corners = [self.view.images[key][1] for key in image_ids if key in self.view.images]
            if corners:
                xy = np.concatenate(corners)
                self.view.fit_xyz(np.column_stack((xy, np.full(len(xy), self.view.center[2]))))
                return
        self.view.show_points = bool(self.targets.selected_ids()[0])
        self.view.fit()
        self.view.show_points = old

    @staticmethod
    def _value(field):
        value, valid = QLocale.c().toDouble(field.text())
        return value if valid and isfinite(value) else None

    def _values(self):
        return [self._value(field) for field in self.fields]

    def _update_actions(self, *_):
        east, north, z = self._values()
        xy_ready = east is not None and north is not None
        self.use_point.setEnabled(xy_ready and (z is not None or not self.require_z))
        self.refine.setEnabled(xy_ready and any(key in self._sources for key in self.targets.selected_ids()[0]))
        self.view.draft_candidate = [east, north, z if z is not None else self.view.center[2]] if xy_ready else None
        self.view.update()

    def _fill(self, xyz):
        for field, value in zip(self.fields, xyz, strict=True):
            field.setText(f"{value:.8f}" if value is not None else "")

    def _saved_pick(self):
        if (point := self.saved.currentData()) is not None:
            self._fill(point)
            self.status.setText("Saved survey point selected. Review its coordinates before using it.")

    def _map_pick(self, east, north):
        cloud, images = self.targets.selected_ids()
        if self.pick_mode.currentData() == "cloud":
            pixel = self.view.project([[east, north, self.view.center[2]]])[0]
            hit = self.view.nearest_visible_point(pixel, keys=set(cloud))
            if hit is None:
                self.status.setText("No displayed return near that click. Zoom in or choose Orthophoto XY.")
                return
            self._fill(hit[1])
            self.status.setText("LAS target selected. Refine in TOPO or use this XYZ.")
        else:
            if not any(self._in_image(self.view.images[key][1], east, north) for key in images if key in self.view.images):
                self.status.setText("Click within a loaded orthophoto or enter the target coordinates.")
                return
            self._fill([east, north, self._value(self.fields[2])])
            self.status.setText("Orthophoto XY selected. Enter a known Z or refine against the selected cloud."
                                if self.require_z else "Orthophoto XY selected.")

    @staticmethod
    def _in_image(corners, east, north):
        origin, right, bottom = corners[:3]
        try:
            uv = np.linalg.solve(np.column_stack((right - origin, bottom - origin)), [east - origin[0], north - origin[1]])
        except np.linalg.LinAlgError:
            return False
        return bool(np.all((0 <= uv) & (uv <= 1)))

    def _initial_height(self, east, north, cloud):
        # A coarse measured return seeds the cube. The operator checks the actual point in TOPO.
        points = [self.view.clouds[key][0] for key in cloud if key in self.view.clouds and len(self.view.clouds[key][0])]
        if not points:
            return None
        nearest = []
        for array in points:
            distance = np.square(array[:, :2] - [east, north]).sum(axis=1)
            index = int(np.argmin(distance))
            nearest.append((distance[index], array[index, 2]))
        closest, z = min(nearest)
        return float(z) if closest <= (15. / self.frame.horizontal_factor) ** 2 else None

    def _open_refine(self):
        east, north, z = self._values()
        cloud, images = self.targets.selected_ids()
        sources = [self._sources[key] for key in cloud if key in self._sources]
        if self._topo is not None or east is None or north is None or not sources:
            return
        if z is None:
            z = self._initial_height(east, north, cloud)
            if z is None:
                self.status.setText("Enter an approximate survey elevation to center the TOPO cube.")
                return
        source = (sources[0] if len(sources) == 1 else
                  GroupedTopoSource(sources, key=self.targets.selection()[0], label=self.targets.cloud.currentText()))
        topo = self._topo = TopoWorkspace(self)
        topo.setWindowTitle("Refine PIX4D survey target in TOPO")
        topo.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        topo.setWindowModality(Qt.WindowModality.WindowModal)
        topo.setStyleSheet(self.styleSheet())
        topo.set_geometry_pick_mode("Use target")
        topo.set_point_budget(self.view.point_budget)
        topo.set_survey(source, [east, north, z], self.project.features,
                        units=self.xy_unit, vertical_units=self.z_unit, provenance={"method": "PIX4D alignment target"})
        topo.set_survey_shots(self.project.draft_shots)
        topo.render_targets.set_project(self.project)
        topo.render_targets.set_selection(cloud_ids=cloud, imagery_ids=images)
        # The picker owns these targets, and TOPO changes only the current candidate.
        topo.render_targets.cloud.setEnabled(False)
        topo.render_targets.imagery.setEnabled(False)
        imagery = [item for item in self.project.datasets if item.id in images and not item.missing]
        topo.set_plan_sources(self.project, imagery)
        overviews = [self.view.images[key] for key in images if key in self.view.images]
        if overviews:
            topo.set_plan_imagery([(self.targets.imagery.currentText(), overviews)])
        topo.geometryPointAccepted.connect(self._use_refined)
        topo.closed.connect(self._refine_closed)
        cancel = QShortcut(QKeySequence("Escape"), topo)
        cancel.activated.connect(topo.close)
        topo.show()
        screen = topo.screen()
        if screen is not None:
            extent = screen.availableGeometry().size()
            topo.resize(min(topo.width(), extent.width()), min(topo.height(), extent.height()))
        topo.raise_()
        topo.activateWindow()

    def _use_refined(self, xyz):
        self._fill(xyz)
        self._topo.close()
        self.status.setText("Refined target ready. Use it or refine again.")

    def _refine_closed(self):
        self._topo = None

    def accept(self):
        point = self._values()[:3 if self.require_z else 2]
        if all(value is not None for value in point):
            self.result_point = point
            super().accept()

    def done(self, result):
        if self._topo is not None:
            self._topo.close()
        self.details.set_suspended(True)
        super().done(result)


def begin_photo_target_pick(host, parent, on_accept, on_cancel, *, require_z=True):
    """Open a child picker and return a single project-coordinate result asynchronously."""
    if host.thread is not None or host._saving:
        on_cancel()
        return None
    picker = PhotoTargetPicker(host, parent, require_z=require_z)

    def finished(result):
        if result == QDialog.DialogCode.Accepted and picker.result_point is not None:
            on_accept(picker.result_point)
        else:
            on_cancel()

    picker.finished.connect(finished)
    picker.open()
    return picker
