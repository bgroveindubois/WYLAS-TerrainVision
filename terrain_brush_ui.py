"""Terrain paint controls for the main map and the project TIN revision tree."""

from dataclasses import asdict

import numpy as np
import shapely
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDockWidget, QFormLayout, QFrame, QGridLayout, QLabel, QMenu,
                               QPushButton, QScrollArea, QSpinBox, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import dialogs
from project_tin import project_tin_frame, select_tin_version
from site_ground_export import SiteGroundSettings
from site_profile_export import DEFAULT_CLASSIFY_DISTANCE_M, SiteProfileSettings
from terrain_brush import TerrainBrushStroke, TerrainRecoveryOptions, brush_footprint
from terrain_brush_workspace import (BRUSH_LABELS, UNCHANGED_CONTOURS_NOTICE, apply_project_terrain_brush,
                                     brush_display_points, virtual_ground_layers)
from terrain_drainage import DEFAULT_DRAINAGE_RADIUS_M
from terrain_ground_finish import (DEFAULT_GROUND_SMOOTHING_MAX_M, DEFAULT_ROUGHNESS_NEIGHBORS,
                                   DEFAULT_ROUGHNESS_THRESHOLD_M)
from terrain_ground_sampling import OCTREE_MAX_LEVEL, sparse_ground_cell_size
from topo_profiles import SECTION_PRESETS


_MODES = (
    ("delete", "#ff6269"),
    ("smooth", "#52aaff"),
    ("restore", "#66df9b"),
    ("recover", "#e867c7"),
    ("drainage", "#c5a2ff"),
    ("thin", "#efc870"),
)
_RECOVERY_METHODS = {"double-grid": "Double Grid", "cloth": "Cloth simulation", "bridge": "Bridge breaklines"}


class _TerrainBrushDock(QDockWidget):
    closed = Signal()

    def closeEvent(self, event):
        super().closeEvent(event)
        if event.isAccepted():
            self.closed.emit()


class TerrainBrushPanel:
    def __init__(self, explorer, layout):
        self.explorer = explorer
        self.host = explorer.host
        self.model_id = None
        self.queued = {}
        self.preview = None
        self.preview_key = None
        self.frame = None
        self.thumb = QPushButton("Terrain brush", objectName="openTerrainBrush")
        self.thumb.clicked.connect(self.toggle)
        layout.addWidget(self.thumb)

        self.panel = QWidget(objectName="terrainBrushPanel")
        self.dock = _TerrainBrushDock("Terrain brush", self.host, objectName="terrainBrushDock")
        self.dock.setWidget(self.panel)
        self.host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.hide()
        self.dock.closed.connect(self.close)
        body = QVBoxLayout(self.panel)
        body.setContentsMargins(6, 4, 6, 6)
        self.scroll = QScrollArea(objectName="terrainBrushScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings = QWidget()
        self.scroll.setWidget(settings)
        body.addWidget(self.scroll, 1)
        scroll_body = QVBoxLayout(settings)
        scroll_body.setContentsMargins(2, 2, 4, 0)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        scroll_body.addLayout(form)
        self.mode = QComboBox(objectName="terrainBrushMode")
        for mode, color in _MODES:
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(color))
            self.mode.addItem(QIcon(swatch), BRUSH_LABELS[mode], mode)
        form.addRow("Paint", self.mode)
        self.radius = dialogs.number(5., .01, 10_000.)
        self.radius.setObjectName("terrainBrushRadius")
        form.addRow("Brush radius", self.radius)
        self.strength = dialogs.number(.1, .001, 100.)
        self.strength.setObjectName("terrainBrushMaxAdjustment")
        form.addRow("Maximum elevation change", self.strength)
        self.roughness = QCheckBox("Smooth only rough areas", objectName="terrainBrushRoughness")
        self.roughness.setToolTip("Move a painted TIN vertex only if its elevation departs from a local plane "
                                  "fitted to the connected neighbors.")
        form.addRow(self.roughness)
        self.roughness_neighbors = QSpinBox(objectName="terrainBrushRoughnessNeighbors")
        self.roughness_neighbors.setRange(3, 64)
        self.roughness_neighbors.setValue(DEFAULT_ROUGHNESS_NEIGHBORS)
        self.roughness_neighbors.setToolTip("Number of neighboring vertices reached along supported TIN edges.")
        form.addRow("Connected neighbors", self.roughness_neighbors)
        self.roughness_threshold = dialogs.number(.05, .0001, 10_000., 6)
        self.roughness_threshold.setObjectName("terrainBrushRoughnessThreshold")
        self.roughness_threshold.setToolTip("Minimum vertical deviation from the local plane, in project elevation units.")
        form.addRow("Roughness threshold", self.roughness_threshold)
        self.sphere = dialogs.number(6.75, .01, 1_000.)
        self.sphere.setObjectName("terrainBrushSphereRadius")
        form.addRow("Rolling-ball radius", self.sphere)
        self.octree = QSpinBox(objectName="terrainBrushOctreeLevel")
        self.octree.setRange(1, OCTREE_MAX_LEVEL)
        self.octree.setValue(17)
        form.addRow("Octree level", self.octree)
        self.cell = QLabel(objectName="terrainBrushOctreeCell")
        form.addRow("Octree cell", self.cell)
        self.recovery_method = QComboBox(objectName="terrainBrushRecoveryMethod")
        for key, label in _RECOVERY_METHODS.items():
            self.recovery_method.addItem(label, key)
        form.addRow("Recover using", self.recovery_method)
        self.grid_preset = QComboBox(objectName="terrainBrushRecoveryGridPreset")
        for key, (label, _) in SECTION_PRESETS.items():
            self.grid_preset.addItem(label, key)
        form.addRow("Profile preset", self.grid_preset)
        self.grid_outliers = QCheckBox("Remove profile outliers", objectName="terrainBrushRecoveryProfileOutliers")
        self.grid_outliers.setChecked(SiteProfileSettings().remove_profile_outliers)
        form.addRow(self.grid_outliers)
        self.cloth_iterations = QSpinBox(objectName="terrainBrushRecoveryClothIterations")
        self.cloth_iterations.setRange(1, 10_000)
        self.cloth_iterations.setValue(SiteGroundSettings().cloth_iterations)
        form.addRow("Cloth iterations", self.cloth_iterations)
        self.cloth_slope = QCheckBox("Slope processing", objectName="terrainBrushRecoveryClothSlope")
        self.cloth_slope.setChecked(SiteGroundSettings().cloth_slope)
        form.addRow(self.cloth_slope)
        self.recovery_neighbors = QSpinBox(objectName="terrainBrushRecoveryNeighbors")
        self.recovery_neighbors.setRange(2, 1_000)
        self.recovery_neighbors.setValue(SiteGroundSettings().sor_neighbors)
        form.addRow("Outlier neighbors", self.recovery_neighbors)
        self.recovery_sigma = dialogs.number(SiteGroundSettings().sor_sigma, 0., 20.)
        self.recovery_sigma.setObjectName("terrainBrushRecoverySigma")
        form.addRow("Outlier standard deviations", self.recovery_sigma)
        self.recovery_distances = {}
        for key, label, vertical, upper in (
            ("grid_interval", "Section interval", False, 1_000.),
            ("grid_thickness", "Section thickness", False, 100.),
            ("grid_tolerance", "Profile fit tolerance", True, 10.),
            ("grid_distance", "Distance from fitted TIN", True, 100.),
            ("cloth_spacing", "Cloth resolution", False, 1_000.),
            ("cloth_distance", "Cloth distance threshold", True, 100.),
            ("bridge_spacing", "Bridge sample spacing", False, 1_000.),
            ("bridge_gap", "Maximum bridge span", False, 1_000.),
        ):
            field = dialogs.number(1., .0001, upper, digits=5)
            field.setObjectName("terrainBrushRecovery" + "".join(word.capitalize() for word in key.split("_")))
            form.addRow(label, field)
            self.recovery_distances[key] = field, vertical, upper
        self.points_only = QCheckBox("Isolate Class 7 points", objectName="terrainBrushClass7Only")
        self.points_only.setChecked(True)
        form.addRow(self.points_only)
        self.show_contours = QCheckBox("Show contours while painting", objectName="terrainBrushShowContours")
        self.show_contours.setChecked(True)
        form.addRow(self.show_contours)
        self.original = QCheckBox("Show original returns", objectName="terrainBrushOriginalReturns")
        self.original.setToolTip("Preview the source Class 7 cloud before terrain edits.")
        form.addRow(self.original)
        self.instructions = QLabel("Drag in the map to paint. Apply updates the TIN and contours.", wordWrap=True)
        scroll_body.addWidget(self.instructions)
        self.tree = QTreeWidget(objectName="terrainBrushEditTree")
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(78)
        self.tree.setMaximumHeight(175)
        self.tree.setToolTip("Right-click a pending stroke to apply the queue or delete that stroke.")
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        scroll_body.addWidget(self.tree)
        scroll_body.addStretch()
        self.feedback = QLabel(wordWrap=True, objectName="terrainBrushFeedback")
        self.feedback.hide()
        body.addWidget(self.feedback)
        actions = QGridLayout()
        body.addLayout(actions)
        self.apply_button = QPushButton("Apply", objectName="terrainBrushApply")
        self.apply_button.clicked.connect(self.apply)
        actions.addWidget(self.apply_button, 0, 0)
        self.undo_stroke = QPushButton("Undo stroke", objectName="terrainBrushUndoStroke")
        self.undo_stroke.clicked.connect(self.drop_stroke)
        actions.addWidget(self.undo_stroke, 0, 1)
        self.undo_button = QPushButton("Undo edit", objectName="terrainBrushUndo")
        self.undo_button.clicked.connect(lambda: self.revise(-1))
        actions.addWidget(self.undo_button, 1, 0)
        self.redo_button = QPushButton("Redo edit", objectName="terrainBrushRedo")
        self.redo_button.clicked.connect(lambda: self.revise(1))
        actions.addWidget(self.redo_button, 1, 1)
        self.form = form
        self.mode.currentIndexChanged.connect(self._refresh_controls)
        self.recovery_method.currentIndexChanged.connect(self._refresh_controls)
        self.radius.valueChanged.connect(self._update_view)
        self.octree.valueChanged.connect(self._refresh_controls)
        self.roughness.toggled.connect(self._refresh_controls)
        self.points_only.toggled.connect(self._points_mode_changed)
        self.show_contours.toggled.connect(self.explorer.refresh_display)
        self.original.toggled.connect(self._request_preview)
        self.host.viewer.terrainBrushStroke.connect(self._queue_stroke)
        self.host.viewer.terrainBrushCancel.connect(self.close)
        self.host.viewer.terrainBrushContextRequested.connect(self._map_menu)
        self._refresh_controls()

    def selection_changed(self, model):
        self.thumb.setEnabled(model is not None and not model.missing)
        if self.model_id is None:
            self.dock.hide()
            return
        if model is None or not model.has_surface or self.model_id != model.id:
            self.close()
            return
        self._reflect_model(model)
        self._request_preview()

    def toggle(self):
        if self.explorer._busy():
            return
        if self.model_id is not None:
            self.close()
            return
        model = self.explorer.selected()
        if model is None or not model.has_surface:
            self.host.status.setText("Build or select a terrain TIN before painting.")
            return
        self.explorer.drainage_review.close()
        self.explorer.edge_review.close()
        map_editor = getattr(self.explorer, "map_editor", None)
        if map_editor is not None and map_editor.toggle.isChecked():
            map_editor.toggle.setChecked(False)
        try:
            self.frame = project_tin_frame(self.host.project, model)
        except (OSError, TypeError, ValueError) as error:
            self.host.on_error(str(error), "Terrain brush")
            return
        self.model_id = model.id
        self.host.project_dock.show()
        self.host.explorer_tabs.setCurrentWidget(self.explorer.page)
        xy, z = self.frame.horizontal_factor, self.frame.vertical_factor
        horizontal = " " + dialogs.UNIT_SUFFIX[self.frame.horizontal_unit]
        vertical = " " + dialogs.UNIT_SUFFIX[self.frame.vertical_unit]
        for field, factor, suffix, value in (
            (self.radius, xy, horizontal, 5 * .3048),
            (self.sphere, xy, horizontal, DEFAULT_DRAINAGE_RADIUS_M),
            (self.strength, z, vertical, DEFAULT_GROUND_SMOOTHING_MAX_M),
            (self.roughness_threshold, z, vertical, DEFAULT_ROUGHNESS_THRESHOLD_M),
        ):
            with QSignalBlocker(field):
                field.setRange(.0001 / factor, 10_000. / factor)
                field.setSuffix(suffix)
                field.setValue(value / factor)
        self._set_recovery_distances(model)
        self.feedback.hide()
        self.dock.show()
        self.dock.raise_()
        self.thumb.setText("Close terrain brush")
        self._reflect_model(model)
        self.explorer.refresh_display()
        self._points_mode_changed()
        self.host.viewer.setFocus(Qt.FocusReason.OtherFocusReason)

    def close(self):
        if self.model_id is None:
            return
        self.model_id = None
        self.dock.hide()
        self.thumb.setText("Terrain brush")
        self.preview = self.preview_key = None
        self.host.viewer.set_terrain_brush()
        self.explorer.refresh_display()
        self.host.cloud_detail.set_work_paused("terrain brush class 7", False)

    def reset(self):
        self.close()
        self.queued.clear()

    def _reflect_model(self, model):
        original_available = self._has_original(model)
        self.original.setEnabled(original_available and self.points_only.isChecked())
        if not original_available:
            with QSignalBlocker(self.original):
                self.original.setChecked(False)
        self._refresh_controls()
        self._refresh_tree(model)

    def _set_recovery_distances(self, model):
        grid, cloth = SiteProfileSettings(), SiteGroundSettings()
        raster = model.raster_recipe.get("settings", {})
        legacy = self.recovery_method.findData("double-grid")
        self.recovery_method.model().item(legacy).setEnabled(not raster)
        if raster and self.recovery_method.currentData() == "double-grid":
            self.recovery_method.setCurrentIndex(self.recovery_method.findData("cloth"))
        spacing = model.ground_spacing_m or model.cell_size_m
        values = {
            "grid_interval": grid.interval_m, "grid_thickness": grid.thickness_m,
            "grid_tolerance": grid.tolerance_m, "grid_distance": DEFAULT_CLASSIFY_DISTANCE_M,
            "cloth_spacing": raster.get("cloth_size_m", cloth.cloth_resolution_m),
            "cloth_distance": raster.get("cloth_threshold_m") or raster.get("resolution_m", cloth.cloth_threshold_m),
            "bridge_spacing": spacing, "bridge_gap": TerrainRecoveryOptions().loft_max_span_m,
        }
        frame = self.frame
        for key, (field, vertical, upper) in self.recovery_distances.items():
            factor = frame.vertical_factor if vertical else frame.horizontal_factor
            unit = frame.vertical_unit if vertical else frame.horizontal_unit
            field.setRange(.0001 / factor, upper / factor)
            field.setSuffix(" " + dialogs.UNIT_SUFFIX[unit])
            field.setValue(values[key] / factor)

    def _refresh_controls(self):
        mode = self.mode.currentData()
        rough = mode == "smooth" and self.roughness.isChecked()
        for widget, show in ((self.strength, mode in {"smooth", "drainage"}), (self.sphere, mode == "drainage"),
                             (self.octree, mode == "thin"), (self.cell, mode == "thin"),
                             (self.roughness, mode == "smooth"), (self.roughness_neighbors, rough),
                             (self.roughness_threshold, rough)):
            self.form.setRowVisible(widget, show)
        recovering = mode == "recover"
        method = self.recovery_method.currentData() if recovering else None
        self.form.setRowVisible(self.recovery_method, recovering)
        for prefix, widgets in (
            ("double-grid", (self.grid_preset, self.grid_outliers)),
            ("cloth", (self.cloth_iterations, self.cloth_slope, self.recovery_neighbors, self.recovery_sigma)),
        ):
            for widget in widgets:
                self.form.setRowVisible(widget, method == prefix)
        key_prefix = "grid" if method == "double-grid" else method
        for key, (field, _, _) in self.recovery_distances.items():
            self.form.setRowVisible(field, key.split("_", 1)[0] == key_prefix)
        self.instructions.setText({
            "double-grid": "Paint an area to refit ground from the original LAS or LAZ returns using Double Grid.",
            "cloth": "Paint an area to recover ground from the original returns using cloth simulation.",
            "bridge": "Paint between surveyed breaklines to try interpolation where ground is missing.",
        }.get(method, "Drag to paint. Right-click the map or a pending stroke for edit actions."))
        model = self.explorer.selected()
        if model is not None and self.frame is not None:
            spacing = model.breakline_spacing_m or model.ground_spacing_m or model.cell_size_m
            size = sparse_ground_cell_size(spacing, self.octree.value())
            self.cell.setText(f"{size / self.frame.horizontal_factor:.5g}{self.radius.suffix()}")
        self._update_view()

    def _pending(self):
        return self.queued.setdefault(self.model_id, [])

    def _refresh_tree(self, model):
        self.tree.clear()
        for index, entry in enumerate(model.brush_versions):
            label = entry["label"]
            row = QTreeWidgetItem(self.tree, [f"{label}  ·  Current" if index == model.brush_index else label])
            for description in entry.get("steps", ()):
                QTreeWidgetItem(row, [description])
            if index == model.brush_index:
                self.tree.setCurrentItem(row)
            row.setExpanded(index == model.brush_index)
        pending = self._pending()
        if pending:
            head = QTreeWidgetItem(self.tree, ["Pending strokes"])
            for index, (stroke, _, _) in enumerate(pending):
                label = BRUSH_LABELS[stroke.operation]
                if stroke.roughness_threshold_m is not None:
                    label += " · Rough areas"
                if stroke.recovery is not None:
                    label += f" · {_RECOVERY_METHODS[stroke.recovery.mode]}"
                    if stroke.recovery.profile is not None:
                        label += f" · {SECTION_PRESETS[stroke.recovery.profile.preset][0]}"
                row = QTreeWidgetItem(head, [label])
                row.setData(0, Qt.ItemDataRole.UserRole, index)
            head.setExpanded(True)
        self.apply_button.setEnabled(bool(pending))
        self.undo_stroke.setEnabled(bool(pending))
        self.undo_button.setEnabled(not pending and model.brush_index > 0)
        self.redo_button.setEnabled(not pending and model.brush_index + 1 < len(model.brush_versions))

    def _update_view(self, *_):
        if self.model_id is not None:
            pending = tuple((stroke.operation, points, radius) for stroke, points, radius in self._pending())
            self.host.viewer.set_terrain_brush(self.mode.currentData(), self.radius.value(),
                                              points_only=self.points_only.isChecked(), points=self.preview,
                                              strokes=pending, preserve_view=True)

    def _points_mode_changed(self, *_):
        if self.model_id is None:
            return
        model = self.explorer.selected()
        only = self.points_only.isChecked()
        self.host.cloud_detail.set_work_paused("terrain brush class 7", only)
        self.original.setEnabled(only and self._has_original(model))
        self._update_view()
        if only:
            self._request_preview()

    def _request_preview(self, *_):
        model = self.explorer.selected()
        if model is None or model.id != self.model_id or not self.points_only.isChecked() or self.host.thread:
            return
        original = self.original.isChecked()
        key = self._point_key(model, original)
        if key == self.preview_key:
            return
        frame, budget = self.frame, self.host.viewer.point_budget
        project = self.host.project

        def task(progress, cancelled, resources):
            progress(.10, "Reading Class 7 preview points")
            return brush_display_points(model, frame, budget, original=original, project=project,
                                        resources=resources, cancelled=cancelled)

        def commit(points):
            self.panel.setEnabled(True)
            if self.model_id != model.id:
                return
            self.preview, self.preview_key = points, key
            self._update_view()
            self.host.status.setText(f"Terrain brush · {len(points):,} preview points")

        if self.host.start_terrain_build("Loading terrain brush", task, commit,
                                         on_stop=lambda: self.panel.setEnabled(True)):
            self.panel.setEnabled(False)

    @staticmethod
    def _point_key(model, original):
        source = model.class7_path if original and model.class7_path else model.path
        return source.name, original

    def _has_original(self, model):
        return bool(model and ((model.class7_path and model.class7_path.is_file())
                               or virtual_ground_layers(self.host.project, model)))

    def _recovery_options(self):
        mode = self.recovery_method.currentData()

        def metres(key):
            field, vertical, _ = self.recovery_distances[key]
            factor = self.frame.vertical_factor if vertical else self.frame.horizontal_factor
            return field.value() * factor

        if mode == "double-grid":
            profile = SiteProfileSettings(
                interval_m=metres("grid_interval"), thickness_m=metres("grid_thickness"),
                tolerance_m=metres("grid_tolerance"), preset=self.grid_preset.currentData(),
                remove_profile_outliers=self.grid_outliers.isChecked(),
            )
            return TerrainRecoveryOptions(mode=mode, profile=profile, classify_distance_m=metres("grid_distance"))
        if mode == "cloth":
            return TerrainRecoveryOptions(
                mode=mode, cloth_resolution_m=metres("cloth_spacing"), cloth_threshold_m=metres("cloth_distance"),
                cloth_iterations=self.cloth_iterations.value(), cloth_slope=self.cloth_slope.isChecked(),
                sor_neighbors=self.recovery_neighbors.value(), sor_sigma=self.recovery_sigma.value(),
            )
        return TerrainRecoveryOptions(mode=mode, loft_max_span_m=metres("bridge_gap"),
                                      loft_spacing_m=metres("bridge_spacing"))

    def _queue_stroke(self, operation, centers, radius):
        model = self.explorer.selected()
        if model is None or model.id != self.model_id or self.explorer._busy():
            return
        points = np.asarray(centers, dtype=float).copy()
        xy = self.frame.horizontal_factor
        roughness = (self.roughness_threshold.value() * self.frame.vertical_factor
                     if operation == "smooth" and self.roughness.isChecked() else None)
        spacing = model.breakline_spacing_m or model.ground_spacing_m or model.cell_size_m
        stroke = TerrainBrushStroke(operation, (points - self.frame.origin_xyz[:2]) * xy, float(radius) * xy,
                                    strength_m=self.strength.value() * self.frame.vertical_factor,
                                    sphere_radius_m=self.sphere.value() * xy,
                                    octree_level=self.octree.value(),
                                    octree_cell_size_m=sparse_ground_cell_size(spacing, self.octree.value()),
                                    recovery=self._recovery_options() if operation == "recover" else None,
                                    roughness_threshold_m=roughness, roughness_neighbors=self.roughness_neighbors.value())
        self._pending().append((stroke, points, radius))
        self.feedback.hide()
        self._refresh_tree(model)
        self._update_view()

    def _tree_menu(self, position):
        row = self.tree.itemAt(position)
        index = None if row is None else row.data(0, Qt.ItemDataRole.UserRole)
        self._edit_menu(self.tree.viewport().mapToGlobal(position), index=index)

    def _map_menu(self, xy, global_position):
        if self.model_id is None or self.explorer._busy():
            return
        pending = self._pending()
        index = 0 if len(pending) == 1 else None
        if len(pending) > 1 and xy is not None:
            point = (np.asarray(xy) - self.frame.origin_xyz[:2]) * self.frame.horizontal_factor
            for row in range(len(pending) - 1, -1, -1):
                if shapely.intersects_xy(brush_footprint(pending[row][0]), *point):
                    index = row
                    break
        self._edit_menu(global_position, index=index)

    def _edit_menu(self, global_position, *, index):
        model = self.explorer.selected()
        if model is None or model.id != self.model_id or self.explorer._busy():
            return
        pending = self._pending()
        menu = QMenu(self.panel, objectName="terrainBrushEditMenu")
        if pending:
            menu.addAction("Apply pending strokes", self.apply).setObjectName("terrainBrushApplyPending")
            if index is not None and 0 <= index < len(pending):
                stroke = pending[index][0]
                label = f"Delete pending stroke {index + 1} · {BRUSH_LABELS[stroke.operation]}"
                menu.addAction(label, lambda: self._remove_stroke(stroke)).setObjectName("terrainBrushDeletePending")
        else:
            if self.undo_button.isEnabled():
                menu.addAction("Undo terrain edit", lambda: self.revise(-1))
            if self.redo_button.isEnabled():
                menu.addAction("Redo terrain edit", lambda: self.revise(1))
        if menu.actions():
            menu.exec(global_position)
        menu.deleteLater()

    def drop_stroke(self):
        self._remove_stroke()

    def _remove_stroke(self, stroke=None):
        model = self.explorer.selected()
        if model is None or model.id != self.model_id or self.explorer._busy():
            return
        pending = self._pending()
        index = len(pending) - 1 if stroke is None else next(
            (row for row, entry in enumerate(pending) if entry[0] is stroke), -1)
        if index < 0:
            return
        pending.pop(index)
        self._refresh_tree(model)
        self._update_view()

    def apply(self):
        model = self.explorer.selected()
        if model is None or model.id != self.model_id or not self._pending() or self.explorer._busy():
            return
        project = self.host.project
        try:
            folder = self.host._temporary_workspace()
        except (OSError, ValueError) as error:
            self.host.on_error(str(error), "Paint terrain")
            return
        strokes = tuple(stroke for stroke, _, _ in self._pending())
        original = self.original.isChecked()
        only = self.points_only.isChecked()
        budget, frame = self.host.viewer.point_budget, self.frame

        def task(progress, cancelled, resources):
            revision, steps, notices = apply_project_terrain_brush(project, model, folder, strokes, progress,
                                                                   cancelled, resources)
            preview = None
            if steps and only:
                preview = brush_display_points(revision, frame, budget, original=original, project=project,
                                               resources=resources, cancelled=cancelled)
            return revision, steps, notices, preview

        def commit(result):
            revision, steps, notices, preview = result
            self.panel.setEnabled(True)
            self.queued.pop(model.id, None)
            for message in notices:
                self.host.log(message)
            if steps:
                self.explorer._replace(revision)
                recovery_options = [dict(asdict(stroke.recovery), stroke=index)
                                    for index, stroke in enumerate(strokes, 1) if stroke.recovery is not None]
                recovery_history = {"recovery_options": recovery_options} if recovery_options else {}
                project.add_history("Paint terrain TIN", tin_id=model.id, strokes=list(steps),
                                    contours_before=model.contour_count, contours_after=revision.contour_count,
                                    **recovery_history)
                self.host._changed()
            if self.model_id == model.id:
                if steps:
                    self.preview = preview
                    self.preview_key = self._point_key(revision, original) if only else None
                self._reflect_model(revision)
            self.explorer.refresh(prefer=model.id)
            if not steps:
                status = notices[0] if notices else "No terrain points changed."
            elif UNCHANGED_CONTOURS_NOTICE in notices:
                status = UNCHANGED_CONTOURS_NOTICE
            else:
                status = "Updated terrain and contours. Save the project to keep the edit."
            self.feedback.setText(status)
            self.feedback.setVisible(not steps or UNCHANGED_CONTOURS_NOTICE in notices)
            self.host.status.setText(status)

        if self.host.start_terrain_build("Applying terrain brush", task, commit,
                                         on_stop=lambda: self.panel.setEnabled(True)):
            self.panel.setEnabled(False)

    def revise(self, direction):
        model = self.explorer.selected()
        if model is None or model.id != self.model_id or self._pending() or self.explorer._busy():
            return
        try:
            updated = select_tin_version(model, model.brush_index + direction)
        except (OSError, ValueError) as error:
            self.host.on_error(str(error), "Terrain brush history")
            return
        self.explorer._replace(updated)
        self.host.project.add_history("Undo terrain edit" if direction < 0 else "Redo terrain edit",
                                     tin_id=model.id, contours=updated.contour_count,
                                     revision=updated.brush_index)
        self.host._changed()
        self.preview = self.preview_key = None
        self.explorer.refresh(prefer=model.id)
        self._request_preview()
