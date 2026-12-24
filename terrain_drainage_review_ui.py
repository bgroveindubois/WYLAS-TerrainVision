"""Preview and commit scoped rolling-ball drainage edits from the main map."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

import dialogs
from project_tin import carry_tin_context, load_project_tin, project_tin_frame, record_tin_version
from terrain_drainage import DEFAULT_DRAINAGE_MAX_RAISE_M, DEFAULT_DRAINAGE_RADIUS_M


@dataclass(frozen=True)
class _Review:
    model: object
    data: object
    changed_xyz: np.ndarray
    outlet_xyz: object
    routes_xyz: tuple
    counts: tuple
    max_raise_m: float
    folder: Path


class TerrainDrainageReview:
    def __init__(self, explorer, layout):
        self.explorer = explorer
        self.host = explorer.host
        self.source = None
        self.frame = None
        self.paths = []
        self.outlet = None
        self.review = None
        self.request = None

        self.button = QPushButton("Rolling-ball drainage…", objectName="openTerrainDrainageReview")
        self.button.setEnabled(False)
        self.button.clicked.connect(self.toggle)
        layout.addWidget(self.button)
        self.panel = QWidget(objectName="terrainDrainageReview")
        body = QVBoxLayout(self.panel)
        body.setContentsMargins(0, 2, 0, 0)
        self.form = QFormLayout()
        body.addLayout(self.form)
        self.scope = QComboBox(objectName="drainageReviewScope")
        self.scope.addItem("Entire TIN", "automatic")
        self.scope.addItem("Rough flow path", "path")
        self.scope.addItem("Painted area", "paint")
        self.form.addRow("Review area", self.scope)
        self.radius = dialogs.number(6.75, .01, 10_000., digits=5)
        self.radius.setObjectName("drainageReviewRadius")
        self.form.addRow("Selection radius", self.radius)
        self.sphere = dialogs.number(6.75, .01, 10_000., digits=5)
        self.sphere.setObjectName("drainageReviewSphere")
        self.form.addRow("Sphere radius", self.sphere)
        self.maximum = dialogs.number(.1, .00001, 100., digits=5)
        self.maximum.setObjectName("drainageReviewMaxRaise")
        self.form.addRow("Maximum elevation change", self.maximum)
        self.high_islands = QCheckBox("Remove small high islands", objectName="drainageReviewHighIslands")
        self.high_islands.setChecked(True)
        self.high_islands.setToolTip("Use the TIN contour thresholds to smooth minor high loops inside the selection.")
        self.form.addRow(self.high_islands)

        picks = QGridLayout()
        body.addLayout(picks)
        self.pick = QPushButton("Pick outlet", checkable=True, objectName="drainageReviewOutlet")
        self.pick.setToolTip("Click the map to set an optional downstream outlet. The preview snaps to a supported TIN vertex.")
        picks.addWidget(self.pick, 0, 0)
        self.clear_outlet = QPushButton("Clear outlet", objectName="drainageReviewClearOutlet")
        picks.addWidget(self.clear_outlet, 0, 1)
        self.undo_stroke = QPushButton("Undo stroke", objectName="drainageReviewUndoStroke")
        picks.addWidget(self.undo_stroke, 1, 0)
        self.instructions = QLabel(wordWrap=True, objectName="drainageReviewInstructions")
        body.addWidget(self.instructions)
        self.summary = QLabel(wordWrap=True, objectName="drainageReviewSummary")
        body.addWidget(self.summary)
        self.show_preview = QCheckBox("Show preview", objectName="drainageReviewShowPreview")
        self.show_preview.setChecked(True)
        body.addWidget(self.show_preview)
        actions = QGridLayout()
        body.addLayout(actions)
        self.preview_button = QPushButton("Preview", objectName="drainageReviewPreview")
        self.commit_button = QPushButton("Commit", objectName="drainageReviewCommit")
        self.discard_button = QPushButton("Discard", objectName="drainageReviewDiscard")
        actions.addWidget(self.preview_button, 0, 0)
        actions.addWidget(self.commit_button, 0, 1)
        actions.addWidget(self.discard_button, 1, 0, 1, 2)
        layout.addWidget(self.panel)
        self.panel.hide()

        self.scope.currentIndexChanged.connect(self._change_scope)
        for field in (self.radius, self.sphere, self.maximum):
            field.valueChanged.connect(self._invalidate)
        self.high_islands.toggled.connect(self._invalidate)
        self.pick.toggled.connect(self._update_view)
        self.clear_outlet.clicked.connect(self._clear_outlet)
        self.undo_stroke.clicked.connect(self._undo_stroke)
        self.show_preview.toggled.connect(self._refresh_preview_display)
        self.preview_button.clicked.connect(self.preview)
        self.commit_button.clicked.connect(self.commit)
        self.discard_button.clicked.connect(self.close)
        self.host.viewer.terrainBrushStroke.connect(self._capture)
        self.host.viewer.terrainBrushCancel.connect(self.close)

    def _matches(self, model):
        return model is not None and self.source == (model.id, model.path)

    def selection_changed(self, model):
        self.button.setEnabled(model is not None and not model.missing)
        if self.source is not None and not self._matches(model):
            self.close()

    def toggle(self):
        if self.source is not None:
            self.close()
            return
        if self.explorer._busy():
            return
        model = self.explorer.selected()
        if model is None or model.missing:
            self.host.status.setText("Select a saved or calculated terrain TIN to review drainage.")
            return
        try:
            self.frame = project_tin_frame(self.host.project, model)
        except (OSError, TypeError, ValueError) as error:
            self.host.on_error(str(error), "Rolling-ball drainage")
            return
        self.explorer.brush.close()
        self.explorer.edge_review.close()
        self.source = model.id, model.path
        self.host.project_dock.show()
        self.host.explorer_tabs.setCurrentWidget(self.explorer.page)
        frame = self.frame
        xy, z = frame.horizontal_factor, frame.vertical_factor
        for field, factor, unit, value, upper in (
            (self.radius, xy, frame.horizontal_unit, DEFAULT_DRAINAGE_RADIUS_M, 10_000.),
            (self.sphere, xy, frame.horizontal_unit, model.drainage_radius_m or DEFAULT_DRAINAGE_RADIUS_M, 1000.),
            (self.maximum, z, frame.vertical_unit, model.drainage_max_raise_m, 100.),
        ):
            with QSignalBlocker(field):
                field.setRange(.0001 / factor, upper / factor)
                field.setSuffix(f" {dialogs.UNIT_SUFFIX[unit]}")
                field.setValue(value / factor)
        with QSignalBlocker(self.scope):
            self.scope.setCurrentIndex(0)
        with QSignalBlocker(self.show_preview):
            self.show_preview.setChecked(True)
        self.button.setText("Close drainage review")
        self.panel.show()
        self._update_view()
        self.host.viewer.setFocus(Qt.FocusReason.OtherFocusReason)

    def close(self):
        if self.source is None:
            return
        source, review = self.source, self.review
        running = self.request is not None
        self.source = self.frame = self.review = self.request = self.outlet = None
        self.paths.clear()
        with QSignalBlocker(self.pick):
            self.pick.setChecked(False)
        self.panel.hide()
        self.button.setText("Rolling-ball drainage…")
        self.summary.clear()
        self.host.viewer.set_terrain_brush()
        if running and self.host.thread is not None:
            self.host.cancel()
        if review is not None:
            self._discard_asset(review.model.path, source[1], review.folder)
        self._refresh_preview_display()

    reset = close

    @staticmethod
    def _discard_asset(path, source, folder):
        if path != source and path.suffix == ".npz" and path.resolve().parent == folder.resolve():
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # The project scratch directory will also be removed on close.
                pass

    def preview_model(self, model):
        if self._matches(model) and self.review is not None and self.show_preview.isChecked():
            return self.review.model
        return None

    def preview_data(self, model):
        if self.preview_model(model) is not None:
            return self.review.data
        return None

    def _refresh_preview_display(self, *_):
        self._update_view()
        self.explorer.refresh_display()
        self.host._refresh_properties()

    def _change_scope(self, *_):
        self.paths.clear()
        self._invalidate()

    def _invalidate(self, *_):
        review, self.review = self.review, None
        self.summary.clear()
        if review is not None and self.source is not None:
            self._discard_asset(review.model.path, self.source[1], review.folder)
            self._refresh_preview_display()
        else:
            self._update_view()

    def _clear_outlet(self):
        self.outlet = None
        self._invalidate()

    def _undo_stroke(self):
        if self.paths:
            self.paths.pop()
            self._invalidate()

    def _capture(self, operation, centers, radius):
        if operation != "drainage" or self.source is None or self.request is not None:
            return
        path = np.asarray(centers, dtype=float).copy()
        if self.pick.isChecked():
            self.outlet = path[-1]
            with QSignalBlocker(self.pick):
                self.pick.setChecked(False)
        elif self.scope.currentData() != "automatic":
            self.paths.append((path, radius))
        self._invalidate()

    def _update_view(self, *_):
        if self.source is None:
            return
        scope = self.scope.currentData()
        local = scope != "automatic"
        self.form.setRowVisible(self.radius, local)
        self.undo_stroke.setVisible(local)
        self.undo_stroke.setEnabled(bool(self.paths))
        self.clear_outlet.setEnabled(self.outlet is not None)
        self.preview_button.setEnabled(self.request is None and (not local or bool(self.paths)))
        available = self.review is not None and self.review.data is not None
        self.show_preview.setEnabled(available)
        self.commit_button.setEnabled(available and self.request is None)
        if self.pick.isChecked():
            instruction = "Click a downstream outlet on the map."
            capture = "point"
        elif scope == "path":
            instruction = "Drag downstream along a rough flow path. Its endpoint sets the outlet unless you pick one."
            capture = "stroke"
        elif scope == "paint":
            instruction = "Drag to paint the area. Add strokes as needed."
            capture = "stroke"
        else:
            instruction = "Preview rolling ball across the selected TIN."
            capture = "none"
        self.instructions.setText(instruction)
        radius = self.radius.value()
        review = self.review if self.show_preview.isChecked() else None
        outlet = self.outlet if review is None or review.outlet_xyz is None else review.outlet_xyz
        self.host.viewer.set_terrain_brush(
            "drainage", radius, strokes=tuple(("drainage", path, width) for path, width in self.paths),
            capture="none" if self.request is not None else capture, outlet=outlet,
            changes=None if review is None else review.changed_xyz, routes=() if review is None else review.routes_xyz)

    def preview(self):
        from terrain_drainage_review import DrainageReviewOptions, preview_project_drainage

        model = self.explorer.selected()
        if not self._matches(model) or self.explorer._busy() or not self.preview_button.isEnabled():
            return
        self._invalidate()
        project, frame = self.host.project, self.frame
        try:
            folder = self.host._temporary_workspace()
        except (OSError, ValueError) as error:
            self.host.on_error(str(error), "Rolling-ball drainage")
            return
        request = object()
        self.request = request
        self._update_view()
        xy = frame.horizontal_factor
        paths = tuple((path - frame.origin_xyz[:2]) * xy for path, _ in self.paths)
        radii = tuple(width * xy for _, width in self.paths)
        outlet = None if self.outlet is None else (self.outlet - frame.origin_xyz[:2]) * xy
        if outlet is None and self.scope.currentData() == "path" and paths:
            outlet = paths[-1][-1]
        options = DrainageReviewOptions(mode=self.scope.currentData(), paths_xy=paths,
                                        selection_radius_m=self.radius.value() * xy, outlet_xy=outlet,
                                        sphere_radius_m=self.sphere.value() * xy,
                                        max_raise_m=self.maximum.value() * frame.vertical_factor,
                                        path_radii_m=radii, remove_high_islands=self.high_islands.isChecked())

        def task(progress, cancelled, resources):
            result = preview_project_drainage(project, model, folder, options, progress, cancelled, resources)
            revised, adjusted = result.model, result.result
            changed, snapped, routes = result.changed_xyz, result.outlet_xyz, result.routes_xyz
            counts = (adjusted.raised_count, adjusted.conditioned_basins, adjusted.preserved_basins,
                      result.high_islands_removed, result.lowered_count)
            most = adjusted.max_raise_m
            del result, adjusted
            try:
                data = None if revised.path == model.path else load_project_tin(revised)
            except (OSError, ValueError, KeyError):
                self._discard_asset(revised.path, model.path, folder)
                raise
            return _Review(revised, data, changed, snapped, routes, counts, most, folder)

        def ready(review):
            if self.request is not request or not self._matches(self.explorer.selected()):
                self._discard_asset(review.model.path, model.path, folder)
                return
            self.request = None
            self.review = review
            with QSignalBlocker(self.show_preview):
                self.show_preview.setChecked(True)
            raised, filled, preserved, islands, lowered = review.counts
            distance = review.max_raise_m / frame.vertical_factor
            z_unit = dialogs.UNIT_SUFFIX[frame.vertical_unit]
            message = (f"{raised:,} vertices raised · {filled:,} depressions adjusted · {preserved:,} preserved\n"
                       f"Maximum raise {distance:.4g} {z_unit} · Contours {model.contour_count:,} → {review.model.contour_count:,}"
                       if review.data is not None else "The preview found no eligible elevation changes.")
            if review.data is not None:
                if islands:
                    message += f"\n{islands:,} small high islands removed · {lowered:,} vertices lowered."
                message += "\nGold points show adjusted vertices. Cyan lines show verified spill routes."
            if options.outlet_xy is not None and review.outlet_xyz is None:
                message += "\nThe outlet did not snap to a supported TIN vertex."
            self.summary.setText(message)
            self._refresh_preview_display()

        def stopped():
            if self.request is request:
                self.request = None
                self._update_view()

        if not self.host.start_terrain_build("Previewing rolling-ball drainage", task, ready, on_stop=stopped):
            stopped()

    def commit(self):
        model, review = self.explorer.selected(), self.review
        if (not self._matches(model) or review is None or review.data is None or self.explorer._busy()):
            return
        mode = self.scope.currentText()
        raised, filled, preserved, islands, lowered = review.counts
        summary = f"{mode} · {raised:,} vertices raised · {filled:,} depressions adjusted"
        if islands:
            summary += f" · {islands:,} high islands removed"
        revised = record_tin_version(model, carry_tin_context(review.model, model), "Rolling-ball drainage", (summary,))
        self.review = None
        self.explorer._replace(revised)
        self.host.project.add_history("Rolling-ball drainage", tin_id=model.id, scope=self.scope.currentData(),
                                      vertices_raised=raised, conditioned_basins=filled, preserved_basins=preserved,
                                      high_islands_removed=islands, vertices_lowered=lowered,
                                      actual_max_raise_m=review.max_raise_m, contours_before=model.contour_count,
                                      contours_after=revised.contour_count)
        self.host._changed()
        self.close()
        self.explorer.refresh(prefer=model.id)
        self.host.log(summary)
        self.host.status.setText("Drainage changes committed. Save the project to keep this revision.")
