"""Compare an alternate supported TIN topology in the current viewport."""

from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

import dialogs
from project_tin import (load_project_tin, preview_project_tin_edge_alignment, project_tin_frame,
                         record_tin_version)
from terrain_edge_alignment import DEFAULT_EDGE_SHIFT_M
from terrain_engine import ExtractionCancelled


class TerrainEdgeReview:
    def __init__(self, explorer):
        self.explorer = explorer
        self.host = explorer.host
        self.source = self.dialog = self.proposed = self.data = self.original = None

    @staticmethod
    def available(model):
        return model is not None and not model.missing and (
            model.support_mode == "sparse" or model.edge_alignment_limit_m is not None
            or bool(model.cleaned_class7_path and model.cleaned_class7_path.is_file()))

    def _matches(self, model):
        return model is not None and self.source == (model.id, model.path)

    def selection_changed(self, model):
        if not self._matches(model):
            self.close()

    def close(self):
        if self.dialog is not None:
            self.dialog.reject()

    def displayed(self, model):
        if not self._matches(model) or self.proposed is None:
            return None
        if self.original.isChecked():
            return model, self.explorer._data_for(model)
        return self.proposed, self.data

    def preview(self):
        model = self.explorer.selected()
        if not self.available(model) or self.explorer._busy():
            return
        if self.dialog is not None:
            self.dialog.raise_()
            return
        project = self.host.project
        try:
            frame = project_tin_frame(project, model)
            folder = self.host._temporary_workspace()
        except (OSError, ValueError) as error:
            self.host.on_error(str(error), "Review TIN edge alignment")
            return
        settings, layout = dialogs.dialog(self.host, "Review TIN edge alignment", 375, 135)
        form = QFormLayout()
        layout.addLayout(form)
        z = frame.vertical_factor
        unit = dialogs.UNIT_SUFFIX[frame.vertical_unit]
        maximum = dialogs.number((model.edge_alignment_limit_m or DEFAULT_EDGE_SHIFT_M) / z,
                                 .0001 / z, 10. / z, digits=4)
        maximum.setSuffix(f" {unit}")
        form.addRow("Maximum edge-swap Z change", maximum)
        scope = dialogs.choice({"Current view": "view", "Entire TIN": "site"}, "view")
        form.addRow("Area", scope)
        buttons = dialogs.action_buttons(settings, layout)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Preview")
        if settings.exec() != QDialog.DialogCode.Accepted:
            return
        bounds = None
        if scope.currentData() == "view":
            data = self.explorer._data_for(model)
            if data is None:
                return
            visible = self.host.viewer.cloud_visible_bounds(data.mesh.vertices)
            if visible is None:
                self.host.status.setText("Move the view over the terrain before previewing.")
                return
            bounds = frame.project_to_metric(np.column_stack((visible.reshape(2, 2), [0., 0.])))[:, :2].ravel()
        self.explorer.brush.close()
        self.explorer.drainage_review.close()
        limit = maximum.value() * z
        source = model.id, model.path

        def task(progress, cancelled, resources):
            def checkpoint():
                if cancelled():
                    raise ExtractionCancelled()

            proposed, message = preview_project_tin_edge_alignment(
                project, model, folder, limit, bounds=bounds, progress=progress, check_cancel=checkpoint,
                resources=resources)
            if proposed is None:
                return proposed, None, message
            try:
                checkpoint()
                return proposed, load_project_tin(proposed, include_reference=False), message
            except BaseException:
                proposed.path.unlink(missing_ok=True)
                raise

        def ready(result):
            proposed, data, message = result
            selected = self.explorer.selected()
            if project is not self.host.project or selected is None or source != (selected.id, selected.path):
                if proposed is not None:
                    proposed.path.unlink(missing_ok=True)
                return
            if proposed is None:
                self.host.status.setText(message)
                return
            self.source, self.proposed, self.data = source, proposed, data
            dialog = QDialog(self.host, Qt.WindowType.Tool)
            self.dialog = dialog
            dialog.setObjectName("terrainEdgeReview")
            dialog.setWindowTitle("TIN edge alignment preview")
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            body = QVBoxLayout(dialog)
            body.addWidget(QLabel(f"{proposed.edge_aligned_count:,} edges aligned · Maximum Z change "
                                  f"{proposed.edge_alignment_actual_shift_m / z:.4g} {unit}"))
            self.original = QCheckBox("Show original TIN", objectName="terrainEdgeShowOriginal")
            self.original.toggled.connect(self._redraw)
            body.addWidget(self.original)
            actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            actions.button(QDialogButtonBox.StandardButton.Ok).setText("Apply")
            actions.accepted.connect(dialog.accept)
            actions.rejected.connect(dialog.reject)
            body.addWidget(actions)
            dialog.finished.connect(self._finish)
            dialog.show()
            self._redraw()

        self.host.start_terrain_build("Comparing TIN edges with measured ground", task, ready)

    def _redraw(self, *_args):
        self.explorer.refresh_display()
        self.host._refresh_properties()

    def _finish(self, code):
        current = self.explorer.selected()
        proposed = self.proposed
        apply = code == QDialog.DialogCode.Accepted and self._matches(current) and not self.explorer._busy()
        self.source = self.dialog = self.proposed = self.data = self.original = None
        if not apply:
            proposed.path.unlink(missing_ok=True)
            self._redraw()
            return
        display = {key: getattr(current, key) for key in ("show_points", "show_triangles", "show_contours", "show_surface")}
        proposed = replace(proposed, name=current.name, **display)
        updated = record_tin_version(current, proposed, "Align TIN edges")
        self.explorer._replace(updated)
        self.host.project.add_history("Align TIN edges", tin_id=current.id, edges=updated.edge_aligned_count,
                                      max_shift_m=updated.edge_alignment_actual_shift_m)
        self.host._changed()
        self.explorer.refresh(prefer=current.id)
        self.host.status.setText(f"Aligned {updated.edge_aligned_count:,} edges. Save to keep the TIN revision.")
