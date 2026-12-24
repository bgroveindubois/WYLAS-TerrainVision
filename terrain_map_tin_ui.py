"""Pick local TIN edit instructions directly from the main map."""

from dataclasses import dataclass

import numpy as np

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QMenu, QPushButton

import dialogs
from project_tin import select_tin_version
from terrain_engine import ExtractionCancelled


@dataclass(frozen=True)
class SegmentChoice:
    path: int
    edge: int
    xyz: np.ndarray
    label: str


class TinMapEditor:
    def __init__(self, explorer, layout):
        self.explorer = explorer
        self.host = explorer.host
        self.toggle = QCheckBox("Edit TIN on map", objectName="terrainTinMapEdit")
        self.toggle.setToolTip("Right-click TIN points or surveyed breakline segments in the main map.")
        self.toggle.toggled.connect(self._toggle)
        layout.addWidget(self.toggle)
        self.history = QPushButton("TIN edit history…", objectName="terrainTinMapHistory")
        self.history.clicked.connect(self.show_history)
        layout.addWidget(self.history)
        self.toggle.setEnabled(False)
        self.history.setEnabled(False)
        self.pending = None
        self.saved_pick = None
        self.selected_key = None

    @property
    def enabled(self):
        return self.toggle.isChecked()

    def selection_changed(self, model):
        valid = model is not None and model.has_surface
        key = (model.id, model.path) if valid else None
        if self.selected_key != key:
            self.cancel()
        if not valid or (self.selected_key is not None and key[0] != self.selected_key[0]):
            self.toggle.setChecked(False)
        self.selected_key = key
        self.toggle.setEnabled(valid)
        self.history.setEnabled(bool(valid and model.brush_versions))

    def _toggle(self, enabled):
        if enabled:
            model = self.explorer.selected()
            if model is None or not model.has_surface or self.explorer._busy():
                self.toggle.setChecked(False)
                self.host.status.setText("Select an available TIN to edit on the map.")
                return
            self.explorer.brush.close()
            self.explorer.drainage_review.close()
            self.explorer.edge_review.close()
            self.host.cad_edit.cancel()
            self.host.georeference.cancel_pick()
            self.host.drafting.cancel_subcommand()
            self.host.drafting.cancel_map_alignment()
            self.host.drafting.cancel_point_adjustment()
            self.host.project_dock.show()
            self.host.explorer_tabs.setCurrentWidget(self.explorer.page)
            self.host.status.setText("Right-click a TIN point or surveyed breakline segment to edit.")
            self.host.viewer.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self.cancel()
        self.explorer.refresh_display()

    def cancel(self):
        if self.pending is None:
            return False
        self.pending = None
        view = self.host.viewer
        if self.saved_pick is not None:
            view.pick_mode, view.pick_cloud_3d = self.saved_pick
            self.saved_pick = None
        view.set_tin_edit_marker()
        self.host.status.setText("TIN map selection cancelled.")
        return True

    def _begin(self, operation, model, *, row=None, segment=None):
        if self.explorer._busy():
            return
        self.cancel()
        self.pending = operation, model.id, model.path, row, segment
        view = self.host.viewer
        self.saved_pick = view.pick_mode, view.pick_cloud_3d
        view.pick_mode = view.pick_cloud_3d = True
        data = self.explorer._data_for(model)
        view.set_tin_edit_marker(data.mesh.vertices[row:row + 1] if segment is None else segment.xyz)
        prompt = {"vertical": "Pick or right-click the toe segment.",
                  "horizontal": "Pick or right-click the segment to level to the reference.",
                  "surface_z": "Pick where to sample elevation on this TIN.",
                  "line_z": "Pick or right-click the surveyed segment to supply elevation.",
                  "interpolate": "Pick or right-click the surveyed segment to connect to."}[operation]
        self.host.status.setText(f"{prompt} Esc cancels.")

    def _segments(self, screen, model, data):
        labels = {item.id: item.draft_code or item.kind for item in self.host.project.features}
        linked = model.project_breakline_ids or ()
        view = self.host.viewer
        found = []
        for index, path in enumerate(data.breaklines):
            pixels, depth = view.project_with_depth(path)
            change = np.diff(pixels, axis=0)
            length = np.einsum("ij,ij->i", change, change)
            ratio = np.einsum("ij,ij->i", screen - pixels[:-1], change) / np.maximum(length, 1e-10)
            ratio = np.clip(ratio, 0., 1.)
            distance = np.linalg.norm(pixels[:-1] + ratio[:, None] * change - screen, axis=1)
            planar = np.any(np.diff(path[:, :2], axis=0) != 0., axis=1)
            for edge in np.flatnonzero(planar & (distance <= 10.)):
                z = path[edge, 2] + ratio[edge] * (path[edge + 1, 2] - path[edge, 2])
                identifier = linked[index] if index < len(linked) else None
                name = labels.get(identifier, "Breakline")
                unit = dialogs.UNIT_SUFFIX[model.vertical_unit]
                choice = SegmentChoice(index, int(edge), path[edge:edge + 2].copy(),
                                       f"{name} {index + 1}.{edge + 1} · Z {z:.3f} {unit}")
                found.append((round(float(distance[edge]), 4), -float(depth[edge]), index, edge, choice))
        return [entry[-1] for entry in sorted(found, key=lambda item: item[:-1])[:12]]

    def _segment_actions(self, menu, segments, model):
        pending = self.pending
        if pending is None:
            for segment in segments:
                item = menu.addMenu(segment.label)
                item.addAction("Set as wall crest (top)…", lambda _=False, choice=segment:
                               self._begin("vertical", model, segment=choice))
                item.addAction("Set as horizontal reference…", lambda _=False, choice=segment:
                               self._begin("horizontal", model, segment=choice))
            return
        operation, _, _, _, reference = pending
        labels = {"vertical": "Set as toe", "horizontal": "Set level from reference",
                  "line_z": "Set point elevation", "interpolate": "Set interpolation source"}
        for segment in segments:
            if reference is not None and (segment.path, segment.edge) == (reference.path, reference.edge):
                continue
            menu.addAction(f"{labels[operation]} · {segment.label}",
                           lambda _=False, choice=segment: self._complete_segment(model, choice))

    def _complete_segment(self, model, segment):
        if self.pending is None:
            return
        operation, identifier, path, row, first = self.pending
        self.cancel()
        if (model.id, model.path) != (identifier, path):
            return
        if first is None:
            info = {"source_segment": segment.label, "source_xyz": segment.xyz.tolist()}
            self._apply(model, operation, vertex_row=row, source=segment.xyz, info=info)
        else:
            info = {"reference_segment": first.label, "target_segment": segment.label,
                    "reference_xyz": first.xyz.tolist(), "target_xyz": segment.xyz.tolist()}
            self._apply(model, operation, source=(first.xyz, segment.xyz), info=info)

    def _point_actions(self, menu, model, row, xyz):
        item = menu.addMenu(f"TIN point · Z {xyz[2]:.3f} {dialogs.UNIT_SUFFIX[model.vertical_unit]}")
        item.addAction("Delete TIN point", lambda: self._apply(model, "delete", vertex_row=row))
        item.addAction("Set elevation from breakline…", lambda: self._begin("line_z", model, row=row))
        surface = item.addMenu("Set elevation from surface")
        surface.addAction("Pick location on this TIN…", lambda: self._begin("surface_z", model, row=row))
        for reference in self.host.project.tins:
            if (reference.id != model.id and reference.has_surface
                    and (reference.crs, reference.horizontal_unit, reference.vertical_unit)
                    == (model.crs, model.horizontal_unit, model.vertical_unit)):
                surface.addAction(f"Use {reference.name} at this XY", lambda _=False, tin=reference:
                                  self._apply(model, "surface_z", vertex_row=row, source=tin,
                                              source_point=xyz, info={"source_tin": tin.name, "source_tin_id": tin.id,
                                                                      "source_xy": xyz[:2].tolist()}))
        item.addAction("Set interpolation source…", lambda: self._begin("interpolate", model, row=row))

    def context_menu(self, screen, position):
        model = self.explorer.selected()
        if not self.enabled or model is None or not model.has_surface:
            return False
        if self.explorer._busy():
            return True
        data = self.explorer._data_for(model)
        if data is None:
            return False
        menu = QMenu(self.host, objectName="terrainTinMapMenu")
        if self.pending is None:
            row = self.host.viewer.nearest_site_tin_vertex(screen)
            if row is not None:
                self._point_actions(menu, model, row, data.mesh.vertices[row])
        if self.pending is not None and self.pending[0] == "surface_z":
            menu.addAction("Sample surface here", lambda: self.pick(*screen, screen=True))
        else:
            self._segment_actions(menu, self._segments(np.asarray(screen), model, data), model)
        if self.pending is not None:
            menu.addAction("Cancel TIN selection", self.cancel)
        else:
            menu.addAction("TIN edit history…", self.show_history).setEnabled(bool(model.brush_versions))
            menu.addAction("Close TIN map editor", lambda: self.toggle.setChecked(False))
        self.host.viewer.add_orbit_actions(menu, QPointF(*screen))
        menu.exec(position)
        return True

    def pick(self, x, y, *, screen=False):
        if self.pending is None:
            return False
        model = self.explorer.selected()
        operation, identifier, path, row, reference = self.pending
        if model is None or (model.id, model.path) != (identifier, path):
            self.cancel()
            return True
        view = self.host.viewer
        data = self.explorer._data_for(model)
        pixel = np.array([x, y]) if screen else view.project([[x, y, view.center[2]]])[0]
        if operation == "surface_z":
            xyz = view.site_tin_pick_location(pixel)
            if xyz is None:
                self.host.status.setText("Pick a location on the visible TIN surface.")
                return True
            self.cancel()
            self._apply(model, operation, vertex_row=row, source_point=xyz,
                        info={"source_tin": model.name, "source_tin_id": model.id, "source_xy": list(xyz[:2])})
            return True
        segments = self._segments(pixel, model, data)
        if reference is not None:
            segments = [item for item in segments if (item.path, item.edge) != (reference.path, reference.edge)]
        if len(segments) == 1:
            self._complete_segment(model, segments[0])
        elif segments:
            menu = QMenu(self.host, objectName="terrainTinChooseSegment")
            self._segment_actions(menu, segments, model)
            menu.exec(view.mapToGlobal(QPoint(*map(int, np.rint(pixel)))))
        else:
            self.host.status.setText("Pick a surveyed TIN breakline segment. Esc cancels.")
        return True

    def _apply(self, model, operation, **options):
        from terrain_map_tin import apply_tin_map_edit

        selected = self.explorer.selected()
        if selected is None or (selected.id, selected.path) != (model.id, model.path) or self.explorer._busy():
            return
        project = self.host.project
        folder = self.host._temporary_workspace()

        def task(progress, cancelled, resources):
            def check():
                if cancelled():
                    raise ExtractionCancelled()
            return apply_tin_map_edit(project, model, folder, operation, progress=progress, resources=resources,
                                      check_cancel=check, **options)

        def commit(result):
            if result is None:
                self.host.status.setText("The point already uses that setting.")
                return
            self.explorer._data_key = (result.model.id, result.model.path)
            self.explorer._surface = result.data
            self.explorer._load_error = ""
            self.explorer._replace(result.model, contours=result.data.contours)
            label = result.model.brush_versions[result.model.brush_index]["label"]
            project.add_history(label, tin_id=model.id, revision=result.model.brush_index, edit=result.step)
            self.host._changed()
            self.explorer.refresh(prefer=model.id)
            count = result.step["replaced_faces"]
            self.host.status.setText(f"{label} · {count:,} affected faces · {result.step['contours']}. Save to keep.")
            self.host.log(self.host.status.text())

        self.host.start_terrain_build("Editing TIN on map", task, commit)

    def show_history(self):
        model = self.explorer.selected()
        if model is None or not model.brush_versions or self.explorer._busy():
            return
        box, layout = dialogs.dialog(self.host, "TIN edit history", 525, 355)
        rows = QListWidget(objectName="terrainTinMapRevisions")
        notes = QLabel(wordWrap=True)
        layout.addWidget(rows, 1)
        layout.addWidget(notes)
        for index, entry in enumerate(model.brush_versions):
            marker = " · current" if index == model.brush_index else ""
            rows.addItem(QListWidgetItem(f"{index + 1}. {entry['label']}{marker}"))
        buttons = dialogs.action_buttons(box, layout)
        restore = buttons.button(QDialogButtonBox.StandardButton.Ok)
        restore.setText("Restore revision")

        def describe(index):
            if index < 0:
                return
            entry = model.brush_versions[index]
            text = [f"{entry['state']['face_count']:,} faces · {entry['state']['contour_count']:,} contours"]
            for step in entry.get("steps", ()):
                for field in ("reference_segment", "target_segment", "source_segment", "source_tin"):
                    if step.get(field):
                        text.append(step[field])
                if "point_xyz" in step:
                    text.append("Point " + ", ".join(f"{value:.3f}" for value in step["point_xyz"]))
                if "replaced_faces" in step:
                    text.append(f"{step['replaced_faces']:,} affected faces · {step['contours']}")
            notes.setText("\n".join(text))
            restore.setEnabled(index != model.brush_index)

        rows.currentRowChanged.connect(describe)
        rows.setCurrentRow(model.brush_index)
        if box.exec() == QDialog.DialogCode.Accepted:
            try:
                selected = select_tin_version(model, rows.currentRow())
            except (OSError, ValueError) as error:
                self.host.on_error(str(error), "TIN edit history")
                return
            self.explorer._replace(selected)
            self.host.project.add_history("Restore TIN revision", tin_id=model.id, revision=selected.brush_index)
            self.host._changed()
            self.explorer.refresh(prefer=model.id)
