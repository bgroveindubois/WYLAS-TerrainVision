"""Project Explorer controls for saved terrain surfaces and their inputs."""

from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QListWidgetItem,
                               QMenu, QMessageBox, QPushButton, QSpinBox, QTableView, QTabWidget, QVBoxLayout, QWidget)

import dialogs
from project_tin import (export_project_tin_landxml, load_project_tin, project_tin_frame, rebuild_project_tin,
                         retrace_project_tin, terrain_contour_spacing)
from terrain_brush_ui import TerrainBrushPanel
from terrain_breakline_clearance import DEFAULT_BREAKLINE_SPACING_M, terrain_breakline_entries
from terrain_csf_ui import TerrainConstructionEdits
from terrain_drainage_review_ui import TerrainDrainageReview
from terrain_drainage_ui import TerrainDrainageFields
from terrain_edge_review_ui import TerrainEdgeReview
from terrain_engine import ExtractionCancelled
from terrain_products import DEFAULT_MIN_CONTOUR_VERTICES


_ID_ROLE = Qt.ItemDataRole.UserRole


class SiteTinExplorer(QObject):
    displayChanged = Signal(object, object, object, bool, bool, bool, bool)

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.page = QWidget(objectName="siteTinExplorer")
        layout = QVBoxLayout(self.page)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        build = QPushButton("Calculate terrain model…", objectName="buildSiteTin")
        build.setToolTip("Build the CSF ground, raster stages, and surveyed TIN from an original LAS or LAZ source.")
        build.clicked.connect(host.build_site_tin)
        layout.addWidget(build)
        self.rows = QListWidget(objectName="siteTinModels")
        self.rows.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.rows.customContextMenuRequested.connect(self._menu)
        self.rows.currentItemChanged.connect(self._selection_changed)
        self.rows.itemDoubleClicked.connect(lambda _: self.zoom())
        layout.addWidget(self.rows, 1)
        self.summary = QLabel("Build a terrain TIN to display or export it.", wordWrap=True)
        self.summary.setObjectName("siteTinSummary")
        layout.addWidget(self.summary)
        self.construction = TerrainConstructionEdits(self, layout)

        display = QGridLayout()
        self.options = {}
        for index, (key, label, tooltip, name) in enumerate((
            ("show_contours", "Contours", "Display contours traced from this TIN. Right-click to export only the contours.",
             "siteTinShowContours"),
            ("show_triangles", "Edges", "Display triangle edges in the map.", "siteTinShowLines"),
            ("show_points", "Points", "Display TIN vertices in the map.", "siteTinShowPoints"),
            ("show_surface", "Surface", "Display shaded TIN faces in the map.", "siteTinShowSurface"),
        )):
            option = QCheckBox(label, objectName=name)
            option.setToolTip(tooltip)
            option.setEnabled(False)
            option.toggled.connect(self._change_display)
            display.addWidget(option, index // 2, index % 2)
            self.options[key] = option
        contours = self.options["show_contours"]
        contours.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        contours.customContextMenuRequested.connect(self._contour_menu)
        layout.addLayout(display)
        self.edit_button = QPushButton("Edit TIN inputs…", objectName="editSiteTinInputs")
        self.edit_button.setEnabled(False)
        self.edit_button.clicked.connect(self.edit_inputs)
        layout.addWidget(self.edit_button)
        self._project = None
        self._data_key = None
        self._surface = None
        self._load_error = ""
        self.brush = TerrainBrushPanel(self, layout)
        self.drainage_review = TerrainDrainageReview(self, layout)
        self.edge_review = TerrainEdgeReview(self)
        from terrain_map_tin_ui import TinMapEditor

        self.map_editor = TinMapEditor(self, layout)
        self._line_signature = None
        self._save_after_breaklines = None
        self._sync_timer = QTimer(self, singleShot=True, interval=80)
        self._sync_timer.timeout.connect(self._sync_survey_breaklines)

    def selected(self):
        row = self.rows.currentItem()
        key = row.data(_ID_ROLE) if row is not None else None
        return next((model for model in self.host.project.tins if model.id == key), None)

    def refresh(self, *, prefer=None):
        project = self.host.project
        changed_project = self._project is not project
        if changed_project:
            self._project = project
            self._data_key = self._surface = None
            self._sync_timer.stop()
            self._save_after_breaklines = None
            self._line_signature, _ = self._survey_breaklines()
        row = self.rows.currentItem()
        selected = prefer or (row.data(_ID_ROLE) if not changed_project and row is not None else None)
        with QSignalBlocker(self.rows):
            self.rows.clear()
            for model in project.tins:
                row = QListWidgetItem(model.name + (" · Missing" if model.missing else ""))
                row.setData(_ID_ROLE, model.id)
                row.setToolTip(f"{model.face_count:,} triangles · {model.contour_count:,} contours")
                self.rows.addItem(row)
                if model.id == selected:
                    self.rows.setCurrentItem(row)
            if self.rows.currentRow() < 0 and self.rows.count():
                self.rows.setCurrentRow(0)
        index = self.host.explorer_tabs.indexOf(self.page)
        if index >= 0:
            count = len(project.tins)
            self.host.explorer_tabs.setTabText(index, f"TIN ({count:,})" if count else "TIN")
        self._selection_changed()

    def _survey_breaklines(self):
        if not any(model.project_breakline_ids is not None and not model.missing for model in self.host.project.tins):
            return None, ()
        entries = terrain_breakline_entries(self.host.project)
        return tuple((key, line.tobytes()) for key, line in entries), entries

    def survey_features_changed(self):
        signature, _ = self._survey_breaklines()
        if self._line_signature is None:
            # The first linked surface was built from the current project lines.
            self._line_signature = signature
            return
        if signature != self._line_signature:
            self._sync_timer.start()

    def sync_before_save(self, path):
        signature, _ = self._survey_breaklines()
        if self._line_signature is None or signature == self._line_signature:
            return False
        self._save_after_breaklines = path
        self._sync_timer.stop()
        self._sync_survey_breaklines()
        return True

    def _sync_survey_breaklines(self):
        from terrain_tin_edits import sync_project_tin_breaklines

        signature, entries = self._survey_breaklines()
        if self._line_signature == signature:
            return
        project = self.host.project
        models = [model for model in project.tins if model.project_breakline_ids is not None and not model.missing]
        if not models:
            self._line_signature = signature
            return
        if self.host.thread is not None or self.host._saving:
            self._sync_timer.start(180)
            return
        try:
            folder = self.host._temporary_workspace()
        except OSError as error:
            self.host.on_error(str(error), "Update surveyed TIN breaklines")
            return
        self.drainage_review.close()

        def task(progress, cancelled, resources):
            revisions = []
            for index, model in enumerate(models):
                model_entries = entries
                if model.raster_recipe:
                    from terrain_raster_tin import raster_terrain_features

                    frame = project_tin_frame(project, model)
                    current, _ = raster_terrain_features(project, frame)
                    model_entries = tuple((key, frame.from_metric(path)) for key, path in current)
                revised = sync_project_tin_breaklines(
                    project, model, folder, model_entries,
                    progress=lambda fraction, text: progress((index + fraction) / len(models), text),
                    check_cancel=lambda: _check_cancelled(cancelled), resources=resources)
                if revised is not model:
                    revisions.append(revised)
            return revisions

        def commit(revisions):
            self._line_signature = signature
            for revision in revisions:
                self._replace(revision)
                project.add_history("Update surveyed TIN breaklines", tin_id=revision.id,
                                    breaklines=revision.breakline_count, contours=revision.contour_count)
            if revisions:
                self.host._changed()
                self.refresh()
            path, self._save_after_breaklines = self._save_after_breaklines, None
            if path is not None:
                self.host._save_to(path)

        def stopped():
            self._save_after_breaklines = None

        self.host.start_terrain_build("Updating surveyed terrain breaklines", task, commit, on_stop=stopped)

    def _data_for(self, model):
        key = (model.id, model.path)
        if self._data_key != key:
            self._data_key = key
            self._surface = None
            self._load_error = ""
            try:
                self._surface = load_project_tin(model, include_reference=False)
            except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
                self._load_error = str(error)
        return self._surface

    def _selection_changed(self, *_):
        model = self.selected()
        available = model is not None and model.has_surface
        if not available:
            self._data_key = self._surface = None
        self.summary.setToolTip(model.notice if available else "")
        for name, option in self.options.items():
            with QSignalBlocker(option):
                option.setEnabled(available)
                option.setChecked(available and getattr(model, name))
        self.edit_button.setEnabled(available)
        self.construction.refresh(model)
        if model is None:
            self.summary.setText("Build a terrain TIN to display or export it.")
        elif model.missing:
            self.summary.setText("The saved TIN file is missing.")
        elif not model.has_surface:
            self.summary.setText("Add a base file to build this TIN.")
        else:
            self.summary.setText(f"{model.point_count:,} ground points · {model.breakline_count:,} breaklines"
                                 f"\n{model.vertex_count:,} vertices · {model.face_count:,} triangles"
                                 f"\n{model.contour_count:,} contours")
        self.brush.selection_changed(model)
        self.drainage_review.selection_changed(model)
        self.edge_review.selection_changed(model)
        self.map_editor.selection_changed(model)
        self.refresh_display()
        self.host._refresh_properties()

    def refresh_display(self):
        model = self.selected()
        if (review := self.edge_review.displayed(model)) is not None and review[1] is not None:
            _, data = review
            self.displayChanged.emit(data.mesh.vertices, data.mesh.triangles, data.contours, True,
                                     True, model.show_points, model.show_surface)
            return
        if (preview := self.drainage_review.preview_data(model)) is not None:
            self.displayChanged.emit(preview.mesh.vertices, preview.mesh.triangles, preview.contours, True,
                                     model.show_triangles, model.show_points, model.show_surface)
            return
        painting = model is not None and self.brush.model_id == model.id
        editing = self.map_editor.enabled
        if model is not None and model.has_surface and (editing or painting or any(
                option.isChecked() for option in self.options.values())):
            data = self._data_for(model)
            if data is not None:
                show_contours = self.brush.show_contours.isChecked() if painting else model.show_contours
                self.displayChanged.emit(data.mesh.vertices, data.mesh.triangles, data.contours, show_contours,
                                         model.show_triangles or editing, model.show_points or editing, model.show_surface)
                return
            self.summary.setText("Could not read the saved TIN.")
            self.summary.setToolTip(self._load_error)
        self.displayChanged.emit(None, None, (), False, False, False, False)

    def stored_contours(self):
        """Return the selected project's committed contour paths for drafting."""
        model = self.selected()
        if model is None or not model.has_surface or not model.contour_count:
            return ()
        data = self._data_for(model)
        return data.contours if data is not None else ()

    def review_surface(self):
        model = self.selected()
        if model is None or not model.has_surface:
            return None, None, False
        if (review := self.edge_review.displayed(model)) is not None:
            proposed, data = review
            return proposed, data, proposed is not model
        preview = self.drainage_review.preview_model(model)
        if preview is not None and (preview_data := self.drainage_review.preview_data(model)) is not None:
            return preview, preview_data, True
        return model, self._data_for(model), False

    def _change_display(self, _):
        model = self.selected()
        if model is None or model.missing:
            return
        updated = replace(model, **{name: option.isChecked() for name, option in self.options.items()})
        self._replace(updated)
        self.host._changed()
        self.refresh_display()

    def _replace(self, model, *, contours=None):
        models = self.host.project.tins
        index = next(index for index, old in enumerate(models) if old.id == model.id)
        previous = models[index]
        models[index] = model
        if previous.path != model.path and model.raster_recipe:
            self.host.refresh_linked_terrain_contours(model, contours=contours)

    def _busy(self):
        if self.host.thread is not None or self.host._saving:
            self.host.status.setText("Wait for the current operation or cancel it.")
            return True
        return False

    def _menu(self, position):
        row = self.rows.itemAt(position)
        if row is not None:
            self.rows.setCurrentItem(row)
        menu = QMenu(self.page)
        if row is None:
            menu.addAction("Calculate terrain model…", self.host.build_site_tin)
        elif model := self.selected():
            if model.raster_recipe:
                menu.addAction("Add base file…", self.construction.choose_base).setObjectName("terrainTinAddBaseFile")
            if model.has_surface:
                menu.addAction("Zoom to TIN", self.zoom)
                menu.addAction("Edit TIN inputs…", self.edit_inputs)
                menu.addAction("Edit TIN on map", self.map_editor.toggle.toggle)
                menu.addAction("TIN edit history…", self.map_editor.show_history).setEnabled(bool(model.brush_versions))
                menu.addAction("Retrace contours", self.retrace_contours).setObjectName("retraceSiteTinContours")
                review = menu.addAction("Review edge alignment…", self.edge_review.preview)
                review.setObjectName("reviewSiteTinEdges")
                review.setEnabled(self.edge_review.available(model))
                menu.addAction("Rolling-ball drainage…", self.drainage_review.toggle)
                menu.addAction("Raise or lower Class 7 ground…", self.adjust_ground)
                menu.addAction("Raise or lower a breakline…", self.choose_breakline_adjustment).setEnabled(bool(model.breakline_count))
                menu.addAction("Export LandXML…", self.export_landxml).setObjectName("exportSiteTinLandxml")
                menu.addAction("Export TIN drawing…", self.export_dxf).setObjectName("exportSiteTinDxf")
                recovery = menu.addAction("Export recovered Class 7 LAS…", self.export_recovered_ground)
                recovery.setObjectName("exportSiteTinClass7Recovery")
                recovery.setEnabled(model.recovered_class7_count > 0)
                menu.addSeparator()
            menu.addAction("Rename TIN…", self.rename)
            menu.addAction("Remove TIN from project…", self.remove)
        menu.exec(self.rows.viewport().mapToGlobal(position))

    def _contour_menu(self, position):
        model = self.selected()
        if model is None or model.missing:
            return
        option = self.options["show_contours"]
        menu = QMenu(option, objectName="siteTinContourMenu")
        menu.addAction("Retrace contours", self.retrace_contours).setObjectName("retraceSiteTinContours")
        action = menu.addAction("Export contours only…", self.export_contours)
        action.setObjectName("exportSiteTinContours")
        action.setEnabled(model.contour_count > 0)
        menu.exec(option.mapToGlobal(position))

    def zoom(self):
        model = self.selected()
        if model is None or not model.has_surface:
            return
        data = self._data_for(model)
        if data is None:
            self.host.on_error(self._load_error, "Zoom to terrain TIN")
        else:
            self.host.viewer.fit_xyz(data.mesh.vertices)

    def adjust_ground(self):
        self._adjust_elevations(None)

    def choose_breakline_adjustment(self):
        model = self.selected()
        if model is None or model.missing or self._busy():
            return
        data = self._data_for(model)
        if data is None:
            self.host.on_error(self._load_error, "Adjust TIN elevations")
            return
        choices = [_TinInputs._line_label(index, path) for index, path in enumerate(data.breaklines)]
        if not choices:
            return
        choice, accepted = QInputDialog.getItem(self.host, "Raise or lower a breakline", "Surveyed breakline",
                                                choices, editable=False)
        if accepted:
            self._adjust_elevations(choices.index(choice))

    def breakline_index(self, feature_id):
        model = self.selected()
        if model and model.project_breakline_ids and feature_id in model.project_breakline_ids:
            return model.project_breakline_ids.index(feature_id)
        return None

    def _adjust_elevations(self, breakline_index):
        from terrain_tin_edits import shift_tin_elevation

        model = self.selected()
        if model is None or model.missing or self._busy():
            return
        project = self.host.project
        title = "Adjust Class 7 ground" if breakline_index is None else "Adjust TIN breakline elevation"
        suffix = dialogs.UNIT_SUFFIX[model.vertical_unit]
        offset, accepted = QInputDialog.getDouble(self.host, title, f"Signed elevation change ({suffix})",
                                                   0., -100_000., 100_000., 5)
        if not accepted or not offset:
            return
        try:
            folder = self.host._temporary_workspace()
        except OSError as error:
            self.host.on_error(str(error), title)
            return

        def task(progress, cancelled, resources):
            return shift_tin_elevation(project, model, folder, offset, breakline_index, progress=progress,
                                       check_cancel=lambda: _check_cancelled(cancelled), resources=resources)

        def commit(updated):
            self._replace(updated)
            project.add_history(title, tin_id=model.id, z_offset=offset, vertical_unit=model.vertical_unit,
                                breakline_index=breakline_index, contours=updated.contour_count)
            self.host._changed()
            self.refresh(prefer=model.id)
            self.host.status.setText(f"Applied {offset:+g} {suffix} and retraced the contours. Save to keep the edit.")

        self.host.start_terrain_build(title, task, commit)

    def rename(self):
        model = self.selected()
        if model is None or self._busy():
            return
        name, accepted = QInputDialog.getText(self.host, "Rename terrain TIN", "TIN name", text=model.name)
        name = name.strip()
        if accepted and name and name != model.name:
            if any(other.id != model.id and other.name.casefold() == name.casefold() for other in self.host.project.tins):
                self.host.on_error("Choose a name distinct from the other TINs in this project.", "Rename terrain TIN")
                return
            self._replace(replace(model, name=name))
            self.host.project.add_history("Rename terrain TIN", model_id=model.id, previous_name=model.name, name=name)
            self.host._changed()
            self.refresh(prefer=model.id)

    def remove(self):
        model = self.selected()
        if model is None or self._busy():
            return
        choice = QMessageBox.question(self.host, "Remove terrain TIN", f"Remove {model.name} from the project?",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if choice == QMessageBox.StandardButton.Yes:
            self.host.project.tins = [other for other in self.host.project.tins if other.id != model.id]
            self.host.project.add_history("Remove terrain TIN", model_id=model.id, name=model.name)
            self.host._changed()
            self.refresh()

    def edit_inputs(self):
        model = self.selected()
        if model is None or model.missing or self._busy():
            return
        project = self.host.project
        data = self._data_for(model)
        if data is None:
            self.host.on_error(self._load_error, "Edit TIN inputs")
            return
        try:
            frame = project_tin_frame(project, model)
            editor = _TinInputs(self.host, model, data, frame)
        except (OSError, ValueError, TypeError) as error:
            self.host.on_error(str(error), "Edit TIN inputs")
            return
        if editor.box.exec() != QDialog.DialogCode.Accepted:
            return
        points, removed, breaklines, interval, minimum, area, vertex_spacing = editor.updates()
        station_spacing = editor.changed_station_spacing()
        radius, max_raise = editor.drainage.values()
        clean = editor.clean_contour_islands.isChecked()
        filter_short = editor.filter_short_contours.isChecked()
        min_open_length = editor.minimum_open_length()
        smooth = editor.smooth_class7_ground.isChecked()
        if (not len(points) and not len(removed) and breaklines is None
                and interval == model.contour_interval_m and minimum == model.min_contour_vertices
                and vertex_spacing == model.contour_vertex_spacing_m
                and station_spacing is None
                and area == model.min_island_area_m2
                and clean == model.clean_contour_islands
                and filter_short == model.filter_short_contours
                and min_open_length == model.min_open_contour_length_m
                and smooth == model.smooth_class7_ground
                and (radius, max_raise) == (model.drainage_radius_m, model.drainage_max_raise_m)):
            return
        try:
            folder = self.host._temporary_workspace()
        except (OSError, ValueError) as error:
            self.host.on_error(str(error), "Edit TIN inputs")
            return

        def task(progress, cancelled, resources):
            return rebuild_project_tin(project, model, folder, added_xyz=points, removed_rows=removed,
                                       breaklines=breaklines, contour_interval_m=interval, min_contour_vertices=minimum,
                                       min_island_area_m2=area, drainage_radius_m=radius, drainage_max_raise_m=max_raise,
                                       contour_vertex_spacing_m=vertex_spacing,
                                       breakline_spacing_m=station_spacing,
                                       clean_contour_islands=clean, smooth_class7_ground=smooth,
                                       filter_short_contours=filter_short,
                                       min_open_contour_length_m=min_open_length,
                                       progress=progress, check_cancel=lambda: _check_cancelled(cancelled),
                                       resources=resources)

        def commit(updated):
            self._replace(updated)
            project.add_history("Edit terrain TIN", model_id=model.id, added_points=len(points),
                                removed_points=len(removed), previous_breaklines=model.breakline_count,
                                breaklines=updated.breakline_count, contour_interval_m=interval,
                                breakline_clearance_m=updated.breakline_clearance_m, filter_short_contours=filter_short,
                                breakline_spacing_m=updated.breakline_spacing_m,
                                previous_contour_count=model.contour_count, contour_count=updated.contour_count,
                                contour_vertex_spacing_m=vertex_spacing,
                                min_open_contour_length_m=min_open_length,
                                min_contour_vertices=minimum, min_island_area_m2=area, drainage_radius_m=radius,
                                drainage_max_raise_m=max_raise, drainage_actual_raise_m=updated.drainage_actual_raise_m,
                                drainage_raised_count=updated.drainage_raised_count,
                                drainage_conditioned_basins=updated.drainage_conditioned_basins,
                                drainage_preserved_basins=updated.drainage_preserved_basins,
                                clean_contour_islands=clean, islands_removed=updated.islands_removed,
                                islands_preserved=updated.islands_preserved, smooth_class7_ground=smooth,
                                ground_smoothed_vertices=updated.ground_smoothed_vertices,
                                contour_spline_fitted=updated.contour_spline_fitted,
                                contour_spline_preserved=updated.contour_spline_preserved)
            self.host._changed()
            self.refresh(prefer=model.id)
            offset = updated.breakline_clearance_m / frame.horizontal_factor
            unit = dialogs.UNIT_SUFFIX[frame.horizontal_unit]
            self.host.log(f"TIN contours · {model.contour_count:,} before · {updated.contour_count:,} after "
                          f"· {offset:.9g} {unit} breakline clearance")
            if radius:
                self.host.log(f"Rolling-ball drainage · {updated.drainage_conditioned_basins:,} depressions adjusted "
                              f"· {updated.drainage_preserved_basins:,} kept")
            if clean:
                self.host.log(f"TIN island cleanup · {updated.islands_removed:,} islands removed "
                              f"· {updated.islands_preserved:,} preserved")
            if smooth:
                self.host.log(f"Clean ground smoothing · {updated.ground_smoothed_vertices:,} TIN vertices adjusted "
                              f"· {updated.contour_spline_fitted:,} contours smoothed")
            self.host.status.setText(f"Updated {model.name} · {updated.face_count:,} triangles. Save the project to keep the edits.")

        self.host.start_terrain_build("Updating terrain TIN", task, commit)

    def retrace_contours(self):
        model = self.selected()
        if model is None or model.missing or self._busy():
            return
        project = self.host.project
        try:
            folder = self.host._temporary_workspace()
        except OSError as error:
            self.host.on_error(str(error), "Retrace contours")
            return

        def task(progress, cancelled, resources):
            return retrace_project_tin(project, model, folder, progress=progress,
                                       check_cancel=lambda: _check_cancelled(cancelled), resources=resources)

        def commit(updated):
            self._replace(updated)
            project.add_history("Retrace TIN contours", tin_id=model.id, before=model.contour_count,
                                after=updated.contour_count)
            self.host._changed()
            self.refresh(prefer=model.id)
            self.host.status.setText(f"Retraced {updated.contour_count:,} contours. Save the project to keep the edit.")

        self.host.start_terrain_build("Retracing TIN contours", task, commit)

    def export_landxml(self):
        self._export_file(".xml")

    def export_dxf(self):
        self._export_file(".dxf")

    def export_contours(self):
        self._export_file(".dxf", contours_only=True)

    def export_recovered_ground(self):
        self._export_file(".las")

    def _export_file(self, extension, *, contours_only=False):
        model = self.selected()
        if model is None or model.missing or self._busy():
            return
        if contours_only and model.contour_count == 0:
            self.host.status.setText("This TIN has no contours at its current interval.")
            return
        project = self.host.project
        landxml = extension == ".xml"
        recovered_ground = extension == ".las"
        if landxml:
            label, filename, filter_text = "terrain TIN to LandXML", "terrain-tin.xml", "LandXML TIN (*.xml)"
        elif recovered_ground:
            label, filename, filter_text = "recovered Class 7", "recovered-class7.las", "LAS point clouds (*.las)"
        elif contours_only:
            label, filename, filter_text = "terrain contours", "terrain-contours.dxf", "DXF contours (*.dxf)"
        else:
            label, filename, filter_text = "terrain TIN drawing", "terrain-tin.dxf", "DXF drawing (*.dxf)"
        path, _ = QFileDialog.getSaveFileName(self.host, f"Export {label}",
                                              str(Path(self.host._project_folder()) / filename), filter_text)
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != extension:
            target = target.with_suffix(extension)
            if target.exists() and QMessageBox.question(self.host, "Replace terrain export?",
                                                        f"Replace {target.name}?") != QMessageBox.StandardButton.Yes:
                return

        def task(progress, cancelled):
            check_cancel = lambda: _check_cancelled(cancelled)
            progress(.1, f"Writing the saved {label}")
            if landxml:
                return export_project_tin_landxml(target, project, model, check_cancel=check_cancel)
            if recovered_ground:
                from project_tin import export_recovered_class7

                return export_recovered_class7(target, project, model, progress=progress, cancelled=cancelled)
            from project_tin import export_project_tin_dxf

            return export_project_tin_dxf(target, project, model, contours_only=contours_only, check_cancel=check_cancel)

        def commit(report):
            if landxml:
                unit = dialogs.UNIT_SUFFIX[report["landxml_units"][0]]
                message = f"Exported LandXML · {target.name} · {model.face_count:,} triangles · {unit}"
            elif recovered_ground:
                message = f"Exported {report['point_count']:,} measured Class 7 points · {target.name}"
            elif contours_only:
                message = f"Exported {model.contour_count:,} contours · {target.name}"
            else:
                message = f"Exported terrain TIN drawing · {target.name}"
            self.host.status.setText(message)
            self.host.log(message)

        self.host._start(f"Exporting {label}", task, commit)


def _check_cancelled(cancelled):
    if cancelled():
        raise ExtractionCancelled("Terrain TIN operation cancelled.")


class _PointRows(QAbstractTableModel):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.kept = np.arange(len(base), dtype=np.intp)
        self.added = np.empty((0, 3))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.kept) + len(self.added)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 3

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return ("Easting", "Northing", "Elevation")[section]
        return super().headerData(section, orientation, role)

    def _xyz(self, row):
        return self.base[self.kept[row]] if row < len(self.kept) else self.added[row - len(self.kept)]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            return f"{self._xyz(index.row())[index.column()]:.5f}"
        return None

    def add_points(self, xyz):
        self.beginResetModel()
        self.added = np.vstack((self.added, xyz))
        self.endResetModel()

    def remove_points(self, rows):
        keep = np.ones(self.rowCount(), dtype=bool)
        keep[rows] = False
        boundary = len(self.kept)
        self.beginResetModel()
        self.kept = self.kept[keep[:boundary]]
        self.added = self.added[keep[boundary:]]
        self.endResetModel()

    def removed_rows(self):
        removed = np.ones(len(self.base), dtype=bool)
        removed[self.kept] = False
        return np.flatnonzero(removed)


class _TinInputs:
    def __init__(self, host, model, data, frame):
        self.host, self.model, self.frame = host, model, frame
        self.box, layout = dialogs.dialog(host, f"Edit TIN inputs · {model.name}", 700, 610)
        self.box.setObjectName("siteTinInputEditor")
        self.original_breaklines = data.breaklines
        self.breaklines = list(data.breaklines)
        self._original_interval = model.contour_interval_m
        self._points = _PointRows(data.samples)
        tabs = QTabWidget()
        tabs.addTab(self._point_page(), "Ground points")
        tabs.addTab(self._breakline_page(), "Breaklines")
        layout.addWidget(tabs, 1)
        factor = frame.vertical_factor
        self.interval = dialogs.number(model.contour_interval_m / factor, .0001 / factor, 100. / factor, digits=5)
        self.interval.setObjectName("siteTinEditContourInterval")
        self.interval.setSuffix(" " + dialogs.UNIT_SUFFIX[frame.vertical_unit])
        self._display_interval = self.interval.value()
        form = QFormLayout()
        form.addRow("Contour interval", self.interval)
        self.vertex_spacing = dialogs.contour_vertex_spacing(frame, terrain_contour_spacing(model),
                                                             "siteTinEditContourVertexSpacing")
        self._display_spacing = self.vertex_spacing.value()
        form.addRow("Minimum vertex spacing", self.vertex_spacing)
        offset = model.breakline_clearance_m / frame.horizontal_factor
        unit = dialogs.UNIT_SUFFIX[frame.horizontal_unit]
        clearance = QLabel(f"{offset:.9g} {unit}", objectName="siteTinEditBreaklineClearance")
        clearance.setToolTip("To change this clearance, calculate a new terrain model from class 7 ground.")
        form.addRow("Breakline clearance used", clearance)
        horizontal = frame.horizontal_factor
        spacing = model.breakline_spacing_m or DEFAULT_BREAKLINE_SPACING_M
        self.station_spacing = dialogs.number(spacing / horizontal, .0001 / horizontal, 1000. / horizontal, digits=5)
        self.station_spacing.setObjectName("siteTinEditBreaklineSpacing")
        self.station_spacing.setSuffix(f" {unit}")
        self.station_spacing.setToolTip("Each inserted vertex takes its XYZ from the surveyed breakline at that station.")
        self._station_display = self.station_spacing.value()
        form.addRow("Insert breakline vertices every", self.station_spacing)
        self.filter_short_contours = QCheckBox("Filter short contours and small loops",
                                               objectName="siteTinEditFilterShortContours")
        self.filter_short_contours.setChecked(model.filter_short_contours)
        self.filter_short_contours.setToolTip("Apply the limits to displayed and exported contours.")
        form.addRow(self.filter_short_contours)
        self.min_contour_vertices = QSpinBox(objectName="siteTinEditMinContourVertices")
        self.min_contour_vertices.setRange(DEFAULT_MIN_CONTOUR_VERTICES, 2_147_483_647)
        self.min_contour_vertices.setValue(model.min_contour_vertices)
        self.min_contour_vertices.setToolTip(
            "Minimum traced closed-contour vertices before spacing. Also used for isolated contours under 15 ft in a terrain brush blend.")
        form.addRow("Minimum contour vertices" if model.raster_recipe else "Minimum closed contour vertices",
                    self.min_contour_vertices)
        self.min_open_length = dialogs.number(model.min_open_contour_length_m / horizontal,
                                             0., 10000. / horizontal, digits=4)
        self.min_open_length.setObjectName("siteTinEditMinOpenContourLength")
        self.min_open_length.setSuffix(f" {unit}")
        self.min_open_length.setSpecialValueText("Keep all open contours")
        self._display_open_length = self.min_open_length.value()
        form.addRow("Minimum open contour length", self.min_open_length)
        self.min_island_area = dialogs.contour_island_area(frame, model.min_island_area_m2, "siteTinEditMinIslandArea")
        self._display_area = self.min_island_area.value()
        form.addRow("Minimum closed contour area", self.min_island_area)
        self.clean_contour_islands = QCheckBox("Apply contour island filters to the TIN", objectName="siteTinEditCleanContourIslands")
        self.clean_contour_islands.setChecked(model.clean_contour_islands)
        self.clean_contour_islands.setToolTip("Regrade isolated high or low areas that fail a closed-contour filter. Surveyed constraints and coverage edges stay fixed.")
        form.addRow(self.clean_contour_islands)
        self.filter_short_contours.toggled.connect(self._update_contour_controls)
        self.clean_contour_islands.toggled.connect(self._update_contour_controls)
        self._update_contour_controls()
        self.smooth_class7_ground = QCheckBox("Smooth clean ground and fit contour splines", objectName="siteTinEditSmoothClass7Ground")
        self.smooth_class7_ground.setChecked(model.smooth_class7_ground)
        self.smooth_class7_ground.setEnabled(model.ground_spacing_m is not None)
        self.smooth_class7_ground.setToolTip("Apply to terrain built from cleaned class 7 ground.")
        form.addRow(self.smooth_class7_ground)
        layout.addLayout(form)
        self.drainage = TerrainDrainageFields(frame, model.drainage_radius_m, model.drainage_max_raise_m)
        layout.addWidget(self.drainage)
        buttons = dialogs.action_buttons(self.box, layout)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Apply")

    def _update_contour_controls(self):
        active = self.filter_short_contours.isChecked() or self.clean_contour_islands.isChecked()
        self.min_contour_vertices.setEnabled(active)
        self.min_island_area.setEnabled(active)
        self.min_open_length.setEnabled(self.filter_short_contours.isChecked())

    def minimum_open_length(self):
        value = self.min_open_length.value()
        return (self.model.min_open_contour_length_m if value == self._display_open_length
                else value * self.frame.horizontal_factor)

    def _point_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        table = QTableView(objectName="siteTinInputPoints")
        table.setModel(self._points)
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table)
        buttons = QHBoxLayout()
        add = QPushButton("Add survey shots…")
        add.setEnabled(bool(self.host.project.draft_shots))
        add.clicked.connect(self._add_shots)
        buttons.addWidget(add)
        enter = QPushButton("Enter XYZ…")
        enter.clicked.connect(lambda: self._enter_xyz(table))
        buttons.addWidget(enter)
        remove = QPushButton("Remove selected", objectName="siteTinRemoveInputPoints")
        remove.setEnabled(False)
        table.selectionModel().selectionChanged.connect(lambda *_: remove.setEnabled(table.selectionModel().hasSelection()))
        remove.clicked.connect(lambda: self._points.remove_points([row.row() for row in table.selectionModel().selectedRows()]))
        buttons.addWidget(remove)
        layout.addLayout(buttons)
        return page

    def _breakline_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.lines = QListWidget(objectName="siteTinInputBreaklines")
        self.lines.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.lines, 1)
        buttons = QHBoxLayout()
        add = QPushButton("Add project feature lines…")
        add.clicked.connect(self._add_breaklines)
        buttons.addWidget(add)
        remove = QPushButton("Remove selected", objectName="siteTinRemoveInputBreaklines")
        remove.setEnabled(False)
        self.lines.itemSelectionChanged.connect(lambda: remove.setEnabled(bool(self.lines.selectedItems())))
        remove.clicked.connect(self._remove_breaklines)
        buttons.addWidget(remove)
        layout.addLayout(buttons)
        self._refresh_breaklines()
        return page

    def _choose(self, title, entries):
        box, layout = dialogs.dialog(self.box, title, 485, 410)
        items = QListWidget()
        items.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        items.addItems(entries)
        layout.addWidget(items, 1)
        buttons = dialogs.action_buttons(box, layout)
        add = buttons.button(QDialogButtonBox.StandardButton.Ok)
        add.setText("Add selected")
        add.setEnabled(False)
        items.itemSelectionChanged.connect(lambda: add.setEnabled(bool(items.selectedItems())))
        return sorted(items.row(item) for item in items.selectedItems()) if box.exec() == QDialog.DialogCode.Accepted else []

    def _add_shots(self):
        shots = [shot for shot in self.host.project.draft_shots if len(shot.xyz) == 3 and np.isfinite(shot.xyz).all()]
        if not shots:
            return
        labels = [f"{shot.point_number} · {shot.code} · E {shot.xyz[0]:,.3f} · N {shot.xyz[1]:,.3f}"
                  for shot in shots]
        rows = self._choose("Add project survey shots to the TIN", labels)
        if rows:
            self._points.add_points([shots[row].xyz for row in rows])

    def _enter_xyz(self, table):
        box, layout = dialogs.dialog(self.box, "Add a terrain point", 375, 175)
        form = QFormLayout()
        layout.addLayout(form)
        selected = table.currentIndex()
        reference = self._points._xyz(selected.row()) if selected.isValid() else self._points.base[0]
        horizontal = dialogs.UNIT_SUFFIX[self.frame.horizontal_unit]
        vertical = dialogs.UNIT_SUFFIX[self.frame.vertical_unit]
        fields = []
        for label, value, units in zip(("Easting", "Northing", "Elevation"), reference, (horizontal, horizontal, vertical)):
            field = dialogs.number(value, -1e12, 1e12, digits=5)
            field.setSuffix(f" {units}")
            form.addRow(label, field)
            fields.append(field)
        dialogs.action_buttons(box, layout)
        if box.exec() == QDialog.DialogCode.Accepted:
            self._points.add_points([[field.value() for field in fields]])

    @staticmethod
    def _line_label(index, path):
        return f"Line {index + 1:,} · {len(path):,} vertices · E {path[0][0]:,.3f} · N {path[0][1]:,.3f}"

    def _refresh_breaklines(self):
        self.lines.clear()
        self.lines.addItems([self._line_label(index, path) for index, path in enumerate(self.breaklines)])

    def _add_breaklines(self):
        project = self.host.project
        try:
            entries = terrain_breakline_entries(project)
        except (OSError, ValueError, TypeError) as error:
            self.host.on_error(str(error), "Add project feature lines")
            return
        by_id = {item.id: item for item in project.features}
        options = [(by_id[key], path) for key, path in entries
                   if not any(np.array_equal(path, current) for current in self.breaklines)]
        if not options:
            QMessageBox.information(self.box, "Add project feature lines",
                                    "This project has no additional eligible 3D feature lines.")
            return
        rows = self._choose("Add project feature lines",
                            [f"{feature.draft_code or feature.kind} · {self._line_label(index, path)}"
                             for index, (feature, path) in enumerate(options)])
        if rows:
            self.breaklines.extend(options[row][1] for row in rows)
            self._refresh_breaklines()

    def _remove_breaklines(self):
        remove = {self.lines.row(item) for item in self.lines.selectedItems()}
        self.breaklines = [path for index, path in enumerate(self.breaklines) if index not in remove]
        self._refresh_breaklines()

    def updates(self):
        same = len(self.breaklines) == len(self.original_breaklines) and all(
            np.array_equal(path, original) for path, original in zip(self.breaklines, self.original_breaklines))
        interval = self.interval.value()
        interval_m = (self._original_interval if interval == self._display_interval
                      else interval * self.frame.vertical_factor)
        area = self.min_island_area.value()
        area_m2 = self.model.min_island_area_m2 if area == self._display_area else area * self.frame.horizontal_factor**2
        spacing = self.vertex_spacing.value()
        spacing_m = (terrain_contour_spacing(self.model) if spacing == self._display_spacing
                     else spacing * self.frame.horizontal_factor)
        return (self._points.added, self._points.removed_rows(), None if same else self.breaklines,
                interval_m, self.min_contour_vertices.value(), area_m2, spacing_m)

    def changed_station_spacing(self):
        value = self.station_spacing.value()
        return None if value == self._station_display else value * self.frame.horizontal_factor
