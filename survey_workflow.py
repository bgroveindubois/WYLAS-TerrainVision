"""Manage map control picking, TOPO cloud ties, fit preview, and adjustment history."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QInputDialog,
                               QPushButton, QTextBrowser, QVBoxLayout)
from pyproj.exceptions import ProjError

from dialogs import survey_point_settings
from geo_io import CoordinateFrame
from georeference_ui import GeoreferenceDialog, control_point_name
from project_data import Dataset
from survey_numbering import commit_point_numbers
from survey_registration import fit_registration
from survey_store import available_controls, import_pnezd, make_adjustment
from terrain_engine import ExtractionCancelled
from topo_render import TopoRenderCancelled


def is_initial_survey_import(project):
    return not (project.datasets or project.features or project.draft_shots or project.survey_control)


def _survey_point_coordinates(project, path, points, settings):
    keys = ("coordinate_mode", "crs", "horizontal_unit", "vertical_unit", "space", "horizontal_scale", "vertical_scale")
    parameters = {key: settings[key] for key in keys if key in settings}
    parameters.setdefault("coordinate_mode", "project")
    source = Dataset(path, kind="Survey points", **parameters)
    if source.coordinate_mode == "source" and not source.crs.strip():
        raise ValueError("Choose the source coordinate system or select Local engineering coordinates.")
    frame = CoordinateFrame(project)
    raw = [point["xyz"] for point in points]
    ellipsoid = any(point.get("height_reference") == "ellipsoid" for point in points)
    xyz = frame.to_project(raw, source, horizontal_only=ellipsoid)
    converted = [dict(point, xyz=coordinate.tolist(), source_xyz=original, import_coordinates=parameters)
                 for point, original, coordinate in zip(points, raw, xyz, strict=True)]
    return converted, xyz, frame.horizontal_factor


class SurveyWorkflow:
    def __init__(self, host):
        self.host = host
        self.dialog = None
        self.phase = None
        self.capture = None
        self.pick_state = None
        self.fit = None
        self.refit = QTimer(host)
        self.refit.setSingleShot(True)
        self.refit.setInterval(150)
        self.refit.timeout.connect(self.preview)

    @property
    def project(self):
        return self.host.project

    def open(self):
        if self.dialog is None:
            self.dialog = panel = GeoreferenceDialog(self.project, self.host)
            panel.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            panel.finished.connect(self.close)
            panel.importRequested.connect(self.import_controls)
            panel.pickControlRequested.connect(self.begin_control)
            panel.pickCloudRequested.connect(self.begin_cloud)
            panel.cancelPickRequested.connect(self.cancel_pick)
            panel.pairsChanged.connect(self._inputs_changed)
            panel.optionsChanged.connect(self._inputs_changed)
            panel.targetsChanged.connect(self._targets_changed)
            panel.solveRequested.connect(lambda: self.preview(select=True))
            panel.acceptRequested.connect(self.accept)
            panel.historyRequested.connect(self.reports)
            frame = CoordinateFrame(self.project)
            options = deepcopy(self.project.settings.get("georeference_options", {}))
            for name in ("threshold", "block_size"):
                metric = options.get(f"{name}_m")
                if metric is not None:
                    options[name] = metric / frame.horizontal_factor
            panel.set_options(options)
        self.refresh_targets()
        self.dialog.show()
        self.dialog.raise_()

    def close(self, *_args):
        self.cancel_pick()
        self.refit.stop()
        current, self.dialog = self.dialog, None
        self.fit = None
        if current and current.isVisible():
            current.close()

    def refresh_targets(self):
        if self.dialog:
            from survey_targets import grouped_targets

            clouds = [(label, ids) for _key, label, ids in grouped_targets(self.project)]
            images = [(label, ids) for _key, label, ids in grouped_targets(self.project, imagery=True)]
            selected_cloud, selected_imagery = self.dialog.selection()
            self.dialog.set_targets(clouds, images, selected_cloud=selected_cloud or self.host.active_las_ids(),
                                    selected_imagery=selected_imagery)
            self.dialog.set_controls(available_controls(self.project))

    def import_controls(self, path=None, *, configure=True):
        if self.host.thread is not None or self.host._saving:
            return False
        if not path:
            path, _ = QFileDialog.getOpenFileName(self.host, "Import survey control", self.host._project_folder(),
                                                  "Survey points (*.csv *.txt *.pnezd);;All files (*)")
        if not path:
            return False
        return self.import_points(path, as_control=True, configure=configure)

    def import_coded_points(self):
        if self.host.thread is not None or self.host._saving:
            return
        paths, _ = QFileDialog.getOpenFileNames(self.host, "Import coded survey points", self.host._project_folder(),
                                               "Survey points (*.csv *.txt *.pnezd);;All files (*)")
        for path in paths:
            self.import_points(path, as_control=False)

    def import_points(self, path, *, as_control, configure=True):
        if self.host.thread is not None or self.host._saving:
            return False
        path = Path(path).resolve()
        title = "Import survey control" if as_control else "Import coded survey points"
        first_survey_data = is_initial_survey_import(self.project)
        try:
            points = import_pnezd(path)
            as_control = as_control or any(point.get("height_reference") == "ellipsoid" for point in points)
            settings = {"as_control": as_control, "coordinate_mode": "project", "zoom": first_survey_data}
            if configure:
                settings = survey_point_settings(self.host, path, points, self.project, as_control=as_control,
                                                 preferences=self.host.prefs, zoom_by_default=first_survey_data)
                if settings is None:
                    return False
            points, xyz, horizontal_factor = _survey_point_coordinates(self.project, path, points, settings)
            if settings["as_control"]:
                self._import_control_points(path, points)
                self.host.explorer_tabs.setCurrentWidget(self.host.control_list)
            else:
                self._import_draft_points(path, points)
                self.host.explorer_tabs.setCurrentWidget(self.host.point_list)
        except (ValueError, OSError, ProjError) as error:
            self.host.on_error(f"{path.name}\n{error}", title)
            return False
        if settings["zoom"]:
            if first_survey_data:
                self.host.viewer.set_view("Top")
            self.host.viewer.fit_xyz(xyz, minimum_span=10. / horizontal_factor)
        return True

    def _import_control_points(self, path, points):
        def identity(point):
            return (point.get("source", ""), point["label"], tuple(point["xyz"]), point.get("description", ""),
                    point.get("height_reference", "project"))

        existing = {identity(point) for point in self.project.survey_control}
        added = []
        for point in points:
            key = identity(point)
            if key not in existing:
                added.append(point)
                existing.add(key)
        if not added:
            self._status(f"{path.name} · All control points are already in the project.")
            return False
        self.project.survey_control.extend(added)
        ellipsoid = sum(point.get("height_reference") == "ellipsoid" for point in added)
        self.project.add_history("Import PNEZD control", source=str(path), points=len(added), ellipsoid_heights=ellipsoid,
                                 checks=sum(point["use"] == "holdout" for point in added))
        self.host._changed()
        self.host._refresh_scene()
        if self.dialog:
            self.dialog.set_controls(available_controls(self.project))
        heights = f" · {ellipsoid:,} ellipsoid heights kept as supplied" if ellipsoid else " · Project coordinates"
        self._status(f"{path.name} · Imported {len(added):,} control points{heights}.")
        return True

    def _import_draft_points(self, path, points):
        from survey_shot_import import prepare_survey_shots
        from topo_standards import standards_for

        if any(point.get("height_reference") == "ellipsoid" for point in points):
            raise ValueError("Import this file as survey control to keep its labeled ellipsoid heights separate from drafted elevations.")
        prepared = prepare_survey_shots(self.project, points)
        if not prepared.added:
            self._status(f"{path.name} · All survey points are already in the project.")
            return False
        changed_codes = prepared.standards != standards_for(self.project)
        self.host._remember(include_standards=changed_codes)
        self.project.draft_shots = prepared.shots
        commit_point_numbers(self.project, prepared.assigned_numbers)
        if changed_codes:
            self.project.settings["draft_standards"] = prepared.standards.to_dict()
            self.host.drafting.update_codes()
        self.host.drafting._install_drafts(prepared.figures)
        self.project.add_history("Import coded survey points", source=str(path), points=prepared.added,
                                 skipped=prepared.skipped, zero_elevations=prepared.zero_elevations)
        self.host._refresh_features()
        self.host._changed()
        if self.dialog:
            self.dialog.set_controls(available_controls(self.project))
        overlap = f" · {prepared.skipped:,} already present" if prepared.skipped else ""
        zero = f" · {prepared.zero_elevations:,} source elevations of zero kept" if prepared.zero_elevations else ""
        named = f" · {len(prepared.assigned_numbers):,} CAD numbers assigned to named points" if prepared.assigned_numbers else ""
        self._status(f"{path.name} · Imported {prepared.added:,} editable survey points{named}{overlap}{zero}.")
        return True

    def _status(self, message):
        if self.dialog:
            self.dialog.set_status(message)
        self.host.status.setText(message)

    def _arm(self, phase, message):
        if self.host.thread is not None or self.host._saving:
            self._status("Wait for the current operation to finish before picking.")
            return False
        self.host.cad_edit.cancel()
        self.host.drafting.cancel_point_adjustment()
        self.host.drafting.cancel_map_alignment()
        view = self.host.viewer
        if self.pick_state is None:
            self.pick_state = view.mode, view.pick_mode, view.pick_cloud_3d, view.show_points
        self.phase = phase
        view.pick_mode, view.pick_cloud_3d = True, False
        if phase == "cloud":
            view.show_points = True
        view.set_view("Top")
        self._status(message)
        return True

    def cancel_pick(self):
        active = bool(self.phase or self.capture)
        self.phase = None
        self.capture = None
        if self.pick_state is not None:
            view = self.host.viewer
            mode, view.pick_mode, view.pick_cloud_3d, view.show_points = self.pick_state
            self.pick_state = None
            view.set_view(mode)
        workspace = self.host.drafting.workspace
        if workspace is not None:
            workspace.set_cloud_match_mode(False)
        return active

    def begin_control(self):
        if not available_controls(self.project):
            self._status("Import a PNEZD file or mark a drafted point as survey control first.")
            return
        self._arm("control", "Pick a survey control triangle in the main Top view.")

    def begin_cloud(self):
        if not self.dialog:
            return
        point = self.dialog.pending_control()
        cloud_ids, _ = self.dialog.selection()
        if not cloud_ids or point is None:
            self._status("Select the LAS target and a survey control point first.")
            return
        if self.host.drafting.ortho_drawing:
            self.host.drafting.mode_3d(orbit=False)
            if self.host.drafting.ortho_drawing:
                return
        members = [self.host.cloud_detail.sources.get(key) for key in cloud_ids]
        if not all(members):
            self._status("Wait for the selected LAS target to load before collecting a match.")
            return
        if not self._arm("cloud", "Finding the low LAS returns within one foot of the control point…"):
            return
        self.host.select_survey_cloud(cloud_ids)
        frame = CoordinateFrame(self.project)
        east, north, _ = point["control_xyz"]
        center = np.array([east, north])
        radius = .3048 / frame.horizontal_factor
        bounds = (*tuple(center - radius), *tuple(center + radius))

        def task(_progress, cancelled):
            def circle(xyz):
                return np.square(xyz[:, :2] - center).sum(axis=1) <= radius ** 2

            minima = {}
            try:
                for source in members:
                    found = source.query_view(bounds, cancelled, limit=250_000, visible=circle)
                    for x, y, z in found.xyz:
                        cell = int(np.floor((x - east) / (radius / 4))), int(np.floor((y - north) / (radius / 4)))
                        minima[cell] = min(minima.get(cell, z), z)
            except TopoRenderCancelled as error:
                raise ExtractionCancelled() from error
            return float(np.mean(list(minima.values()))) if minima else None

        def done(z):
            if self.phase != "cloud" or not self.dialog or self.dialog.pending_control() != point:
                return
            if z is None:
                self._status("No LAS returns were found within one foot. Pick a displayed cloud return in the main Top view.")
                return
            self._open_match(cloud_ids[0], (east, north, z), source_ids=cloud_ids,
                             provenance={"method": "mean low returns within one foot"})

        self.host._start("Finding LAS elevation near control", task, done)

    def map_pick(self, x, y, *, screen=False):
        if not self.phase or not self.dialog:
            return False
        view = self.host.viewer
        if view.mode != "Top":
            view.set_view("Top")
            self._status("Pick the control or cloud match in the main Top view.")
            return True
        pixel = np.array([x, y]) if screen else view.project([[x, y, view.center[2]]])[0]
        if self.phase == "control":
            controls = available_controls(self.project)
            if not controls:
                return True
            projected = view.project([item["xyz"] for item in controls])
            distances = np.linalg.norm(projected - pixel, axis=1)
            hit = [controls[i] for i in np.argsort(distances) if distances[i] <= 15]
            if not hit:
                self._status("Pick near a survey control triangle. Other map items are ignored during this step.")
                return True
            point = hit[0]
            if len(hit) > 1:
                rows = [control_point_name(row) for row in hit]
                rows = [f"{index + 1}. {label}" for index, label in enumerate(rows)]
                selected, ok = QInputDialog.getItem(self.host, "Choose nearby control", "Point number, elevation and description",
                                                    rows, 0, False)
                if not ok:
                    return True
                point = hit[rows.index(selected)]
            self.dialog.set_pending_control(point["xyz"], control_id=point["id"], label=point["label"],
                                            description=point["description"], use=point["use"],
                                            height_reference=point.get("height_reference"))
            self.begin_cloud()
        else:
            ids, _ = self.dialog.selection()
            match = view.nearest_visible_point(pixel, keys=set(ids))
            if match is None:
                self._status("Pick a visible return from the selected LAS target.")
            else:
                self._open_match(match[0], match[1], source_ids=ids,
                                 provenance={"method": "displayed LAS observation", "source": match[0]})
        return True

    def _open_match(self, dataset_id, xyz, *, source_ids, provenance):
        dataset = next(item for item in self.project.datasets if item.id == dataset_id)
        self.capture = dataset_id
        self.phase = "cloud"
        self.host.drafting._open_topo(dataset, xyz, source_ids=source_ids, provenance=provenance)
        workspace = self.host.drafting.workspace
        workspace.set_cloud_match_mode(True)
        self._status("Adjust the cloud match in TOPO, then choose Use cloud point.")

    def match_accepted(self, xyz):
        if self.capture is None or not self.dialog:
            return False
        workspace = self.host.drafting.workspace
        self.dialog.set_pending_cloud(xyz, self.capture, provenance=workspace.candidate_provenance if workspace else None)
        self.cancel_pick()
        self.dialog.raise_()
        self._status("Cloud point selected. Add the pair to see its residual, or pick again to refine it.")
        return True

    def _targets_changed(self):
        self.cancel_pick()
        self._inputs_changed()

    def _inputs_changed(self):
        self.fit = None
        self.refit.start()

    def preview(self, *, select=False):
        if not self.dialog:
            return
        try:
            ids, imagery = self.dialog.selection()
            pairs, options = self.dialog.pairs(), self.dialog.options()
            if not any(pair["use"] == "include" for pair in pairs):
                if select:
                    raise ValueError("Add at least one fitting control pair to start.")
                return
            if not ids or any(pair["dataset_id"] not in ids for pair in pairs if pair["use"] != "exclude"):
                raise ValueError("Every fitting and check pair must come from the selected LAS target.")
            ellipsoid = {pair.get("height_reference") == "ellipsoid" for pair in pairs if pair["use"] != "exclude"}
            if len(ellipsoid) > 1:
                raise ValueError("The selected controls mix ellipsoid heights and project elevations. Use one height reference for this adjustment.")
            if ellipsoid == {True} and any(dataset.id in ids and dataset.geoid for dataset in self.project.datasets):
                raise ValueError("The selected LAS target uses geoid elevations. Choose project-elevation control points for this adjustment.")
            used = {}
            for pair in pairs:
                if pair.get("control_id") and pair["use"] != "exclude":
                    previous = used.setdefault(pair["control_id"], pair)
                    if previous is not pair and "holdout" in (previous["use"], pair["use"]):
                        raise ValueError(f"Point {pair['label']} is already used. An independent check needs its own control point.")
            frame = CoordinateFrame(self.project)
            factors = np.array([frame.horizontal_factor, frame.horizontal_factor, frame.vertical_factor])
            roles = {"include": "fit", "holdout": "check", "exclude": "disabled"}
            fit = fit_registration(np.asarray([row["cloud_xyz"] for row in pairs]) * factors,
                                   np.asarray([row["control_xyz"] for row in pairs]) * factors,
                                   roles=[roles[pair["use"]] for pair in pairs],
                                   threshold_m=options["threshold"] * frame.horizontal_factor,
                                   allow_rotation=options["method"] != "translation", allow_scale=options["allow_scale"],
                                   local=options["method"] == "local", block_size_m=options["block_size"] * frame.horizontal_factor,
                                   overlap=options["overlap"])
            residuals = [dict(pair_id=pairs[row["index"]]["id"], delta=(np.asarray(row["residual_xyz_m"]) / factors).tolist(),
                              horizontal=row["horizontal_m"] / frame.horizontal_factor) for row in fit.residuals
                         if row["residual_xyz_m"] is not None]
            stats = fit.summary
            parameters = (f"Rotation {stats['rotation_deg']:.6f}° · Scale {stats['scale']:.9f}"
                          if stats["rotation_deg"] is not None else "First-order XY fit with continuous local correction")
            check = stats["check_max_3d_m"]
            check_line = (f"\nMaximum independent check residual {check / frame.horizontal_factor:,.4f} {self.dialog.xy_unit}"
                          if check is not None else "\nNo independent check residuals")
            text = (f"{stats['mode']} · {stats['fit_count']} fitting controls · {stats['check_count']} checks\n"
                    f"Maximum 3D fit residual {stats['max_3d_m'] / frame.horizontal_factor:,.4f} {self.dialog.xy_unit}\n"
                    f"{parameters}{check_line}\n" + "\n".join(stats.get("warnings", [])))
            self.fit = ids, imagery, pairs, options, frame, fit
            self.dialog.set_report(dict(summary=text, can_accept=True, residuals=residuals), select=select)
        except (ValueError, OSError) as error:
            self.fit = None
            self.dialog.set_report(dict(summary=str(error), can_accept=False), select=select)

    def accept(self):
        if self.host.thread is not None or self.host._saving:
            self._status("Wait for the current operation before accepting the adjustment.")
            return
        self.preview()
        if self.fit is None:
            return
        sources, images, pairs, options, frame, fit = self.fit
        targets = [item for item in self.project.datasets if item.id in sources]
        imagery = [item for item in self.project.datasets if item.id in images]
        if any(item.metadata.get("pixel_grid") for item in imagery):
            self._status("The selected TIFF has no map placement. Choose imagery already placed in the project grid.")
            return
        report = make_adjustment(self.project, targets, imagery, frame, pairs, options, fit)
        stamp = dict(id=report["id"], recipe=fit.recipe, project_crs=report["project_crs"],
                     horizontal_unit=frame.horizontal_unit, vertical_unit=frame.vertical_unit)
        for dataset in (*targets, *imagery):
            dataset.registrations.append(deepcopy(stamp))
        self.project.survey_adjustments.append(report)
        self.project.settings["georeference_options"] = {**options, "threshold_m": options["threshold"] * frame.horizontal_factor,
                                                          "block_size_m": options["block_size"] * frame.horizontal_factor}
        self.project.add_history("Georeference survey data", report=report["id"], sources=sources, imagery=images,
                                 fitted=fit.summary["fit_count"], checks=fit.summary["check_count"])
        self.host.models = None
        self.host._changed()
        if self.host.drafting.workspace is not None:
            self.host.drafting.workspace.close()
        self.dialog.set_pairs([])
        self.fit = None
        self.host._refresh_preview(fit=False)
        self._status("Adjustment applied. Review the HTML report under Reports and use Save to keep the project edits.")

    def reports(self):
        if not self.project.survey_adjustments:
            self._status("This project has no accepted georeference reports yet.")
            return
        box = QDialog(self.host)
        box.setWindowTitle("Georeference reports")
        box.resize(950, 710)
        layout = QVBoxLayout(box)
        chooser = QComboBox()
        for record in reversed(self.project.survey_adjustments):
            chooser.addItem(f"{record['at']}   ·   {', '.join(record['sources'])}", record)
        layout.addWidget(chooser)
        browser = QTextBrowser()
        layout.addWidget(browser, 1)
        row = QHBoxLayout()
        export = QPushButton("Save HTML…")
        close = QPushButton("Close")
        row.addStretch()
        row.addWidget(export)
        row.addWidget(close)
        layout.addLayout(row)

        def save_html():
            record = chooser.currentData()
            target, _ = QFileDialog.getSaveFileName(box, "Save georeference report", "Georeference.html", "HTML report (*.html)")
            if target:
                try:
                    Path(target).with_suffix(".html").write_text(record["html"], encoding="utf-8")
                except OSError as error:
                    self.host.on_error(str(error))

        chooser.currentIndexChanged.connect(lambda: browser.setHtml(chooser.currentData()["html"]))
        browser.setHtml(chooser.currentData()["html"])
        export.clicked.connect(save_html)
        close.clicked.connect(box.accept)
        box.exec()
