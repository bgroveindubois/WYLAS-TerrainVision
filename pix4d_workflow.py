"""Verification checklist, floating photo refinement, and TOPO splat entry points."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout)
from shiboken6 import isValid

from pix4d_photo import (PHOTO_PROJECT_KEY, camera_horizontal_factor, camera_point_to_project, export_colmap_camera_setup,
                         photo_counts, project_point_to_camera)
from pix4d_alignment import apply_photo_adjustment, normalize_photo_adjustment
from pix4d_verification import (VERTICAL_QC_TOLERANCE_M, apply_control_marks, check_control_elevation, save_check,
                                verification_keys, verification_setup, verified_on_disk, workflow_status,
                                write_flight_cache, zero_local_placement)
from project_data import UNITS, timestamp


_PLACEMENT_METHODS = {
    "gcp": "Match a GCP in the photos · fit XYZ shift",
    "ortho": "Compare before and after orthos · fit XY first",
    "vertical_check": "Geoid conversion · check vertical only",
    "no_shift": "Same height datum · no site shift",
    "advanced": "Advanced · enter grid, ground and site shift",
}
_PLACEMENT_ACTIONS = {
    "gcp": "Choose GCP and mark photos…", "ortho": "Compare orthos…",
    "vertical_check": "Choose GCP and check Z…", "no_shift": "Confirm no site shift",
    "advanced": "Review grid, ground and shift…",
}
_UNIT_SYMBOLS = {"meter": "m", "foot": "ft", "us_survey_foot": "ft US"}


def _configured_photo_view(parent, project, manifest, *, mode="xyz", records=None, seed_from_two=False,
                           photo_only=False, minimum_marks=5):
    from pix4d_synced_view import Pix4DSyncedView

    frame, options, _, alignment = verification_setup(project, manifest)

    def to_camera(xyz):
        return project_point_to_camera(xyz, frame, manifest, alignment)

    def from_camera(xyz):
        base = camera_point_to_project(xyz, frame, manifest, alignment)
        return apply_photo_adjustment(alignment.get("site_adjustment"), base)

    return Pix4DSyncedView(parent, manifest, project_to_camera=to_camera, camera_to_project=from_camera, mode=mode,
                           camera_xy_factor=camera_horizontal_factor(manifest, alignment, frame.horizontal_factor),
                           camera_z_factor=UNITS[options["z_unit"]], project_z_factor=frame.vertical_factor,
                           records=records, seed_from_two=seed_from_two, photo_only=photo_only, minimum_marks=minimum_marks,
                           survey_unit=frame.horizontal_unit)


def _set_manifest(host, manifest, operation):
    if manifest == host.project.settings.get(PHOTO_PROJECT_KEY):
        return False
    host.project.settings[PHOTO_PROJECT_KEY] = manifest
    host.project.add_history(operation, flight=manifest["calibration_id"])
    host._changed()
    return True


def _mark_positions(records):
    return sorted((mark["image"], tuple(mark["pixel"])) for mark in (records or {}).get("marks", ()))


class FlightVerificationDialog(QDialog):
    def __init__(self, host, parent=None, *, splats=False):
        super().__init__(parent or host, objectName="pix4dVerificationChecklist")
        self.host = host
        self.setWindowTitle("PIX4D flight verification")
        self.resize(690, 410)
        self._preview = None

        layout = QVBoxLayout(self)
        methods = QHBoxLayout()
        self.method = QComboBox(objectName="pix4dPlacementMethod")
        for key, title in _PLACEMENT_METHODS.items():
            self.method.addItem(title, key)
        existing = self.manifest or {}
        method = existing.get("placement_method")
        if method is None and existing.get("verification", {}).get("horizontal"):
            method = "advanced"
        self.method.setCurrentIndex(max(0, self.method.findData(method)))
        label = QLabel("Placement method")
        label.setBuddy(self.method)
        methods.addWidget(label)
        methods.addWidget(self.method, 1)
        layout.addLayout(methods)
        control_row = QHBoxLayout()
        self.controls = QLabel(objectName="pix4dControlStatus")
        self.controls.setWordWrap(True)
        self.import_controls = QPushButton("Import control CSV…", objectName="pix4dImportControls")
        self.import_controls.clicked.connect(self._import_control_csv)
        control_row.addWidget(self.controls, 1)
        control_row.addWidget(self.import_controls)
        layout.addLayout(control_row)
        grid = QGridLayout()
        layout.addLayout(grid)
        self.rows = {}
        self.row_labels = {}
        self._row(grid, 0, "Match original flight photos", ("Match photos…", self._match))
        self._row(grid, 1, "Flight placement", ("", self._placement))
        self._row(grid, 2, "Verify elevation from GCP", ("Choose GCP and mark photos…", self._vertical))
        self._row(grid, 3, "Gaussian preview", ("Prepare preview", self._prepare_splat))
        self._row(grid, 4, "Full-scene tools", ("Export known poses…", self._colmap),
                  ("Configure…", self._configure_tools), ("Train scene…", self._train_splat),
                  ("Load trained PLY…", self._splat))
        self.splat_options = QCheckBox("Advanced Gaussian tools", objectName="pix4dShowSplatSetup")
        self.splat_options.setChecked(splats)
        self.splat_options.toggled.connect(self.refresh)
        layout.addWidget(self.splat_options)
        self.cancel_build = QPushButton("Cancel preparation", objectName="pix4dCancelGaussianPreparation")
        self.cancel_build.clicked.connect(lambda: self.host.cancel())
        layout.addWidget(self.cancel_build)
        self.shift_summary = QLabel(objectName="pix4dCurrentSiteShift")
        self.shift_summary.setWordWrap(True)
        layout.addWidget(self.shift_summary)
        self.feedback = QLabel(objectName="pix4dVerificationFeedback")
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        layout.addStretch(1)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        actions.rejected.connect(self.reject)
        self.save = actions.addButton("Save verified project", QDialogButtonBox.ButtonRole.ActionRole)
        self.save.clicked.connect(self._save)
        self.review_marks = actions.addButton("Review GCP marks…", QDialogButtonBox.ButtonRole.ActionRole)
        self.review_marks.clicked.connect(self._review_marks)
        self.publish = actions.addButton("Publish setup to flight folder", QDialogButtonBox.ButtonRole.ActionRole)
        self.publish.clicked.connect(self._publish)
        layout.addWidget(actions)
        self.method.currentIndexChanged.connect(self.refresh)
        self.refresh()

    @property
    def manifest(self):
        return self.host.project.settings.get(PHOTO_PROJECT_KEY)

    def _row(self, grid, row, label, *actions):
        self.row_labels[row] = QLabel(label)
        grid.addWidget(self.row_labels[row], row, 0)
        state = QLabel()
        state.setTextFormat(Qt.TextFormat.PlainText)
        grid.addWidget(state, row, 1)
        buttons = []
        for column, (caption, handler) in enumerate(actions, 2):
            button = QPushButton(caption)
            button.clicked.connect(handler)
            grid.addWidget(button, row, column)
            buttons.append(button)
        self.rows[row] = state, buttons

    def _show_row(self, row, visible):
        self.row_labels[row].setVisible(visible)
        state, buttons = self.rows[row]
        state.setVisible(visible)
        for button in buttons:
            button.setVisible(visible)

    def refresh(self):
        from pix4d_control_pick import has_photo_controls, usable_photo_controls
        from pix4d_splat_workflow import available_splat

        manifest = self.manifest
        project = self.host.project
        method = self.method.currentData()
        needs_control = method != "no_shift"
        eligible = bool(has_photo_controls(project)) if needs_control else False
        status = workflow_status(project, manifest)
        matched = photo_counts(manifest)["matched"] if manifest else 0
        saved = bool(manifest and verified_on_disk(project, manifest))
        record = (manifest or {}).get("verification", {})
        height_setup = (manifest or {}).get("height_setup") or (manifest or {}).get("alignment") or {}
        uses_geoid = height_setup.get("height_mode") == "geoid18"
        ready = bool(matched and height_setup.get("height_mode") and height_setup.get("z_unit"))
        try:
            controls = usable_photo_controls(project, manifest) if needs_control and eligible and ready else ()
        except (OSError, TypeError, ValueError, RuntimeError):
            controls = ()
        matching_method = (manifest or {}).get("placement_method") in (None, method)
        horizontal = bool(matching_method and status.get("horizontal"))
        vertical = bool(matching_method and status.get("vertical"))
        minimum = 2 if needs_control else 1
        ready_to_place = ready and matched >= minimum and (bool(controls) if needs_control else not uses_geoid)
        ready_to_place &= (method != "vertical_check" or uses_geoid)
        split_fit = method in {"ortho", "advanced"}
        model_ready = bool(saved and available_splat(project, manifest))
        self.rows[1][1][0].setText(_PLACEMENT_ACTIONS[method])
        self.controls.setVisible(needs_control)
        self.import_controls.setVisible(needs_control)
        if needs_control:
            self.controls.setText(f"{len(controls):,} survey controls ready for matching" if controls else
                                  "Survey control imported. Confirm its height reference when matching the flight." if eligible else
                                  "Import the GCP CSV before matching and shifting the flight.")
        self._show_row(2, split_fit and horizontal)
        show_preview = saved and horizontal and vertical
        show_advanced = show_preview and self.splat_options.isChecked()
        self.splat_options.setVisible(show_preview)
        self.cancel_build.setVisible(show_preview and self.host.thread is not None)
        self._show_row(3, show_preview)
        self._show_row(4, show_advanced)
        self.rows[4][1][2].setText("Show trained scene" if model_ready else "Train scene…")
        availability = [(not needs_control or eligible), ready_to_place, ready_to_place and horizontal,
                        show_preview and self.host.thread is None,
                        show_advanced and self.host.thread is None]
        captions = [f"{matched:,} matched" if matched else "Input required",
                    "XY verified" if split_fit and horizontal else "Verified" if horizontal and vertical else "Pending",
                    "Verified" if vertical else "Check needed",
                    "Uses the local TOPO cube",
                    "Ready" if model_ready else ""]
        for index, (state, buttons) in self.rows.items():
            state.setText(captions[index])
            for button in buttons:
                button.setEnabled(availability[index])
        self.save.setText("Verification saved" if saved and horizontal and vertical else "Save verified project")
        self.save.setEnabled(horizontal and vertical and not saved)
        evidence = record.get("vertical", {})
        self.review_marks.setVisible(horizontal and vertical and bool(evidence.get("control") and evidence.get("photo_marks")))
        self.publish.setVisible(saved and horizontal and vertical)
        self._show_shift(manifest)
        if needs_control and not eligible:
            message = "Import project GCPs from the control CSV to continue."
        elif not matched:
            message = "Match the optimized PIX4D cameras to the original flight photos."
        elif matched < minimum:
            message = "Match at least two original photos for a control check."
        elif not ready:
            message = "Choose the PIX4D height interpretation and elevation unit in Match photos."
        elif method == "no_shift" and uses_geoid:
            message = "A GEOID18 conversion needs a vertical control check. Choose the geoid verification method."
        elif method == "vertical_check" and not uses_geoid:
            message = "Select GEOID18 in Match photos to check the geoid conversion."
        elif needs_control and not controls:
            message = "The imported controls do not provide a usable project elevation. Review their height reference or import another control."
        elif horizontal and vertical:
            message = "Flight placement verified and saved." if saved else "Save the project to enable synced photos and photo training."
        elif matching_method and record.get("vertical_qc") and not record["vertical_qc"][-1]["passed"]:
            message = "The last elevation check needs review. Review its photo marks or try another GCP."
        else:
            message = "Choose the placement action to continue."
        self.feedback.setText(message)

    def _show_shift(self, manifest):
        self.shift_summary.clear()
        if not manifest:
            return
        try:
            frame, options, _, alignment = verification_setup(self.host.project, manifest)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            return
        adjustment = normalize_photo_adjustment(alignment.get("site_adjustment"))
        east, north, z = adjustment["shift"]
        hz, vt = _UNIT_SYMBOLS[frame.horizontal_unit], _UNIT_SYMBOLS[frame.vertical_unit]
        height = "GEOID18 conversion" if options["height_mode"] == "geoid18" else "Same height datum"
        self.shift_summary.setText(f"{height}\nCurrent site adjustment   E {east:+.4f} {hz}   N {north:+.4f} {hz}   "
                                   f"Z {z:+.4f} {vt}   XY factor {adjustment['factor']:.9f}")

    def _import_control_csv(self):
        self.host.georeference.import_controls()
        self.refresh()

    def _match(self):
        from pix4d_photo_dialog import open_photo_setup

        open_photo_setup(self.host, parent=self)
        manifest = self.manifest or {}
        if self.method.currentData() == "no_shift" and manifest.get("height_setup", {}).get("height_mode") == "geoid18":
            self.method.setCurrentIndex(self.method.findData("vertical_check"))
        self.refresh()

    def _placement(self):
        from pix4d_photo_dialog import edit_ortho_placement, edit_photo_placement

        method = self.method.currentData()
        try:
            if method == "no_shift":
                self._accept_no_shift()
                return
            if method in {"gcp", "vertical_check"}:
                self._match_control(method)
                return
            editor = edit_ortho_placement if method == "ortho" else edit_photo_placement
            result = editor(self.host, self.manifest, parent=self)
            if result is None:
                return
            result["placement_method"] = method
            evidence = {"method": "Ortho pair translation" if method == "ortho" else "Entered grid and site adjustment"}
            if fit := result.get("placement", {}).get("horizontal_fit"):
                evidence["placement_fit"] = fit
            result = save_check(self.host.project, result, "horizontal", evidence)
            _set_manifest(self.host, result, "Verify PIX4D horizontal placement")
            self.refresh()
            self._vertical()
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.feedback.setText(str(error))

    def _accept_no_shift(self):
        project, manifest = self.host.project, self.manifest
        zero = zero_local_placement(project, manifest, "no_shift")
        if zero["height_setup"]["height_mode"] == "geoid18":
            raise ValueError("GEOID18 requires a vertical control check.")
        response = QMessageBox.question(self, "Use original flight placement",
                                        "Use the selected coordinate system and height datum with zero site shift and an XY factor of 1?")
        if response == QMessageBox.StandardButton.Yes:
            evidence = {"method": "No local shift confirmed"}
            result = save_check(project, save_check(project, zero, "horizontal", evidence), "vertical", evidence)
            _set_manifest(self.host, result, "Verify PIX4D flight without a site shift")
            self.refresh()

    def _vertical(self):
        self._match_control(self.method.currentData())

    def _match_control(self, method):
        from pix4d_control_pick import choose_photo_control

        manifest = self.manifest
        if not manifest:
            return
        try:
            control = choose_photo_control(self.host, self, manifest)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            self.feedback.setText(str(error))
            return
        if control is not None:
            self._control_target(method, control)
        else:
            self.refresh()

    def _review_marks(self):
        from pix4d_control_pick import usable_photo_controls

        manifest = self.manifest or {}
        record = manifest.get("verification", {}).get("vertical", {})
        control = record.get("control")
        if not control:
            return
        try:
            current = next((item for item in usable_photo_controls(self.host.project, manifest)
                            if item["id"] == control["id"]), None)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.feedback.setText(str(error))
            return
        if current is None:
            self.feedback.setText("The saved control is unavailable. Choose another GCP to check the placement.")
            return
        self._control_target(self.method.currentData(), current, previous=record)

    def _control_target(self, method, control, *, previous=None):
        try:
            current = self.manifest
            project = self.host.project
            hold_xy = method != "gcp"
            initial = current
            if method in {"ortho", "advanced"} and not workflow_status(project, current).get("horizontal"):
                raise ValueError("Confirm the horizontal placement before checking elevation.")
            if previous is None and method in {"gcp", "vertical_check"}:
                initial = zero_local_placement(project, current, method)
            if method == "vertical_check":
                if initial["height_setup"]["height_mode"] != "geoid18":
                    raise ValueError("Choose GEOID18 in Match photos before running this elevation check.")
                if previous is None:
                    initial = save_check(project, initial, "horizontal", {"method": "No horizontal site shift"})
            frame, options, _, alignment = verification_setup(project, initial)
            target = np.asarray(control["xyz"], dtype=float)
            view = self._preview = _configured_photo_view(self, project, initial, mode="z" if hold_xy else "xyz",
                                                          seed_from_two=True, records=(previous or {}).get("photo_marks"))
            view.setWindowTitle(f"Mark survey control {control['label']} in photos")
            view.setWindowModality(Qt.WindowModality.WindowModal)
            view.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            view.set_candidate(target)
            proposal = QLabel(objectName="pix4dControlShiftPreview")
            proposal.setWordWrap(True)
            proposal.setText("Mark this control in two different photos to calculate its position and project it into the other photos.")
            view.layout().insertWidget(view.layout().count() - 1, proposal)
            check_only = QCheckBox("Check elevation only · keep the current Z shift", view, objectName="pix4dCheckElevationOnly")
            default_check = ((previous or {}).get("method") == "Vertical control QC" if previous else
                             options["height_mode"] == "geoid18")
            check_only.setChecked(method == "vertical_check" or default_check)
            if method in {"ortho", "advanced"}:
                view.layout().insertWidget(view.layout().count() - 1, check_only)
            else:
                check_only.hide()
            alternate = QPushButton("Choose another GCP…", objectName="pix4dAnotherGcp")
            actions = view.layout().itemAt(view.layout().count() - 1).layout()
            actions.insertWidget(0, alternate)
            finish = QPushButton("Apply and save", objectName="pix4dSaveMarkedVerification")
            actions.insertWidget(actions.count() - 1, finish)
            save_when_applied = False

            def try_another():
                view.close()
                QTimer.singleShot(0, self._placement if method in {"gcp", "vertical_check"} else self._vertical)

            alternate.clicked.connect(try_another)
            base = np.asarray(normalize_photo_adjustment(alignment.get("site_adjustment"))["shift"])
            horizontal_unit = _UNIT_SYMBOLS[frame.horizontal_unit]
            vertical_unit = _UNIT_SYMBOLS[frame.vertical_unit]

            def check():
                return hold_xy and check_only.isChecked()

            def unchanged(records):
                return (previous and previous.get("target") == target.tolist()
                        and (previous.get("method") == "Vertical control QC") == check()
                        and _mark_positions(previous.get("photo_marks")) == _mark_positions(records))

            def show_proposal(records):
                view.apply.setText("Check elevation" if check() else "Apply Z shift" if hold_xy else "Apply XYZ shift")
                fitted = records.get("fitted_xyz")
                finish.setEnabled(fitted is not None and not unchanged(records))
                if fitted is None:
                    instructions = "Mark this control in two different photos to project it into the other photos."
                    if hold_xy:
                        instructions = (f"Using confirmed XY placement   E {base[0]:+.4f} {horizontal_unit}   "
                                        f"N {base[1]:+.4f} {horizontal_unit}\n{instructions}")
                    proposal.setText(instructions)
                    return
                delta = target - np.asarray(fitted)
                if check():
                    residual_ft = abs(delta[2]) * frame.vertical_factor / UNITS["foot"]
                    limit_ft = VERTICAL_QC_TOLERANCE_M / UNITS["foot"]
                    proposal.setText(f"Vertical difference {residual_ft:.3f} ft   Limit {limit_ft:.2f} ft   Z shift stays {base[2]:+.4f} {vertical_unit}")
                elif hold_xy:
                    proposal.setText(f"Proposed Z shift {base[2] + delta[2]:+.4f} {vertical_unit}   "
                                     f"Keeps E {base[0]:+.4f} {horizontal_unit} and N {base[1]:+.4f} {horizontal_unit}")
                else:
                    proposal.setText(f"Proposed site shift   E {base[0] + delta[0]:+.4f} {horizontal_unit}   "
                                     f"N {base[1] + delta[1]:+.4f} {horizontal_unit}   Z {base[2] + delta[2]:+.4f} {vertical_unit}")

            view.marksChanged.connect(show_proposal)
            check_only.toggled.connect(lambda: show_proposal(view.snapshot()))
            show_proposal({})

            def accept(fitted):
                nonlocal current, initial
                if self.manifest is not current:
                    return
                try:
                    marks = view.snapshot()
                    if unchanged(marks):
                        view.close()
                        self.refresh()
                        return
                    if check():
                        result, qc = check_control_elevation(self.host.project, initial, control, fitted, marks)
                        _set_manifest(self.host, result, "Check PIX4D elevation against survey control")
                        current = initial = result
                        residual = qc["residual_m"] / UNITS["foot"]
                        if not qc["passed"]:
                            message = f"Review needed · {residual:.3f} ft exceeds 0.10 ft. Review these marks or choose another GCP."
                            proposal.setText(message)
                            self.refresh()
                            self.feedback.setText(message)
                            return
                        message = f"Elevation check passed · {residual:.3f} ft. Save to retain the check."
                    else:
                        result = apply_control_marks(self.host.project, initial, control, fitted, marks, hold_xy=hold_xy)
                        _set_manifest(self.host, result, "Fit PIX4D site shift from survey control")
                        message = "Applied the control fit. Save the project to retain the placement and marks."
                    view.close()
                    self.refresh()
                    self.feedback.setText(message)
                    if save_when_applied:
                        self._save()
                except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                    proposal.setText(str(error))

            def apply_and_save():
                nonlocal save_when_applied
                save_when_applied = True
                try:
                    view.apply.click()
                finally:
                    save_when_applied = False

            finish.clicked.connect(apply_and_save)
            view.candidateRefined.connect(accept)
            view.show()
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.feedback.setText(str(error))

    def _colmap(self):
        from pix4d_splat_workflow import request_seed_cloud

        def export(ids):
            if not isValid(self) or not verified_on_disk(self.host.project, self.manifest or {}):
                return
            parent = QFileDialog.getExistingDirectory(self, "Choose folder for the new COLMAP setup")
            if not parent:
                return
            directory = Path(parent) / "WYLAS PIX4D COLMAP setup"
            suffix = 2
            while directory.exists():
                directory = Path(parent) / f"WYLAS PIX4D COLMAP setup {suffix}"
                suffix += 1
            live_project = self.host.project
            project = deepcopy(live_project)
            manifest = project.settings[PHOTO_PROJECT_KEY]

            def complete(result):
                if self.host.project is not live_project:
                    return
                current = deepcopy(live_project.settings.get(PHOTO_PROJECT_KEY))
                if current and current.get("calibration_id") == manifest["calibration_id"]:
                    current.setdefault("verification", {})["colmap"] = {
                        "folder": str(directory), "calibration_id": current["calibration_id"], "at": timestamp(), **result}
                    _set_manifest(self.host, current, "Export PIX4D known poses and project LAS seed")
                self._splat_notice(f"Exported {result['cameras']:,} known camera poses and {result['seed_points']:,} seed points from the project LAS.")

            if self.host._start("Exporting known PIX4D poses",
                                lambda progress, cancelled: export_colmap_camera_setup(manifest, directory, project=project,
                                                                                        source_ids=ids, progress=progress,
                                                                                        cancelled=cancelled), complete,
                                on_stop=lambda: self._splat_notice("Known-pose export stopped.")):
                self._splat_notice("Exporting known poses and sampling the project LAS.")

        request_seed_cloud(self.host, self, export)

    def _splat_notice(self, text):
        if isValid(self):
            self.refresh()
            self.feedback.setText(text)

    def _prepare_splat(self, *, trained=False):
        from pix4d_splat_workflow import request_seed_cloud

        def show_preview(ids):
            if not isValid(self) or not self.isVisible():
                return
            manifest = self.manifest
            if not verified_on_disk(self.host.project, manifest):
                self._splat_notice("The project coordinate frame changed. Review the saved flight placement.")
                return
            vertical = manifest["verification"]["vertical"]
            anchor = vertical.get("target") or (vertical.get("control") or {}).get("xyz")
            try:
                self.host.drafting.prepare_gaussian_preview(ids, anchor, trained=trained)
            except (OSError, ValueError, RuntimeError) as error:
                self._splat_notice(str(error))
                return
            self.accept()

        request_seed_cloud(self.host, self, show_preview)

    def _train_splat(self):
        from pix4d_splat_workflow import request_splat

        request_splat(self.host, self, ready=lambda: self._prepare_splat(trained=True), notice=self._splat_notice)

    def _configure_tools(self):
        from pix4d_splat_workflow import configure_splat_tools

        configure_splat_tools(self.host, self)

    def _splat(self):
        from pix4d_splats import splat_header

        path, _ = QFileDialog.getOpenFileName(self, "Load trained Gaussian scene", "", "Gaussian PLY (*.ply)")
        if not path:
            return
        if QMessageBox.question(self, "Confirm Gaussian scene coordinates",
                                "Does this trained PLY use the original centered coordinates from the WYLAS COLMAP setup?") != QMessageBox.StandardButton.Yes:
            return
        try:
            _, count, _, _ = splat_header(path)
            manifest = deepcopy(self.manifest)
            manifest.setdefault("verification", {})["splat"] = {
                "path": str(Path(path).resolve()), "calibration_id": manifest["calibration_id"], "vertices": count}
            _set_manifest(self.host, manifest, "Load trained PIX4D Gaussian scene")
            self.refresh()
            self.feedback.setText(f"Loaded {count:,} trained Gaussian centers.")
            self._prepare_splat(trained=True)
        except (OSError, ValueError) as error:
            self.feedback.setText(str(error))

    def _save(self):
        manifest = self.manifest
        status = workflow_status(self.host.project, manifest)
        needs_save = (status.get("horizontal") and status.get("vertical")
                      and not verified_on_disk(self.host.project, manifest))
        if needs_save and self.host.save_project():
            self.refresh()

    def _publish(self):
        try:
            path = write_flight_cache(self.host.project, self.manifest)
            self.feedback.setText(f"Published reusable placement and verification to {path.name}.")
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            self.feedback.setText(str(error))


def open_flight_verification(host, parent=None, *, splats=False):
    if host.thread is None and not host._saving:
        FlightVerificationDialog(host, parent, splats=splats).exec()


class TopoFlightTools:
    def __init__(self, host, workspace):
        self.host, self.workspace = host, workspace
        self._photo = None
        self._marks = None
        self._photo_key = None
        self._mark_anchor = None

    def verify(self):
        open_flight_verification(self.host, self.workspace)

    def active_splat(self):
        from pix4d_splat_workflow import available_splat, seed_cloud_ids

        project = self.host.project
        manifest = project.settings.get(PHOTO_PROJECT_KEY)
        if not manifest or not verified_on_disk(project, manifest):
            return None
        model = available_splat(project, manifest)
        if model is None or not seed_cloud_ids(self.host):
            return None
        frame, _, _, alignment = verification_setup(project, manifest)
        return model["path"], frame, manifest, alignment

    def show_photos(self):
        if self.workspace.candidate is None:
            self.workspace.statusBar().showMessage("Pick a survey point before opening the linked photos.", 4500)
            return
        project = self.host.project
        manifest = project.settings.get(PHOTO_PROJECT_KEY)
        if not manifest or not verified_on_disk(project, manifest):
            self.verify()
            project = self.host.project
            manifest = project.settings.get(PHOTO_PROJECT_KEY)
        if not manifest or not verified_on_disk(project, manifest):
            return
        if self._photo is not None and self._photo_key != manifest["verification"]["vertical"]["key"]:
            self._photo.close()
            self._photo = None
        if self._photo is None:
            records = self._nearby_marks(manifest)
            self._start_marks(self.workspace.candidate, records)
            self._photo = view = _configured_photo_view(self.workspace, project, manifest, records=records)
            self._photo_key = manifest["verification"]["vertical"]["key"]
            view.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            view.finished.connect(lambda _result: self._photo_closed(view))
            view.marksChanged.connect(self._store_marks)
            view.candidateRefined.connect(self._refine_candidate)
        self._photo.show()
        self._photo.set_candidate(self.workspace.candidate)
        self._photo.raise_()
        self._photo.activateWindow()

    def _nearby_marks(self, manifest):
        from geo_io import CoordinateFrame

        frame = CoordinateFrame(self.host.project)
        target = frame.project_to_metric(self.workspace.candidate)
        _, key = verification_keys(self.host.project, manifest)
        for record in reversed(manifest.get("synced_marks", ())):
            positions = (record.get(field) for field in ("anchor", "candidate", "fitted_xyz"))
            if record.get("verification_key") == key and any(
                    np.linalg.norm(frame.project_to_metric(point) - target) < .05 for point in positions if point is not None):
                return record
        return None

    def _start_marks(self, xyz, records):
        self._marks = None
        self._mark_anchor = (records or {}).get("anchor", (records or {}).get("candidate"))
        if self._mark_anchor is None and xyz is not None:
            self._mark_anchor = list(xyz)

    def _photo_closed(self, view):
        if self._photo is view:
            self._photo = None
            self._photo_key = None

    def close(self):
        if self._photo is not None:
            self._photo.close()

    def set_candidate(self, xyz, *, new_point=False):
        if self._photo is not None:
            records = None
            if new_point:
                manifest = self.host.project.settings.get(PHOTO_PROJECT_KEY)
                if not manifest or not verified_on_disk(self.host.project, manifest) or self._photo_key != (
                        manifest["verification"]["vertical"]["key"]):
                    self.close()
                    return
                if xyz is not None:
                    records = self._nearby_marks(manifest)
                self._start_marks(xyz, records)
            self._photo.set_candidate(xyz, new_point=new_point, records=records)

    def _store_marks(self, records):
        manifest = self.host.project.settings.get(PHOTO_PROJECT_KEY)
        if (not manifest or records.get("calibration_id") != manifest["calibration_id"]
                or not verified_on_disk(self.host.project, manifest)):
            return
        point = records.get("candidate")
        if point is None:
            return
        try:
            _, xyz_key = verification_keys(self.host.project, manifest)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            return
        if xyz_key != self._photo_key:
            return
        anchor = self._mark_anchor if self._mark_anchor is not None else point
        snapshot = {**records, "anchor": anchor, "verification_key": xyz_key}
        saved = [item for item in manifest.get("synced_marks", ())
                 if item.get("verification_key") != xyz_key or item.get("anchor", item.get("candidate")) != anchor]
        if records.get("marks"):
            saved.append(snapshot)
        if saved != manifest.get("synced_marks", []):
            self.host.project.settings[PHOTO_PROJECT_KEY] = {**manifest, "synced_marks": saved}
            self.host._changed()
        self._marks = snapshot

    def _refine_candidate(self, xyz):
        if self._marks and self._marks.get("applied") and self._marks.get("fitted_xyz") == list(xyz):
            self.workspace._change_candidate(xyz, {"method": "calibrated PIX4D photo refinement",
                                                   "flight_photo_marks": self._marks})
