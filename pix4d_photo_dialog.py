"""Project tools for matching photos to optimized PIX4Dmapper cameras."""

from math import isclose
from pathlib import Path

from pyproj import CRS
from pyproj.exceptions import ProjError
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from geo_io import CoordinateFrame, _axis_unit
from pix4d_alignment import normalize_photo_adjustment
from pix4d_photo import (
    PHOTO_COORDINATE_MODES, PHOTO_HEIGHT_MODES, PHOTO_PROJECT_KEY, build_photo_manifest, camera_horizontal_factor,
    camera_point_to_project, enable_photo_alignment, photo_alignment_active, photo_counts, photo_placement_basis,
    project_point_to_camera,
)
from project_data import UNITS
from survey_geoid import GeoidTransform


_LINEAR_UNITS = {"meter": "Metres", "foot": "International feet", "us_survey_foot": "US survey feet"}
_UNIT_LABELS = {"meter": "m", "foot": "ft", "us_survey_foot": "ftUS"}
_CALIBRATION_FILTER = ("PIX4D calibration and project files (*_calibrated_camera_parameters.txt *.p4d report.xml);;"
                       "PIX4D optimized camera exports (*_calibrated_camera_parameters.txt);;"
                       "PIX4D project (*.p4d);;PIX4D report (report.xml)")


class Pix4DPhotoDialog(QDialog):
    def __init__(self, parent, project, *, folder=""):
        super().__init__(parent, objectName="pix4dPhotoDialog")
        self.setWindowTitle("Match PIX4D flight photos")
        self.resize(880, 650)
        self.project = project
        self.folder = folder or (str(project.path.parent) if project.path else "")
        self.manifest = project.settings.get(PHOTO_PROJECT_KEY)
        self.result_manifest = self.manifest
        self._camera_crs = None
        self._project_xy_factor = None

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.calibration = QLineEdit(objectName="pix4dCalibration")
        self.calibration.setPlaceholderText("PIX4D project folder, params folder, or calibration file")
        self.flights = QLineEdit(objectName="pix4dFlights")
        self.flights.setPlaceholderText("Folder containing the original full-resolution flight photos")
        form.addRow("PIX4D calibration source", self._path_field(self.calibration, ("File…", self._choose_calibration),
                                                                ("Folder…", self._choose_calibration_folder)))
        calibration_guide = QLabel(
            "In your PIX4D output folder, look in <b>1_initial/params</b> for "
            "<code>*_calibrated_camera_parameters.txt</code>. Keep <code>*_offset.xyz</code> and <code>*_wkt.prj</code> "
            "with the same project name beside it. WYLAS can also locate these files from the project <code>.p4d</code> "
            "or from <code>1_initial/report/report.xml</code> while the nearby <code>params</code> folder is intact. "
            "To generate the files in PIX4Dmapper, enable <b>Camera Internals and Externals, AAT, BBA</b> under "
            "<b>1. Initial Processing → Calibration → Export</b>.",
            objectName="pix4dCalibrationGuide")
        calibration_guide.setTextFormat(Qt.TextFormat.RichText)
        calibration_guide.setWordWrap(True)
        form.addRow("", calibration_guide)
        form.addRow("Raw flights folder", self._path_field(self.flights, ("Folder…", self._choose_flights)))
        flights_guide = QLabel(
            "Choose the folder above the flight subfolders, for example <code>001_RawSensorData/000_RawDrone</code>. "
            "WYLAS searches subfolders and checks the original image names and dimensions.", objectName="pix4dFlightsGuide")
        flights_guide.setTextFormat(Qt.TextFormat.RichText)
        flights_guide.setWordWrap(True)
        form.addRow("", flights_guide)
        layout.addLayout(form)

        scan_row = QHBoxLayout()
        self.scan = QPushButton("Match photos", objectName="pix4dMatch")
        self.scan.clicked.connect(self._match)
        self.scan_parent = QPushButton("Search suggested parent", objectName="pix4dSearchParent")
        self.scan_parent.clicked.connect(self._match_parent)
        self.scan_parent.hide()
        self.search = QLineEdit(placeholderText="Search name or status")
        self.search.textChanged.connect(self._filter)
        scan_row.addWidget(self.scan)
        scan_row.addWidget(self.scan_parent)
        scan_row.addWidget(self.search, 1)
        layout.addLayout(scan_row)
        self.summary = QLabel(objectName="pix4dPhotoSummary")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 3, objectName="pix4dPhotoTable")
        self.table.setHorizontalHeaderLabels(["Calibrated image", "Status", "Path in raw flights"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table, 1)

        vertical = QFormLayout()
        self.coordinate_mode = QComboBox(objectName="pix4dCoordinateMode")
        for key, label in PHOTO_COORDINATE_MODES.items():
            self.coordinate_mode.addItem(label, key)
        self.coordinate_mode.setToolTip("Use the calibrated CRS for its XY grid and datum. Choose project coordinates only "
                                       "if TBC assigned the project grid and kept the original numeric eastings and northings.")
        self.xy_unit = QComboBox(objectName="pix4dHorizontalUnit")
        self.xy_unit.addItem("Auto · from calibrated WKT or project", "auto")
        self.z_unit = QComboBox(objectName="pix4dElevationUnit")
        for key, name in _LINEAR_UNITS.items():
            self.xy_unit.addItem(name, key)
            self.z_unit.addItem(name, key)
        self.xy_unit.setToolTip("Use an override when the camera XY numbers are in a different unit. Auto uses the "
                                "calibrated WKT unit or the project unit in same-coordinate mode.")
        self.z_unit.setToolTip("The unit used for Z in the optimized PIX4D export, usually the same unit as the PIX4D XY grid.")
        self.height_mode = QComboBox(objectName="pix4dHeightAlignment")
        self.height_mode.addItem("Choose how the PIX4D and WYLAS heights relate", "")
        for key, label in PHOTO_HEIGHT_MODES.items():
            self.height_mode.addItem(label, key)
        vertical.addRow("Camera coordinates", self.coordinate_mode)
        vertical.addRow("PIX4D horizontal unit", self.xy_unit)
        vertical.addRow("PIX4D elevation unit", self.z_unit)
        vertical.addRow("Height alignment", self.height_mode)
        layout.addLayout(vertical)

        self.units_note = QLabel(objectName="pix4dUnitsGuide")
        self.units_note.setWordWrap(True)
        layout.addWidget(self.units_note)
        self.height_note = QLabel(objectName="pix4dHeightGuide")
        self.height_note.setWordWrap(True)
        layout.addWidget(self.height_note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.apply = buttons.addButton("Use in project", QDialogButtonBox.ButtonRole.AcceptRole)
        self.clear = buttons.addButton("Clear from project", QDialogButtonBox.ButtonRole.DestructiveRole)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.clear.clicked.connect(self._clear)
        layout.addWidget(buttons)
        if self.manifest:
            self.calibration.setText(self.manifest["camera_export"])
            self.flights.setText(self.manifest["flights_root"])
        self._populate()
        self.calibration.textChanged.connect(self._input_path_changed)
        self.flights.textChanged.connect(self._input_path_changed)
        self.coordinate_mode.currentIndexChanged.connect(self._height_choice_changed)
        self.height_mode.currentIndexChanged.connect(self._height_choice_changed)
        self.xy_unit.currentIndexChanged.connect(self._height_choice_changed)
        self.z_unit.currentIndexChanged.connect(self._height_choice_changed)

    def _path_field(self, edit, *actions):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        for label, choose in actions:
            browse = QPushButton(label)
            browse.clicked.connect(choose)
            layout.addWidget(browse)
        return widget

    def _choose_calibration(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose the PIX4D project, report, or optimized calibration file", self.calibration.text() or self.folder,
            _CALIBRATION_FILTER)
        if path:
            self.calibration.setText(path)

    def _choose_calibration_folder(self):
        previous = Path(self.calibration.text()) if self.calibration.text() else None
        if previous and previous.is_file():
            previous = previous.parent
        path = QFileDialog.getExistingDirectory(self, "Choose the PIX4D project output or params folder",
                                               str(previous) if previous else self.folder)
        if path:
            self.calibration.setText(path)

    def _choose_flights(self):
        path = QFileDialog.getExistingDirectory(self, "Choose the raw drone flights folder", self.flights.text() or self.folder)
        if path:
            self.flights.setText(path)

    def _current(self):
        return bool(self.manifest and self.calibration.text() == self.manifest["camera_export"]
                    and self.flights.text() == self.manifest["flights_root"])

    def _refresh_actions(self):
        current = self._current()
        matched = photo_counts(self.manifest)["matched"] if current else 0
        self.apply.setEnabled(bool(matched))
        self.height_mode.setEnabled(bool(matched))
        self.xy_unit.setEnabled(bool(matched))
        self.z_unit.setEnabled(bool(matched))
        self.coordinate_mode.setEnabled(bool(matched))
        self.clear.setVisible(PHOTO_PROJECT_KEY in self.project.settings)
        self.scan.setEnabled(bool(self.calibration.text().strip() and self.flights.text().strip()))
        suggested = (self.manifest or {}).get("match_diagnostics", {}).get("suggested_parent")
        self.scan_parent.setVisible(bool(suggested and current))
        self.scan_parent.setToolTip(suggested or "")

    def _input_path_changed(self, *_):
        self._refresh_actions()
        if self.manifest and not self._current():
            self.summary.setText("Match photos to review the selected calibration source and flights folder.")
            self.units_note.clear()

    def _match(self):
        current = self._current()
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            manifest = build_photo_manifest(self.calibration.text().strip(), self.flights.text().strip())
        except (OSError, RuntimeError, ValueError) as error:
            self.summary.setText(str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        if self.manifest and all(manifest[key] == self.manifest.get(key) for key in ("calibration_id", "flights_root")):
            previous_paths = [row["path"] for row in self.manifest["images"]]
            same_matches = previous_paths == [row["path"] for row in manifest["images"]]
            carry = ("height_setup", "placement", "placement_method", "reference_sources")
            if same_matches:
                carry += ("alignment", "verification", "synced_marks")
            for key in carry:
                if key in self.manifest:
                    manifest[key] = self.manifest[key]
            if current:
                manifest["height_setup"] = self._height_setup()
        else:
            from pix4d_verification import reusable_flight_setup, verification_setup

            if saved := reusable_flight_setup(self.project, manifest):
                manifest["height_setup"] = saved["height_setup"]
                basis = verification_setup(self.project, manifest)[2]
                manifest["placement"] = {**saved["placement"], "basis": basis}
                if saved.get("placement_method"):
                    manifest["placement_method"] = saved["placement_method"]
                manifest["reused_calibration"] = True
        self.manifest = manifest
        self.calibration.setText(manifest["camera_export"])
        self.flights.setText(manifest["flights_root"])
        self._populate()

    def _match_parent(self):
        if suggested := (self.manifest or {}).get("match_diagnostics", {}).get("suggested_parent"):
            self.flights.setText(suggested)
            self._match()

    def _populate(self):
        if not self.manifest:
            self._refresh_actions()
            self.units_note.clear()
            self._describe_height_choice()
            return
        counts = photo_counts(self.manifest)
        rows = self.manifest["images"]
        outside = sum(bool(row.get("outside_selected")) for row in rows)
        unreadable = sum(bool(row.get("unreadable")) for row in rows)
        missing = counts["missing"] - outside - unreadable
        diagnostics = self.manifest.get("match_diagnostics", {})
        scan_note = ""
        if diagnostics:
            scan_note = f"\nScanned {diagnostics['folders']:,} folders and found {diagnostics['photo_files']:,} supported image files."
            if diagnostics["skipped_folders"]:
                scan_note += f" Skipped {diagnostics['skipped_folders']:,} unreadable folders."
        if self.manifest.get("reused_calibration"):
            scan_note += "\nLoaded reusable placement settings from the flight folder. Confirm them in this project."
        others = (f"    {outside:,} outside selected folder" if outside else "") + (
            f"    {unreadable:,} unreadable" if unreadable else "")
        source = self._camera_crs = CRS.from_wkt(self.manifest["crs"])
        source_unit = _LINEAR_UNITS.get(_axis_unit(source), "See PIX4D projection")
        try:
            frame = CoordinateFrame(self.project)
            target = frame.project_crs.name if frame.project_crs else "No project CRS assigned"
            project_info = (f"WYLAS project · {target} · {_LINEAR_UNITS.get(frame.horizontal_unit, frame.horizontal_unit)} XY"
                            f" / {_LINEAR_UNITS.get(frame.vertical_unit, frame.vertical_unit)} Z")
        except (TypeError, ValueError, ProjError):
            frame = None
            project_info = "Check the WYLAS project coordinate settings."
        self._project_xy_factor = frame.horizontal_factor if frame else None
        self.summary.setText(f"{counts['matched']:,} of {counts['calibrated']:,} matched    "
                             f"{missing:,} missing    {counts['ambiguous']:,} ambiguous    "
                             f"{counts['wrong_size']:,} wrong dimensions{others}\n"
                             f"PIX4D output · {source.name} · {source_unit} XY\n{project_info}{scan_note}")
        self.table.setRowCount(len(rows))
        for number, row in enumerate(rows):
            if row["path"]:
                status, path = "Matched", row["path"]
            elif row["candidates"]:
                status, path = "Ambiguous", "\n".join(row["candidates"])
            elif row.get("outside_selected"):
                status, path = "Outside selected folder", "\n".join(row["outside_selected"])
            elif row.get("unreadable"):
                status, path = "Unreadable", row.get("match_note", "")
            else:
                status, path = ("Wrong dimensions" if row.get("wrong_size") else "Missing"), row.get("match_note", "")
            for column, text in enumerate((row["name"], status, path)):
                item = QTableWidgetItem(text)
                item.setToolTip("\n".join(dict.fromkeys(part for part in (text, row.get("match_note", "")) if part)))
                self.table.setItem(number, column, item)
        setup = _saved_setup(self.manifest)
        xy_unit = setup.get("xy_unit", "auto")
        unit = setup.get("z_unit") or _axis_unit(source)
        coordinates = setup["coordinate_mode"]
        mode = setup["height_mode"] if setup["height_mode"] is not None else self._suggest_height_mode(frame)
        with (QSignalBlocker(self.xy_unit), QSignalBlocker(self.z_unit), QSignalBlocker(self.height_mode),
              QSignalBlocker(self.coordinate_mode)):
            self.xy_unit.setCurrentIndex(max(0, self.xy_unit.findData(xy_unit)))
            self.z_unit.setCurrentIndex(max(0, self.z_unit.findData(unit)))
            self.height_mode.setCurrentIndex(max(0, self.height_mode.findData(mode)))
            self.coordinate_mode.setCurrentIndex(max(0, self.coordinate_mode.findData(coordinates)))
        self._refresh_actions()
        self._describe_unit_choice()
        self._describe_height_choice()
        self._filter(self.search.text())

    def _suggest_height_mode(self, frame):
        evidence = self.manifest.get("height_evidence") or {}
        if (frame is None or "nad83(2011)" not in str(evidence.get("input_horizontal_crs", "")).casefold()
                or str(evidence.get("output_vertical_reference", "")).casefold() != "constshift"
                or evidence.get("output_geoid_shift") != 0):
            return ""
        try:
            GeoidTransform.validate_crs(frame.project_crs)
        except (ValueError, ProjError):
            return ""
        return "geoid18"

    def _height_choice_changed(self, *_):
        self._refresh_actions()
        self._describe_unit_choice()
        self._describe_height_choice()

    def _describe_unit_choice(self):
        if not self._current() or self._camera_crs is None:
            self.units_note.clear()
            return
        detected = _LINEAR_UNITS.get(_axis_unit(self._camera_crs), self._camera_crs.axis_info[0].unit_name)
        try:
            factor = camera_horizontal_factor(self.manifest, self._height_setup(),
                                              project_horizontal_factor=self._project_xy_factor)
            effective = next((label for key, label in _LINEAR_UNITS.items()
                              if isclose(factor, UNITS[key], rel_tol=1e-10)), f"{factor:.12g} m per unit")
        except ValueError:
            effective = "Set the WYLAS project XY units"
        self.units_note.setText(f"PIX4D WKT detects {detected} XY · Using {effective} XY and {self.z_unit.currentText()} Z")

    def _describe_height_choice(self):
        mode = self.height_mode.currentData()
        if mode == "geoid18":
            message = ("For a cloud converted in TBC with GEOID18, WYLAS uses the bundled CONUS grid to lift NAVD88 picks "
                       "to NAD83(2011) ellipsoid height, then projects them into the calibrated camera frame.")
        elif mode == "same":
            message = ("Use this when the PIX4D cameras and the active WYLAS survey data share a height datum. "
                       "WYLAS converts between the selected elevation units.")
        else:
            message = ("Choose GEOID18 for a PIX4D NAD83(2011) ellipsoid export paired with a TBC GEOID18 NAVD88 cloud, "
                       "or choose the same height datum when both already share the same vertical reference.")
        evidence = (self.manifest or {}).get("height_evidence") or {}
        if (str(evidence.get("output_vertical_reference", "")).casefold() == "constshift"
                and evidence.get("output_geoid_shift") == 0):
            message += " The PIX4D report records a zero vertical shift. Check the original height reference during placement."
        elif evidence.get("output_geoid_shift") not in (None, 0, ""):
            message += " The PIX4D report records a vertical shift. Check which elevations the camera export represents."
        if self.coordinate_mode.currentData() == "project":
            message += (" Use this XY mode when TBC assigned the project grid to the PIX4D coordinates. "
                        "Auto treats those numbers as project units.")
        self.height_note.setText(message)

    def _filter(self, search):
        term = search.strip().casefold()
        for idx in range(self.table.rowCount()):
            self.table.setRowHidden(idx, all(term not in self.table.item(idx, column).text().casefold()
                                             for column in range(self.table.columnCount())))

    def _height_setup(self):
        setup = {"height_mode": self.height_mode.currentData(), "z_unit": self.z_unit.currentData(),
                 "coordinate_mode": self.coordinate_mode.currentData()}
        if self.xy_unit.currentData() != "auto":
            setup["xy_unit"] = self.xy_unit.currentData()
        return setup

    def _accept(self):
        if not self._current():
            return
        manifest = {**self.manifest, "height_setup": self._height_setup()}
        if alignment := manifest.get("alignment"):
            try:
                same_setup = manifest["height_setup"] == _saved_setup({"alignment": alignment})
                active = same_setup and photo_alignment_active(manifest, self.project, CoordinateFrame(self.project))
            except (TypeError, ValueError, ProjError):
                active = False
            if not active:
                manifest.pop("alignment")
        self.result_manifest = manifest
        self.accept()

    def _clear(self):
        self.result_manifest = None
        self.accept()


def _saved_setup(manifest):
    alignment = manifest.get("alignment") or {}
    stored = manifest.get("height_setup") or alignment
    setup = {"height_mode": stored.get("height_mode", "same" if alignment else None),
             "coordinate_mode": stored.get("coordinate_mode") or "calibrated", "z_unit": stored.get("z_unit")}
    if (xy_unit := stored.get("xy_unit")) in UNITS:
        setup["xy_unit"] = xy_unit
    return setup


def _placement_inputs(project, manifest):
    if not manifest or not photo_counts(manifest)["matched"]:
        raise ValueError("Match the original flight photos before opening their placement.")
    frame = CoordinateFrame(project)
    setup = _saved_setup(manifest)
    if not setup["height_mode"] or not setup["z_unit"]:
        raise ValueError("Choose the PIX4D elevation unit and height alignment in Match photos before placing the flight.")
    prefit = enable_photo_alignment(manifest, frame, project=project, **setup)["alignment"]
    basis = photo_placement_basis(manifest, frame, project, setup)
    placement = manifest.get("placement") or {}
    alignment = manifest.get("alignment") or {}
    if placement.get("basis") != basis:
        adjustment = alignment.get("site_adjustment")
        if (not placement and adjustment and setup == _saved_setup({"alignment": alignment})
                and photo_alignment_active(manifest, project, frame)):
            placement = {"basis": basis, "adjustment": adjustment}
        else:
            placement = {}
    return frame, setup, basis, placement, prefit


def _with_placement(manifest, settings, basis, previous):
    result = {**manifest, "placement": {**settings, "basis": basis}}
    if (basis != previous.get("basis") or normalize_photo_adjustment(settings.get("adjustment"))
            != normalize_photo_adjustment(previous.get("adjustment"))):
        result.pop("alignment", None)
    return result


def edit_photo_placement(host, manifest, *, parent=None):
    """Stage an advanced site placement independently of the matching dialog."""
    from pix4d_alignment_dialog import PhotoAlignmentDialog
    from pix4d_target_pick import begin_photo_target_pick

    parent = parent or host
    try:
        frame, setup, basis, initial, prefit = _placement_inputs(host.project, manifest)
        camera_xy_factor = camera_horizontal_factor(manifest, prefit, project_horizontal_factor=frame.horizontal_factor)
    except (KeyError, OSError, TypeError, ValueError, ProjError) as error:
        QMessageBox.warning(parent, "Camera placement", str(error))
        return None
    picker = (lambda accept, cancel: begin_photo_target_pick(host, dialog, accept, cancel)) if hasattr(host, "viewer") else None
    pick_horizontal = (lambda accept, cancel: begin_photo_target_pick(
        host, dialog, accept, cancel, require_z=False)) if picker is not None else None
    dialog = PhotoAlignmentDialog(
        parent, manifest, units=(_UNIT_LABELS[frame.horizontal_unit], _UNIT_LABELS[frame.vertical_unit]),
        grid_ground=host.project.settings.get("grid_ground"), initial=initial, project_frame=frame,
        camera_to_project=lambda native: camera_point_to_project(native, frame, manifest, prefit),
        project_to_camera=lambda xyz, adjustment: project_point_to_camera(
            xyz, frame, manifest, {**prefit, "site_adjustment": adjustment}),
        pick_target=picker,
        pick_horizontal_target=pick_horizontal,
        camera_xy_factor=camera_xy_factor, camera_z_factor=UNITS[setup["z_unit"]], project_xy_factor=frame.horizontal_factor,
        project_z_factor=frame.vertical_factor,
    )
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return _with_placement(manifest, dialog.result_settings, basis, initial)
    return None


def edit_ortho_placement(host, manifest, *, parent=None):
    """Stage an E/N translation from before and after ortho georeferencing."""
    from pix4d_ortho_dialog import OrthoShiftDialog

    parent = parent or host
    try:
        frame, _, basis, initial, _ = _placement_inputs(host.project, manifest)
    except (KeyError, OSError, TypeError, ValueError, ProjError) as error:
        QMessageBox.warning(parent, "Compare ortho placement", str(error))
        return None
    dialog = OrthoShiftDialog(parent, frame, _UNIT_LABELS[frame.horizontal_unit], initial.get("horizontal_fit"))
    if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_data is None:
        return None
    proof = dialog.result_data
    previous = normalize_photo_adjustment(initial.get("adjustment"))
    adjustment = normalize_photo_adjustment({"factor": 1., "origin": proof["origin"],
                                             "shift": [*proof["shift"], previous["shift"][2]]})
    settings = {**initial, "adjustment": adjustment, "horizontal_fit": proof}
    if adjustment != previous:
        settings.pop("vertical_fit", None)
    return _with_placement(manifest, settings, basis, initial)


def open_photo_placement(host, *, parent=None):
    if host.thread is not None or host._saving:
        return False
    previous = host.project.settings.get(PHOTO_PROJECT_KEY)
    manifest = edit_photo_placement(host, previous, parent=parent)
    if manifest is None or manifest == previous:
        return False
    host.project.settings[PHOTO_PROJECT_KEY] = manifest
    host.project.add_history("Edit PIX4D site placement", site_adjustment=manifest["placement"]["adjustment"],
                             site_check_count=len(manifest["placement"].get("checks", ())))
    host._changed()
    return True


def open_photo_setup(host, *, placement=False, parent=None):
    if placement:
        return open_photo_placement(host, parent=parent)
    if host.thread is not None or host._saving:
        return False
    dialog = Pix4DPhotoDialog(parent or host, host.project, folder=host._project_folder())
    if not dialog.exec():
        return False
    manifest = dialog.result_manifest
    if manifest == host.project.settings.get(PHOTO_PROJECT_KEY):
        return False
    if manifest is None:
        host.project.settings.pop(PHOTO_PROJECT_KEY, None)
        host.project.add_history("Clear PIX4D photo setup")
    else:
        host.project.settings[PHOTO_PROJECT_KEY] = manifest
        setup = manifest["height_setup"]
        host.project.add_history("Match PIX4D flight photos", **photo_counts(manifest),
                                 height_mode=setup["height_mode"] or "unselected", pix4d_elevation_unit=setup["z_unit"],
                                 camera_coordinate_mode=setup["coordinate_mode"],
                                 pix4d_horizontal_unit=setup.get("xy_unit", "auto"))
    host._changed()
    return True
