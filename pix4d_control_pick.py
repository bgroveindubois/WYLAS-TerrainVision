"""Select a project-frame survey control for a calibrated PIX4D photo tie."""

import numpy as np
from pyproj import CRS
from pyproj.exceptions import ProjError
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QLabel,
                               QLineEdit, QTableWidget, QTableWidgetItem, QVBoxLayout)

from dialogs import UNIT_SUFFIX
from geo_io import CoordinateFrame, _horizontal
from pix4d_photo import _geoid18
from survey_geoid import GeoidTransform
from survey_store import available_controls


def _fitting_point(point):
    if point.get("use", "include") != "include":
        return False
    try:
        xyz = np.asarray(point["xyz"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return False
    return xyz.shape == (3,) and bool(np.isfinite(xyz).all())


def has_photo_controls(project):
    """Check for imported or designated control before the flight height setup is chosen."""
    return any(_fitting_point(point) for point in available_controls(project))


def _project_height(frame, manifest):
    setup = (manifest or {}).get("height_setup") or (manifest or {}).get("alignment") or {}
    if frame.primary and frame.primary.geoid:
        model = frame.primary.geoid
        return "orthometric", lambda: GeoidTransform(model["model"], model["grid"], frame.project_crs,
                                                         frame.horizontal_factor, frame.vertical_factor)
    if setup.get("height_mode") == "geoid18":
        return "orthometric", lambda: _geoid18(frame)
    crs = frame.project_crs
    if crs is not None:
        if any(part.is_vertical for part in crs.sub_crs_list):
            return "orthometric", None
        if len(crs.axis_info) == 3 and "ellipsoid" in crs.axis_info[-1].name.casefold():
            return "ellipsoid", None
    return "project", None


def _same_ellipsoid(point, frame):
    settings = point.get("import_coordinates") or {}
    if settings.get("coordinate_mode") != "source":
        # These controls were imported in the project grid and its reference frame.
        return True
    try:
        source = _horizontal(CRS.from_user_input(settings["crs"])).geodetic_crs
        target = _horizontal(frame.project_crs).geodetic_crs
        return source.to_2d().equals(target.to_2d(), ignore_axis_order=True)
    except (AttributeError, KeyError, TypeError, ValueError, ProjError):
        return False


def _control_rows(project, frame, manifest):
    height, geoid_factory = _project_height(frame, manifest)
    geoid = None
    for point in available_controls(project):
        if point.get("use") == "holdout":
            yield point, "Independent checkpoint"
        elif not _fitting_point(point):
            yield point, "Unavailable for matching"
        elif point.get("height_reference") == "ellipsoid":
            if not _same_ellipsoid(point, frame):
                yield point, "The imported ellipsoid frame differs from the project frame"
            elif geoid_factory is not None:
                try:
                    if geoid is None:
                        geoid = geoid_factory()
                    xyz = geoid.apply(point["xyz"])[0].tolist()
                except (KeyError, OSError, TypeError, ValueError, ProjError) as error:
                    yield point, str(error)
                else:
                    yield {**point, "xyz": xyz, "height_reference": "orthometric",
                           "input_height_reference": "ellipsoid", "input_height": point["xyz"][2]}, ""
            elif height == "ellipsoid":
                yield point, ""
            else:
                yield point, "Project elevation needed. Set the flight height conversion or import elevation control"
        elif point.get("height_reference") == "orthometric" and height == "ellipsoid":
            yield point, "The project uses ellipsoid heights"
        else:
            yield point, ""


def usable_photo_controls(project, manifest=None):
    """Return fitting controls whose XYZ already use or were converted to the project height frame."""
    frame = CoordinateFrame(project)
    return tuple(point for point, reason in _control_rows(project, frame, manifest) if not reason)


class PhotoControlPicker(QDialog):
    def __init__(self, host, parent, manifest=None):
        super().__init__(parent, objectName="pix4dControlPicker")
        self.host = host
        self.manifest = manifest
        self.target = None
        self.rows = []
        self.setWindowTitle("Match a survey control in photos")
        self.resize(910, 470)

        layout = QVBoxLayout(self)
        self.search = QLineEdit(objectName="pix4dControlSearch")
        self.search.setPlaceholderText("Search by point number or description")
        layout.addWidget(self.search)
        self.table = QTableWidget(0, 6, objectName="pix4dControlTable")
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        action = QDialogButtonBox.ButtonRole
        self.import_button = buttons.addButton("Import survey control…", action.ActionRole)
        self.use_button = buttons.addButton("Use control", action.AcceptRole)
        self.import_button.clicked.connect(self._import_controls)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.search.textChanged.connect(self._filter_rows)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.cellDoubleClicked.connect(lambda _row, _column: self.accept())
        self._populate()

    def _populate(self):
        project = self.host.project
        frame = CoordinateFrame(project)
        xy, z = UNIT_SUFFIX[frame.horizontal_unit], UNIT_SUFFIX[frame.vertical_unit]
        self.rows = list(_control_rows(project, frame, self.manifest))
        self.table.clearSelection()
        self.table.setHorizontalHeaderLabels(("Point", "Description", f"Easting ({xy})", f"Northing ({xy})",
                                              f"Height ({z})", "Height reference"))
        self.table.setRowCount(len(self.rows))
        for row, (point, reason) in enumerate(self.rows):
            reference = {"orthometric": "Orthometric", "ellipsoid": "Ellipsoid h"}.get(
                point.get("height_reference"), "Project elevation")
            if point.get("input_height_reference") == "ellipsoid":
                reference += " · geoid converted"
            if point.get("use") == "holdout":
                reference += " · Checkpoint"
            elif reason:
                reference += " · Unavailable"
            try:
                east, north, elevation = (f"{float(value):,.4f}" for value in point["xyz"])
            except (KeyError, TypeError, ValueError):
                east = north = elevation = "—"
            fields = (str(point["label"]), point.get("description", ""), east, north, elevation, reference)
            for index, text in enumerate(fields):
                item = QTableWidgetItem(text)
                item.setToolTip(reason if reason else point.get("source", ""))
                if index in {2, 3, 4}:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, index, item)
        self.table.resizeColumnsToContents()
        self._filter_rows(self.search.text())

    def _filter_rows(self, text):
        term = text.strip().casefold()
        for index, (point, _) in enumerate(self.rows):
            searchable = f"{point['label']} {point.get('description', '')} {point.get('feature_code', '')}"
            self.table.setRowHidden(index, term not in searchable.casefold())
        self._selection_changed()

    def _selection_changed(self):
        row = self.table.currentRow()
        selected = 0 <= row < len(self.rows) and bool(self.table.selectedItems()) and not self.table.isRowHidden(row)
        reason = self.rows[row][1] if selected else ""
        self.use_button.setEnabled(selected and not reason)
        eligible = sum(not status and not self.table.isRowHidden(index) for index, (_, status) in enumerate(self.rows))
        self.notice.setText(reason or (f"{eligible:,} control points available for matching." if eligible else
                                      "Import survey control with coordinates and heights that match this project."))

    def _import_controls(self):
        if self.host.georeference.import_controls():
            self._populate()

    def accept(self):
        if self.use_button.isEnabled():
            self.target = self.rows[self.table.currentRow()][0]
            super().accept()


def choose_photo_control(host, parent, manifest=None):
    picker = PhotoControlPicker(host, parent, manifest)
    return picker.target if picker.exec() == QDialog.DialogCode.Accepted else None
