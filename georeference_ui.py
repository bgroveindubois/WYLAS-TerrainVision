"""Qt controls for collecting and reviewing survey control pairs."""

from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from math import isfinite
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from dialogs import UNIT_SUFFIX, action_buttons, choice, dialog, number
from geo_io import CoordinateFrame
from project_data import UNITS


_PAIR_USES = {"Include": "include", "Exclude": "exclude", "Checkpoint": "holdout"}
_METHODS = {"Automatic shift and yaw": "rigid", "XYZ shift only": "translation",
            "Experimental local correction": "local"}


def _xyz(value):
    values = tuple(float(coordinate) for coordinate in value)
    if len(values) != 3 or not all(isfinite(coordinate) for coordinate in values):
        raise ValueError("Survey points require finite easting, northing, and elevation.")
    return values


def _coordinates_text(value):
    return "   ".join(f"{axis} {coordinate:,.4f}" for axis, coordinate in zip("ENZ", value)) if value else "—"


def control_point_name(control):
    label = str(control.get("label", control.get("number", "Control")))
    height = "Ellipsoid h" if control.get("height_reference") == "ellipsoid" else "Z"
    words = [label, f"{height} {control['xyz'][2]:,.4f}"]
    if control.get("description"):
        words.append(control["description"])
    if control.get("use") == "holdout":
        words.append("Checkpoint")
    return " · ".join(words)


def _caption(text=""):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class GeoreferenceDialog(QDialog):
    """Collect project-coordinate control pairs without taking focus away from map tools."""

    importRequested = Signal(str)
    pickControlRequested = Signal()
    pickCloudRequested = Signal()
    cancelPickRequested = Signal()
    pairsChanged = Signal()
    targetsChanged = Signal()
    optionsChanged = Signal()
    solveRequested = Signal()
    acceptRequested = Signal()
    historyRequested = Signal()

    def __init__(self, project, parent=None):
        super().__init__(parent, objectName="georeferenceControl")
        self.setWindowTitle("Georeference from ground control")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.resize(920, 720)
        self.project = project
        frame = CoordinateFrame(project)
        self.xy_unit = UNIT_SUFFIX[frame.horizontal_unit]
        self.z_unit = UNIT_SUFFIX[frame.vertical_unit]
        self._controls = []
        self._pairs = []
        self._pending_control = None
        self._pending_cloud = None
        self._report = None
        self._busy = False

        root = QVBoxLayout(self)
        root.addWidget(self._setup_panel(UNITS["foot"] / frame.horizontal_factor))
        self.tabs = QTabWidget()
        self.tabs.addTab(self._pair_panel(), "Control pairs")
        self.tabs.addTab(self._report_panel(), "Fit report")
        root.addWidget(self.tabs, stretch=1)
        self.status = _caption()
        self.status.setObjectName("georeferenceStatus")
        root.addWidget(self.status)
        footer = QHBoxLayout()
        self.history = QPushButton("History…", objectName="georeferenceHistory")
        self.history.clicked.connect(self.historyRequested)
        footer.addWidget(self.history)
        footer.addStretch()
        self.preview = QPushButton("Finish and preview fit", objectName="georeferencePreview")
        self.preview.clicked.connect(self._preview)
        footer.addWidget(self.preview)
        self.apply_fit = QPushButton("Apply correction", objectName="georeferenceApply")
        self.apply_fit.clicked.connect(self.acceptRequested)
        footer.addWidget(self.apply_fit)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        root.addLayout(footer)
        self._update_controls()

    def _setup_panel(self, foot_in_project):
        panel = QGroupBox("Data and fit")
        form = QFormLayout(panel)
        self.clouds = QComboBox(objectName="georeferenceCloudTarget")
        self.imagery = QComboBox(objectName="georeferenceImageryTarget")
        self.imagery.setToolTip("Optionally apply the same horizontal correction to the selected georeferenced imagery.")
        self.imagery.addItem("None", ())
        self.method = choice(_METHODS, "rigid")
        self.method.setObjectName("georeferenceMethod")
        self.scale = QCheckBox("Unlock uniform scale", objectName="georeferenceScale")
        self.scale.setToolTip("Only enable scale when the source requires a scale correction.")
        self.threshold = number(.2 * foot_in_project, .000001, 1e6, 6)
        self.threshold.setObjectName("georeferenceThreshold")
        self.threshold.setSuffix(f" {self.xy_unit}")
        self.threshold.setToolTip("Automatic fit starts with an XYZ shift and only considers yaw when residuals exceed this threshold.")
        self.block_size = number(5 * foot_in_project, .000001, 1e7, 6)
        self.block_size.setObjectName("georeferenceBlockSize")
        self.block_size.setSuffix(f" {self.xy_unit}")
        self.overlap = number(25, 0, 95, 1)
        self.overlap.setObjectName("georeferenceBlockOverlap")
        self.overlap.setSuffix("%")
        self.method_note = _caption()
        form.addRow("Point cloud", self.clouds)
        form.addRow("Linked imagery", self.imagery)
        fit = QHBoxLayout()
        fit.addWidget(self.method, stretch=1)
        fit.addWidget(self.scale)
        form.addRow("Fit method", fit)
        distances = QHBoxLayout()
        for text, widget in (("Residual threshold", self.threshold), ("Local block width", self.block_size),
                             ("Block overlap", self.overlap)):
            label = QLabel(text)
            label.setBuddy(widget)
            distances.addWidget(label)
            distances.addWidget(widget)
        distances.addStretch()
        form.addRow(distances)
        form.addRow(self.method_note)
        for widget in (self.clouds, self.imagery):
            widget.currentIndexChanged.connect(self._targets_changed)
        self.method.currentIndexChanged.connect(self._options_changed)
        self.scale.toggled.connect(self._options_changed)
        for widget in (self.threshold, self.block_size, self.overlap):
            widget.valueChanged.connect(self._options_changed)
        return panel

    def _pair_panel(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QGroupBox("Collect a control pair")
        form = QFormLayout(controls)
        self.control_source = QComboBox(objectName="georeferenceControlPoint")
        self.control_source.addItem("Choose a point", -1)
        self.control_source.currentIndexChanged.connect(self._select_control)
        self.import_control = QPushButton("Import control points…", objectName="georeferenceImportControl")
        self.import_control.clicked.connect(self._import_control)
        self.pick_control = QPushButton("Pick GCP on map", objectName="georeferencePickControl")
        self.pick_control.clicked.connect(self.pickControlRequested)
        choose_control = QHBoxLayout()
        choose_control.addWidget(self.control_source, stretch=1)
        choose_control.addWidget(self.import_control)
        choose_control.addWidget(self.pick_control)
        form.addRow("Survey control", choose_control)
        self.control_coordinates = _caption("—")
        self.cloud_coordinates = _caption("—")
        self.pick_cloud = QPushButton("Match in TOPO…", objectName="georeferencePickCloud")
        self.pick_cloud.clicked.connect(self.pickCloudRequested)
        form.addRow("Control coordinates", self.control_coordinates)
        choose_cloud = QHBoxLayout()
        choose_cloud.addWidget(self.cloud_coordinates, stretch=1)
        choose_cloud.addWidget(self.pick_cloud)
        form.addRow("Cloud coordinates", choose_cloud)
        form.addRow(_caption("Pick a survey control first. Check its matching cloud location in the TOPO views, then record the pair."))
        actions = QHBoxLayout()
        actions.addStretch()
        self.clear_pick = QPushButton("Clear pending pick", objectName="georeferenceClearPending")
        self.clear_pick.clicked.connect(self._cancel_pick)
        actions.addWidget(self.clear_pick)
        self.continue_pair = QPushButton("Record and continue", objectName="georeferenceRecordPair")
        self.continue_pair.clicked.connect(self._record_pending)
        actions.addWidget(self.continue_pair)
        form.addRow(actions)
        layout.addWidget(controls)

        self.table = QTableWidget(0, 8, objectName="georeferenceResidualTable")
        self.table.setHorizontalHeaderLabels(["Point", "Use", f"ΔE ({self.xy_unit})", f"ΔN ({self.xy_unit})",
                                              f"ΔZ ({self.z_unit})", f"XY error ({self.xy_unit})", "Survey control", "Cloud match"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._update_pair_actions)
        self.table.cellDoubleClicked.connect(lambda _row, _column: self._edit_pair())
        layout.addWidget(self.table, stretch=1)
        table_actions = QHBoxLayout()
        table_actions.addStretch()
        self.edit_pair = QPushButton("Edit selected pair…", objectName="georeferenceEditPair")
        self.edit_pair.clicked.connect(self._edit_pair)
        table_actions.addWidget(self.edit_pair)
        self.remove_pair = QPushButton("Remove selected pair", objectName="georeferenceRemovePair")
        self.remove_pair.clicked.connect(self._remove_pair)
        table_actions.addWidget(self.remove_pair)
        layout.addLayout(table_actions)
        return tab

    def _report_panel(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.report_text = QPlainTextEdit(objectName="georeferenceFitReport")
        self.report_text.setReadOnly(True)
        self.report_text.setPlaceholderText("Preview the fit to see the proposed correction and checkpoint statistics.")
        layout.addWidget(self.report_text)
        return tab

    @staticmethod
    def _target_ids(value):
        return (value,) if isinstance(value, str) else tuple(value or ())

    def set_targets(self, clouds, imagery, selected_cloud=None, selected_imagery=None):
        """Load named cloud and imagery groups from the current project."""
        previous = self.selection()
        for widget, entries, selected, prior in ((self.clouds, clouds, selected_cloud, previous[0]),
                                                  (self.imagery, imagery, selected_imagery, previous[1])):
            wanted = self._target_ids(prior if selected is None else selected)
            with QSignalBlocker(widget):
                widget.clear()
                if widget is self.imagery:
                    widget.addItem("None", ())
                for label, members in entries:
                    ids = self._target_ids(members)
                    if ids:
                        widget.addItem(label, ids)
                index = next((i for i in range(widget.count()) if widget.itemData(i) == wanted), 0)
                widget.setCurrentIndex(index)
        if previous != self.selection():
            self.set_report(None)
        self._update_controls()

    def selection(self):
        return tuple(list(widget.currentData() or ()) for widget in (self.clouds, self.imagery))

    def options(self):
        method = self.method.currentData()
        return {"method": method, "allow_scale": self.scale.isChecked() and method != "translation",
                "threshold": self.threshold.value(), "block_size": self.block_size.value(),
                "overlap": self.overlap.value() / 100}

    def set_options(self, values):
        with ExitStack() as stack:
            for widget in (self.method, self.scale, self.threshold, self.block_size, self.overlap):
                stack.enter_context(QSignalBlocker(widget))
            index = self.method.findData(values.get("method"))
            if index >= 0:
                self.method.setCurrentIndex(index)
            self.scale.setChecked(bool(values.get("allow_scale", self.scale.isChecked())))
            self.threshold.setValue(float(values.get("threshold", self.threshold.value())))
            self.block_size.setValue(float(values.get("block_size", self.block_size.value())))
            self.overlap.setValue(float(values.get("overlap", self.overlap.value() / 100)) * 100)
        self.set_report(None)

    def _targets_changed(self, _index):
        self.set_report(None)
        self.targetsChanged.emit()

    def _options_changed(self, _value):
        self.set_report(None)
        self.optionsChanged.emit()

    def set_controls(self, controls):
        """Populate the surveyed control list (ID, label, XYZ, and optional description/use)."""
        self._controls = [dict(value, xyz=_xyz(value["xyz"])) for value in controls]
        with QSignalBlocker(self.control_source):
            self.control_source.clear()
            self.control_source.addItem("Choose a point", -1)
            for index, value in enumerate(self._controls):
                self.control_source.addItem(control_point_name(value), index)
            self._highlight_pending_control()
        self._update_controls()

    def _select_control(self, _index):
        row = self.control_source.currentData()
        if row is None or row < 0:
            self._clear_pending()
            return
        point = self._controls[row]
        self.set_pending_control(point["xyz"], control_id=point.get("id", point.get("control_id", "")),
                                 label=point.get("label", point.get("number", "Control")),
                                 description=point.get("description", ""), use=point.get("use", "include"),
                                 height_reference=point.get("height_reference"))

    def _highlight_pending_control(self):
        point_id = (self._pending_control or {}).get("control_id")
        choice_index = next((i + 1 for i, value in enumerate(self._controls)
                             if value.get("id", value.get("control_id", "")) == point_id), 0)
        with QSignalBlocker(self.control_source):
            self.control_source.setCurrentIndex(choice_index)

    def set_pending_control(self, xyz, *, control_id, label, description="", use="include", height_reference=None):
        point = {"control_id": control_id, "label": str(label), "description": description,
                 "control_xyz": _xyz(xyz), "use": use}
        if height_reference:
            point["height_reference"] = height_reference
        if self._pending_control != point:
            self._pending_cloud = None
        self._pending_control = point
        self._highlight_pending_control()
        self._update_controls()

    def set_pending_cloud(self, xyz, dataset_id="", *, provenance=None):
        self._pending_cloud = {"cloud_xyz": _xyz(xyz), "dataset_id": dataset_id, "provenance": dict(provenance or {})}
        self._update_controls()

    def pending_control(self):
        return deepcopy(self._pending_control)

    def pending_cloud(self):
        return deepcopy(self._pending_cloud)

    def _clear_pending(self):
        self._pending_control = self._pending_cloud = None
        self._highlight_pending_control()
        self._update_controls()

    def _cancel_pick(self):
        self._clear_pending()
        self.cancelPickRequested.emit()

    def pairs(self):
        return deepcopy(self._pairs)

    def set_pairs(self, pairs):
        self._pairs = [dict(deepcopy(row), control_xyz=_xyz(row["control_xyz"]), cloud_xyz=_xyz(row["cloud_xyz"]))
                       for row in pairs]
        self._rebuild_table()
        self.set_report(None)

    def _record_pending(self):
        if self._pending_control is None or self._pending_cloud is None:
            return
        self._pairs.append(dict(self._pending_control, **self._pending_cloud, id=uuid4().hex))
        self._clear_pending()
        self._pairs_changed()

    def _pairs_changed(self):
        self._rebuild_table()
        self.set_report(None)
        self.pairsChanged.emit()

    def _rebuild_table(self):
        self.table.clearContents()
        self.table.setRowCount(len(self._pairs))
        for index, pair in enumerate(self._pairs):
            name = str(pair["label"])
            if pair.get("height_reference") == "ellipsoid":
                name += " · Ellipsoid"
            label = QTableWidgetItem(name)
            if pair.get("description"):
                label.setToolTip(str(pair["description"]))
            self.table.setItem(index, 0, label)
            status = choice(_PAIR_USES, pair.get("use", "include"))
            status.setAccessibleName(f"Use for {pair['label']}")
            status.currentIndexChanged.connect(lambda _, row=index, widget=status: self._set_use(row, widget.currentData()))
            self.table.setCellWidget(index, 1, status)
            for column, field in ((6, "control_xyz"), (7, "cloud_xyz")):
                text = _coordinates_text(pair[field])
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(index, column, item)

    def _set_use(self, index, use):
        self._pairs[index]["use"] = use
        self.set_report(None)
        self.pairsChanged.emit()

    def _edit_pair(self):
        index = self.table.currentRow()
        if not 0 <= index < len(self._pairs):
            return
        pair = self._pairs[index]
        box, layout = dialog(self, "Edit control pair", 485, 355)
        form = QFormLayout()
        layout.addLayout(form)
        label = QLineEdit(pair["label"])
        description = QLineEdit(pair.get("description", ""))
        use = choice(_PAIR_USES, pair.get("use", "include"))
        form.addRow("Point number or name", label)
        form.addRow("Description", description)
        form.addRow("Use", use)
        fields = {}
        for key, title in (("control_xyz", "Survey control"), ("cloud_xyz", "Cloud match")):
            row = QHBoxLayout()
            fields[key] = []
            for value, axis, unit in zip(pair[key], "ENZ", (self.xy_unit, self.xy_unit, self.z_unit)):
                control = number(value, -1e12, 1e12, 6)
                control.setAccessibleName(f"{title} {axis}")
                control.setPrefix(f"{axis} ")
                control.setSuffix(f" {unit}")
                row.addWidget(control)
                fields[key].append(control)
            form.addRow(title, row)
        action_buttons(box, layout)
        if box.exec() == QDialog.DialogCode.Accepted:
            pair.update(label=label.text().strip() or pair["label"], description=description.text().strip(), use=use.currentData())
            pair.update({key: tuple(widget.value() for widget in row) for key, row in fields.items()})
            self._pairs_changed()
            self.table.selectRow(index)

    def _remove_pair(self):
        index = self.table.currentRow()
        if 0 <= index < len(self._pairs):
            del self._pairs[index]
            self._pairs_changed()
            if self._pairs:
                self.table.selectRow(min(index, len(self._pairs) - 1))

    def _preview(self):
        self._record_pending()
        self.solveRequested.emit()

    def set_report(self, report, *, select=False):
        """Set a fit preview and update residual columns using report rows keyed by pair ID."""
        self._report = report
        self.report_text.setPlainText(str(report.get("summary", "")) if report else "")
        raw = (report.get("residuals") or ()) if report else ()
        residuals = raw if isinstance(raw, Mapping) else {row.get("pair_id", row.get("id")): row for row in raw}
        for index, pair in enumerate(self._pairs):
            row = residuals.get(pair["id"], {})
            components = row.get("delta", row.get("residual_xyz"))
            values = (row.get("east"), row.get("north"), row.get("vertical"), row.get("horizontal"))
            if components is not None and len(components) == 3:
                values = (*components, values[3])
            for column, value in enumerate(values, 2):
                self.table.setItem(index, column, QTableWidgetItem(f"{value:,.4f}" if value is not None else "—"))
        if select and report:
            self.tabs.setCurrentIndex(1)
        self._update_controls()

    def set_status(self, text):
        self.status.setText(str(text))

    def set_busy(self, busy):
        self._busy = busy
        self._update_controls()

    def _update_pair_actions(self):
        selected = 0 <= self.table.currentRow() < len(self._pairs)
        self.edit_pair.setEnabled(selected and not self._busy)
        self.remove_pair.setEnabled(selected and not self._busy)

    def _update_controls(self):
        method = self.method.currentData()
        self.scale.setEnabled(method != "translation" and not self._busy)
        self.threshold.setEnabled(method != "translation" and not self._busy)
        for widget in (self.block_size, self.overlap):
            widget.setEnabled(method == "local" and not self._busy)
        notes = {"rigid": "Starts with an XYZ shift. Above the threshold it can also fit yaw about the vertical axis.",
                 "translation": "Applies a uniform easting, northing, and elevation shift.",
                 "local": "Experimental control-based deformation with overlapping blocks. It uses matched control pairs to estimate local shifts."}
        self.method_note.setText(notes[method])
        for widget in (self.clouds, self.imagery, self.method, self.import_control, self.table):
            widget.setEnabled(not self._busy)
        pending_control, pending_cloud = self._pending_control or {}, self._pending_cloud or {}
        self.control_coordinates.setText(_coordinates_text(pending_control.get("control_xyz")))
        self.cloud_coordinates.setText(_coordinates_text(pending_cloud.get("cloud_xyz")))
        self.control_source.setEnabled(bool(self._controls) and not self._busy)
        self.pick_control.setEnabled(bool(self._controls) and not self._busy)
        self.pick_cloud.setEnabled(bool(pending_control and self.selection()[0]) and not self._busy)
        self.clear_pick.setEnabled(not self._busy)
        complete = bool(pending_control and pending_cloud)
        self.continue_pair.setEnabled(complete and not self._busy)
        include = [pair for pair in self._pairs if pair.get("use") == "include"]
        ready = bool(include or (complete and pending_control.get("use") == "include"))
        self.preview.setEnabled(ready and bool(self.selection()[0]) and not self._busy)
        self.apply_fit.setEnabled(bool(self._report and self._report.get("can_accept", self._report.get("accepted", True)))
                                  and not self._busy)
        self._update_pair_actions()

    def _import_control(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import survey control", str(self.project.path.parent) if self.project.path else "",
                                              "PNEZD survey points (*.csv *.txt *.pnzd *.pnezd);;All files (*.*)")
        if path:
            self.importRequested.emit(path)
