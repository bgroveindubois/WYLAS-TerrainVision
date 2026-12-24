"""Review manual survey examples and feedback on automated extraction."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QFileDialog,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QTabWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)


PROFILE_EXTENSION = ".wylaslearn"
PROFILE_FILTER = "WYLAS learning profiles (*.wylaslearn)"


def _table(columns, object_name):
    table = QTableWidget(0, len(columns), objectName=object_name)
    table.setHorizontalHeaderLabels(columns)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(True)
    return table


class FeatureLearningDialog(QDialog):
    """Keep profile operations, scanning, and geometry changes with the desktop host."""

    profileChosen = Signal(str)
    profileCreated = Signal(str)
    captureChanged = Signal(bool)
    automatedCaptureChanged = Signal(bool)
    sensorChanged = Signal(str)
    importRequested = Signal(str)
    exportRequested = Signal(str)
    scanRequested = Signal()
    previewRequested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("featureLearningDialog")
        self.setWindowTitle("Feature Learning")
        self.setModal(False)
        self.resize(860, 520)
        self._profile = ""
        self._sensor = ""
        self._scanning = False
        self._suggestions = ()

        root = QVBoxLayout(self)
        profile_row = QHBoxLayout()
        profile_label = QLabel("Firm profile")
        self.profile = QLineEdit(objectName="learningProfilePath")
        self.profile.setReadOnly(True)
        self.profile.setPlaceholderText("Choose a local .wylaslearn profile")
        profile_label.setBuddy(self.profile)
        profile_row.addWidget(profile_label)
        profile_row.addWidget(self.profile, 1)
        self.open_button = QPushButton("Open…", objectName="learningOpenProfile")
        self.open_button.setToolTip("Open an existing firm learning profile.")
        self.open_button.clicked.connect(self._open_profile)
        profile_row.addWidget(self.open_button)
        self.create_button = QPushButton("New…", objectName="learningCreateProfile")
        self.create_button.setToolTip("Create a separate learning profile for your firm.")
        self.create_button.clicked.connect(self._create_profile)
        profile_row.addWidget(self.create_button)
        root.addLayout(profile_row)

        sensor_row = QHBoxLayout()
        sensor_label = QLabel("Sensor for unnamed sources")
        self.sensor = QLineEdit(objectName="learningSensorLabel")
        self.sensor.setPlaceholderText("Use project sensor")
        self.sensor.setToolTip("Used when the source has no drone or sensor name. A name assigned at import takes priority.")
        self.sensor.editingFinished.connect(self._commit_sensor)
        sensor_label.setBuddy(self.sensor)
        sensor_row.addWidget(sensor_label)
        sensor_row.addWidget(self.sensor, 1)
        root.addLayout(sensor_row)

        self.tabs = QTabWidget()
        manual_page = QWidget()
        manual_layout = QVBoxLayout(manual_page)
        self.capture = QCheckBox("Collect examples from manual TOPO LAS shots", objectName="learningCaptureShots")
        self.capture.setToolTip("Project Save adds the accepted manual shots to the selected profile.")
        self.capture.toggled.connect(self.captureChanged.emit)
        manual_layout.addWidget(self.capture)

        actions = QHBoxLayout()
        self.counts = QLabel(objectName="learningExampleCounts")
        actions.addWidget(self.counts, 1)
        self.scan_button = QPushButton("Suggest features in current TOPO cube", objectName="learningScanCube")
        self.scan_button.clicked.connect(self.scanRequested.emit)
        actions.addWidget(self.scan_button)
        manual_layout.addLayout(actions)

        self.manual_tabs = QTabWidget()
        examples_page = QWidget()
        examples_layout = QVBoxLayout(examples_page)
        self.examples = _table(("Sensor", "Code", "Layer", "Saved", "Usable"), "learningExamples")
        examples_layout.addWidget(self.examples)
        self.manual_tabs.addTab(examples_page, "Examples")
        suggestions_page = QWidget()
        suggestions_layout = QVBoxLayout(suggestions_page)
        self.suggestions = _table(("Code", "Layer", "Similarity", "Easting", "Northing", "Elevation", "Examples"),
                                  "learningSuggestions")
        self.suggestions.horizontalHeaderItem(2).setToolTip("Geometric similarity to saved training examples.")
        self.suggestions.horizontalHeaderItem(6).setToolTip("Eligible training examples for this feature code and layer.")
        self.suggestions.itemSelectionChanged.connect(self._update_actions)
        self.suggestions.cellDoubleClicked.connect(lambda *_: self._preview_selection())
        suggestions_layout.addWidget(self.suggestions)
        self.preview_button = QPushButton("Preview selected in TOPO", objectName="learningPreviewSuggestion")
        self.preview_button.setToolTip("Move the TOPO candidate to the suggestion for manual review and recording.")
        self.preview_button.clicked.connect(self._preview_selection)
        suggestions_layout.addWidget(self.preview_button, alignment=Qt.AlignmentFlag.AlignRight)
        self._suggestions_tab = self.manual_tabs.addTab(suggestions_page, "Suggestions")
        manual_layout.addWidget(self.manual_tabs, 1)
        self._manual_tab = self.tabs.addTab(manual_page, "Manual Virtual Survey Training")

        automated_page = QWidget()
        automated_layout = QVBoxLayout(automated_page)
        self.automated_capture = QCheckBox("Collect reviews and corrections of extracted features", objectName="learningCaptureAutomated")
        self.automated_capture.setToolTip("Project Save adds automated feature reviews and corrections to the selected profile.")
        self.automated_capture.toggled.connect(self.automatedCaptureChanged.emit)
        automated_layout.addWidget(self.automated_capture)
        automated_hint = QLabel("Review extracted features with Accept or Reject. Corrections to extracted features in TOPO or CAD also count here. Save the project to keep your feedback.")
        automated_hint.setWordWrap(True)
        automated_layout.addWidget(automated_hint)
        self.automated_counts = QLabel(objectName="learningAutomatedCounts")
        automated_layout.addWidget(self.automated_counts)
        self.automated_examples = _table(("Workflow", "Sensor", "Feature", "Layer", "Accepted", "Rejected", "Corrected"),
                                         "learningAutomatedExamples")
        automated_layout.addWidget(self.automated_examples, 1)
        self.tabs.addTab(automated_page, "Automated Training")
        root.addWidget(self.tabs, 1)

        backup_actions = QHBoxLayout()
        self.profile_size = QLabel(objectName="learningProfileSize")
        backup_actions.addWidget(self.profile_size, 1)
        self.import_button = QPushButton("Import examples…", objectName="learningImportExamples")
        self.import_button.setToolTip("Merge both training tracks from another profile or a backup into the active profile.")
        self.import_button.clicked.connect(self._import_examples)
        backup_actions.addWidget(self.import_button)
        self.export_button = QPushButton("Export backup…", objectName="learningExportBackup")
        self.export_button.setToolTip("Save a portable copy of both training tracks in the active profile.")
        self.export_button.clicked.connect(self._export_backup)
        backup_actions.addWidget(self.export_button)
        root.addLayout(backup_actions)

        bottom = QHBoxLayout()
        self.status = QLabel(objectName="learningStatus")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        bottom.addWidget(close)
        root.addLayout(bottom)
        for button in (self.open_button, self.create_button, self.import_button, self.export_button,
                       self.scan_button, self.preview_button, close):
            button.setAutoDefault(False)
        self.set_profile_state(None, False, ())
        self.set_automated_state(False, ())
        self.set_message("Choose a firm profile and opt in to collect examples on project Save.")

    def set_profile_state(self, path, capture_enabled, summaries, pending_count=0, *, sensor="", size_bytes=0):
        """Show profile counts and any manual shots waiting for project Save."""
        selected = str(path) if path else ""
        if (selected, sensor) != (self._profile, self._sensor):
            self.set_suggestions(())
        profile_changed = selected != self._profile
        self._profile, self._sensor = selected, sensor
        if profile_changed:
            self.set_automated_state(False, ())
        self.profile.setText(self._profile)
        self.profile.setToolTip(self._profile)
        with QSignalBlocker(self.capture), QSignalBlocker(self.sensor):
            self.capture.setChecked(bool(self._profile and capture_enabled))
            self.sensor.setText(sensor)

        summaries = list(summaries)
        self.examples.setRowCount(len(summaries))
        for row, item in enumerate(summaries):
            for column, key in enumerate(("sensor", "code", "layer", "total", "usable")):
                self._set_cell(self.examples, row, column, item[key])
        total = sum(item["total"] for item in summaries)
        usable = sum(item["usable"] for item in summaries)
        counts = [f"{total:,} saved examples", f"{usable:,} usable"]
        if pending_count:
            counts.append(f"{pending_count:,} pending project save")
        self.counts.setText(" · ".join(counts))
        size = f"{size_bytes / 1024:,.0f} KiB" if size_bytes < 1024 ** 2 else f"{size_bytes / 1024 ** 2:,.1f} MiB"
        self.profile_size.setText(f"Profile size · {size}" if self._profile and size_bytes else "")
        self._update_actions()

    def set_automated_state(self, enabled, summaries):
        """Show saved extraction reviews and the independent collection switch."""
        with QSignalBlocker(self.automated_capture):
            self.automated_capture.setChecked(bool(self._profile and enabled))
        summaries = list(summaries) if self._profile else []
        self.automated_examples.setRowCount(len(summaries))
        for row, item in enumerate(summaries):
            for column, key in enumerate(("workflow", "sensor", "kind", "layer", "accepted", "rejected", "corrected")):
                self._set_cell(self.automated_examples, row, column, item[key])
        total = sum(item["total"] for item in summaries)
        accepted = sum(item["accepted"] for item in summaries)
        rejected = sum(item["rejected"] for item in summaries)
        corrected = sum(item["corrected"] for item in summaries)
        self.automated_counts.setText(f"{total:,} saved examples · {accepted:,} accepted · {rejected:,} rejected · {corrected:,} corrected")
        self._update_actions()

    def set_scan_state(self, active):
        self._scanning = bool(active)
        if self._scanning:
            self.set_suggestions(())
            self.set_message("Searching the active TOPO cube for learned features…")
        self._update_actions()

    def set_suggestions(self, rows):
        """Display ranked rows and wait for explicit TOPO preview approval."""
        self._suggestions = tuple(rows)
        self.suggestions.clearSelection()
        self.suggestions.setRowCount(len(self._suggestions))
        for row, item in enumerate(self._suggestions):
            values = (item["code"], item["layer"], f"{item['score']:.0%}",
                      *(f"{value:,.4f}" for value in item["xyz"]), item["examples"])
            for column, value in enumerate(values):
                self._set_cell(self.suggestions, row, column, value)
        if self._suggestions:
            self.tabs.setCurrentIndex(self._manual_tab)
            self.manual_tabs.setCurrentIndex(self._suggestions_tab)
        self._update_actions()

    def set_message(self, message):
        self.status.setText(message)

    @staticmethod
    def _set_cell(table, row, column, value):
        item = QTableWidgetItem()
        item.setData(Qt.ItemDataRole.DisplayRole, value)
        table.setItem(row, column, item)

    def _update_actions(self):
        ready = bool(self._profile and not self._scanning)
        self.open_button.setEnabled(not self._scanning)
        self.create_button.setEnabled(not self._scanning)
        self.import_button.setEnabled(ready)
        self.export_button.setEnabled(ready)
        self.capture.setEnabled(ready)
        self.automated_capture.setEnabled(ready)
        self.sensor.setEnabled(ready)
        self.scan_button.setEnabled(ready)
        self.preview_button.setEnabled(ready and bool(self.suggestions.selectedItems()))

    def _preview_selection(self):
        selected = self.suggestions.selectedItems()
        if self.preview_button.isEnabled() and selected:
            self.previewRequested.emit(self._suggestions[selected[0].row()])

    def _commit_sensor(self):
        sensor = self.sensor.text().strip()
        if self._profile and sensor != self._sensor:
            self._sensor = sensor
            self.set_suggestions(())
            self.sensor.setText(sensor)
            self.sensorChanged.emit(sensor)

    def _open_profile(self):
        path = self._choose_source("Open firm learning profile")
        if path:
            self.profileChosen.emit(path)

    def _import_examples(self):
        path = self._choose_source("Import examples into the current profile")
        if path:
            self.importRequested.emit(path)

    def _choose_source(self, title):
        folder = str(Path(self._profile).parent) if self._profile else ""
        path, _ = QFileDialog.getOpenFileName(self, title, folder, PROFILE_FILTER)
        return path

    def _create_profile(self):
        folder = Path(self._profile).parent if self._profile else Path.home()
        path = self._choose_destination("Create firm learning profile", folder / ("Firm features" + PROFILE_EXTENSION))
        if path:
            self.profileCreated.emit(path)

    def _export_backup(self):
        source = Path(self._profile)
        suggested = source.with_name(f"{source.stem} - backup{PROFILE_EXTENSION}")
        path = self._choose_destination("Export firm learning profile backup", suggested)
        if path:
            self.exportRequested.emit(path)

    def _choose_destination(self, title, suggested):
        path, _ = QFileDialog.getSaveFileName(self, title, str(suggested), PROFILE_FILTER)
        if path and not path.lower().endswith(PROFILE_EXTENSION):
            path += PROFILE_EXTENSION
        return path
