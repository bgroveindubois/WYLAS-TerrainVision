"""Browse and edit the shared survey reference without changing firm code mappings."""

from html import escape
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QSplitter,
                               QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

from survey_feature_illustrations import sketch_icon, sketch_pixmap
from survey_feature_library import (export_reference_edits, import_reference_edits, load_feature_library,
                                    load_library_settings, write_library_settings)


def _list_section(title, items):
    entries = "".join(f"<li>{escape(item)}</li>" for item in items)
    return f"<h3>{escape(title)}</h3><ul>{entries}</ul>"


def _feature_details(feature):
    references = "".join(f'<li><a href="{escape(source.url, quote=True)}">{escape(source.title)}</a></li>'
                         for source in feature.sources)
    return (f"<p>{escape(feature.description)}</p>"
            + _list_section("Capture when visible", feature.attributes)
            + _list_section("Check in the field or records", feature.field_checks)
            + f"<h3>Orientation and shot position</h3><p>{escape(feature.orientation)}</p>"
            + f"<h3>Reference sources</h3><ul>{references}</ul>")


class SurveyFeatureBrowser(QDialog):
    """Search common above-ground assets, with optional canonical mapping selection."""

    featureChosen = Signal(str)
    libraryChanged = Signal()

    def __init__(self, prefs, selected_id=None, parent=None, *, allow_choose=False):
        super().__init__(parent, objectName="surveyFeatureBrowser")
        self.setWindowTitle("Survey feature reference")
        self.resize(1090, 690)
        self.prefs = prefs
        self.features = load_feature_library(load_library_settings(prefs))
        self.selected_id = None
        self._icons = {}
        self._selection_role = Qt.ItemDataRole.UserRole

        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.search = QLineEdit(objectName="surveyFeatureSearch")
        self.search.setPlaceholderText("Search features, aliases, or tags")
        self.search.setAccessibleName("Search survey reference")
        self.search.setClearButtonEnabled(True)
        filters.addWidget(self.search, 2)
        self.category = QComboBox(objectName="surveyFeatureCategory")
        self.category.setAccessibleName("Utility or feature type")
        self.category.addItems(["All utilities and site features", *sorted({item.category for item in self.features.values()})])
        filters.addWidget(self.category, 1)
        self.group = QComboBox(objectName="surveyFeatureGroup")
        self.group.setAccessibleName("Feature group")
        filters.addWidget(self.group, 1)
        self.geometry = QComboBox(objectName="surveyFeatureGeometry")
        self.geometry.setAccessibleName("Geometry type")
        for label, value in (("All geometry", ""), ("Points", "point"), ("Lines", "line"), ("Areas", "area")):
            self.geometry.addItem(label, value)
        filters.addWidget(self.geometry)
        layout.addLayout(filters)

        body = QSplitter(Qt.Orientation.Horizontal)
        self.results = QListWidget(objectName="surveyFeatureResults")
        self.results.setAccessibleName("Matching survey features")
        self.results.setIconSize(QSize(76, 53))
        self.results.setMinimumWidth(225)
        self.results.setAlternatingRowColors(True)
        body.addWidget(self.results)

        detail = QWidget()
        details = QVBoxLayout(detail)
        details.setContentsMargins(8, 0, 0, 0)
        self.name = QLabel()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        font = self.name.font()
        font.setPointSize(font.pointSize() + 6)
        font.setBold(True)
        self.name.setFont(font)
        details.addWidget(self.name)
        self.short = QLabel()
        self.short.setTextFormat(Qt.TextFormat.PlainText)
        self.short.setWordWrap(True)
        details.addWidget(self.short)
        views = QHBoxLayout()
        self.views = {}
        for view in ("top", "left", "front"):
            panel = QVBoxLayout()
            label = QLabel(view.title(), alignment=Qt.AlignmentFlag.AlignCenter)
            image = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, objectName=f"surveyReference{view.title()}")
            image.setAccessibleName(f"{view.title()} schematic")
            panel.addWidget(label)
            panel.addWidget(image)
            views.addLayout(panel, 1)
            self.views[view] = image
        details.addLayout(views)
        self.details = QTextBrowser(objectName="surveyFeatureDetails")
        self.details.setOpenExternalLinks(True)
        details.addWidget(self.details, 1)
        body.addWidget(detail)
        body.setStretchFactor(1, 1)
        body.setSizes([290, 766])
        layout.addWidget(body, 1)

        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        actions.rejected.connect(self.reject)
        self.edit = QPushButton("Edit shared reference…")
        self.edit.clicked.connect(self._edit_reference)
        actions.addButton(self.edit, QDialogButtonBox.ButtonRole.ActionRole)
        self.restore = QPushButton("Restore this feature")
        self.restore.clicked.connect(self._restore_reference)
        actions.addButton(self.restore, QDialogButtonBox.ButtonRole.ActionRole)
        transfer = QPushButton("Shared edits")
        transfer_menu = QMenu(transfer)
        transfer_menu.addAction("Export shared edits…", self._export_edits)
        transfer_menu.addAction("Import shared edits…", self._import_edits)
        transfer_menu.addAction("Reset all shared edits…", self._reset_edits)
        transfer.setMenu(transfer_menu)
        actions.addButton(transfer, QDialogButtonBox.ButtonRole.ActionRole)
        self.choose = None
        if allow_choose:
            self.choose = QPushButton("Use this feature")
            self.choose.clicked.connect(self._choose)
            self.results.itemDoubleClicked.connect(self._choose)
            actions.addButton(self.choose, QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(actions)

        self.search.textChanged.connect(self._refresh_list)
        self.category.currentIndexChanged.connect(self._change_category)
        self.group.currentIndexChanged.connect(self._refresh_list)
        self.geometry.currentIndexChanged.connect(self._refresh_list)
        self.results.currentItemChanged.connect(self._show_feature)
        self._change_category()
        if selected_id:
            self.select_feature(selected_id)

    def select_feature(self, feature_id):
        """Reveal a known feature regardless of existing search filters."""
        if feature_id not in self.features:
            return False
        with QSignalBlocker(self.search), QSignalBlocker(self.category), QSignalBlocker(self.geometry):
            self.search.clear()
            self.category.setCurrentIndex(0)
            self.geometry.setCurrentIndex(0)
        self._rebuild_groups()
        self._refresh_list(preferred=feature_id)
        return True

    def _rebuild_groups(self):
        category = self.category.currentText() if self.category.currentIndex() > 0 else ""
        groups = {feature.group for feature in self.features.values() if not category or feature.category == category}
        with QSignalBlocker(self.group):
            self.group.clear()
            self.group.addItems(["All groups", *sorted(groups)])

    def _change_category(self, *_):
        self._rebuild_groups()
        self._refresh_list()

    def _refresh_list(self, *_, preferred=None):
        preferred = preferred or self.selected_id
        category = self.category.currentText() if self.category.currentIndex() > 0 else ""
        group = self.group.currentText() if self.group.currentIndex() > 0 else ""
        geometry = self.geometry.currentData()
        candidates = [feature for feature in self.features.values()
                      if (not category or feature.category == category) and (not group or feature.group == group)
                      and (not geometry or feature.geometry == geometry) and feature.matches(self.search.text())]
        selected = None
        with QSignalBlocker(self.results):
            self.results.clear()
            for feature in sorted(candidates, key=lambda item: (item.category, item.group, item.name)):
                icon = self._icons.get(feature.sketch)
                if icon is None:
                    icon = self._icons[feature.sketch] = sketch_icon(feature.sketch)
                row = QListWidgetItem(icon, feature.name)
                row.setData(self._selection_role, feature.id)
                row.setToolTip(f"{feature.category} · {feature.group}\n{feature.short_description}")
                self.results.addItem(row)
                if feature.id == preferred:
                    selected = row
            selected = selected or self.results.item(0)
            self.results.setCurrentItem(selected)
        self._show_feature(selected)

    def _show_feature(self, item, *_):
        self.selected_id = item.data(self._selection_role) if item else None
        feature = self.features.get(self.selected_id)
        self.edit.setEnabled(feature is not None)
        self.restore.setEnabled(self.selected_id in load_library_settings(self.prefs))
        if self.choose is not None:
            self.choose.setEnabled(feature is not None)
        if feature is None:
            self.name.setText("No matching features")
            self.short.clear()
            self.details.clear()
            for image in self.views.values():
                image.clear()
            return
        self.name.setText(feature.name)
        self.short.setText(f"{feature.category} · {feature.group} · {feature.geometry.title()}\n{feature.short_description}")
        for view, image in self.views.items():
            image.setPixmap(sketch_pixmap(feature.sketch, view, 182, 132))
        self.details.setHtml(_feature_details(feature))

    def _choose(self, *_):
        if self.selected_id is not None:
            self.featureChosen.emit(self.selected_id)

    def _edit_reference(self):
        feature = self.features.get(self.selected_id)
        if feature is None:
            return
        dialog = QDialog(self, objectName="surveyReferenceEdit")
        dialog.setWindowTitle(f"Edit shared reference · {feature.name}")
        dialog.resize(530, 330)
        layout = QVBoxLayout(dialog)
        explanation = QLabel("These descriptions and tags appear in every project and firm profile on this computer.")
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QFormLayout()
        short = QLineEdit(feature.short_description, objectName="surveyReferenceShortEdit")
        description = QTextEdit(feature.description, objectName="surveyReferenceDescriptionEdit")
        description.setAcceptRichText(False)
        tags = QLineEdit(", ".join(feature.tags), objectName="surveyReferenceTagEdit")
        form.addRow("Short description", short)
        form.addRow("Reference details", description)
        form.addRow("Tags, separated by commas", tags)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        defaults = load_feature_library()[feature.id]
        fields = {"short_description": short.text().strip() or defaults.short_description,
                  "description": description.toPlainText().strip() or defaults.description,
                  "tags": tuple(dict.fromkeys(tag.strip().casefold() for tag in tags.text().split(",") if tag.strip()))}
        edits = load_library_settings(self.prefs)
        values = {field: value for field, value in fields.items() if value != getattr(defaults, field)}
        if values:
            edits[feature.id] = values
        else:
            edits.pop(feature.id, None)
        self._publish(edits)

    def _restore_reference(self):
        if self.selected_id is None:
            return
        confirmed = QMessageBox.question(self, "Restore shared reference",
                                         "Replace the shared descriptions and tags for this feature with the originals?",
                                         QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                         QMessageBox.StandardButton.Cancel)
        if confirmed == QMessageBox.StandardButton.Yes:
            edits = load_library_settings(self.prefs)
            edits.pop(self.selected_id, None)
            self._publish(edits)

    def _publish(self, edits):
        write_library_settings(self.prefs, edits)
        self.features = load_feature_library(edits)
        self._refresh_list()
        self.libraryChanged.emit()

    def _export_edits(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export shared descriptions and tags", "Survey reference edits.json",
                                              "Shared reference edits (*.json)")
        if path:
            try:
                export_reference_edits(Path(path).with_suffix(".json"), self.prefs)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, self.windowTitle(), str(error))

    def _import_edits(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import shared descriptions and tags", "", "Shared reference edits (*.json)")
        if path:
            try:
                edits = import_reference_edits(path, self.prefs)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, self.windowTitle(), str(error))
                return
            if QMessageBox.question(self, "Import shared edits",
                                    "Apply these descriptions and tags to every firm profile on this computer?") == QMessageBox.StandardButton.Yes:
                self._publish(edits)

    def _reset_edits(self):
        if QMessageBox.question(self, "Restore the shared reference",
                                "Restore the bundled descriptions and tags across all firm profiles on this computer?") == QMessageBox.StandardButton.Yes:
            self._publish({})
