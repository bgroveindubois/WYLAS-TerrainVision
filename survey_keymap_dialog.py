"""Review and save client survey codes and their reference-library assignments."""

from dataclasses import replace
from pathlib import Path
from xml.etree.ElementTree import ParseError

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QMenu, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from survey_keymaps import KeymapStore, default_profile, feature_roles, merge_profiles, read_import_files, suggest_feature


_FILTER = ("Survey code files (*.fxl *.keymap *.wylaskey *.fdb_xdef *.f2f_xdef *.csv *.tsv *.txt *.dxf *.json)")
_DATA = Qt.ItemDataRole.UserRole


class SurveyKeymapDialog(QDialog):
    def __init__(self, parent, profile, prefs, *, folder=""):
        super().__init__(parent, objectName="surveyKeymapDialog")
        from survey_feature_library import load_feature_library, load_library_settings

        self.setWindowTitle("Firm survey codes")
        self.resize(1120, 635)
        self.prefs, self.folder = prefs, folder
        self.store = KeymapStore(prefs)
        self.library = load_feature_library(load_library_settings(prefs))
        self.profile = profile
        self.result_profile = None
        self.reasons = {}
        self.protected = set()
        self._populating = False

        root = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self._button(toolbar, "Import…", self.import_files)
        self._button(toolbar, "AutoMap", self.automap)
        self._button(toolbar, "Map selected…", self._map_selected)
        self._button(toolbar, "Edit codes and Quick buttons…", self._edit_codes)
        self._button(toolbar, "Rename group…", self._rename_group)
        self._button(toolbar, "Export Civil 3D tool…", self._export_lisp)
        root.addLayout(toolbar)

        profiles = QHBoxLayout()
        profiles.addWidget(QLabel("Saved profiles"))
        self.saved = QComboBox(objectName="savedSurveyKeymaps")
        self.saved.activated.connect(self._load_saved)
        profiles.addWidget(self.saved, 1)
        self._button(profiles, "Remove saved profile…", self._delete_saved)
        self._button(profiles, "Reset to WYLAS defaults…", self._reset)
        root.addLayout(profiles)

        self.search = QLineEdit(objectName="surveyKeymapSearch")
        self.search.setPlaceholderText("Search codes, feature names, mappings, or layers")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        root.addWidget(self.search)
        self.table = QTableWidget(0, 8, objectName="surveyKeymapMappings")
        self.table.setHorizontalHeaderLabels(("Code", "Geometry", "Source name", "Layer", "Group", "Reference feature",
                                              "Match evidence", "Personal remark"))
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemDoubleClicked.connect(lambda item: self._map_selected() if item.column() == 5 else None)
        self.table.itemChanged.connect(self._table_changed)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        root.addWidget(self.table, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.save_changes = buttons.addButton("Save remembered changes", QDialogButtonBox.ButtonRole.ActionRole)
        self.save_changes.clicked.connect(self._save_remembered)
        buttons.addButton("Export .wylaskey…", QDialogButtonBox.ButtonRole.ActionRole).clicked.connect(self._export)
        buttons.addButton("Apply to project", QDialogButtonBox.ButtonRole.AcceptRole).clicked.connect(self._apply)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._refresh_saved()
        self._refresh()

    def _button(self, layout, label, handler):
        button = QPushButton(label)
        button.clicked.connect(handler)
        layout.addWidget(button)

    def _refresh_saved(self):
        self.saved.clear()
        self.saved.addItem("Choose a remembered client profile…", None)
        for profile in self.store.profiles():
            self.saved.addItem(profile.name, profile)
            if profile.id == self.profile.id:
                self.saved.setCurrentIndex(self.saved.count() - 1)

    def _load_saved(self, index):
        if profile := self.saved.itemData(index):
            self.profile = profile
            self.reasons.clear()
            self.protected.clear()
            self._refresh()

    def _delete_saved(self):
        if (profile := self.saved.currentData()) and QMessageBox.question(
                self, "Remove saved profile", f"Remove {profile.name} from WYLAS’s saved list?") == QMessageBox.StandardButton.Yes:
            try:
                self.store.remove(profile.id)
                if self.profile.id == profile.id:
                    self.profile = replace(self.profile, id="")
                self._refresh_saved()
            except OSError as error:
                self._error(error)

    def _reset(self):
        if QMessageBox.question(self, "Reset firm codes",
                                "Replace the active setup with the stock WYLAS codes and Quick buttons?") == QMessageBox.StandardButton.Yes:
            self.profile = default_profile()
            self.reasons.clear()
            self.protected.clear()
            self._refresh()
            self._refresh_saved()

    def _refresh(self):
        layout = self.profile.layout
        roles = sorted(feature_roles(self.profile.standards), key=lambda entry: entry[0])
        self._populating = True
        self.table.setRowCount(len(roles))
        for row, (key, definition) in enumerate(roles):
            identity = layout.bindings.get(key)
            feature = self.library.get(identity)
            group = layout.group_for(key, definition, self.library)
            layer = definition.point_style_for_export()[0] if definition.geometry == "point" else definition.layer
            values = (definition.code, definition.geometry.title(), definition.name, layer, layout.group_names.get(group, group),
                      feature.name if feature else "Unmapped",
                      self.reasons.get(key, "Retained" if key in self.protected else "Mapped" if feature else ""),
                      layout.remarks.get(key, ""))
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column not in {4, 7}:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if column == 0:
                    item.setData(_DATA, key)
                if column == 5 and feature:
                    item.setToolTip(feature.short_description)
                self.table.setItem(row, column, item)
        for col in (0, 1, 4, 5, 6):
            self.table.resizeColumnToContents(col)
        self.table.setColumnWidth(2, 185)
        self.table.setColumnWidth(3, 150)
        self._populating = False
        self.save_changes.setEnabled(bool(self.profile.id and self.profile.name))
        self._filter(self.search.text())

    def _filter(self, value):
        query = value.casefold().split()
        for row in range(self.table.rowCount()):
            text = " ".join(self.table.item(row, col).text() for col in range(self.table.columnCount())).casefold()
            self.table.setRowHidden(row, any(word not in text for word in query))

    def _table_changed(self, item):
        if self._populating or item.column() not in {4, 7}:
            return
        key = self.table.item(item.row(), 0).data(_DATA)
        layout = self.profile.layout
        field = "groups" if item.column() == 4 else "remarks"
        updated = {**getattr(layout, field), key: item.text().strip()}
        self.profile = replace(self.profile, layout=replace(layout, **{field: updated}))

    def _selected_key(self):
        return self.table.item(self.table.currentRow(), 0).data(_DATA) if self.table.currentRow() >= 0 else None

    def _table_menu(self, position):
        item = self.table.itemAt(position)
        if item is None:
            return
        self.table.selectRow(item.row())
        key = self._selected_key()
        menu = QMenu(self)
        menu.addAction("Choose reference feature…", self._map_selected)
        clear = menu.addAction("Clear mapping", lambda: self._clear_mapping(key))
        clear.setEnabled(bool(self.profile.layout.bindings.get(key)))
        menu.exec(self.table.viewport().mapToGlobal(position))

    def _clear_mapping(self, key):
        bindings = {**self.profile.layout.bindings, key: ""}
        self.reasons[key] = "Cleared"
        self.profile = replace(self.profile, layout=replace(self.profile.layout, bindings=bindings))
        self._refresh()

    def _map_selected(self):
        from survey_feature_browser import SurveyFeatureBrowser
        from survey_feature_library import load_feature_library, load_library_settings

        key = self._selected_key()
        if key is None:
            self.status.setText("Select a firm field code to map.")
            return
        browser = SurveyFeatureBrowser(self.prefs, self.profile.layout.bindings.get(key), self, allow_choose=True)

        def refresh_library():
            self.library = load_feature_library(load_library_settings(self.prefs))

        def mapped(identity):
            selected = self.library.get(identity)
            if selected is None or (selected.geometry == "point") != key.endswith(":point"):
                QMessageBox.warning(browser, "Feature geometry", "Choose a reference feature with the matching point or figure geometry.")
                return
            bindings = {**self.profile.layout.bindings, key: identity}
            self.profile = replace(self.profile, layout=replace(self.profile.layout, bindings=bindings))
            self.reasons[key] = "Reviewed"
            browser.accept()

        browser.libraryChanged.connect(refresh_library)
        browser.featureChosen.connect(mapped)
        browser.exec()
        self._refresh()

    def _rename_group(self):
        groups = sorted({self.profile.layout.group_for(key, definition, self.library)
                         for key, definition in feature_roles(self.profile.standards)})
        if groups:
            group, ok = QInputDialog.getItem(self, "Rename code group", "Current group", groups, editable=False)
            if ok:
                name, ok = QInputDialog.getText(self, "Rename code group", "Display name", text=self.profile.layout.group_names.get(group, group))
                if ok and name.strip():
                    names = {**self.profile.layout.group_names, group: name.strip()}
                    self.profile = replace(self.profile, layout=replace(self.profile.layout, group_names=names))
                    self._refresh()

    def _edit_codes(self):
        from topo_workspace import _CodeSettings

        editor = _CodeSettings(self, self.profile.standards, allow_rename=True)
        if editor.exec() == QDialog.DialogCode.Accepted:
            def renamed(key):
                code, role = key.rsplit(":", 1)
                return f"{editor.renamed_codes.get(code, code)}:{role}"

            layout = self.profile.layout
            for field in ("bindings", "groups", "remarks"):
                values = getattr(layout, field)
                updates = {renamed(key) if ":" in key else key: value for key, value in values.items()}
                layout = replace(layout, **{field: updates})
            self.profile = replace(self.profile, standards=editor.result_standards, layout=layout)
            self._refresh()

    def import_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Import firm field codes and optional DXF layers", self.folder, _FILTER)
        if not paths:
            return
        choices = ("Retain all current codes", "Retain selected groups", "Clear current field codes")
        choice, accepted = QInputDialog.getItem(self, "Merge firm survey codes", "Existing codes", choices, editable=False)
        if not accepted:
            return
        groups = []
        if choice == choices[1]:
            layout = self.profile.layout
            options = sorted({layout.group_for(key, item, self.library) for key, item in feature_roles(self.profile.standards)})
            picker = QDialog(self)
            picker.setWindowTitle("Retain selected code groups")
            from PySide6.QtWidgets import QListWidget

            panel = QVBoxLayout(picker)
            listing = QListWidget()
            listing.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
            listing.addItems(options)
            panel.addWidget(listing)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(picker.accept)
            buttons.rejected.connect(picker.reject)
            panel.addWidget(buttons)
            if picker.exec() != QDialog.DialogCode.Accepted or not listing.selectedItems():
                return
            groups = [entry.text() for entry in listing.selectedItems()]
        try:
            updated, diagnostics = read_import_files(paths)
            self.protected = {key for key, definition in feature_roles(self.profile.standards)
                              if choice == choices[0] or self.profile.layout.group_for(key, definition, self.library) in groups}
            self.profile = merge_profiles(self.profile, updated, self.library, groups, keep_all=choice == choices[0])
            self.reasons = {key: "Retained" for key in self.protected}
            count = self.automap(update_status=False)
            message = f"{count} mapping suggestions to review. Edit the reference feature to confirm or change it."
            if diagnostics:
                message += "\n" + "\n".join(diagnostics)
            if self.protected:
                message += "\nExisting protected definitions and linework control tokens were retained."
            self.status.setText(message)
        except (OSError, TypeError, ValueError, KeyError, ParseError) as error:
            self._error(error)

    def automap(self, _checked=False, *, update_status=True):
        layout = self.profile.layout
        bindings = dict(layout.bindings)
        hints = layout.native.get("field_attributes", {})
        count = 0
        for key, definition in feature_roles(self.profile.standards):
            if key in self.protected or key in bindings:
                continue
            identity, reason = suggest_feature(definition, self.library, tuple(hints.get(definition.code, ())))
            self.reasons[key] = reason
            if identity:
                bindings[key] = identity
                count += 1
        self.profile = replace(self.profile, layout=replace(layout, bindings=bindings))
        self._refresh()
        if update_status:
            self.status.setText(f"{count} mapping suggestions. Review the feature names before applying.")
        return count

    def _export_lisp(self):
        from civil_keymap import export_wylaskeys_lisp

        path, _ = QFileDialog.getSaveFileName(self, "Export the wylasKeys Civil 3D command",
                                              str(Path(self.folder) / "WYLASKeys.lsp"), "AutoLISP (*.lsp)")
        if path:
            try:
                export_wylaskeys_lisp(Path(path).with_suffix(".lsp"))
                self.status.setText("Load the LSP with APPLOAD in Civil 3D, then run WYLASKEYS.")
            except OSError as error:
                self._error(error)

    def _export(self):
        name, ok = QInputDialog.getText(self, "Save client profile", "Profile name", text=self.profile.name)
        if not ok or not name.strip():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export WYLAS keymap", str(Path(self.folder) / (name + ".wylaskey")),
                                              "WYLAS keymap (*.wylaskey)")
        if path:
            try:
                self.profile = self.store.save(replace(self.profile, name=name.strip()), Path(path).with_suffix(".wylaskey"))
                self._refresh_saved()
                self.status.setText(f"Saved {self.profile.name} in the application and exported a .wylaskey copy.")
            except (OSError, ValueError) as error:
                self._error(error)

    def _apply(self):
        self.result_profile = self.profile
        self.accept()

    def _save_remembered(self):
        try:
            self.profile = self.store.save(self.profile)
            self._refresh_saved()
            self.status.setText(f"Updated the remembered profile {self.profile.name}.")
        except (OSError, ValueError) as error:
            self._error(error)

    def _error(self, error):
        QMessageBox.warning(self, "Firm survey codes", str(error))
