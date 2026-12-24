"""Grouped shot-code keypad for the linked TOPO LAS views."""

from math import isfinite

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QMenu, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTabBar, QWidget,
                               QVBoxLayout)

from project_data import DraftAssignment
from survey_numbering import MAX_POINT_NUMBER
from survey_keymaps import KeymapLayout, default_code_group, feature_roles, role_key, suggest_feature
from topo_field_codes import auto_begin_for
from topo_standards import CIVIL_ONLY_CONTROLS, CONTROL_ARGUMENTS, CONTROL_KEYS, EXTRA_CONTROL_KEYS


_GROUPS = ("Quick", "Browse", "Points")
_CONTROL_NAMES = {
    "B": "Begin", "C": "Continue", "E": "End", "CLS": "Close",
    "PC": "Begin curve", "OC": "On curve", "PT": "End curve",
    "H": "Horizontal offset", "V": "Vertical offset", "SO": "Stop offsets",
    "RPN": "Recall point", "CPN": "Connect point", "RECT": "Rectangle",
    "RT": "Right turn", "X": "Extend", "CIR": "Circle",
}
_CONTROL_SETS = (("B", "C", "E", "CLS"), ("PC", "OC", "PT"))


class ShotCodesPopup(QDialog):
    shotRequested = Signal(object, str)
    endFigureRequested = Signal(str)
    pointNumberChanged = Signal(int)
    importRequested = Signal()
    helpRequested = Signal(str)
    favoriteChanged = Signal(str, bool)
    remarkRequested = Signal(str)

    def __init__(self, parent, standards, *, recent_code="", recent_point_only=False):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle("TOPO LAS shot codes")
        self.setObjectName("topoShotCodes")
        self.setStyleSheet("QPushButton[shotControl=true]:checked { background: #32688a; color: white; }")
        self.resize(724, 644)
        self.standards = standards
        self.position = None
        self.active_figures = ()
        self.used_figures = ()
        self.recent_code = recent_code
        self.recent_point_only = bool(recent_point_only)
        self._submitted_code = ""
        self._submitted_point_only = False
        self._suppressed_begin = ""
        self._proposed_point_number = 1
        self._point_number_override = None
        self.allow_multiple = True
        self.page = 0
        self.pending = {}
        self.selected_controls = {}
        self.tiles = []
        self.control_buttons = {}
        self.active_buttons = {}
        self._compact = False
        self._full_size = self.size()
        self.keymap = KeymapLayout()
        self.library = {}
        self.favorites = ()
        self.frequent = ()
        self._category_cache = {}

        root = QVBoxLayout(self)
        heading = QHBoxLayout()
        self.coordinates = QLabel()
        heading.addWidget(self.coordinates, stretch=1)
        self.point_number = QSpinBox(objectName="shotPointNumber")
        self.point_number.setRange(0, MAX_POINT_NUMBER)
        self.point_number.setSpecialValueText("Choose number")
        self.point_number.setValue(1)
        self.point_number.setKeyboardTracking(False)
        self.point_number.setToolTip("Set the number for this shot. Subsequent shots continue from it.")
        self.point_number.valueChanged.connect(self._edit_point_number)
        number_label = QLabel("Point number")
        number_label.setBuddy(self.point_number)
        heading.addWidget(number_label)
        heading.addWidget(self.point_number)
        root.addLayout(heading)

        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._body = QWidget()
        content = QVBoxLayout(self._body)
        content.setContentsMargins(0, 0, 6, 0)
        self._scroll.setWidget(self._body)
        root.addWidget(self._scroll, 1)

        self._palette = QWidget()
        palette = QVBoxLayout(self._palette)
        palette.setContentsMargins(0, 0, 0, 0)
        content.addWidget(self._palette)
        self.group_tabs = QTabBar(objectName="shotCodeGroups")
        self.group_tabs.setExpanding(False)
        for group in _GROUPS:
            self.group_tabs.addTab(group)
        self.group_tabs.currentChanged.connect(self._restart_page)
        palette.addWidget(self.group_tabs)

        tools = QHBoxLayout()
        self.search = QLineEdit(objectName="shotCodeSearch")
        self.search.setPlaceholderText("Search all codes, names, or layers")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._restart_page)
        self.kind = QComboBox(objectName="shotCodeType")
        for name, key in (("All feature types", "all"), ("Point features", "point"), ("Lines and areas", "figure")):
            self.kind.addItem(name, key)
        self.kind.currentIndexChanged.connect(self._restart_page)
        tools.addWidget(self.search, 1)
        tools.addWidget(self.kind)
        palette.addLayout(tools)
        filters = QHBoxLayout()
        self.utility = QComboBox(objectName="shotSurveyUtility")
        self.subgroup = QComboBox(objectName="shotSurveyFeatureGroup")
        self.utility.addItem("All utilities and features", "")
        self.subgroup.addItem("All subgroups", "")
        self.utility.currentIndexChanged.connect(self._populate_subgroups)
        self.subgroup.currentIndexChanged.connect(self._restart_page)
        filters.addWidget(self.utility, 1)
        filters.addWidget(self.subgroup, 1)
        palette.addLayout(filters)

        grid = QGridLayout()
        for index in range(9):
            button = QPushButton()
            button.setObjectName(f"shotCodeSlot{index + 1}")
            button.setMinimumHeight(48)
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked=False, tile=button: self._select(tile.property("code"),
                                                                                   point_only=tile.property("pointCode")))
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            button.customContextMenuRequested.connect(lambda pos, tile=button: self._tile_menu(tile, pos))
            self.tiles.append(button)
            grid.addWidget(button, index // 3, index % 3)
        palette.addLayout(grid)

        pages = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.following = QPushButton("Next")
        self.page_label = QLabel()
        self.previous.clicked.connect(lambda: self._move_page(-1))
        self.following.clicked.connect(lambda: self._move_page(1))
        pages.addStretch(1)
        for widget in (self.previous, self.page_label, self.following):
            pages.addWidget(widget)
        palette.addLayout(pages)

        form = QHBoxLayout()
        self.assignment = QLineEdit(objectName="shotFigureCode")
        self.assignment.setPlaceholderText("Code or figure name")
        self.assignment.textChanged.connect(self._assignment_changed)
        self.point_only = QCheckBox("Standalone point", objectName="shotStandalonePoint")
        self.point_only.setToolTip("Record the point form of this code without starting or continuing a figure.")
        self.point_only.toggled.connect(self._point_role_changed)
        self.new_figure = QPushButton("New figure")
        self.new_figure.clicked.connect(self._next_figure)
        code_label = QLabel("Code")
        code_label.setBuddy(self.assignment)
        form.addWidget(code_label)
        form.addWidget(self.assignment, 1)
        form.addWidget(self.point_only)
        form.addWidget(self.new_figure)
        content.addLayout(form)

        self._details = QWidget()
        details = QVBoxLayout(self._details)
        details.setContentsMargins(0, 0, 0, 0)
        content.addWidget(self._details)

        self._active_panel = QWidget()
        active = QHBoxLayout(self._active_panel)
        active.setContentsMargins(0, 0, 0, 0)
        self.active_label = QLabel("Active figures")
        active.addWidget(self.active_label)
        scroll = QScrollArea(objectName="shotActiveFigures")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedHeight(52)
        figures = QWidget()
        self.active_row = QHBoxLayout(figures)
        self.active_row.setContentsMargins(2, 0, 2, 0)
        self.active_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        scroll.setWidget(figures)
        active.addWidget(scroll, 1)
        content.insertWidget(0, self._active_panel)

        assignments = QHBoxLayout()
        self.queued = QListWidget(objectName="shotQueuedCodes")
        self.queued.setMaximumHeight(68)
        self.queued.setToolTip("Additional codes for this same measured point")
        self.queued.itemSelectionChanged.connect(self._update_actions)
        buttons = QVBoxLayout()
        self.add_code = QPushButton("Add code to shot")
        self.add_code.clicked.connect(self._queue_code)
        self.remove_code = QPushButton("Remove queued code")
        self.remove_code.clicked.connect(self._remove_code)
        buttons.addWidget(self.add_code)
        buttons.addWidget(self.remove_code)
        assignments.addWidget(self.queued, 1)
        assignments.addLayout(buttons)
        details.addLayout(assignments)

        self.description = QLineEdit(objectName="shotDescription")
        self.description.setPlaceholderText("Optional shot description")
        details.addWidget(self.description)
        self.use_as_control = QCheckBox("Use this shot as survey control", objectName="shotUseAsControl")
        self.use_as_control.setToolTip("Makes this measurement available as a reference in Georeference regardless of its feature code.")
        details.addWidget(self.use_as_control)

        self._linework_panel = QWidget()
        controls = QVBoxLayout(self._linework_panel)
        controls.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self._linework_panel)
        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        controls.addWidget(rule)
        controls.addWidget(QLabel("Linework controls"))
        self._control_row(controls, CONTROL_KEYS)
        self._control_row(controls, EXTRA_CONTROL_KEYS[:5])
        self._control_row(controls, EXTRA_CONTROL_KEYS[5:])
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.import_codes = actions.addButton("Import…", QDialogButtonBox.ButtonRole.ActionRole)
        self.import_codes.setObjectName("importShotCodeProfile")
        self.import_codes.clicked.connect(self.importRequested.emit)
        self.help_codes = actions.addButton("Help", QDialogButtonBox.ButtonRole.HelpRole)
        self.help_codes.setObjectName("helpShotCodeReference")
        self.help_codes.clicked.connect(self._help_selected)
        self.expand_palette = actions.addButton("Full code palette", QDialogButtonBox.ButtonRole.ActionRole)
        self.expand_palette.setObjectName("expandShotCodePalette")
        self.expand_palette.clicked.connect(lambda: self.set_compact(False))
        self.expand_palette.hide()
        self.record = actions.addButton("Record shot", QDialogButtonBox.ButtonRole.AcceptRole)
        self.record.setObjectName("recordCodedShot")
        self.record.setDefault(True)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(button is self.record)
        actions.accepted.connect(self._record_shot)
        actions.rejected.connect(self.reject)
        root.addWidget(actions)
        for field in (self.assignment, self.point_number, self.point_number.lineEdit()):
            field.installEventFilter(self)

        self.set_active_figures(())
        self.set_standards(standards)
        self.set_position(None, ("", ""))
        self.reset_selection()

    @property
    def compact(self):
        return self._compact

    def set_compact(self, compact):
        """Use a short record review when the shot has no hidden field edits."""
        compact = bool(compact and not (self.pending or self.selected_controls or self._suppressed_begin
                                       or self.description.text().strip() or self.use_as_control.isChecked()))
        if compact != self._compact:
            self._compact = compact
            if compact:
                self._full_size = self.size()
            self.setWindowTitle("Review survey shot" if compact else "TOPO LAS shot codes")
            for widget in (self.coordinates, self._palette, self._details, self.new_figure, self._linework_panel):
                widget.setVisible(not compact)
            self._active_panel.setVisible(bool(self.active_figures) and not compact)
            self.expand_palette.setVisible(compact)
            self.layout().activate()
            if compact:
                self._body.layout().activate()
                self._scroll.setFixedHeight(self._body.sizeHint().height())
                self.resize(max(375, self.minimumSizeHint().width()), self.sizeHint().height())
            else:
                self._scroll.setMinimumHeight(0)
                self._scroll.setMaximumHeight(16_777_215)
                self.resize(self._full_size)
        return self._compact

    def set_suggested_code(self, code, *, prefer_recent=True):
        """Fill an empty code without replacing an operator's choice or queue."""
        if not self.assignment.text().strip() and not self.pending:
            if prefer_recent and self.recent_code:
                self.set_code(self.recent_code, point_only=self.recent_point_only)
            elif code:
                self.set_code(code)

    def set_code(self, code, *, point_only=None):
        """Apply a code and, when supplied, its explicitly selected geometry."""
        self.assignment.setText(code)
        if point_only is not None:
            self.point_only.setChecked(point_only and self._dual_code() and self.allow_multiple)
        self._update_actions()

    def _control_row(self, parent, keys):
        row = QHBoxLayout()
        for key in keys:
            button = QPushButton()
            button.setObjectName(f"shotControl_{key}")
            button.setProperty("shotControl", True)
            button.setCheckable(True)
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda enabled, name=key: self._toggle_control(name, enabled))
            self.control_buttons[key] = button
            row.addWidget(button, 1)
        parent.addLayout(row)

    def set_standards(self, standards):
        previous = self.standards
        prior_role = self._dual_code(), self._is_figure()
        self.standards = standards
        if prior_role != (self._dual_code(), self._is_figure()):
            self._assignment_changed()
        elif previous.controls != standards.controls:
            self._clear_controls()
        for key, button in self.control_buttons.items():
            self._label_control(key)
        self._category_cache.clear()
        self._populate_utilities()
        self._update_actions()

    def set_keymap(self, layout, library, favorites, frequent):
        changed = layout != self.keymap or library != self.library
        self.keymap, self.library = layout, library
        self.favorites, self.frequent = tuple(favorites), tuple(frequent)
        if changed:
            self._category_cache.clear()
            self._populate_utilities()
        else:
            self._update_tiles()

    def _reference(self, feature):
        key = role_key(feature.code, feature.geometry)
        if key not in self._category_cache:
            binding = self.keymap.binding_key(feature)
            identity = self.keymap.bindings[binding] if binding in self.keymap.bindings else suggest_feature(feature, self.library)[0]
            item = self.library.get(identity)
            category = self.keymap.groups.get(key) or (item.category if item else feature.category or default_code_group(feature))
            self._category_cache[key] = (category, item.group if item else "", item)
        return self._category_cache[key]

    def _populate_utilities(self):
        previous = self.utility.currentData()
        groups = {self._reference(item)[0] for _, item in feature_roles(self.standards)}
        with QSignalBlocker(self.utility):
            self.utility.clear()
            self.utility.addItem("All utilities and features", "")
            for group in sorted(groups):
                self.utility.addItem(self.keymap.group_names.get(group, group), group)
            self.utility.setCurrentIndex(max(0, self.utility.findData(previous)))
        self._populate_subgroups()

    def _populate_subgroups(self, *_):
        previous = self.subgroup.currentData()
        category = self.utility.currentData()
        groups = {group for _, item in feature_roles(self.standards)
                  for parent, group, _ in (self._reference(item),) if group and (not category or category == parent)}
        with QSignalBlocker(self.subgroup):
            self.subgroup.clear()
            self.subgroup.addItem("All subgroups", "")
            for group in sorted(groups):
                self.subgroup.addItem(group, group)
            self.subgroup.setCurrentIndex(max(0, self.subgroup.findData(previous)))
        self._restart_page()

    def _tile_menu(self, tile, position):
        if not (code := tile.property("code")):
            return
        key = role_key(code, "point" if tile.property("pointCode") else "figure")
        menu = QMenu(self)
        pinned = key in self.favorites
        menu.addAction("Unpin project favorite" if pinned else "Pin as project favorite",
                       lambda: self.favoriteChanged.emit(key, not pinned))
        menu.addAction("Open reference guide", lambda: self.helpRequested.emit(key))
        menu.addAction("Personal remark…", lambda: self.remarkRequested.emit(key))
        menu.exec(tile.mapToGlobal(position))

    def _help_selected(self):
        code = self.assignment.text().strip()
        if not code:
            self.helpRequested.emit("")
            return
        self.helpRequested.emit(role_key(code, "figure" if self._is_figure() else "point"))

    def set_active_figures(self, codes, used_codes=()):
        codes = tuple(codes)
        self.used_figures = tuple(used_codes)
        self._active_panel.setVisible(bool(codes) and not self._compact)
        if codes == self.active_figures:
            self._update_actions()
            return
        self.active_figures = codes
        for button in self.active_buttons.values():
            self.active_row.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.active_buttons.clear()
        self.active_label.setText(f"Active figures ({len(self.active_figures)})")
        for code in self.active_figures:
            button = QPushButton(code)
            button.setAutoDefault(False)
            button.setToolTip("Click to continue this figure. Right-click to end it at its last shot.")
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            button.clicked.connect(lambda _checked=False, name=code: self.select_active_figure(name))
            button.customContextMenuRequested.connect(lambda _position, name=code: self.endFigureRequested.emit(name))
            self.active_row.addWidget(button)
            self.active_buttons[code] = button
        self._show_pending()

    def select_active_figure(self, code):
        if code in self.active_figures:
            self._select(code, exact=True, point_only=False)

    def set_position(self, xyz, units):
        self.position = None if xyz is None else tuple(xyz)
        horizontal, vertical = units
        self.coordinates.setText("Select a candidate in TOPO LAS to record a shot." if xyz is None else "   ·   ".join(
            f"{axis} {value:,.3f} {unit}".rstrip()
            for axis, value, unit in zip("ENZ", xyz, (horizontal, horizontal, vertical), strict=True)))
        self._update_actions()

    def set_point_number(self, number):
        """Refresh the proposed number without treating it as an operator override."""
        self._proposed_point_number = number or 0
        self._point_number_override = None
        with QSignalBlocker(self.point_number):
            self.point_number.setValue(self._proposed_point_number)
        self._update_actions()

    def point_number_override(self):
        return self._point_number_override

    def _edit_point_number(self, value):
        self._point_number_override = value if value and value != self._proposed_point_number else None
        self._update_actions()
        if self._point_number_override is not None:
            self.pointNumberChanged.emit(self._point_number_override)

    def set_multiple_codes_allowed(self, allowed):
        self.allow_multiple = bool(allowed)
        self._show_pending()

    def _catalog(self):
        group = self.group_tabs.tabText(self.group_tabs.currentIndex())
        query = self.search.text().strip().casefold()
        kind = "point" if group == "Points" else self.kind.currentData()
        catalog = set(self.standards.catalog_codes())
        quick = group == "Quick" and not query and kind == "all"
        if quick:
            roles = dict(feature_roles(self.standards))
            result = [roles[key] for key in dict.fromkeys((*self.favorites, *self.frequent)) if key in roles]
            seen = {item.code for item in result}
            for code in self.standards.palette:
                if code in catalog and code not in seen:
                    result.append(self.standards.point_code_for(code) or self.standards.code_for(code))
            return result
        keys = sorted(catalog)
        category = self.utility.currentData() if group == "Browse" else ""
        subgroup = self.subgroup.currentData() if group == "Browse" else ""
        result = []
        for key in keys:
            if key not in catalog:
                continue
            item = self.standards.code_for(key)
            point = self.standards.point_code_for(key)
            if kind == "point":
                choices = (point,) if point else ()
            elif kind == "figure":
                choices = (item,) if item.geometry != "point" else ()
            elif point and item.geometry != "point":
                choices = (point, item)
            else:
                choices = (item,)
            for feature in choices:
                layer = feature.point_style_for_export()[0] if feature.geometry == "point" else feature.layer
                group_name, sub, reference = self._reference(feature)
                if (category and group_name != category) or (subgroup and sub != subgroup):
                    continue
                reference_terms = " ".join((reference.name, *reference.tags, *reference.aliases)) if reference else ""
                terms = f"{key} {feature.name} {layer} {group_name} {sub} {reference_terms}".casefold()
                if query and not all(term in terms for term in query.split()):
                    continue
                result.append(feature)
        return result

    def _restart_page(self, *_):
        self.page = 0
        self._update_tiles()

    def _move_page(self, offset):
        self.page += offset
        self._update_tiles()

    def _update_tiles(self):
        group = self.group_tabs.tabText(self.group_tabs.currentIndex())
        self.kind.setVisible(group != "Points")
        self.utility.setVisible(group == "Browse")
        self.subgroup.setVisible(group == "Browse")
        catalog = self._catalog()
        pages = max(1, (len(catalog) + 8) // 9)
        self.page = max(0, min(self.page, pages - 1))
        page = catalog[self.page * 9:(self.page + 1) * 9]
        for index, button in enumerate(self.tiles):
            code = page[index] if index < len(page) else None
            button.setProperty("code", code.code if code else "")
            button.setProperty("pointCode", code is not None and code.geometry == "point")
            button.setEnabled(code is not None)
            if code is None:
                button.setText("—")
                button.setToolTip("")
            else:
                _, _, reference = self._reference(code)
                name = QFontMetrics(button.font()).elidedText(reference.name if reference else code.name, Qt.TextElideMode.ElideRight, 178)
                geometry = code.geometry.title()
                key = role_key(code.code, code.geometry)
                pinned = "★  " if key in self.favorites else ""
                button.setText(f"{pinned}{code.code} · {geometry}\n{name}")
                layer = code.point_style_for_export()[0] if code.geometry == "point" else code.layer
                remark = self.keymap.remarks.get(key) or self.keymap.remarks.get(reference.id if reference else "")
                button.setToolTip("\n".join(item for item in (f"{code.code} · {code.name}", f"{geometry} · {layer}",
                                                             reference.short_description if reference else "", remark) if item))
        self.previous.setEnabled(self.page > 0)
        self.following.setEnabled(self.page + 1 < pages)
        self.page_label.setText(f"{len(catalog):,} codes · Page {self.page + 1} of {pages}" if catalog else "No matching codes")

    def _select(self, token, exact=False, *, point_only=None):
        if not token:
            return
        if not exact and not point_only and self.standards.code_for(token).geometry != "point":
            figures = [name for name in self.active_figures if name == token or (name.startswith(token) and name[len(token):].isdigit())]
            if figures:
                token = token if token in figures else figures[0]
        self._clear_controls()
        self.set_code(token, point_only=point_only)
        self.status.clear()
        self._update_actions()

    def _next_figure(self):
        token = self.assignment.text().strip().upper()
        used = set((*self.active_figures, *self.used_figures, *self.pending))
        base = token.rstrip("0123456789") if token not in self.standards.catalog_codes() else token
        if not base:
            return
        index = 1
        while f"{base}{index}" in used:
            index += 1
        self._select(f"{base}{index}", exact=True, point_only=False)
        self._toggle_control("B", True)

    def _label_control(self, key):
        button = self.control_buttons[key]
        token = self.standards.controls.get(key, key)
        operand = " ".join(self.selected_controls.get(key, [token])[1:])
        button.setText(f"{token}{' ' + operand if operand else ''}\n{_CONTROL_NAMES[key]}")
        suffix = " · Civil 3D export" if key in CIVIL_ONLY_CONTROLS else ""
        if key == "B":
            suffix = " · Selected automatically on the first shot of an inactive line"
        button.setToolTip(f"{token} · {_CONTROL_NAMES[key]}{suffix}")

    def _toggle_control(self, key, enabled):
        token = self.standards.controls.get(key, key)
        if key == "B":
            self._suppressed_begin = "" if enabled else self.assignment.text().strip().upper()
        if not enabled:
            self.selected_controls.pop(key, None)
        else:
            operands = []
            if key in CONTROL_ARGUMENTS:
                value, accepted = QInputDialog.getText(self, f"{token} · {_CONTROL_NAMES[key]}", CONTROL_ARGUMENTS[key])
                operands = value.split()
                if not accepted or not self._valid_operands(key, operands):
                    button = self.control_buttons[key]
                    button.setChecked(False)
                    if accepted:
                        self.status.setText(f"Enter a valid value for {token}.")
                    return
            for group in _CONTROL_SETS:
                if key in group:
                    for other in group:
                        if other != key and other in self.selected_controls:
                            self.selected_controls.pop(other)
                            self.control_buttons[other].setChecked(False)
                            self._label_control(other)
            self.selected_controls[key] = [token, *operands]
        self.status.clear()
        self._label_control(key)
        self._update_actions()

    def _valid_operands(self, key, operands):
        if not operands:
            return key in {"RPN", "RECT", "CIR"}
        if key != "RT" and len(operands) != 1:
            return False
        if key in {"CPN", "RPN"}:
            return operands[0].isdecimal() and int(operands[0]) > 0
        rt_tokens = {self.standards.controls.get(name, name).upper() for name in ("RECT", "X")}
        for text in operands:
            if key == "RT" and text.upper() in rt_tokens:
                continue
            try:
                if not isfinite(float(text)) or (key == "CIR" and float(text) <= 0):
                    return False
            except ValueError:
                return False
        return True

    def _clear_controls(self):
        self._suppressed_begin = ""
        self.selected_controls.clear()
        for key, button in self.control_buttons.items():
            button.setChecked(False)
            self._label_control(key)

    def _dual_code(self):
        try:
            if self.assignment.text().strip():
                definition = self.standards.code_for(self.assignment.text())
                return definition.geometry != "point" and definition.also_point
        except ValueError:
            pass
        return False

    def _assignment_changed(self, *_):
        self._clear_controls()
        code = self.assignment.text().strip().upper()
        with QSignalBlocker(self.point_only):
            self.point_only.setChecked(self._dual_code() and code in self.standards.codes and self.allow_multiple)
        self._update_actions()

    def _point_role_changed(self, *_):
        self._clear_controls()
        self._update_actions()

    def _standalone(self):
        return self.allow_multiple and self._dual_code() and self.point_only.isChecked()

    def _is_figure(self):
        try:
            return (bool(self.assignment.text().strip()) and not self._standalone()
                    and self.standards.code_for(self.assignment.text()).geometry != "point")
        except ValueError:
            return False

    def _update_actions(self, *_):
        is_figure = self._is_figure()
        self.point_only.setVisible(self.allow_multiple and self._dual_code())
        for button in self.control_buttons.values():
            button.setEnabled(is_figure)
        code = self.assignment.text().strip().upper()
        begin = is_figure and ("B" in self.selected_controls or
                               self._automatic_begin(self._current_assignment(), code == self._suppressed_begin))
        self.control_buttons["B"].setChecked(begin)
        self.new_figure.setEnabled(is_figure)
        has_code = bool(self.assignment.text().strip())
        self.add_code.setEnabled(has_code and self.allow_multiple)
        self.remove_code.setEnabled(bool(self.queued.selectedItems()))
        self.record.setEnabled(self.position is not None and self.point_number.value() > 0 and (has_code or bool(self.pending)))

    def _current_assignment(self):
        text = self.assignment.text().strip()
        if not text:
            return None
        feature = self.standards.code_for(text)
        controls = [value for control in self.selected_controls.values() for value in control]
        standalone = self._standalone()
        if (feature.geometry == "point" or standalone) and controls:
            raise ValueError("Choose a line or area code for linework controls.")
        return DraftAssignment(feature.code, controls, point_only=standalone)

    def _automatic_begin(self, assignment, suppressed):
        return auto_begin_for(self.standards, assignment, self.active_figures,
                              allowed=self.allow_multiple, suppressed=suppressed)

    def _submission(self, assignment, suppressed):
        controls = list(assignment.controls)
        if self._automatic_begin(assignment, suppressed):
            controls.insert(0, self.standards.controls["B"])
        payload = {"code": assignment.code, "controls": controls}
        if assignment.point_only:
            payload["point_only"] = True
        return payload

    def _queue_code(self):
        try:
            assignment = self._current_assignment()
            if assignment is not None:
                self.pending[assignment.code] = (assignment, assignment.code == self._suppressed_begin)
                self.assignment.clear()
                self._clear_controls()
                self._show_pending()
                self.status.clear()
        except ValueError as error:
            self.shot_rejected(str(error))

    def _remove_code(self):
        for item in self.queued.selectedItems():
            self.pending.pop(item.data(Qt.ItemDataRole.UserRole), None)
        self._show_pending()
        self.status.clear()

    def _show_pending(self):
        self.queued.clear()
        for code, assignment in self.pending.items():
            display = f"{code} · Point" if assignment[0].point_only else " ".join([code, *self._submission(*assignment)["controls"]])
            self.queued.addItem(display)
            self.queued.item(self.queued.count() - 1).setData(Qt.ItemDataRole.UserRole, code)
        self._update_actions()

    def _record_shot(self):
        try:
            assignments = self.pending.copy()
            if (current := self._current_assignment()) is not None:
                assignments[current.code] = (current, current.code == self._suppressed_begin)
            if not assignments or self.position is None or not self.point_number.value():
                return
            if not self.allow_multiple and len(assignments) > 1:
                raise ValueError("Select one code for the active CAD polyline.")
            submitted = current if current is not None else assignments[next(reversed(assignments))][0]
            self._submitted_code, self._submitted_point_only = submitted.code, submitted.point_only
            self.shotRequested.emit([self._submission(*assignment) for assignment in assignments.values()],
                                    self.description.text().strip())
        except ValueError as error:
            self.shot_rejected(str(error))

    def shot_committed(self):
        if self._submitted_code:
            self.recent_code = self._submitted_code
            self.recent_point_only = self._submitted_point_only
        self.set_point_number(self._proposed_point_number)
        self.reset_selection()
        if self._compact:
            self.hide()
        return self.recent_code

    def reset_selection(self):
        self._submitted_code = ""
        self._submitted_point_only = False
        self.pending.clear()
        self._clear_controls()
        self.set_code(self.recent_code, point_only=self.recent_point_only)
        self.description.clear()
        self.use_as_control.setChecked(False)
        self.status.clear()
        self._show_pending()

    def shot_rejected(self, message):
        self._submitted_code = ""
        self._submitted_point_only = False
        self.status.setText(message)

    def reject(self):
        self.set_point_number(self._proposed_point_number)
        self.reset_selection()
        super().reject()

    def confirm_shot(self):
        self.point_number.interpretText()
        self.record.click()

    def _compact_enter(self, event):
        if not self._compact or event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return False
        if not event.isAutoRepeat():
            self.confirm_shot()
        event.accept()
        return True

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and self._compact_enter(event):
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        if self._compact_enter(event):
            return
        index = event.key() - Qt.Key.Key_1
        if not self._compact and 0 <= index < len(self.tiles) and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.tiles[index].click()
            event.accept()
            return
        super().keyPressEvent(event)
