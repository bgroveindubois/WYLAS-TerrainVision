"""Edit one saved survey observation and its figure lifecycle commands."""

from dataclasses import replace

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QInputDialog, QLabel,
                               QLineEdit, QSpinBox, QVBoxLayout)

from dialogs import choice, number
from survey_point_edits import PointCodeChange, validate_point_controls
from survey_numbering import MAX_POINT_NUMBER


_FIGURE_ACTIONS = {"B": "Start new line", "C": "Continue line", "E": "End line", "CLS": "Close line"}
_ENDING_ACTIONS = {"E", "CLS"}


def choose_nearby_point(points, unit, parent):
    labels = []
    for point in points:
        codes = ", ".join(assignment.code for assignment in point.feature_assignments)
        elevation = f"Z {point.xyz[2]:.3f} {unit}".rstrip()
        labels.append("  ·  ".join(filter(None, (f"Point {point.point_number}", point.source_point_name,
                                                codes, elevation, point.description.strip()))))
    selected, ok = QInputDialog.getItem(parent, "Choose a survey point", "Points near this click", labels, 0, False)
    return points[labels.index(selected)] if ok else None


def line_assignments(shot, standards, *, ending_only=False):
    return [item for item in shot.feature_assignments
            if not item.point_only and standards.code_for(item.code).geometry != "point"
            and (not ending_only or standards.semantic_controls(item.controls) & _ENDING_ACTIONS)]


def set_figure_action(assignment, standards, action):
    """Replace explicit start/continue/end/close controls, keeping all other tokens verbatim."""
    if action == "reopen":
        controls = [token for token in assignment.controls
                    if not standards.semantic_controls((token,)).intersection(_ENDING_ACTIONS)]
        return replace(assignment, controls=controls)
    if action not in {"", *_FIGURE_ACTIONS}:
        raise ValueError("Choose a valid linework action.")
    retained = []
    position = None
    for token in assignment.controls:
        if standards.semantic_controls((token,)).intersection(_FIGURE_ACTIONS):
            if position is None:
                position = len(retained)
        else:
            retained.append(token)
    if action:
        if position is None:
            position = 0 if action in {"B", "C"} else len(retained)
        retained.insert(position, standards.controls[action])
    return replace(assignment, controls=retained)


def set_figure_lifecycle(shot, standards, code, role):
    """Apply one explicit linework action to the chosen figure on a saved shot."""
    definition = standards.code_for(code)
    if definition.geometry == "point":
        raise ValueError("Choose a line or area code for this action.")
    assignments = list(shot.feature_assignments)
    index = next((i for i, assignment in enumerate(assignments) if assignment.code == definition.code), None)
    if index is None:
        raise ValueError(f"This point has no {definition.code} figure assignment.")
    if assignments[index].point_only:
        raise ValueError(f"{definition.code} was recorded as a standalone point.")
    assignments[index] = set_figure_action(assignments[index], standards, role)
    if shot.assignments:
        return replace(shot, assignments=assignments)
    return replace(shot, controls=list(assignments[0].controls))


class SurveyPointEditor(QDialog):
    """Stage point fields, linework controls, and a code change without mutating the project."""

    deleteRequested = Signal()

    def __init__(self, shot, standards, *, used_numbers=(), units=("", ""), can_reposition=False,
                 controls_only=False, code_only=False, code_change=None, figure_point_count=None, parent=None):
        super().__init__(parent, objectName="surveyPointEditor")
        title = "Feature code for point" if code_only else "Linework controls for point" if controls_only else "Edit survey point"
        self.setWindowTitle(f"{title} {shot.point_number}")
        self.resize(460, 220 if controls_only or code_only else 460)
        self.shot = shot
        self.standards = standards
        self.controls_only = controls_only
        self.code_only = code_only
        self._whole_point = not (controls_only or code_only)
        self.used_numbers = set(used_numbers) - {shot.point_number}
        self.result_shot = None
        self.code_change = None
        self.delete_selected = False
        self.reposition_requested = False
        self.can_reposition = can_reposition
        self._assignments = shot.feature_assignments
        self._figure_changes = {}
        self._control_changes = {}
        self._replacement_codes = {}
        self._code_scopes = {}
        self._figure_point_count = figure_point_count
        self._connected_counts = {}

        root = QVBoxLayout(self)
        form = QFormLayout()
        root.addLayout(form)
        if self._whole_point:
            self._add_point_fields(form, units)

        self.figure = choice([assignment.code for assignment in self._assignments])
        self.figure.setObjectName("surveyPointEditFigure")
        if controls_only and (editable := line_assignments(shot, standards)):
            self.figure.setCurrentIndex(self._assignments.index(editable[0]))
        if not controls_only and code_change is not None:
            index = self.figure.findData(code_change.original_code)
            if index >= 0:
                self.figure.setCurrentIndex(index)
                self._replacement_codes[index] = code_change.replacement_code
                self._code_scopes[index] = code_change.scope
        form.addRow("Recorded feature", self.figure)
        if not controls_only:
            self._add_code_fields(form)
        if not code_only:
            self._add_linework_fields(form)
        self.line_preview = QLabel()
        self.line_preview.setTextFormat(Qt.TextFormat.PlainText)
        self.line_preview.setWordWrap(True)
        self.line_preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Field codes", self.line_preview)
        self.figure.currentIndexChanged.connect(self._show_assignment)
        self._show_assignment(self.figure.currentIndex())

        self.status = QLabel()
        self.status.setObjectName("surveyPointEditStatus")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        root.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save.setObjectName("surveyPointSave")
        if code_only:
            self.save.setText("Stage code change")
        elif controls_only:
            self.save.setText("Stage controls")
        else:
            self.reposition = buttons.addButton("Adjust in TOPO LAS…", QDialogButtonBox.ButtonRole.ActionRole)
            self.reposition.setObjectName("surveyPointReposition")
            self.reposition.setToolTip("Place the point in the linked TOPO views before applying these edits."
                                       if can_reposition else "Enable an LAS or LAZ source to adjust the point in TOPO LAS.")
            self.reposition.clicked.connect(lambda: self._save(reposition=True))
            self.delete_button = buttons.addButton("Delete point", QDialogButtonBox.ButtonRole.DestructiveRole)
            self.delete_button.setObjectName("surveyPointDelete")
            self.delete_button.clicked.connect(self._delete)
            self.point_number.valueChanged.connect(self._validate_number)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._validate_number()

    def _add_code_fields(self, form):
        catalog = tuple(dict.fromkeys((*self.standards.catalog_codes(), *(item.code for item in self._assignments))))
        self.new_code = choice(catalog)
        self.new_code.setObjectName("surveyPointEditNewCode")
        self.new_code.setEditable(True)
        self.new_code.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.new_code.lineEdit().setPlaceholderText("Type or choose a survey code")
        for index, code in enumerate(catalog):
            definition = self.standards.code_for(code)
            role = definition.geometry.title()
            if definition.also_point and definition.geometry != "point":
                role += " and point"
            self.new_code.setItemData(index, f"{role} · {definition.name}", Qt.ItemDataRole.ToolTipRole)
        self.code_scope = QComboBox(objectName="surveyPointEditCodeScope")
        form.addRow("New feature code", self.new_code)
        form.addRow("Apply code change to", self.code_scope)
        self.new_code.currentTextChanged.connect(self._edit_code)
        self.code_scope.currentIndexChanged.connect(self._edit_code_scope)

    def _add_linework_fields(self, form):
        options = {"Keep recorded linework controls": None, "Remove explicit line command": ""}
        options.update({f"{name} ({self.standards.controls[key]})": key for key, name in _FIGURE_ACTIONS.items()})
        options["Reopen figure · remove End/Close"] = "reopen"
        options["Edit control tokens manually"] = "custom"
        self.line_action = choice(options)
        self.line_action.setObjectName("surveyPointEditLineAction")
        self.line_controls = QLineEdit(objectName="surveyPointEditControlTokens")
        self.line_controls.setPlaceholderText("Space-separated controls and operands")
        form.addRow("Linework action", self.line_action)
        form.addRow("Control tokens", self.line_controls)
        self.line_action.currentIndexChanged.connect(self._change_assignment)
        self.line_controls.textChanged.connect(self._edit_controls)

    def _add_point_fields(self, form, units):
        shot = self.shot
        self.point_number = QSpinBox(objectName="surveyPointEditNumber")
        self.point_number.setRange(1, MAX_POINT_NUMBER)
        self.point_number.setKeyboardTracking(False)
        self.point_number.setValue(shot.point_number)
        self.point_number.setToolTip("Renumbering can also move later points to keep the figure in ascending order.")
        form.addRow("Point number", self.point_number)
        if shot.source_point_name:
            source_name = QLabel(shot.source_point_name)
            source_name.setTextFormat(Qt.TextFormat.PlainText)
            source_name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addRow("Imported point name", source_name)
        self.coordinates = []
        horizontal, vertical = units
        for name, axis, value, unit in zip(("Easting", "Northing", "Elevation"), "ENZ", shot.xyz,
                                          (horizontal, horizontal, vertical), strict=True):
            control = number(value, -1e14, 1e14, 8)
            control.setObjectName(f"surveyPointEdit{axis}")
            if unit:
                control.setSuffix(f" {unit}")
            self.coordinates.append(control)
            form.addRow(name, control)
        self._shown_coordinates = tuple(widget.value() for widget in self.coordinates)
        self.description = QLineEdit(shot.description, objectName="surveyPointEditDescription")
        form.addRow("Description", self.description)
        self.use_as_control = QCheckBox("Use as survey control", objectName="surveyPointEditAsControl")
        self.use_as_control.setChecked(shot.use_as_control)
        self.use_as_control.setToolTip("Mark this measurement as a georeferencing control. GCP-coded shots also qualify by code.")
        form.addRow(self.use_as_control)

    def _validate_number(self, *_):
        if not self._whole_point:
            return True
        duplicate = self.point_number.value() in self.used_numbers
        self.status.setText("That point number is already in use." if duplicate else "")
        self.save.setEnabled(not duplicate)
        self.reposition.setEnabled(self.can_reposition and not duplicate)
        return not duplicate

    def _show_assignment(self, index):
        if not self.controls_only:
            with QSignalBlocker(self.new_code):
                original = self._assignments[index].code if index >= 0 else ""
                self.new_code.setEditText(self._replacement_codes.get(index, original))
            self.new_code.setEnabled(index >= 0)
            self._show_code_scope(index)
        if not self.code_only:
            editable = self._is_figure_assignment(index)
            self.line_action.setEnabled(editable)
            self.line_controls.setEnabled(editable)
            with QSignalBlocker(self.line_action):
                action = self._figure_changes.get(index)
                self.line_action.setCurrentIndex(self.line_action.findData(action))
            with QSignalBlocker(self.line_controls):
                self.line_controls.setText(" ".join(self._assignment(index).controls) if index >= 0 else "")
        self._show_field_codes(index)

    def _is_figure_assignment(self, index):
        if index < 0:
            return False
        item = self._assignments[index]
        return not item.point_only and self.standards.code_for(item.code).geometry != "point"

    def _connected_count(self, index):
        if not self._is_figure_assignment(index):
            return 0
        if index not in self._connected_counts:
            self._connected_counts[index] = (self._figure_point_count(self._assignments[index].code)
                                             if self._figure_point_count is not None else 0)
        return self._connected_counts[index]

    def _show_code_scope(self, index):
        changed = index in self._replacement_codes
        connected = self._connected_count(index) if changed else 0
        with QSignalBlocker(self.code_scope):
            self.code_scope.clear()
            if connected > 1:
                self.code_scope.addItem("Choose the points to recode", None)
            self.code_scope.addItem("This point only", "point")
            if connected > 1:
                self.code_scope.addItem(f"Entire connected line ({connected} points)", "figure")
                self.code_scope.setCurrentIndex(max(0, self.code_scope.findData(self._code_scopes.get(index))))
        self.code_scope.setEnabled(connected > 1)

    def _edit_code(self, text):
        index = self.figure.currentIndex()
        if index < 0:
            return
        code = text.strip().upper()
        if code and code != self._assignments[index].code:
            self._replacement_codes[index] = code
        else:
            self._replacement_codes.pop(index, None)
            self._code_scopes.pop(index, None)
        self._show_code_scope(index)
        self._show_field_codes(index)

    def _edit_code_scope(self, _index):
        index = self.figure.currentIndex()
        if index in self._replacement_codes:
            self._code_scopes[index] = self.code_scope.currentData()
            self._show_field_codes(index)

    def _selected_code_scope(self, index):
        return self._code_scopes.get(index) if self._connected_count(index) > 1 else "point"

    def _staged_code_change(self):
        if not self._replacement_codes:
            return None
        if len(self._replacement_codes) > 1:
            raise ValueError("Apply one feature code change at a time. Restore the other replacement codes to their recorded values.")
        index, replacement = next(iter(self._replacement_codes.items()))
        if self.figure.currentIndex() != index:
            self.figure.setCurrentIndex(index)
        scope = self._selected_code_scope(index)
        if scope is None:
            self.code_scope.setFocus()
            raise ValueError("Choose This point only or Entire connected line.")
        definition = self.standards.code_for(replacement)
        if scope == "figure" and definition.geometry == "point":
            raise ValueError("Choose a line or area code for the entire connected line.")
        if scope == "point" and self.standards.point_code_for(replacement) is None:
            raise ValueError("Choose a code with a standalone point definition for This point only.")
        if any(other.code == definition.code for other in self._assignments):
            raise ValueError(f"Point {self.shot.point_number} already has a {definition.code} assignment. Choose a different code.")
        original = self._assignments[index]
        standalone = scope == "point" and definition.geometry != "point"
        self.standards.validate_assignment(replace(original, code=definition.code, controls=(), point_only=standalone))
        return PointCodeChange(original.code, definition.code, scope)

    def _change_assignment(self, _index):
        index = self.figure.currentIndex()
        if index >= 0 and self.line_action.isEnabled():
            action = self.line_action.currentData()
            if action == "custom":
                self._control_changes[index] = self._assignment(index).controls
                self.line_controls.setFocus()
            else:
                self._control_changes.pop(index, None)
            self._figure_changes[index] = action
            self._show_assignment(index)

    def _edit_controls(self, text):
        index = self.figure.currentIndex()
        if index >= 0 and self.line_controls.isEnabled():
            self._control_changes[index] = replace(self._assignments[index], controls=text).controls
            self._figure_changes[index] = "custom"
            with QSignalBlocker(self.line_action):
                self.line_action.setCurrentIndex(self.line_action.findData("custom"))
            self._show_field_codes(index)

    def _assignment(self, index):
        item = self._assignments[index]
        action = self._figure_changes.get(index)
        if action == "custom":
            return replace(item, controls=self._control_changes[index])
        return item if action is None else set_figure_action(item, self.standards, action)

    def _show_field_codes(self, index):
        if index < 0:
            self.line_preview.setText("—")
        else:
            item = self._assignment(index)
            tokens = self.standards.assignment_tokens(item)
            if index in self._replacement_codes:
                tokens[0] = self._replacement_codes[index]
                if self._selected_code_scope(index) == "point":
                    tokens = tokens[:1]
            self.line_preview.setText(self.standards.delimiter.join(tokens))

    def _save(self, *, reposition=False):
        if not self._validate_number():
            return
        try:
            code_change = self._staged_code_change()
        except ValueError as error:
            self.status.setText(str(error))
            return
        assignments = [self._assignment(index) for index in range(len(self._assignments))]
        for index, (current, original) in enumerate(zip(assignments, self._assignments, strict=True)):
            try:
                validate_point_controls(self.standards, current, original.controls)
            except ValueError as error:
                self.figure.setCurrentIndex(index)
                self.line_controls.setFocus()
                self.status.setText(str(error))
                return
        values = {}
        if self._whole_point:
            xyz = [original if control.value() == shown else control.value()
                   for original, shown, control in zip(self.shot.xyz, self._shown_coordinates, self.coordinates, strict=True)]
            values.update(point_number=self.point_number.value(), xyz=xyz, description=self.description.text().strip(),
                          use_as_control=self.use_as_control.isChecked())
        if self.shot.assignments:
            values["assignments"] = assignments
        elif assignments:
            values["controls"] = list(assignments[0].controls)
        self.result_shot = replace(self.shot, **values)
        self.code_change = code_change
        self.reposition_requested = reposition
        self.accept()

    def _delete(self):
        self.delete_selected = True
        self.deleteRequested.emit()
        self.accept()
