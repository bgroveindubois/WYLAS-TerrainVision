"""Common Qt controls for project distances and extraction settings."""

from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox, QWidget


class SettingFields(QWidget):
    """Present a settings registry subset and return the values in engine units."""

    def __init__(self, definitions, values, horizontal=(1.0, "m"), vertical=(1.0, "m"), parent=None, show_help=True):
        super().__init__(parent)
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.show_help = show_help
        self.reset(definitions, values, horizontal, vertical)

    def reset(self, definitions, values, horizontal=(1.0, "m"), vertical=(1.0, "m")):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.controls = {}
        self.original_numbers = {}
        self.axis_units = {"horizontal": horizontal, "vertical": vertical, None: (1.0, "")}
        for field in definitions:
            factor, units = self.axis_units[field.axis]
            value = values.get(field.key, field.default)
            if field.kind == "boolean":
                control = QCheckBox()
                control.setChecked(bool(value))
            elif field.kind == "integer":
                control = QSpinBox()
                control.setRange(int(field.minimum), int(field.maximum))
                control.setSingleStep(max(1, int(field.step or 1)))
                control.setValue(int(value))
            else:
                control = QDoubleSpinBox()
                control.setDecimals(field.digits)
                control.setRange(field.minimum / factor, field.maximum / factor)
                control.setKeyboardTracking(False)
                if field.step:
                    control.setSingleStep(field.step / factor)
                control.setValue(value / factor)
                if field.minimum <= value <= field.maximum:
                    self.original_numbers[field.key] = (control.value(), value)
            control.setObjectName(f"setting_{field.key}")
            control.setToolTip(field.help)
            label = QLabel(f"{field.label} ({units})" if units else field.label)
            label.setBuddy(control)
            label.setToolTip(field.help)
            self.form.addRow(label, control)
            if self.show_help and field.help:
                hint = QLabel(field.help)
                hint.setWordWrap(True)
                hint.setStyleSheet("color: #415f70; font-size: 9pt")
                self.form.addRow(hint)
            self.controls[field.key] = (control, factor)

    def values(self):
        result = {}
        for key, (control, factor) in self.controls.items():
            if isinstance(control, QCheckBox):
                result[key] = control.isChecked()
            elif isinstance(control, QSpinBox):
                result[key] = control.value()
            else:
                value = control.value()
                displayed, canonical = self.original_numbers.get(key, (None, None))
                result[key] = canonical if value == displayed else value * factor
        return result
