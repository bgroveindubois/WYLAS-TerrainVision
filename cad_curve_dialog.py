"""Live survey curve calculator in the project's horizontal units."""

from PySide6.QtCore import QLocale, QSignalBlocker, Qt
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout

from cad_cogo import curve_parameters


_PARAMETERS = {"radius": "Radius", "delta_deg": "Delta (degrees)", "arc_length": "Arc length", "chord": "Chord",
               "tangent": "Tangent", "external": "External", "middle_ordinate": "Middle ordinate"}


class CurveCalculator(QDialog):
    """Check two input fields and update the other curve quantities as they are entered."""

    def __init__(self, units="", parent=None):
        super().__init__(parent, Qt.WindowType.Tool, objectName="cadCurveCalculator")
        self.setWindowTitle("Curve calculator")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.resize(425, 390)
        self.result = None
        self.known = {}
        self.values = {}
        self._entered = {}

        layout = QVBoxLayout(self)
        units_caption = f"Project horizontal units ({units})" if units else "Project horizontal units"
        layout.addWidget(QLabel(units_caption))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for key, name in _PARAMETERS.items():
            checkbox = QCheckBox(name, objectName=f"curveKnown_{key}")
            value = QLineEdit(objectName=f"curveValue_{key}")
            value.setAccessibleName(name)
            value.setReadOnly(True)
            validator = QDoubleValidator(value)
            locale = QLocale.c()
            locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
            validator.setLocale(locale)
            validator.setBottom(0.)
            value.setValidator(validator)
            checkbox.toggled.connect(lambda checked, field=key: self._configure_field(field, checked))
            value.textChanged.connect(self._recalculate)
            self.known[key], self.values[key] = checkbox, value
            form.addRow(checkbox, value)
        layout.addLayout(form)

        self.major = QCheckBox("Use major arc when two branches are possible", objectName="curveMajorArc")
        self.major.toggled.connect(self._recalculate)
        layout.addWidget(self.major)
        self.status = QLabel(objectName="curveCalculatorStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._recalculate()

    def _configure_field(self, key, checked):
        field = self.values[key]
        with QSignalBlocker(field):
            if checked:
                field.setText(self._entered.get(key, field.text()))
            elif not field.isReadOnly():
                self._entered[key] = field.text()
            field.setReadOnly(not checked)
            field.setClearButtonEnabled(checked)
        self._recalculate()

    def _recalculate(self, *_):
        fields = {key: self.values[key] for key, checkbox in self.known.items() if checkbox.isChecked()}
        self.result = None
        status = "Check two known values to calculate the curve."
        if len(fields) == 2:
            status = "Enter both known values."
            if all(field.text().strip() and field.hasAcceptableInput() for field in fields.values()):
                try:
                    values = {key: float(field.text()) for key, field in fields.items()}
                    self.result = curve_parameters(major=self.major.isChecked(), **values)
                    status = "The tangents are parallel at a semicircle." if self.result.tangent is None else ""
                except ValueError as error:
                    status = str(error)
        for key, field in self.values.items():
            if key in fields:
                continue
            with QSignalBlocker(field):
                value = getattr(self.result, key, None)
                field.setText(f"{value:.12g}" if value is not None else "")
                field.setPlaceholderText("Undefined" if self.result is not None and value is None else "—")
        self.status.setText(status)
