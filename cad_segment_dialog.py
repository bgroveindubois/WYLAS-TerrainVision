"""Edit one 3D segment using an explicitly selected fixed vertex."""

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
                               QLineEdit, QVBoxLayout)

from cad_cogo import parse_grade
from cad_line_tools import plan_segment_dimensions, segment_dimensions
from dialogs import UNIT_SUFFIX
from geo_io import CoordinateFrame


class SegmentProperties(QDialog):
    def __init__(self, project, feature, edge, parent=None):
        super().__init__(parent)
        self.setWindowTitle("3D segment properties")
        self.resize(490, 280)
        self.project, self.feature, self.edge = project, feature, edge
        self.edit_result = None
        frame = CoordinateFrame(project)
        unit = UNIT_SUFFIX[frame.horizontal_unit]
        root = QVBoxLayout(self)
        form = QFormLayout()
        root.addLayout(form)
        self.fixed = QComboBox(objectName="segmentFixedVertex")
        for side, vertex in (("start", feature.xyz[edge]), ("end", feature.xyz[edge + 1])):
            xyz = "   ".join(f"{axis} {number:,.3f}" for axis, number in zip("ENZ", vertex))
            self.fixed.addItem(f"{side.title()} · {xyz}", side)
        form.addRow("Hold vertex fixed", self.fixed)
        self.operation = QComboBox(objectName="segmentEditType")
        self.operation.addItem("Grade · move elevation only", "grade")
        self.operation.addItem("Length · keep 3D direction and dip", "length")
        form.addRow("Edit", self.operation)
        self.grade = QLineEdit(objectName="segmentGrade")
        self.grade.setPlaceholderText("2%, -2%, or 3:1")
        form.addRow("Grade from fixed vertex", self.grade)
        self.length = QDoubleSpinBox(objectName="segmentLength")
        self.length.setDecimals(6)
        self.length.setRange(.000001, 1e9)
        self.length.setSuffix(f" {unit}")
        form.addRow("3D length", self.length)
        self.status = QLabel("Only the other endpoint can move. Every other vertex stays fixed.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Apply edit")
        self.buttons.accepted.connect(self._apply)
        self.buttons.rejected.connect(self.reject)
        root.addWidget(self.buttons)
        self.fixed.currentIndexChanged.connect(self._refresh)
        self.operation.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _refresh(self):
        data = segment_dimensions(self.project, self.feature, self.edge, fixed=self.fixed.currentData())
        self.grade.setText("Vertical" if data.grade_percent is None else f"{data.grade_percent:.6f}%")
        self.length.setValue(data.length)
        edit_grade = self.operation.currentData() == "grade"
        self.grade.setEnabled(edit_grade and data.grade_percent is not None)
        self.length.setEnabled(not edit_grade)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not edit_grade or data.grade_percent is not None)

    def _apply(self):
        try:
            values = {"grade_percent": 100 * parse_grade(self.grade.text())} if self.operation.currentData() == "grade" else {
                "length": self.length.value()}
            self.edit_result = plan_segment_dimensions(self.project, self.feature, self.edge, fixed=self.fixed.currentData(), **values)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.accept()
