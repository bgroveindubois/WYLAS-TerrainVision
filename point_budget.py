"""Shared live point budget control for the main and TOPO LAS views."""

from math import log

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QSlider, QSpinBox, QWidget


MIN_POINT_BUDGET = 10_000
DEFAULT_POINT_BUDGET = 600_000
MAX_POINT_BUDGET = 100_000_000
_SLIDER_STEPS = 4_000
_BUDGET_STEP = 10_000
_BUDGET_RATIO = MAX_POINT_BUDGET / MIN_POINT_BUDGET


def normalize_point_budget(value):
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_POINT_BUDGET
    return min(MAX_POINT_BUDGET, max(MIN_POINT_BUDGET, value))


class PointBudgetControl(QWidget):
    budgetChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.slider = QSlider(Qt.Orientation.Horizontal, objectName="pointBudgetSlider")
        self.slider.setAccessibleName("Point budget slider")
        self.slider.setRange(0, _SLIDER_STEPS)
        self.slider.setSingleStep(50)
        self.slider.setPageStep(250)
        self.slider.setTracking(False)
        self.count = QSpinBox(objectName="pointBudgetCount")
        self.count.setAccessibleName("Point budget")
        self.count.setRange(MIN_POINT_BUDGET, MAX_POINT_BUDGET)
        self.count.setSingleStep(_BUDGET_STEP)
        self.count.setKeyboardTracking(False)
        self.count.setGroupSeparatorShown(True)
        self.setFocusProxy(self.count)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.slider, 1)
        row.addWidget(self.count)
        self.setToolTip("Maximum cloud returns used for one view. A higher budget uses more memory and drawing time.")
        self.set_budget(DEFAULT_POINT_BUDGET)
        self.slider.valueChanged.connect(self._slider_changed)
        self.count.valueChanged.connect(self._changed)

    def budget(self):
        return self.count.value()

    def set_budget(self, value):
        value = normalize_point_budget(value)
        if value != self.budget():
            with QSignalBlocker(self.count):
                self.count.setValue(value)
            self._position_slider(value)

    def _position_slider(self, budget):
        # Equal slider movements cover equal relative changes in the count.
        position = round(_SLIDER_STEPS * log(budget / MIN_POINT_BUDGET, _BUDGET_RATIO))
        with QSignalBlocker(self.slider):
            self.slider.setValue(position)

    def _slider_changed(self, position):
        budget = MIN_POINT_BUDGET * _BUDGET_RATIO ** (position / _SLIDER_STEPS)
        self.count.setValue(round(budget / _BUDGET_STEP) * _BUDGET_STEP)

    def _changed(self, value):
        self._position_slider(value)
        self.budgetChanged.emit(value)
