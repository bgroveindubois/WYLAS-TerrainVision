"""Level survey circles from a radius or three perimeter observations."""

from math import asin, ceil, isfinite, pi, sqrt

import numpy as np
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout

from dialogs import choice, number


def fit_circle(points_xyz, elevation):
    """Return project XYZ center and XY radius, fitting only the observations' XY."""
    points = np.asarray(points_xyz, dtype=float)
    if points.shape not in {(3, 2), (3, 3)} or not np.isfinite(points[:, :2]).all() or not isfinite(elevation):
        raise ValueError("Choose three finite perimeter locations and a finite circle elevation.")
    offsets = points[1:, :2] - points[0, :2]
    scale = float(np.hypot(offsets[:, 0], offsets[:, 1]).max())
    if not isfinite(scale) or scale <= 1e-12:
        raise ValueError("Choose three distinct noncollinear perimeter locations.")
    local = offsets / scale
    if abs(float(np.linalg.det(local))) <= 1e-9:
        raise ValueError("Choose three distinct noncollinear perimeter locations.")
    relative = np.linalg.solve(2. * local, np.sum(local ** 2, axis=1)) * scale
    center = np.r_[points[0, :2] + relative, elevation]
    radius = float(np.hypot(*relative))
    if not np.isfinite(center).all() or not isfinite(radius):
        raise ValueError("The selected locations do not define a finite circle.")
    return center, radius


def circle_path(center, radius):
    """Sample a closed horizontal circle around the center's original elevation."""
    center = np.asarray(center, dtype=float)
    radius = float(radius)
    if center.shape != (3,) or not np.isfinite(center).all() or not isfinite(radius) or radius <= 0:
        raise ValueError("Use a finite circle center and a positive radius.")
    step = 4. * asin(min(1., sqrt(.002 / (2. * radius))))
    segments = min(1440, max(64, ceil(2. * pi / max(step, 1e-6))))
    theta = np.arange(segments + 1) * (2. * pi / segments)
    ring = center + radius * np.column_stack((np.cos(theta), np.sin(theta), np.zeros(len(theta))))
    if not np.isfinite(ring).all() or np.any(np.all(np.diff(ring[:, :2], axis=0) == 0., axis=1)):
        raise ValueError("The circle radius is outside the coordinate precision at this location.")
    ring[-1] = ring[0]
    return ring


class CircleOptions(QDialog):
    """Choose radius entry or fitting the circle to three horizontal locations."""

    def __init__(self, units="", parent=None, *, radius=1.):
        super().__init__(parent, objectName="cadCircleOptions")
        self.setWindowTitle("Place level circle")
        self.resize(410, 165)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.method = choice({"Enter radius": "radius", "Fit three perimeter points": "fit"})
        self.method.setObjectName("cadCircleMethod")
        self.radius_input = number(radius, .000001, 1e10, 6)
        self.radius_input.setObjectName("cadCircleRadius")
        if units:
            self.radius_input.setSuffix(f" {units}")
        form.addRow("Method", self.method)
        form.addRow("Radius", self.radius_input)
        layout.addLayout(form)
        help_text = QLabel("The circle stays at the selected center elevation.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.method.currentIndexChanged.connect(self._method_changed)

    @property
    def mode(self):
        return self.method.currentData()

    @property
    def radius(self):
        return self.radius_input.value()

    def _method_changed(self, _index):
        self.radius_input.setEnabled(self.mode == "radius")
