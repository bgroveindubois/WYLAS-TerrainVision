"""Shared rolling-ball settings for building and editing a terrain TIN."""

from PySide6.QtWidgets import QFormLayout, QGroupBox

import dialogs
from terrain_drainage import DEFAULT_DRAINAGE_MAX_RAISE_M, DEFAULT_DRAINAGE_RADIUS_M


class TerrainDrainageFields(QGroupBox):
    def __init__(self, frame, radius_m=0., max_raise_m=DEFAULT_DRAINAGE_MAX_RAISE_M):
        super().__init__("Rolling-ball ditch conditioning", objectName="terrainDitchConditioning")
        self.setCheckable(True)
        self.setChecked(radius_m > 0.)
        self.setToolTip("Test shallow depressions for a route to lower terrain. Surveyed breaklines stay fixed.")
        self._radius_m = radius_m or DEFAULT_DRAINAGE_RADIUS_M
        self._max_raise_m = max_raise_m
        self._xy = frame.horizontal_factor
        self._z = frame.vertical_factor
        form = QFormLayout(self)
        self.radius = dialogs.number(self._radius_m / self._xy, .001 / self._xy, 1000. / self._xy, digits=5)
        self.radius.setObjectName("terrainRollingBallRadius")
        self.radius.setSuffix(" " + dialogs.UNIT_SUFFIX[frame.horizontal_unit])
        self.radius.setToolTip("Radius of the sphere used to test whether it can bridge a local dip.")
        self.max_raise = dialogs.number(max_raise_m / self._z, .00001 / self._z, 100. / self._z, digits=5)
        self.max_raise.setObjectName("terrainRollingBallMaxRaise")
        self.max_raise.setSuffix(" " + dialogs.UNIT_SUFFIX[frame.vertical_unit])
        self.max_raise.setToolTip("Maximum increase in elevation allowed at any adjusted TIN vertex.")
        self._display_radius, self._display_raise = self.radius.value(), self.max_raise.value()
        form.addRow("Sphere radius", self.radius)
        form.addRow("Maximum elevation raise", self.max_raise)

    def values(self):
        radius, maximum = self.radius.value(), self.max_raise.value()
        radius_m = self._radius_m if radius == self._display_radius else radius * self._xy
        max_raise_m = self._max_raise_m if maximum == self._display_raise else maximum * self._z
        return (radius_m if self.isChecked() else 0.), max_raise_m
