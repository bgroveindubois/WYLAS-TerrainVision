"""Live settings for CAD object snaps in the drafting viewport."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout


_SNAP_MODES = (
    ("endpoint", "Endpoint", "Snap to the end of a line segment."),
    ("midpoint", "Midpoint", "Snap halfway between a line segment's endpoints."),
    ("intersection", "Plan intersection", "Find where two lines cross in XY. Use the average of their elevations at the crossing."),
    ("near", "Near", "Snap to the closest position along a line segment."),
    ("perpendicular", "Perpendicular", "Snap to the foot of a perpendicular from the preceding CAD vertex."),
    ("node", "Node", "Snap to a recorded survey point."),
)
SNAP_MODE_KEYS = tuple(key for key, _, _ in _SNAP_MODES)
DEFAULT_SNAP_MODES = frozenset({"endpoint", "midpoint", "node"})


class CadSnapPopup(QDialog):
    """Edit the enabled snap types without interrupting an active drafting command."""

    changed = Signal(bool, object)
    toggleRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Tool, objectName="cadSnapSettings")
        self.setWindowTitle("Object snaps")
        self.setWindowModality(Qt.WindowModality.NonModal)

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.master = QCheckBox("Object snap on", objectName="cadSnapEnabled")
        self.master.setToolTip("Toggle object snapping with F3 while drafting.")
        self.master.toggled.connect(self._emit_state)
        header.addWidget(self.master)
        header.addStretch()
        header.addWidget(QLabel("F3"))
        layout.addLayout(header)

        self.modes = {}
        grid = QGridLayout()
        for index, (key, text, tip) in enumerate(_SNAP_MODES):
            mode = QCheckBox(text, objectName=f"cadSnap_{key}")
            mode.setToolTip(tip)
            mode.toggled.connect(self._emit_state)
            self.modes[key] = mode
            grid.addWidget(mode, index // 2, index % 2)
        layout.addLayout(grid)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.set_state(False, DEFAULT_SNAP_MODES)

    def state(self):
        return self.master.isChecked(), frozenset(key for key, mode in self.modes.items() if mode.isChecked())

    def set_state(self, enabled, modes):
        """Show host or project preferences without emitting a user change."""
        modes = frozenset(modes)
        with QSignalBlocker(self.master):
            self.master.setChecked(enabled)
        for key, mode in self.modes.items():
            with QSignalBlocker(mode):
                mode.setChecked(key in modes)

    def _emit_state(self, _checked):
        self.changed.emit(*self.state())

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F3 and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if not event.isAutoRepeat():
                self.toggleRequested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)
