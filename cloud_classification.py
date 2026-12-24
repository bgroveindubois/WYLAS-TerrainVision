"""Main viewport class toggles for the LAS or LAZ sources currently displayed."""

from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QThread, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from geo_io import _laspy
from project_data import Dataset
from terrain_source_layers import ground_rows
from point_styles import classification_palette


_ALL_CLASSES = frozenset(range(256))
_CLASS_ROLE = Qt.ItemDataRole.UserRole
# ASPRS LAS point classes, https://asprslas.org/latest/02.00_definition.html#classification
_NAMES = {0: "Never classified", 1: "Unclassified", 2: "Ground", 3: "Low vegetation",
          4: "Medium vegetation", 5: "High vegetation", 6: "Building", 7: "Low point (noise)",
          9: "Water", 10: "Rail", 11: "Road surface", 13: "Guard wire", 14: "Conductor wire",
          15: "Transmission tower", 16: "Wire connector", 17: "Bridge deck", 18: "High noise",
          19: "Overhead structure", 20: "Ignored ground", 21: "Snow", 22: "Temporal exclusion"}


def las_class_counts(paths, cancelled=lambda: False):
    """Count every source record, including classes absent from the display sample."""
    counts = np.zeros(256, dtype=np.int64)
    laspy = _laspy()
    for item in paths:
        if cancelled():
            return None
        dataset = item if isinstance(item, Dataset) else None
        path = item if dataset is None else dataset.path
        with laspy.open(path, read_evlrs=False) as reader:
            ground = ground_rows(dataset, reader.header.point_count) if dataset is not None else None
            first = 0
            for records in reader.chunk_iterator(250_000):
                if cancelled():
                    return None
                values = np.asarray(records.classification, dtype=np.uint8)
                stop = first + len(records)
                if ground is not None:
                    values = values[ground.window(first, stop)]
                first = stop
                counts += np.bincount(values, minlength=len(counts))
    return {int(code): int(counts[code]) for code in np.flatnonzero(counts)}


class _InventorySignals(QObject):
    finished = Signal(object, object)


class _Inventory(QRunnable):
    def __init__(self, key, paths):
        super().__init__()
        self.key, self.paths = key, paths
        self.cancelled = Event()
        self.signals = _InventorySignals()

    @Slot()
    def run(self):
        try:
            result = las_class_counts(self.paths, self.cancelled.is_set)
        except Exception as error:
            result = error
        self.signals.finished.emit(self, result)


class CloudClassificationPanel(QWidget):
    """Show exact source classes and preserve the per-target display selection in this session."""

    def __init__(self, cloud_detail, parent=None):
        super().__init__(parent, objectName="cloudClassificationPanel")
        self.cloud_detail = cloud_detail
        self._project = None
        self._target = self._signature = ()
        self._paths = ()
        self._active = False
        self._hidden = {}
        self._inventories = {}
        self._job = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pool.setThreadPriority(QThread.Priority.LowPriority)
        self._palette = classification_palette()

        body = QVBoxLayout(self)
        body.setContentsMargins(4, 4, 4, 4)
        body.addWidget(QLabel("LAS classes"))
        self.status = QLabel(wordWrap=True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        body.addWidget(self.status)
        self.classes = QTreeWidget(objectName="cloudClassificationClasses")
        self.classes.setHeaderLabels(("Class", "Source points"))
        self.classes.setRootIsDecorated(False)
        self.classes.setUniformRowHeights(True)
        self.classes.setMinimumHeight(108)
        self.classes.setMaximumHeight(202)
        self.classes.itemChanged.connect(self._class_changed)
        body.addWidget(self.classes)
        actions = QHBoxLayout()
        self.show_all = QPushButton("Show all", objectName="cloudClassificationShowAll")
        self.hide_all = QPushButton("Hide all", objectName="cloudClassificationHideAll")
        self.show_all.clicked.connect(lambda: self._set_all(True))
        self.hide_all.clicked.connect(lambda: self._set_all(False))
        actions.addWidget(self.show_all)
        actions.addWidget(self.hide_all)
        body.addLayout(actions)
        self.setToolTip("Changes the main viewer in Classification mode. Exports and terrain tools use the source settings.")
        self.hide()

    def sources_page(self, list_widget):
        page = QWidget(objectName="sourcesPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(list_widget, 1)
        layout.addWidget(self)
        return page

    def refresh(self, project, active_ids, style):
        active = set(active_ids)
        datasets = [item for item in project.datasets if item.id in active and item.kind in {"LAS", "LAZ"}]
        target = tuple(sorted(item.id for item in datasets))
        signature = tuple((item.id, item.path, id(item.metadata)) for item in datasets)
        classification = style == "classification" and bool(target)
        if project is self._project and (target, signature, classification) == (self._target, self._signature, self._active):
            return
        self.close_inventory()
        if project is not self._project:
            self._project = project
            self._hidden.clear()
            self._inventories.clear()
        self._target, self._signature, self._active = target, signature, classification
        self._paths = tuple({(item.path, item.metadata.get("terrain_stage", {}).get("mask_path")): item
                             for item in datasets}.values())
        self._show_inventory(self._inventories.get(signature))
        self._apply_classes()
        self.setVisible(classification)
        self._start_inventory()

    def showEvent(self, event):
        super().showEvent(event)
        self._start_inventory()

    def _start_inventory(self):
        if (not self._active or not self.isVisible() or self._job is not None
                or self._signature in self._inventories):
            return
        self._job = _Inventory(self._signature, self._paths)
        self._job.signals.finished.connect(self._inventory_ready)
        self._pool.start(self._job)

    @Slot(object, object)
    def _inventory_ready(self, job, result):
        if job is not self._job:
            return
        self._job = None
        if job.cancelled.is_set() or result is None:
            return
        if isinstance(result, Exception):
            self.status.setText(f"Could not read source classes. {result}")
            return
        self._inventories[job.key] = result
        self._show_inventory(result)
        self._apply_classes()

    def close_inventory(self):
        if self._job is not None:
            self._job.cancelled.set()
            self._job = None
        self._pool.clear()

    def _show_inventory(self, counts):
        hidden = self._hidden.get(self._target, ())
        with QSignalBlocker(self.classes):
            self.classes.clear()
            for code, count in (counts or {}).items():
                name = _NAMES.get(code)
                row = QTreeWidgetItem((f"{code} · {name}" if name else f"Class {code}", f"{count:,}"))
                row.setData(0, _CLASS_ROLE, code)
                color = QPixmap(12, 12)
                color.fill(QColor(*map(int, self._palette[code])))
                row.setIcon(0, QIcon(color))
                if code == 7:
                    row.setToolTip(0, "Class 7 in LAS. WYLAS terrain tools also use this code for classified terrain returns.")
                row.setCheckState(0, Qt.CheckState.Unchecked if code in hidden else Qt.CheckState.Checked)
                self.classes.addTopLevelItem(row)
        self.classes.resizeColumnToContents(0)
        if counts is None:
            self.status.setText("Reading classes from the current cloud…")
        else:
            self.status.setText(f"{len(counts):,} classes in the current cloud" if counts else "The current cloud has no points.")
        self._update_buttons()

    def _class_changed(self, _item, column):
        if column != 0:
            return
        hidden = frozenset(item.data(0, _CLASS_ROLE) for index in range(self.classes.topLevelItemCount())
                           if (item := self.classes.topLevelItem(index)).checkState(0) == Qt.CheckState.Unchecked)
        self._hidden[self._target] = hidden
        self._apply_classes()
        self._update_buttons()

    def _set_all(self, visible):
        counts = self._inventories.get(self._signature, {})
        self._hidden[self._target] = frozenset() if visible else frozenset(counts)
        self._show_inventory(counts)
        self._apply_classes()

    def _apply_classes(self):
        hidden = self._hidden.get(self._target, frozenset())
        counts = self._inventories.get(self._signature)
        if counts and hidden.issuperset(counts):
            hidden = _ALL_CLASSES
        self.cloud_detail.set_classification_hidden({key: hidden for key in self._target} if self._active else {})

    def _update_buttons(self):
        counts = self._inventories.get(self._signature, {})
        hidden = self._hidden.get(self._target, ())
        self.show_all.setEnabled(any(code in hidden for code in counts))
        self.hide_all.setEnabled(any(code not in hidden for code in counts))
