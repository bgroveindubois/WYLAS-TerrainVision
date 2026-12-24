"""Read a native-resolution imagery window for the active TOPO Top cube."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtGui import QImage

from draft_imagery import read_image_detail
from project_import import ImportCancelled


_CACHED_WINDOWS = 4
_CACHE_BYTES = 64 * 1024 * 1024


class _DetailSignals(QObject):
    ready = Signal(object, object)


class _ReadDetail(QRunnable):
    def __init__(self, request, project, datasets):
        super().__init__()
        self.request, self.project, self.datasets = request, project, datasets
        self.cancelled = Event()
        self.signals = _DetailSignals()

    @Slot()
    def run(self):
        images = []
        try:
            for source in self.datasets:
                if self.cancelled.is_set():
                    break
                try:
                    result = read_image_detail(source, self.project, self.request[1], cancelled=self.cancelled.is_set)
                except ImportCancelled:
                    break
                except (OSError, ValueError, RuntimeError):
                    result = None
                if result is not None and not self.cancelled.is_set():
                    rgba = np.ascontiguousarray(result.rgba)
                    height, width = rgba.shape[:2]
                    image = QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
                    images.append((image, result.corners))
        finally:
            self.signals.ready.emit(self, images)


class OrthoDetail(QObject):
    def __init__(self, workspace):
        super().__init__(workspace)
        self.workspace = workspace
        self.overviews = ()
        self.project = None
        self.sources = ()
        self.key = None
        self.frame = None
        self.paused = False
        self.active = None
        self.cache = None
        self._windows = []
        self.applied = None
        self.controls = workspace.plan_imagery
        self.controls.changed.connect(self.request)

    def set_overviews(self, images):
        self.overviews = tuple(images)
        self.applied = None
        self._display()

    def set_sources(self, project, datasets):
        datasets = tuple(datasets)
        key = (str(project.settings.get("project_crs")), project.settings.get("horizontal_unit"),
               repr(project.settings.get("grid_ground")), tuple(
                   (item.id, item.path, item.crs, item.coordinate_mode, item.horizontal_unit, item.horizontal_scale,
                    item.space, repr(item.registrations), self._stamp(item.path)) for item in datasets))
        if key == self.key:
            return
        if self.active is not None:
            self.active.cancelled.set()
        self.key = key
        self.cache = None
        self._windows.clear()
        self.sources = deepcopy(datasets)
        self.project = replace(project, settings=deepcopy(project.settings), datasets=deepcopy(project.datasets),
                               features=[], draft_shots=[], history=[], survey_control=[], survey_adjustments=[])
        self.applied = None
        self._display()

    @staticmethod
    def _stamp(path):
        try:
            stat = path.stat()
            return stat.st_size, stat.st_mtime_ns
        except OSError:
            return None

    def set_frame(self, frame):
        self.frame = frame
        self.request()

    def set_paused(self, paused):
        self.paused = paused
        if paused and self.active is not None:
            self.active.cancelled.set()
        if not paused:
            self.request()

    def _bounds(self):
        width = self.frame.stats["cube_width_m"]
        half = width / 2
        xy = self.frame.from_local([(x, y, 0.) for x in (-half, half) for y in (-half, half)])[:, :2]
        return xy.min(axis=0), xy.max(axis=0), width

    def _covered(self, request, low, high, width):
        return (request[0] == self.key and np.all(low >= request[1][:2]) and np.all(high <= request[1][2:])
                and width >= request[2] * .72)

    def request(self):
        if self.paused or self.frame is None or not self.sources or not self.workspace.isVisible():
            return
        if self.controls.overlays() is None:
            if self.active is not None:
                self.active.cancelled.set()
            return
        low, high, width = self._bounds()
        for index, entry in enumerate(self._windows):
            if self._covered(entry[0], low, high, width):
                self.cache = entry
                self._windows.insert(0, self._windows.pop(index))
                self._display()
                return
        self._display()
        if self.active is not None:
            if not self._covered(self.active.request, low, high, width):
                self.active.cancelled.set()
            return
        margin = (high - low) * .14
        request = self.key, (*tuple(low - margin), *tuple(high + margin)), width
        self.active = job = _ReadDetail(request, self.project, self.sources)
        job.signals.ready.connect(self._finish)
        self.workspace.set_preview_busy(self, True)
        QThreadPool.globalInstance().start(job)

    def _display(self):
        matching = self.frame is not None and self.cache is not None and self._covered(self.cache[0], *self._bounds())
        version = self.cache[0] if matching else "overview"
        if self.applied == version:
            return
        self.applied = version
        if matching and self.cache[1]:
            name = self.overviews[0][0] if self.overviews else self.controls.source.currentText()
            self.controls.set_images(((name, self.cache[1]),))
        else:
            self.controls.set_images(self.overviews)

    @Slot(object, object)
    def _finish(self, job, images):
        if self.active is not job:
            return
        self.active = None
        self.workspace.set_preview_busy(self, False)
        if not job.cancelled.is_set() and job.request[0] == self.key:
            self.cache = job.request, tuple(images)
            self._windows.insert(0, self.cache)
            total = 0
            for index, (_, tiles) in enumerate(self._windows):
                total += sum(image.sizeInBytes() for image, _ in tiles)
                if index >= _CACHED_WINDOWS or (index > 0 and total > _CACHE_BYTES):
                    del self._windows[index:]
                    break
        if not self.paused:
            self.request()
