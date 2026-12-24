"""Stream measured display points as the main viewport camera changes."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, QTimer, Signal, Slot


def _contains(outer, inner):
    return (outer[:2] <= inner[:2]).all() and (outer[2:] >= inner[2:]).all()


def allocate_point_budget(capacities, budget):
    """Share a total point limit among sources and redistribute any unused share."""
    remaining = max(0, int(budget))
    quotas = {key: 0 for key in capacities}
    active = {key: max(0, int(count)) for key, count in capacities.items()}
    while active and remaining:
        share, extra = divmod(remaining, len(active))
        exhausted = [key for key, count in active.items() if count <= share]
        if not exhausted:
            quotas.update((key, share + (index < extra)) for index, key in enumerate(active))
            break
        for key in exhausted:
            quotas[key] = active.pop(key)
            remaining -= quotas[key]
    return quotas


def sample_display_points(points, limit):
    """Return a stable selector usable on XYZ and the matching point attributes."""
    limit = int(limit)
    if limit <= 0:
        return slice(0, 0)
    if len(points) <= limit:
        return slice(None)
    return np.linspace(0, len(points) - 1, limit, dtype=np.intp)


@dataclass(frozen=True)
class _Region:
    camera: tuple
    bounds: np.ndarray | None  # None means the entire source is in view, or its extent is unknown.
    visible: Callable[[np.ndarray], np.ndarray]
    projector: object


@dataclass(frozen=True)
class _Details:
    region: _Region
    limit: int
    available: int | None
    complete: bool


def _covered(previous, current):
    if previous.camera == current.camera:
        return True
    return (previous.camera[0] == current.camera[0] == "Top" and previous.bounds is not None
            and current.bounds is not None and _contains(previous.bounds, current.bounds))


def _nearby(previous, current):
    """Let the in-flight read contribute during small camera movements."""
    mode, heading, pitch, z_ratio, scale, x, y, z, width, height = previous.camera
    new_mode, new_heading, new_pitch, new_z_ratio, new_scale, nx, ny, nz, nw, nh = current.camera
    if (mode, z_ratio, width, height) != (new_mode, new_z_ratio, nw, nh):
        return False
    if not .82 <= new_scale / scale <= 1.22:
        return False
    if mode != "Top" and (abs((new_heading - heading + 180) % 360 - 180) > 10 or abs(new_pitch - pitch) > 8):
        return False
    dz = 0. if mode == "Top" else (z - nz) * z_ratio
    return max(scale, new_scale) ** 2 * ((x - nx) ** 2 + (y - ny) ** 2 + dz ** 2) <= 64 ** 2


class _DetailSignals(QObject):
    finished = Signal(object, object)
    progress = Signal(object, str, object)


class _ReadCloud(QRunnable):
    def __init__(self, sources, requested, *, overview=False, refresh=(), hidden_classes=None):
        super().__init__()
        self.sources, self.requested = sources, requested
        self.overview = overview
        self.streaming = {key for key in self.requested if not overview and hasattr(sources[key], "stream_view")}
        self.refresh = self.requested.keys() & refresh
        self.hidden_classes = hidden_classes or {}
        self.cancelled = Event()
        self.signals = _DetailSignals()

    @Slot()
    def run(self):
        results = {}
        for key, (region, limit) in self.requested.items():
            if self.cancelled.is_set():
                break
            try:
                source = self.sources[key]
                if key in self.refresh:
                    if hasattr(source, "invalidate_display_cache"):
                        source.invalidate_display_cache()
                    else:
                        source.invalidate_cache()
                if self.overview:
                    results[key] = source.overview_with_channels(self.cancelled.is_set, limit=limit)
                elif key in self.streaming:
                    class_options = {"hidden_classes": classes} if (classes := self.hidden_classes.get(key)) else {}
                    results[key] = source.stream_view(region.bounds, self.cancelled.is_set, limit=limit,
                                                      camera=region.projector,
                                                      update=lambda result: self.signals.progress.emit(self, key, result),
                                                      **class_options)
                else:
                    results[key] = source.query_view(region.bounds, self.cancelled.is_set, limit=limit,
                                                     visible=region.visible)
            except Exception as error:
                if not self.cancelled.is_set():
                    results[key] = error
        self.signals.finished.emit(self, results)


class CloudDetail(QObject):
    warning = Signal(str)
    activity = Signal(str)

    def __init__(self, viewport, budget=600_000):
        super().__init__(viewport)
        self.view = viewport
        self.budget = max(1, int(budget))
        self.sources = {}
        self._completed = {}
        self._overview_limits = {}
        self._refresh_overview = False
        self._refresh_requested = set()
        self.suspended = False
        self._work_pauses = set()
        self._job = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pool.setThreadPriority(QThread.Priority.LowPriority)
        self._timer = QTimer(self, interval=65, singleShot=True)
        self._timer.timeout.connect(self._start)
        viewport.navigationChanged.connect(self.queue)

    def set_sources(self, sources):
        self.sources = sources
        self._completed.clear()
        self._overview_limits.clear()
        self._refresh_requested.clear()
        self.view.detail_clouds.clear()
        self.view.detail_channels.clear()
        self.view.streaming_clouds.clear()
        if self._job is not None:
            self._job.cancelled.set()
        self.queue()

    def set_budget(self, budget):
        budget = max(1, int(budget))
        if budget != self.budget:
            self.budget = budget
            if self._job is not None:
                self._job.cancelled.set()
            self.refresh_overviews()

    def set_classification_hidden(self, masks):
        """Apply display-only class masks and replenish the streamed point budget."""
        previous = self.view.classification_hidden
        updated = {key: frozenset(codes) for key, codes in masks.items() if codes}
        if updated == previous:
            return
        self.view.classification_hidden = updated
        for key in previous.keys() | updated.keys():
            if previous.get(key) == updated.get(key):
                continue
            self._completed.pop(key, None)
            if len(updated.get(key, ())) == 256:
                self.view.detail_clouds.pop(key, None)
                self.view.detail_channels.pop(key, None)
            self.view.streaming_clouds.add(key)
        if self._job is not None:
            self._job.cancelled.set()
        self.view.update()
        self.queue()

    def refresh_overviews(self):
        self._refresh_overview = True
        self.queue()

    def refresh_display(self):
        """Reread the active display while retaining the current sample until it finishes."""
        active = self.sources.keys() & self.view.visible
        if self.suspended or not self.view.show_points or not active:
            return False
        self._refresh_requested.update(active)
        if self._job is not None:
            self._job.cancelled.set()
        self._timer.stop()
        self._start()
        return True

    def set_suspended(self, suspended):
        was_paused = self._paused
        self.suspended = bool(suspended)
        self._update_pause(was_paused)

    @property
    def _paused(self):
        return self.suspended or bool(self._work_pauses)

    def set_work_paused(self, reason, paused):
        """Give survey and terrain operations precedence over speculative viewport reads."""
        was_paused = self._paused
        if paused:
            self._work_pauses.add(reason)
        else:
            self._work_pauses.discard(reason)
        self._update_pause(was_paused)

    def _update_pause(self, was_paused):
        if self._paused == was_paused:
            return
        if self._paused:
            self._timer.stop()
            if self._job is not None:
                self._job.cancelled.set()
            self.activity.emit("")
        else:
            self.queue()

    def _regions(self):
        view = self.view
        if not view.show_points:
            return {}
        camera = (view.mode, view.heading, view.pitch, view.z_ratio, view.scale, *view.center, view.width(), view.height())
        projector = view.cloud_stream_camera()
        visible = projector.contains_points
        regions = {}
        for key in dict.fromkeys((*view.clouds, *self.sources)):
            if key not in view.visible:
                continue
            extent = view.source_extents.get(key)
            if extent is None or not len(extent):
                regions[key] = _Region(camera, None, visible, projector)
                continue
            bounds = view.cloud_visible_bounds(extent)
            if bounds is None:
                continue
            minimum, maximum = extent.min(axis=0), extent.max(axis=0)
            corners = np.array([(x, y, z) for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1])
                                for z in (minimum[2], maximum[2])])
            regions[key] = _Region(camera, None if visible(corners).all() else bounds, visible, projector)
        return regions

    def _allocation(self, regions=None):
        if regions is None:
            regions = self._regions()
        capacities = {}
        for key, region in regions.items():
            if len(getattr(self.view, "classification_hidden", {}).get(key, ())) == 256:
                capacities[key] = 0
                continue
            current, _ = self.view.clouds.get(key, ((), None))
            count = len(current)
            source_count = 0
            if key in self.sources:
                source_count = int(self.sources[key].dataset.metadata.get("point_count") or self.budget)
                count = max(count, source_count)
            previous = self._completed.get(key)
            if (region.bounds is not None or hasattr(self.sources.get(key), "stream_view")) \
                    and key not in self._refresh_requested:
                if previous is not None and previous.available is not None and _covered(previous.region, region):
                    if previous.region.camera == region.camera:
                        count = min(count, previous.available)
                    elif previous.complete:
                        points = self.view.detail_clouds.get(key)
                        count = min(count, int(region.visible(points).sum()) if 0 < previous.available <= 50_000
                                    and points is not None else previous.available)
                elif 0 < len(current) <= 50_000 and len(current) >= source_count:
                    count = int(region.visible(current).sum())
            capacities[key] = count
        return allocate_point_budget(capacities, self.budget)

    def _wanted_overviews(self, allocation, regions):
        return {key: (regions[key], limit) for key, limit in allocation.items()
                if key in self.sources and not hasattr(self.sources[key], "stream_view")
                and regions[key].bounds is None and limit and
                (key in self._refresh_requested or (self._refresh_overview and limit > max(
                    len(self.view.clouds.get(key, ((), None))[0]), self._overview_limits.get(key, 0))))}

    def _wanted_details(self, allocation, regions):
        requested = {}
        for key, source in self.sources.items():
            limit = allocation.get(key, 0)
            region = regions.get(key)
            points, _ = self.view.clouds.get(key, ((), None))
            count = int(source.dataset.metadata.get("point_count") or 0)
            if not limit or region is None or (region.bounds is None and not hasattr(source, "stream_view")):
                continue
            if key not in self._refresh_requested:
                if count and len(points) >= count:
                    continue
                previous = self._completed.get(key)
                if previous is not None:
                    if previous.complete and (previous.available == count or _covered(previous.region, region)):
                        continue
                    if previous.region.camera == region.camera and previous.limit >= limit:
                        continue
            requested[key] = region, limit
        return requested

    def _trim_offscreen_overviews(self, regions):
        # Keep a small coarse fallback for the first frame after panning back to a cloud.
        offscreen = {key: min(len(self.view.clouds[key][0]), 25_000) for key in self.sources
                     if key not in regions and key in self.view.clouds}
        for key, limit in allocate_point_budget(offscreen, min(self.budget, 100_000)).items():
            points, color = self.view.clouds[key]
            if len(points) <= limit:
                continue
            take = sample_display_points(points, limit)
            self.view.clouds[key] = points[take].copy(), color
            self.view.cloud_channels[key] = {name: values[take].copy()
                                             for name, values in self.view.cloud_channels.get(key, {}).items()}
            self._overview_limits.pop(key, None)

    def queue(self):
        if self._paused:
            return
        regions = self._regions()
        allocation = self._allocation(regions)
        for key in list(self.view.detail_clouds):
            region = regions.get(key)
            previous = self._completed.get(key)
            if region is not None and hasattr(self.sources.get(key), "stream_view"):
                if previous is None or not previous.complete or not _covered(previous.region, region):
                    if previous is None or previous.region.camera != region.camera:
                        self.view.streaming_clouds.add(key)
                continue
            if region is None or region.bounds is None or previous is None or not _covered(previous.region, region):
                self.view.detail_clouds.pop(key)
                self.view.detail_channels.pop(key, None)
                self.view.streaming_clouds.discard(key)
                self._completed.pop(key, None)
                self.view.update()
        job = self._job
        if job is not None:
            if job.overview:
                stale = any(regions.get(key) is None or regions[key].bounds is not None or allocation.get(key) != limit
                            for key, (_, limit) in job.requested.items())
            else:
                stale = any(key not in regions or allocation.get(key) != limit or
                            (not _nearby(region, regions[key]) if key in job.streaming
                             else region.camera != regions[key].camera)
                            for key, (region, limit) in job.requested.items())
            if stale:
                job.cancelled.set()
        if not self._timer.isActive():
            self._timer.start()

    def _start(self):
        if self._paused or self._job is not None:
            return
        regions = self._regions()
        self._trim_offscreen_overviews(regions)
        allocation = self._allocation(regions)
        if requested := self._wanted_details(allocation, regions):
            self._submit(_ReadCloud(self.sources, requested, refresh=self._refresh_requested,
                                    hidden_classes=getattr(self.view, "classification_hidden", {})))
        elif overviews := self._wanted_overviews(allocation, regions):
            self._submit(_ReadCloud(self.sources, overviews, overview=True, refresh=self._refresh_requested))
        else:
            self.activity.emit("")

    def _submit(self, job):
        self._job = job
        job.signals.finished.connect(self._commit)
        job.signals.progress.connect(self._progress)
        self.activity.emit("Loading cloud overview…" if job.overview else "Streaming visible cloud detail…")
        self._pool.start(job)

    def _show_detail(self, key, result):
        self.view.clouds.setdefault(key, (np.empty((0, 3)), None))
        self.view.detail_clouds[key] = result.xyz
        self.view.detail_channels[key] = result.channels
        self.view.preview_active = True

    @Slot(object, str, object)
    def _progress(self, job, key, result):
        if self._paused or job is not self._job or job.cancelled.is_set() or key not in self.view.visible:
            return
        self._completed.pop(key, None)
        self.view.streaming_clouds.add(key)
        self._show_detail(key, result)
        self.view.update()

    @Slot(object, object)
    def _commit(self, job, results):
        if job is not self._job:
            return
        self._job = None
        if not job.cancelled.is_set():
            regions = self._regions() if job.streaming else {}
            for key, result in results.items():
                self._refresh_requested.discard(key)
                region, limit = job.requested[key]
                if job.overview:
                    self._overview_limits[key] = limit
                else:
                    healthy = not isinstance(result, Exception)
                    self._completed[key] = _Details(region, limit, result.available if healthy else None,
                                                     result.complete if healthy else False)
                if isinstance(result, Exception):
                    self.warning.emit(f"{self.sources[key].dataset.name} · {result}")
                    continue
                overview, color = self.view.clouds.get(key, (np.empty((0, 3)), None))
                if job.overview:
                    points, channels = result
                    if key in job.refresh or len(points) >= len(overview):
                        self.view.clouds[key] = points, color
                        self.view.cloud_channels[key] = channels
                        self.view.preview_active = True
                else:
                    if key in job.streaming:
                        current = regions.get(key)
                        if current is None:
                            continue
                        if result.complete and _covered(region, current):
                            self.view.streaming_clouds.discard(key)
                        else:
                            self.view.streaming_clouds.add(key)
                        self._show_detail(key, result)
                    elif len(result.xyz):
                        self._show_detail(key, result)
                    else:
                        self.view.detail_clouds.pop(key, None)
                        self.view.detail_channels.pop(key, None)
            self.view.update()
        if not self._timer.isActive():
            self._start()
