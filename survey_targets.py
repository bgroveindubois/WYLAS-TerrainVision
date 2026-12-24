"""Logical survey targets and a shared TOPO clip over their managed tiles."""

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from cloud_detail import allocate_point_budget
from draft_imagery import IMAGERY_KIND
from geo_io import _dataset_crs, _geodetic, _horizontal
from point_budget import DEFAULT_POINT_BUDGET
from topo_render import _Cloud, _PlanRotation, _check, _xy_bounds


CLOUD_TARGET_SETTING = "survey_cloud_target"
IMAGERY_TARGET_SETTING = "survey_imagery_target"
CLOUD_KINDS = {"LAS", "LAZ"}
_ROW_BITS = 48
_ROW_MASK = (1 << _ROW_BITS) - 1


def grouped_targets(project, *, imagery=False):
    """Return target keys, labels and tile IDs in project order."""
    kinds = {IMAGERY_KIND} if imagery else CLOUD_KINDS
    grouped = {}
    for dataset in project.datasets:
        if dataset.kind not in kinds or dataset.missing:
            continue
        group = dataset.group.strip()
        key = f"group:{group.casefold()}" if group else dataset.id
        if key not in grouped:
            grouped[key] = group or dataset.name, []
        grouped[key][1].append(dataset.id)
    return [(key, f"{name} ({len(ids)} {'tile' if len(ids) == 1 else 'tiles'})" if key.startswith("group:") else name, ids)
            for key, (name, ids) in grouped.items()]


def _target_key(choice, options):
    if isinstance(choice, str):
        if choice in options:
            return choice
        choice = [choice] if choice else []
    members = set(() if choice is None else choice)
    return next((key for key, ids in options.items() if members and members.issubset(ids)), "")


def default_targets(project):
    """Resolve target keys without persisting automatically chosen defaults."""
    clouds = {key: ids for key, _, ids in grouped_targets(project)}
    images = {key: ids for key, _, ids in grouped_targets(project, imagery=True)}
    return _default_keys(project, clouds, images)


def _default_keys(project, clouds, images):
    primary = project.primary
    default_cloud = _target_key(primary.id, clouds) if primary is not None else ""
    recent_image = next((dataset.id for dataset in reversed(project.datasets)
                         if dataset.kind == IMAGERY_KIND and not dataset.missing), "")
    return (_target_key(project.settings.get(CLOUD_TARGET_SETTING, default_cloud or next(iter(clouds), "")), clouds),
            _target_key(project.settings.get(IMAGERY_TARGET_SETTING, recent_image), images))


class RenderTargets(QWidget):
    """Select the point-cloud and imagery targets displayed in the drafting view."""

    changed = Signal(str, str)
    refreshRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("surveyRenderTargets")
        self.cloud = QComboBox(objectName="surveyCloudTarget")
        self.imagery = QComboBox(objectName="surveyImageryTarget")
        self.refresh_button = QPushButton("Refresh cloud", objectName="refreshSurveyCloud")
        self.refresh_button.setToolTip("Read the selected cloud again without moving the view (F5).")
        self.refresh_button.clicked.connect(self.refreshRequested.emit)
        self._options = ({}, {})
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 4, 6, 4)
        for label, combo in (("Point cloud", self.cloud), ("Imagery", self.imagery)):
            text = QLabel(label)
            text.setBuddy(combo)
            combo.setAccessibleName(label)
            combo.setMinimumContentsLength(16)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            combo.currentIndexChanged.connect(self._emit_selection)
            row.addWidget(text)
            row.addWidget(combo, 1)
            if combo is self.cloud:
                row.addWidget(self.refresh_button)
        self.set_project(None)

    def _emit_selection(self):
        self.refresh_button.setEnabled(bool(self.cloud.currentData()))
        self.changed.emit(*self.selection())

    def set_project(self, project):
        """Refresh choices from project data and stored render target keys."""
        choices = (grouped_targets(project), grouped_targets(project, imagery=True)) if project is not None else ([], [])
        self._options = tuple({key: ids for key, _, ids in options} for options in choices)
        selection = _default_keys(project, *self._options) if project is not None else ("", "")
        for combo, options, value, none in zip((self.cloud, self.imagery), choices, selection,
                                               ("No point cloud", "No imagery"), strict=True):
            with QSignalBlocker(combo):
                combo.clear()
                combo.addItem(none, "")
                for key, label, _ in options:
                    combo.addItem(label, key)
                combo.setCurrentIndex(max(0, combo.findData(value)))
                combo.setEnabled(bool(options))
        self.refresh_button.setEnabled(bool(self.cloud.currentData()))

    def selection(self):
        """Return current cloud and image target keys; empty key means none."""
        return self.cloud.currentData() or "", self.imagery.currentData() or ""

    def selected_ids(self):
        """Return managed cloud and image IDs for the current logical targets."""
        return tuple(list(options.get(key, ())) for options, key in zip(self._options, self.selection(), strict=True))

    def set_selection(self, cloud_ids=None, imagery_ids=None):
        """Select by target key or managed member IDs. Pass an empty string or list to clear."""
        before = self.selection()
        for combo, options, choice in zip((self.cloud, self.imagery), self._options, (cloud_ids, imagery_ids), strict=True):
            if choice is not None:
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(max(0, combo.findData(_target_key(choice, options))))
        if self.selection() != before:
            self._emit_selection()


def _project_xy_extent(source):
    """Bound a tile only if the raw header is current and its XY conversion can be bounded."""
    dataset, frame = source.dataset, source.frame
    metadata = dataset.metadata
    bounds = np.asarray(metadata.get("bounds", ()), dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        return None, None
    stamp = dataset.path.stat()
    signature = stamp.st_size, stamp.st_mtime_ns
    if signature != (metadata.get("size_bytes"), metadata.get("modified_ns")):
        return None, None
    if dataset.coordinate_mode == "source":
        source_crs = _dataset_crs(dataset)
        project_crs = frame.project_crs
        if _geodetic(_horizontal(source_crs)) and _geodetic(_horizontal(project_crs)) and not source_crs.equals(
                project_crs, ignore_axis_order=True):
            # A curved or height-dependent reprojection cannot safely use just the header corners.
            return None, None
    corners = np.array([[x, y] for x in bounds[:, 0] for y in bounds[:, 1]])
    project_xy = frame.to_project_xy(corners, replace(dataset, registrations=[]))
    bounds = np.r_[project_xy.min(axis=0), project_xy.max(axis=0)]
    if dataset.registrations:
        from survey_registration import forward_registration_bounds

        horizontal = frame.horizontal_factor
        for adjustment in dataset.registrations:
            bounds = np.asarray(forward_registration_bounds(adjustment["recipe"], bounds * horizontal)) / horizontal
    slack = np.maximum(np.abs(bounds), 1.) * 1e-12
    return bounds + slack * [-1, -1, 1, 1], signature


class GroupedTopoSource:
    """Read a survey as multiple original LAS/LAZ tiles without merging their files."""

    def __init__(self, sources, *, key, label, max_points=DEFAULT_POINT_BUDGET):
        self.sources = tuple(sorted(sources, key=lambda source: source.dataset.id))
        if not self.sources or len(self.sources) >= 1 << (63 - _ROW_BITS):
            raise ValueError("A TOPO group needs between one and 32,767 tiles.")
        self._by_id = {source.dataset.id: source for source in self.sources}
        if len(self._by_id) != len(self.sources):
            raise ValueError("A TOPO group cannot contain repeated tile IDs.")
        first = self.sources[0]
        self.frame, self.factors = first.frame, first.factors
        if any(not np.array_equal(source.factors, self.factors) or source.frame.project_crs != self.frame.project_crs
               for source in self.sources):
            raise ValueError("Grouped TOPO tiles must use the same project coordinates and units.")
        self.radius_m, self.max_points = first.radius_m, int(max_points)
        self._capacities = {tile: int(source.dataset.metadata.get("point_count") or 0)
                           for tile, source in self._by_id.items()}
        self.dataset = replace(first.dataset, id=key, name=label,
                               metadata={"point_count": sum(self._capacities.values()), "tile_ids": list(self._by_id)})
        self._tile_number = {tile: number for number, tile in enumerate(self._by_id)}
        self._extents = {tile: _project_xy_extent(source) for tile, source in self._by_id.items()}

    @property
    def available_modes(self):
        return set.intersection(*(source.available_modes for source in self.sources))

    def invalidate_cache(self):
        for source in self.sources:
            source.invalidate_cache()

    def center(self):
        centers = np.array([source.center() for source in self.sources])
        extents = [bounds for bounds, _ in self._extents.values() if bounds is not None]
        low = np.min([bounds[:2] for bounds in extents] + [centers[:, :2].min(axis=0)], axis=0)
        high = np.max([bounds[2:] for bounds in extents] + [centers[:, :2].max(axis=0)], axis=0)
        return np.r_[(low + high) / 2., np.median(centers[:, 2])]

    def provenance_for_row(self, encoded_row):
        """Return the original managed tile ID and the source record number."""
        encoded_row = int(encoded_row)
        return self.sources[encoded_row >> _ROW_BITS].dataset.id, encoded_row & _ROW_MASK

    def _intersecting(self, bounds, cancelled):
        tiles = {}
        for tile, source in self._by_id.items():
            _check(cancelled)
            extent, known_stamp = self._extents[tile]
            if extent is not None and (np.any(extent[:2] > bounds[2:]) or np.any(extent[2:] < bounds[:2])):
                stamp = source.dataset.path.stat()
                if (stamp.st_size, stamp.st_mtime_ns) == known_stamp:
                    continue
            tiles[tile] = source
        return tiles

    def iter_cube_points(self, center, radius_m, rotation, cancelled):
        half_width = radius_m * (abs(rotation.cosine) + abs(rotation.sine)) / self.factors[0]
        for source in self._intersecting(np.r_[center[:2] - half_width, center[:2] + half_width], cancelled).values():
            yield from source.iter_cube_points(center, radius_m, rotation, cancelled)

    def read_xy_exact(self, bounds, cancelled=lambda: False):
        """Return the unsampled project XYZ of every intersecting tile in an XY rectangle."""
        bounds = _xy_bounds(bounds)
        tiles = self._intersecting(bounds, cancelled)
        points = [source.read_xy_exact(bounds, cancelled) for source in tiles.values()]
        _check(cancelled)
        return np.concatenate(points) if points else np.empty((0, 3), dtype=float)

    def clip(self, center, radius_m, cancelled, *, limit=None, rotation_deg=0.):
        """Clip a rotated physical cube and share a single budget among intersecting tiles."""
        limit = self.max_points if limit is None else int(limit)
        center = np.asarray(center, dtype=float).reshape(3)
        if not np.isfinite(center).all() or not np.isfinite(radius_m) or radius_m <= 0 or limit < 1:
            raise ValueError("A grouped TOPO clip needs a finite center, positive radius and positive point budget.")
        rotation = _PlanRotation(rotation_deg)
        half_width = radius_m * (abs(rotation.cosine) + abs(rotation.sine)) / self.factors[0]
        tiles = self._intersecting(np.r_[center[:2] - half_width, center[:2] + half_width], cancelled)
        initial = allocate_point_budget({tile: self._capacities[tile] or limit for tile in tiles}, limit)
        clips = {tile: source.clip(center, radius_m, cancelled, limit=max(1, initial[tile]), rotation_deg=rotation.degrees)
                 for tile, source in tiles.items()}
        capacity = {tile: clip.count for tile, clip in clips.items()}
        quotas = allocate_point_budget(capacity, limit)
        retained = []
        for tile, clip in clips.items():
            _check(cancelled)
            quota = quotas[tile]
            if not quota:
                continue
            if len(clip.xyz) < quota:
                clip = tiles[tile].clip(center, radius_m, cancelled, limit=quota, rotation_deg=rotation.degrees)
            clip = clip.limited(quota)
            if np.any(clip.source_rows > _ROW_MASK) or np.any(clip.source_rows < 0):
                raise ValueError("The source LAS record number is out of range for a grouped TOPO clip.")
            rows = (np.int64(self._tile_number[tile]) << _ROW_BITS) | clip.source_rows.astype(np.int64)
            retained.append(_Cloud(clip.xyz, rows, clip.channels, clip.count))
        if not retained:
            return _Cloud(np.empty((0, 3)), np.empty(0, dtype=np.int64), {}, 0)
        common = set.intersection(*(set(clip.channels) for clip in retained))
        return _Cloud(np.concatenate([clip.xyz for clip in retained]), np.concatenate([clip.source_rows for clip in retained]),
                      {key: np.concatenate([clip.channels[key] for clip in retained]) for key in common}, sum(capacity.values()))
