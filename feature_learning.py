"""Application-scoped learning controls and read-only TOPO suggestions."""

from dataclasses import replace
from pathlib import Path
import sqlite3
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot

from feature_learning_ui import FeatureLearningDialog
from feature_library import (automated_library_summary, create_library, export_library, import_library, library_examples,
                             library_identity, library_summary, pending_recipes, prepare_saved_automated_project,
                             prepare_saved_project, project_key, publish_automated_project, publish_descriptors, publish_project)
from feature_matcher import FeatureMatchCancelled, NEIGHBORHOOD_RADII_M, suggest_features, valid_descriptor
from geo_io import CoordinateFrame
from learning_appearance import ortho_evidence, rescore_appearance
from survey_keymaps import PROJECT_KEY, KeymapProfile, feature_roles
from survey_targets import GroupedTopoSource
from topo_render import TopoRenderCancelled, TopoSource
from topo_standards import standards_for


_LIBRARY_KEY = "featureLearningLibrary"
_ENABLED_KEY = "featureLearningEnabled"
_AUTOMATED_KEY = "featureLearningAutomatedEnabled"
_SENSOR_KEY = "featureLearningSensor"
_ERRORS = (OSError, sqlite3.Error, TypeError, ValueError)


def _training_targets(profile):
    by_feature = {}
    by_code_layer = {}
    for key, rule in feature_roles(profile.standards):
        if feature := profile.layout.bindings.get(key):
            is_point = rule.geometry == "point"
            layer = rule.point_style_for_export()[0] if is_point else rule.layer
            target = rule.code, layer, is_point and profile.standards.code_for(rule.code).also_point
            by_feature.setdefault(feature, set()).add(target)
            by_code_layer.setdefault((rule.code, layer.casefold()), set()).add(feature)
    return {feature: (code, layer, point_only) for feature, targets in by_feature.items() if len(targets) == 1
            for code, layer, point_only in targets if len(by_code_layer[code, layer.casefold()]) == 1}


class _JobSignals(QObject):
    finished = Signal(object, str)


class _Job(QRunnable):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.cancelled = Event()
        self.signals = _JobSignals()

    @Slot()
    def run(self):
        try:
            value = self.task(self.cancelled.is_set)
        except (FeatureMatchCancelled, TopoRenderCancelled):
            self.signals.finished.emit(None, "Operation cancelled.")
        except Exception as error:
            self.signals.finished.emit(None, str(error))
        else:
            self.signals.finished.emit(value, "")


class FeatureLearning:
    def __init__(self, host):
        self.host = host
        self.dialog = None
        stored = self.host.prefs.value(_LIBRARY_KEY, "", type=str)
        self.path = Path(stored) if stored else None
        self.library_id = None
        self._scan = self._transfer = None
        self._scan_scope = None
        self._builds = {}
        if self.path is not None:
            try:
                self.library_id = library_identity(self.path)
            except _ERRORS:
                pass

    @property
    def enabled(self):
        return self.host.prefs.value(_ENABLED_KEY, False, type=bool)

    @property
    def automated_enabled(self):
        return self.host.prefs.value(_AUTOMATED_KEY, False, type=bool)

    @property
    def sensor_tag(self):
        return self.host.prefs.value(_SENSOR_KEY, "", type=str)

    @property
    def sensor(self):
        return self.sensor_tag or self.host.project.settings.get("sensor") or "Unspecified sensor"

    def sensor_for(self, source):
        if source is None:
            return self.sensor
        metadata = {item.id: item.metadata for item in self.host.project.datasets}
        return self._combine_sensors(metadata.get(tile.dataset.id, tile.dataset.metadata)
                                     for tile in getattr(source, "sources", (source,)))

    def sensor_for_source_ids(self, source_ids):
        ids = {source_ids} if isinstance(source_ids, str) else set(source_ids or ())
        return self._combine_sensors(item.metadata for item in self.host.project.datasets if item.id in ids)

    def _combine_sensors(self, metadata):
        names = [str(item.get("capture_sensor") or self.sensor).strip() or self.sensor for item in metadata]
        if not names:
            return self.sensor
        unique = {name.casefold(): name for name in names}
        return names[0] if len(unique) == 1 else "Mixed sensors · " + " + ".join(unique[key] for key in sorted(unique))

    def capture_config(self, source=None):
        if self.enabled and self.library_id is not None:
            return dict(library_id=self.library_id, sensor=self.sensor_for(source))
        return None

    def automated_capture_config(self, source_ids=None, *, fallback_sensor=None):
        if self.automated_enabled and self.library_id is not None:
            return dict(library_id=self.library_id, sensor=fallback_sensor or self.sensor_for_source_ids(source_ids))
        return None

    def show(self):
        if self.dialog is None:
            dialog = self.dialog = FeatureLearningDialog(self.host)
            dialog.profileChosen.connect(self._open)
            dialog.profileCreated.connect(lambda path: self._open(path, create=True))
            dialog.captureChanged.connect(self._set_enabled)
            dialog.automatedCaptureChanged.connect(self._set_automated_enabled)
            dialog.sensorChanged.connect(self._set_sensor)
            dialog.scanRequested.connect(self.scan)
            dialog.previewRequested.connect(self.preview)
            dialog.importRequested.connect(lambda path: self._copy_library(path, exporting=False))
            dialog.exportRequested.connect(lambda path: self._copy_library(path, exporting=True))
        self.refresh()
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def _message(self, message):
        if self.dialog is not None:
            self.dialog.set_message(message)
        self.host.log(message)

    def refresh(self):
        if self.dialog is None:
            return
        try:
            summaries = library_summary(self.path) if self.library_id else ()
            automated = automated_library_summary(self.path) if self.library_id else ()
            size = self.path.stat().st_size if self.library_id else 0
        except _ERRORS as error:
            self.dialog.set_profile_state(None, False, (), sensor=self.sensor_tag)
            self.dialog.set_automated_state(False, ())
            self.dialog.set_message(f"Open your feature learning library again. {error}")
            return
        self.dialog.set_profile_state(self.path if self.library_id else None, self.enabled, summaries,
                                      sensor=self.sensor_tag, size_bytes=size)
        self.dialog.set_automated_state(self.automated_enabled, automated)

    def _open(self, path, *, create=False):
        try:
            path = Path(path).resolve()
            if create:
                create_library(path)
            identity = library_identity(path)
        except _ERRORS as error:
            self._message(str(error))
            return
        self.reset_view()
        self.path, self.library_id = path, identity
        self.host.prefs.setValue(_LIBRARY_KEY, str(path))
        self.host.prefs.sync()
        self.refresh()
        self._message(f"Opened {path.name}. Choose the training tracks you want to collect.")

    def _set_enabled(self, enabled):
        self.host.prefs.setValue(_ENABLED_KEY, bool(enabled))
        self.host.prefs.sync()
        if not enabled:
            self.reset_view()
            for job in self._builds.values():
                job.cancelled.set()
        self.refresh()
        self._message("Manual Virtual Survey Training is on. Project Save updates the library." if enabled else
                      "Manual Virtual Survey Training is off.")

    def _set_automated_enabled(self, enabled):
        self.host.prefs.setValue(_AUTOMATED_KEY, bool(enabled))
        self.host.prefs.sync()
        self.refresh()
        self._message("Automated Training is on. Project Save publishes reviewed and corrected features." if enabled else
                      "Automated Training is off.")

    def _set_sensor(self, sensor):
        self.host.prefs.setValue(_SENSOR_KEY, sensor)
        self.host.prefs.sync()
        self.reset_view()
        self.refresh()
        self._message(f"Sensor for the next examples and searches · {self.sensor}")

    def reset_view(self):
        self._scan_scope = None
        if self._scan is not None:
            self._scan.cancelled.set()
        if self.dialog is not None:
            self.dialog.set_suggestions(())

    def close(self):
        self.reset_view()
        for job in self._builds.values():
            job.cancelled.set()

    def _copy_library(self, destination, *, exporting):
        if self.library_id is None or self._transfer is not None:
            return
        path = self.path
        action = export_library if exporting else import_library
        job = self._transfer = _Job(lambda _cancelled: action(path, destination))
        self.dialog.set_scan_state(True)
        self.dialog.set_message("Exporting the training library…" if exporting else "Importing training examples…")

        def finished(result, error):
            self._transfer = None
            self.dialog.set_scan_state(False)
            self.refresh()
            self._message(error or (f"Exported {result.name}." if exporting else f"Imported {result:,} project snapshots."))

        job.signals.finished.connect(finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def prepare_save(self, snapshot):
        if self.library_id is None:
            return None
        manual = self.enabled and prepare_saved_project(snapshot, self.library_id)
        automated = self.automated_enabled and prepare_saved_automated_project(snapshot, self.library_id)
        if manual or automated:
            return self.path, self.library_id, manual, automated
        return None

    def saved(self, snapshot, target):
        if target is None:
            return
        path, identity, manual, automated = target
        manual_published = False
        if manual:
            manual_published = self._publish_track(publish_project, snapshot, path, identity, "Manual Virtual Survey Training")
        if automated:
            self._publish_track(publish_automated_project, snapshot, path, identity, "Automated Training")
        self.refresh()
        if not manual_published:
            return
        key = path, project_key(snapshot, identity)
        # The project and labels are durable at this point. Missing geometry can be filled from managed sources.
        if previous := self._builds.get(key):
            previous.cancelled.set()
        job = self._builds[key] = _Job(lambda cancelled: self._enrich(snapshot, path, key[1], cancelled))

        def finished(_count, error):
            if self._builds.get(key) is job:
                self._builds.pop(key, None)
            if error and not job.cancelled.is_set():
                self._message(f"Training neighborhoods could not be completed · {error}")
            self.refresh()

        job.signals.finished.connect(finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def _publish_track(self, publish, snapshot, path, identity, name):
        try:
            publish(snapshot, path, identity)
        except _ERRORS as error:
            self.host.status.setText("Project saved. Training library needs attention.")
            self._message(f"Project saved. {name} could not update the library · {error}")
            return False
        return True

    @staticmethod
    def _enrich(project, path, project_id, cancelled):
        from training_capture import fill_training_descriptor

        pending = pending_recipes(path, project_id)
        datasets = {item.id: item for item in project.datasets if item.kind in {"LAS", "LAZ"} and not item.missing}
        sources = {}
        filled, published = [], 0
        for shot, recipe, context in pending:
            if cancelled():
                return 0
            ids = tuple(sorted(set(context.get("source_ids", ()))))
            if not ids or any(key not in datasets for key in ids):
                continue
            if ids not in sources:
                frame = CoordinateFrame(project, project.primary or datasets[ids[0]])
                tiles = [TopoSource(replace(datasets[key], classification="all"), frame) for key in ids]
                sources[ids] = tiles[0] if len(tiles) == 1 else GroupedTopoSource(tiles, key="training", label="Training tiles")
            try:
                result = fill_training_descriptor(context, sources[ids], cancelled)
            except (OSError, ValueError):
                continue
            descriptor = result.get("descriptor")
            if valid_descriptor(descriptor):
                filled.append((shot, recipe, descriptor))
            if len(filled) == 16 and not cancelled():
                publish_descriptors(path, project_id, filled)
                published += len(filled)
                filled.clear()
        if filled and not cancelled():
            publish_descriptors(path, project_id, filled)
            published += len(filled)
        return published

    def _workspace(self):
        workspace = self.host.drafting.workspace
        if (workspace is None or not workspace.isVisible() or workspace.sample is None or workspace.candidate is None or
                workspace.editing or workspace._geometry_pick or workspace._cloud_match or workspace._render_paused or
                self.host.drafting.command or self.host.cad_edit.active):
            return None
        return workspace

    def _scope(self, workspace):
        project = self.host.project
        return (id(project), self.library_id, self.sensor_for(workspace.sample), id(workspace), id(workspace.sample),
                workspace._revision, tuple(workspace.candidate), id(project.settings.get(PROJECT_KEY)),
                id(project.settings.get("draft_standards")))

    def scan(self):
        if self._scan is not None or self._transfer is not None:
            return
        if not self.capture_config():
            self._message("Turn on Manual Virtual Survey Training and choose a library to search.")
            return
        workspace = self._workspace()
        if workspace is None:
            self._message("Pick a point in TOPO LAS before searching near it.")
            return
        source, scope = workspace.sample, self._scope(workspace)
        path, sensor = self.path, self.sensor_for(source)
        project = self.host.project
        profile = KeymapProfile.from_project(project, standards_for(project))
        targets = _training_targets(profile) if PROJECT_KEY in project.settings else None
        center = workspace.candidate.copy()
        controls = workspace.render_controls
        cube_radius = controls.cube.value() * controls.factor / 2.
        reach = min(cube_radius, 1. + NEIGHBORHOOD_RADII_M[-1])
        search = min(1., reach * .55)
        if reach - search < NEIGHBORHOOD_RADII_M[0]:
            self._message("Increase the TOPO cube width to include more measured context.")
            return

        def find(cancelled):
            examples = library_examples(path, sensor, canonical_targets=targets)
            if not examples:
                return (), (), f"Save manual shots for {sensor} to start building examples."
            cloud = source.clip(center, reach, cancelled, limit=90_000)
            frame = source.frame
            ranked = suggest_features(frame.project_to_metric(cloud.xyz), frame.project_to_metric(center), examples,
                                      channels=cloud.channels, coverage_radius_m=reach, search_radius_m=search,
                                      cancelled=cancelled)
            return ranked, examples, ("Review a suggested position in TOPO LAS before recording." if ranked else
                                      "No sufficiently supported match in this cube. Save more examples or try a different area.")

        job = self._scan = _Job(find)
        self._scan_scope = None
        self.dialog.set_scan_state(True)

        def finished(result, error):
            self._scan = None
            self.dialog.set_scan_state(False)
            active = self._workspace()
            if job.cancelled.is_set() or active is None or self._scope(active) != scope:
                self.dialog.set_message("Search again for the current TOPO position.")
                return
            if error:
                self._message(error)
                return
            ranked, examples, message = result
            frame = source.frame
            ranked = rescore_appearance(ranked, examples, lambda xyz: ortho_evidence(active, frame.from_metric(xyz)))
            roles = {(item["code"], item["layer"]): item["point_only"] for item in examples if "point_only" in item}
            rows = [dict(code=item.code, layer=item.layer, score=item.score, examples=item.example_count,
                         point_only=roles.get((item.code, item.layer)),
                         xyz=frame.from_metric(item.xyz_m).tolist()) for item in ranked]
            self._scan_scope = scope
            self.dialog.set_suggestions(rows)
            self.dialog.set_message(message)

        job.signals.finished.connect(finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def preview(self, row):
        workspace = self._workspace()
        if workspace is None or self._scan_scope != self._scope(workspace):
            self.reset_view()
            self._message("Search again before previewing a suggestion at the current TOPO position.")
            return
        code = row["code"]
        standards = standards_for(self.host.project)
        rule = standards.code_for(code)
        current_layer = rule.point_style_for_export()[0] if rule.geometry == "point" else rule.layer
        same_layer = current_layer.casefold() == row["layer"].casefold()
        point = standards.point_code_for(code) if rule.also_point else None
        point_matches = bool(point and point.point_style_for_export()[0].casefold() == row["layer"].casefold())
        point_only = point_matches and row.get("point_only") is not False
        if row.get("point_only") is True:
            same_layer = False
        provenance = dict(method="Learned feature suggestion", survey_code=code, layer=row["layer"],
                          similarity=row["score"], example_count=row["examples"])
        if not workspace.preview_feature_suggestion(row["xyz"], code if same_layer or point_only else "", provenance,
                                                    point_only=point_only):
            self._message("Finish the current TOPO edit before previewing a suggestion.")
            return
        self._scan_scope = self._scope(workspace)
        if not (same_layer or point_only):
            self._message(f"{code} maps to {current_layer} here. Review the project's code mapping before recording.")
