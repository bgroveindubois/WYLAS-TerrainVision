"""CAD command entry, TOPO LAS editing, and coded survey shots."""

from dataclasses import dataclass, replace
from collections import Counter
from pathlib import Path
import re
from uuid import uuid4
from xml.etree.ElementTree import ParseError

import numpy as np
from ezdxf.colors import aci2rgb
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QCompleter, QDialog, QFileDialog, QHBoxLayout, QInputDialog,
                             QLabel, QLineEdit, QPushButton, QWidget)

from cad_cogo_entry import CogoEntry
from cad_drafting import PolylineCommand
from geo_io import CoordinateFrame
from project_data import DraftAssignment, DraftShot, Feature
from survey_keymaps import FAVORITES_KEY, PROJECT_KEY, KeymapProfile, KeymapStore, role_key, suggest_feature
from survey_numbering import MAX_POINT_NUMBER, allocate_point_numbers, commit_point_numbers, next_point_number, preserve_point_sequence
from survey_point_edits import PointCodeChange, connected_figure_point_count
from survey_point_editor import SurveyPointEditor, line_assignments
from topo_ground_promotion import (GROUND_FEATURE, GROUND_POINT_METHOD, ground_batch_training_context,
                                   ground_point_codes, ground_sample_positions, prepare_ground_shots)
from topo_profile_promotion import accepted_profile_constraints, prepare_profile_shots, profile_runs
from survey_targets import grouped_targets
from topo_standards import (DraftStandards, _figure_positions, active_figure_codes, linework_from_shots,
                            read_standards, read_survey_code_table, standards_for, write_pnezd)
from training_capture import LEARNING_KEY, camera_context, capture_training_context


_CONTROL = {"begin": "B", "continue": "C", "end": "E", "close": "CLS", "begin_curve": "PC", "point_on_curve": "OC", "end_curve": "PT"}
_UNIT = {"meter": "m", "foot": "ft", "us_survey_foot": "ftUS"}
_IDLE = "Enter PL, ARC, TOPO LAS, TRIM, EXTEND, or JOIN."


def _remap_shot_controls(shot, previous, standards):
    assignments = []
    for assignment in shot.feature_assignments:
        commands = previous.control_commands(assignment.controls)
        tokens = []
        for key, operands in commands:
            token = standards.controls.get(key)
            if not token:
                raise ValueError(f"Point {shot.point_number} uses linework control {key}. Keep it enabled to preserve the figure.")
            tokens.extend((token, *operands))
        updated = replace(assignment, controls=tokens)
        try:
            standards.validate_assignment(updated)
        except ValueError as error:
            raise ValueError(f"Point {shot.point_number} · {error}") from error
        if standards.control_commands(updated.controls) != commands:
            raise ValueError(f"The new linework tokens are ambiguous for point {shot.point_number}.")
        assignments.append(updated)
    if shot.assignments:
        return replace(shot, assignments=assignments)
    return replace(shot, controls=list(assignments[0].controls)) if assignments else shot


def _preserve_standalone_roles(shot, previous, proposed):
    assignments = []
    changed = False
    for assignment in shot.feature_assignments:
        if (not assignment.point_only and not assignment.controls
                and proposed.code_for(assignment.code).also_point
                and previous.code_for(assignment.code).geometry == "point"):
            assignment = replace(assignment, point_only=True)
            changed = True
        assignments.append(assignment)
    return replace(shot, assignments=assignments) if changed else shot


@dataclass
class _PointAdjustment:
    original: DraftShot
    staged: DraftShot
    pick_mode: tuple[bool, bool]
    previous_candidate: np.ndarray | None
    previous_provenance: dict
    previous_initial_pick: dict | None
    previous_pending: bool
    workspace_visible: bool
    code_change: PointCodeChange | None = None


class DraftingSession:
    def __init__(self, host):
        self.host = host
        self.workspace = None
        self.photo_survey = None
        self.cloud_source = None
        self.cloud_key = None
        self.current_source_ids = set()
        self.code = None
        self._editing = None
        self._point_adjustment = None
        self._armed = False
        self._map_alignment = None
        self._recent_code = ""
        self._recent_point_only = False
        self._survey_reference = None
        self.command = None
        self.frame = None
        self.planar = False
        self.ortho_drawing = False
        self._resume_topo_after_ortho = False
        self.plan_z = 0.
        self._shot_metadata = {}
        self._polyline_first_number = None
        self.cogo = CogoEntry(self)
        self.bearing_segments = []
        self._resume_pending = False
        self._resume = None
        self._calculator = None
        self.bar = QWidget()
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(0, 2, 0, 2)
        tag = QLabel("Command")
        row.addWidget(tag)
        self.entry = QLineEdit(objectName="cadCommand")
        self.entry.setPlaceholderText(_IDLE)
        self.entry.returnPressed.connect(self.submit)
        self.entry.textEdited.connect(self.cogo.live)
        tag.setBuddy(self.entry)
        row.addWidget(self.entry, 2)
        self.prompt = QLabel(_IDLE)
        self.prompt.setWordWrap(True)
        row.addWidget(self.prompt, 3)
        self.codes = QComboBox(objectName="cadDraftCode")
        self.codes.setEditable(True)
        self.codes.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        # Keep exact short codes such as G when they are also prefixes of other codes.
        self.codes.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._typed_map_code = None
        self.codes.textActivated.connect(self._select_map_shot_code)
        self.codes.lineEdit().textEdited.connect(self._stage_typed_map_shot_code)
        self.codes.lineEdit().editingFinished.connect(self._select_typed_map_shot_code)
        self.codes.setMinimumWidth(76)
        row.addWidget(QLabel("Code"))
        row.addWidget(self.codes)
        calculator = QPushButton("Curve calculator…", objectName="cadCurveCalculator")
        calculator.clicked.connect(self.curve_calculator)
        row.addWidget(calculator)

    @property
    def project(self):
        return self.host.project

    def _message(self, text):
        self.prompt.setText(text)
        self.host.status.setText(text)

    def _current_code(self):
        return self.code or self.codes.currentText().strip().upper() or "GB"

    def _select_map_shot_code(self, code):
        self._typed_map_code = None
        if self.workspace is not None:
            self.workspace.select_map_shot_code(code.strip().upper())

    def _stage_typed_map_shot_code(self, code):
        self._typed_map_code = code

    def _select_typed_map_shot_code(self):
        code, self._typed_map_code = self._typed_map_code, None
        if code is not None and code == self.codes.currentText():
            self._select_map_shot_code(code)

    def load_project(self):
        self._unlock_ortho(restore=False)
        self.cancel()
        if self.photo_survey is not None:
            self.photo_survey.view.close()
        preserve_point_sequence(self.project)
        self._recent_code = ""
        self._recent_point_only = False
        self.planar = False
        self.host.viewer.show_points = True
        self.plan_z = float(self.project.settings.get("draft_elevation", 0.))
        if self.workspace is not None:
            self.workspace.close()
        self.cloud_source = self.cloud_key = None
        self.current_source_ids.clear()
        self.update_codes()

    def update_codes(self):
        standards = standards_for(self.project)
        codes = [*standards.palette, *(key for key in standards.catalog_codes() if key not in standards.palette)]
        previous = self.codes.currentText() or "GB"
        self.codes.clear()
        for code in codes:
            self.codes.addItem(code)
            self.codes.setItemData(self.codes.count() - 1, standards.code_for(code).name, Qt.ItemDataRole.ToolTipRole)
        self.codes.setCurrentText(previous)
        if self.workspace is not None:
            self.workspace.set_standards(standards)
        if self.photo_survey is not None:
            self.photo_survey.sync_codes(standards)

    def sync_scene(self):
        standards = standards_for(self.project)
        self.host.viewer.draft_points = self.project.draft_shots
        colors = {}
        for feature in self.project.features:
            if not feature.draft_code:
                continue
            style = standards.code_for(feature.draft_code)
            colors[feature.id] = QColor.fromRgb(style.true_color) if style.true_color is not None else QColor(*aci2rgb(style.color))
        self.host.viewer.line_colors = colors
        point_colors = {}
        for code in {shot.code for shot in self.project.draft_shots if shot.code}:
            _, color, true_color = standards.code_for(code).point_style_for_export()
            point_colors[code] = QColor.fromRgb(true_color) if true_color is not None else QColor(*aci2rgb(color))
        self.host.viewer.draft_point_colors = point_colors
        from cad_annotations import property_layer

        self.host.viewer.bearing_feature_ids = {item.id for item in self.project.features if item.cad_bearings and property_layer(
            standards.code_for(item.draft_code).layer if item.draft_code else self.project.rule_for(item.kind).layer)}
        if self.workspace is not None or self.photo_survey is not None:
            self._sync_keymap(standards)
        if self.photo_survey is not None:
            self.photo_survey.sync_codes(standards)
        if self.workspace is not None:
            self.workspace.set_survey_shots(self.project.draft_shots)
            self.refresh_point_number()
            self.workspace.set_active_figures(active_figure_codes(self.project.draft_shots, standards), used_codes={
                assignment.code for shot in self.project.draft_shots for assignment in shot.feature_assignments})
            self.workspace.set_linework([feature for feature in self.project.features if feature.status != "Rejected"])
            self.workspace.set_profile_constraints(accepted_profile_constraints(self.project, standards))
            previews = self.host.viewer.images
            visible = set(self.host.active_imagery_ids()) & {source.id for source in self.project.datasets if source.visible} & previews.keys()
            self.workspace.set_plan_sources(self.project, [source for source in self.project.datasets if source.id in visible])
            self.workspace.set_plan_imagery((label, [previews[key] for key in ids if key in visible])
                                            for _, label, ids in grouped_targets(self.project, imagery=True))

    def mode_2d(self):
        if self.command:
            self._message("Finish or cancel the current polyline before changing the drafting plane.")
            return
        self.cancel()
        self.planar = True
        self.host.viewer.show_points = False
        self.host.viewer.set_view("Top")
        self.host.viewer.fit()
        self._message(f"2D drafting at elevation {self.plan_z:g}. Enter PL or ARC to draw.")

    def draw_on_ortho(self):
        if self.host.thread is not None or self.host._saving:
            self._message("Wait for the current background operation before switching the drawing mode.")
            self.host._update_ortho_button()
            return
        if self.command or self.host.cad_edit.active:
            self._message("Finish or cancel the current drawing command before changing the drafting view.")
            self.host._update_ortho_button()
            return
        if self.ortho_drawing:
            self.mode_3d(orbit=False)
            return
        self.host.georeference.cancel_pick()
        self.cancel()
        self.ortho_drawing = self.planar = True
        view = self.host.viewer
        view.clear_orbit_pivot(notify=False)
        view.top_locked, view.show_points = True, False
        self.host.cloud_detail.set_suspended(True)
        view.set_view("Top")
        if self.workspace is not None:
            self._resume_topo_after_ortho = self.workspace.isVisible()
            self.workspace.set_render_paused(True)
            self.workspace.hide()
        images = [corners for key, (_, corners) in view.images.items() if key in view.visible]
        if images:
            corners = np.concatenate(images)
            view.fit_xyz(np.column_stack((corners, np.full(len(corners), self.plan_z))))
        self.host._update_ortho_button()
        self._message("Draw on ortho · Top is locked and cloud previews are paused. Enter PL to draw." if images else
                      "Draw on ortho · Choose or import an imagery target. Top is locked and cloud previews are paused.")

    def _unlock_ortho(self, *, restore=True):
        if not self.ortho_drawing:
            return
        self.ortho_drawing = False
        self.host.viewer.top_locked = False
        self.host.cloud_detail.set_suspended(False)
        if self.workspace is not None:
            self.workspace.set_render_paused(False)
            if restore and self._resume_topo_after_ortho:
                self.workspace.show()
        self._resume_topo_after_ortho = False
        self.host._update_ortho_button()

    def mode_3d(self, *, orbit=True):
        if self.ortho_drawing and (self.host.thread is not None or self.host._saving):
            self._message("Wait for the current imagery operation before returning to 3D.")
            return
        if self.command:
            self._message("Finish or cancel the current polyline before changing the drafting plane.")
            return
        self.cancel()
        self._unlock_ortho()
        self.planar = False
        self.host.viewer.show_points = True
        if orbit and self.host.viewer.mode == "Top":
            self.host.viewer.set_view("Isometric")
        self.host.viewer.update()
        self.host.cloud_detail.refresh_overviews()
        if self.host._deferred_cloud_preview and self.host.thread is None:
            self.host._refresh_preview(fit=False)
        self._message(_IDLE)

    def set_elevation(self):
        if self.command:
            self._message("Finish or cancel the current command before changing its elevation.")
            return
        value, ok = QInputDialog.getDouble(self.host, "Plan elevation", "Elevation in project vertical units", self.plan_z,
                                           -1e10, 1e10, 6)
        if ok:
            self.plan_z = value
            self.project.settings["draft_elevation"] = value
            self.host._changed()
            if self.planar:
                self._message(f"2D drafting at elevation {self.plan_z:g}.")

    def curve_calculator(self):
        from cad_curve_dialog import CurveCalculator

        frame = CoordinateFrame(self.project)
        self._calculator = CurveCalculator(_UNIT[frame.horizontal_unit], self.host)
        self._calculator.show()

    def focus(self):
        self.host.console_dock.show()
        self.entry.setFocus()

    def submit(self):
        value = self.entry.text().strip()
        if self._map_alignment is None and self._point_adjustment is None and not self.topo_code_pending:
            self.entry.clear()
        try:
            self.execute(value, from_entry=True)
        except (OSError, ValueError) as error:
            self._message(str(error))

    @property
    def topo_code_pending(self):
        return (self._armed and not (self.command or self._editing or self._point_adjustment or self._map_alignment
                                    or self.ortho_drawing or self.cogo.active or self._resume_pending)
                and self.workspace is not None and self.workspace.keyboard_shot_ready)

    def _submit_topo_code(self, value):
        from topo_field_codes import parse_field_codes

        workspace = self.workspace
        selected = workspace.orbit_code.text().strip()
        preferred = (DraftAssignment(selected, point_only=workspace.orbit_point_only.isChecked())
                     if selected else None)
        text = value or selected
        if not text:
            raise ValueError("Type a survey code for this point, then press Enter to record.")
        standards = standards_for(self.project)
        assignments, description = parse_field_codes(
            text, standards, active_figures=workspace.active_figures, preferred_assignment=preferred)
        workspace.record_keyboard_shot(assignments, description)

    def abandon_topo_shot(self):
        if not self.topo_code_pending:
            return False
        self.workspace.abandon_candidate()
        self.entry.clear()
        self.entry.setPlaceholderText(_IDLE)
        self._message("Shot abandoned. Pick the next point in the main view.")
        return True

    def _forward_topo_command_text(self, text):
        if not self.topo_code_pending:
            return False
        self.host.activateWindow()
        self.focus()
        self.entry.insert(text)
        return True

    def execute(self, value, *, from_entry=False):
        key = value.strip().upper()
        editor = getattr(self.host, "cad_edit", None)
        if editor is not None and editor.command_coordinates(value):
            return
        if self._map_alignment is not None:
            self._message(self.workspace._alignment_prompt())
            return
        if self._point_adjustment is not None:
            self._message("Adjust the recorded point in TOPO LAS, then choose Apply point edit. Esc cancels.")
            return
        if self.host.thread is not None or self.host._saving:
            raise ValueError("Wait for the active operation before drafting.")
        if self.cogo.active:
            self.cogo.enter(value)
            return
        if self._resume_pending:
            self._message("Pick the end of an existing polyline in the map or TOPO. Esc cancels this option.")
            return
        if self.command is not None:
            if not key or key == "C":
                self._finish(close=key == "C")
            elif key in {"A", "S", "L", "U"}:
                if key == "U" and self._resume is not None and not self.command.segments and self.command.second is None:
                    self._resume = None
                    self._resume_pending = True
                    self.command = PolylineCommand()
                    self._preview()
                    self._message("Pick another polyline endpoint to resume.")
                    return
                self.command.option(key)
                if self.command.start is None:
                    self.code = None
                    self._shot_metadata.clear()
                    self._polyline_first_number = None
                self._preview()
            elif key in {"BD", "TC", "NTC"}:
                self.cogo.begin(key)
            elif key in {"E", "RESUME"}:
                if self.command.start is not None:
                    raise ValueError("Choose Resume before setting the first point of the new polyline.")
                self._resume_pending = True
                self._message("Pick the end of an existing polyline in the map or TOPO. Esc cancels this option.")
            else:
                self._add(self._coordinates(value))
            return
        if from_entry and self.topo_code_pending:
            self._submit_topo_code(value)
        elif self._editing and key and re.match(r"[-+\d.]", key):
            self._apply_edit(self._coordinates(value))
        elif key in {"PL", "PLINE", "POLYLINE", "ARC"}:
            self.start_polyline(key == "ARC")
        elif key in {"TOPO", "TOPO LAS", "TOPOLAS"}:
            self.start_topo()
        elif key in {"GEOREFERENCE", "GEOREF"}:
            self.host.georeference.open()
        elif key == "EDIT":
            self.start_vertex_edit()
        elif key in {"2D", "3D"}:
            (self.mode_2d if key == "2D" else self.mode_3d)()
        elif key in {"ORTHO", "DRAW ON ORTHO"}:
            self.draw_on_ortho()
        elif key == "Z":
            self.set_elevation()
        elif key == "JOIN":
            self.host.join_features()
        elif key in {"TRIM", "TR", "EXTEND", "EX"}:
            self.host.cad_edit.begin_boundary_command("trim" if key in {"TRIM", "TR"} else "extend")
        elif key in {"CC", "CURVECALC"}:
            self.curve_calculator()
        elif key:
            raise ValueError("Pick a point in the main view before typing a survey code." if self._armed else _IDLE)

    def _coordinates(self, value):
        fields = re.split(r"[\s,]+", value.strip())
        if len(fields) not in ({2, 3} if self.planar else {3}):
            raise ValueError("Enter easting and northing for plan drafting." if self.planar else "Enter easting, northing, elevation.")
        try:
            coordinates = list(map(float, fields))
        except ValueError as error:
            raise ValueError("Enter numeric coordinates separated by commas or spaces.") from error
        if self.planar:
            coordinates = [*coordinates[:2], self._plan_elevation()]
        if not np.isfinite(coordinates).all():
            raise ValueError("Enter finite coordinates.")
        return coordinates

    def _plan_elevation(self):
        return self._resume[2] if self._resume is not None else self.plan_z

    def start_polyline(self, standalone_arc=False):
        if self.host.thread or self.command:
            return
        self.cancel()
        self.frame = CoordinateFrame(self.project)
        self.command = PolylineCommand(standalone_arc)
        if self.workspace is not None:
            self.workspace.set_multiple_codes_allowed(False)
        self._arm_map_pick()
        self.focus()
        self._preview()

    def _preview(self):
        points = self.command.coordinates(preview=True)
        self.host.viewer.draft_preview = self.frame.from_metric(points) if len(points) else None
        self.host.viewer.update()
        self.refresh_point_number()
        prompt = self.command.prompt
        if self.command.start is None and not self.command.standalone_arc:
            prompt += " E resumes an existing polyline."
        self._message(prompt)

    def _add(self, xyz, metadata=None, *, point_number=None):
        metric = self.frame.project_to_metric([xyz])[0]
        starting = self.command.start is None
        if point_number is not None:
            if self.planar or not starting:
                raise ValueError("Choose the starting point number before recording the first 3D polyline vertex.")
            point_number, = allocate_point_numbers(self.project, first=point_number)
        if starting:
            self.code = str(metadata["code"]).upper() if metadata else self._current_code()
            standards_for(self.project).code_for(self.code)
        elif metadata and str(metadata["code"]).upper() != self.code:
            raise ValueError(f"This polyline uses {self.code}. Choose that code or finish the line before starting another code.")
        complete = self.command.add(metric)
        if starting:
            self._polyline_first_number = point_number
        self._shot_metadata[tuple(metric)] = (metadata or {}).get("provenance", {"method": "Entered coordinate"})
        if complete:
            self._finish()
        else:
            self._preview()

    def _finish(self, close=False):
        if self._resume is not None:
            self._finish_resume(close)
            return
        path = self.command.finish(close)
        feature = Feature(kind="Draft linework", xyz=self.frame.from_metric(path).tolist(), status="Accepted", locked=True,
                          draft_code=self.code, draft_planar=self.planar, source="Polyline", cad_arcs=self.command.arc_spans(),
                          cad_bearings=self._bearing_spans())
        shots = []
        numbers = ()
        if not self.planar:
            standards = standards_for(self.project)
            controls = self.command.control_points()
            numbers = allocate_point_numbers(self.project, len(controls), first=self._polyline_first_number)
            for number, (coordinate, roles, user_point) in zip(numbers, controls, strict=True):
                provenance = dict(self._shot_metadata.get(tuple(coordinate), {})) if user_point else {"method": "Computed arc midpoint"}
                provenance["tool"] = "Polyline"
                position = self.frame.from_metric([coordinate])[0].tolist()
                if LEARNING_KEY in provenance:
                    provenance[LEARNING_KEY] = {**provenance[LEARNING_KEY], "xyz": position}
                shot = DraftShot(point_number=number, xyz=position, code=self.code,
                                 controls=[standards.controls[_CONTROL[key]] for key in roles], feature_id=feature.id, provenance=provenance)
                shots.append(shot)
            feature.draft_shot_ids = [shot.id for shot in shots]
        self.host._remember()
        self.project.draft_shots.extend(shots)
        commit_point_numbers(self.project, numbers)
        self.project.features.append(feature)
        self.project.add_history("Draft polyline", feature=feature.id, code=self.code, planar=self.planar, vertices=len(path))
        self.cancel()
        self._changed(feature.id)
        self._message(f"Stored {feature.draft_code} polyline with {len(path)} vertices.")

    def _bearing_spans(self):
        labels, start = [], 0
        tracked = {id(segment) for segment in self.bearing_segments}
        for segment in self.command.segments:
            end = start + len(segment.path) - 1
            if id(segment) in tracked:
                labels.append([start, end])
            start = end
        return labels

    def cancel_subcommand(self):
        if not (self.cogo.active or self._resume_pending):
            return False
        self.cogo.reset()
        self._resume_pending = False
        if self.command is not None:
            self._preview()
        return True

    def capture_map_subcommand(self, x, y, *, screen=False):
        if not (self.cogo.active or self._resume_pending):
            return False
        view = self.host.viewer
        pixel = [x, y] if screen else view.project([[x, y, view.center[2]]])[0]
        if self._resume_pending:
            self._pick_resume(pixel, "main")
        elif self.cogo.picking_bearing:
            snapped = self.host.cad_edit._snap(pixel, "main")
            measured = view.nearest_visible_point(pixel, keys=set(self.host.active_las_ids()))
            if snapped is not None:
                self.cogo.pick_bearing(snapped.xyz)
            elif measured is not None:
                self.cogo.pick_bearing(measured[1])
            elif not screen:
                self.cogo.pick_bearing([x, y, view.center[2]])
            else:
                self._message("Pick a displayed cloud return for the bearing, or enter the bearing in the Command field.")
        return True

    def capture_topo_subcommand(self, view, pixel, workspace):
        if not (self.cogo.active or self._resume_pending):
            return False
        if self._resume_pending:
            self._pick_resume(pixel, view, workspace)
        elif self.cogo.picking_bearing:
            if view == "orbit":
                from PySide6.QtCore import QPointF

                observed = workspace.orbit_view.nearest(QPointF(*pixel))
            else:
                plot = workspace.plots[view]
                observed = plot.nearest(pixel) if plot.nearest is not None else None
                if observed is None and view == "top" and plot.unproject is not None and workspace.candidate is not None:
                    observed = (plot.unproject(pixel, workspace.candidate), {})
            if observed is not None:
                self.cogo.pick_bearing(observed[0])
            else:
                self._message("Pick a visible return or use the Top pane for the bearing.")
        return True

    def _pick_resume(self, pixel, view, workspace=None):
        cad_edit = self.host.cad_edit
        hit = cad_edit._hit_segment(pixel, view, workspace)
        if hit is None:
            self._message("Pick near an endpoint of the polyline you want to resume.")
            return
        from cad_line_tools import resumable_feature

        try:
            resumable_feature(hit.feature)
            if self.ortho_drawing and not hit.feature.draft_planar:
                raise ValueError("Switch to Cloud 3D to continue this 3D polyline.")
            project, _, _ = cad_edit._frame_options(view, workspace)
            coords = np.asarray(hit.feature.xyz, dtype=float)
            prepend = int(np.argmin(np.linalg.norm(project(coords[[0, -1]]) - pixel, axis=1))) == 0
            indices = [1, 0] if prepend else [-2, -1]
            tail = self.frame.project_to_metric(coords[indices])
            tangent = tail[-1] - tail[0]
            from cad_feature_edits import snap_spans

            spans = snap_spans(self.project, hit.feature)
            if spans:
                lo, hi = spans[0 if prepend else -1]
                if hi - lo >= 2:
                    from cad_drafting import _three_point_arc

                    vertices = [lo + 2, lo + 1, lo] if prepend else [hi - 2, hi - 1, hi]
                    try:
                        _, tangent = _three_point_arc(*self.frame.project_to_metric(coords[vertices]))
                    except ValueError:
                        pass
            command = PolylineCommand(initial_tangent=tangent)
            command.add(tail[-1])
            self.command = command
            self.planar = bool(hit.feature.draft_planar)
            self.code = hit.feature.draft_code or self._current_code()
            self.codes.setCurrentText(self.code)
            self._resume = hit.feature.id, prepend, float(coords[indices[-1], 2])
            self._resume_pending = False
            self._arm_map_pick()
            self._preview()
        except ValueError as error:
            self._message(str(error))

    def _finish_resume(self, close):
        from cad_line_tools import resume_feature
        from survey_point_edits import plan_numbered_feature_edit

        key, prepend, _ = self._resume
        feature = next((item for item in self.project.features if item.id == key), None)
        if feature is None:
            raise ValueError("The polyline being resumed was removed.")
        path = self.frame.from_metric(self.command.finish(False))
        controls, observations = [], {}
        for xyz, flags, measured in self.command.control_points():
            position = self.frame.from_metric([xyz])[0]
            controls.append((position, flags, measured))
            if measured:
                metadata = self._shot_metadata.get(tuple(xyz), {})
                if LEARNING_KEY in metadata:
                    observations[tuple(position)] = {**metadata[LEARNING_KEY], "xyz": position.tolist()}
        result = resume_feature(self.project, feature, prepend=prepend, path_xyz=path, control_points=controls, close=close,
                                bearing_spans=self._bearing_spans())
        result = plan_numbered_feature_edit(self.project, result)
        if observations:
            numbers = set(result.new_numbers)
            for shot in result.shots:
                if shot.point_number in numbers and (context := observations.get(tuple(shot.xyz))) is not None:
                    shot.provenance[LEARNING_KEY] = context
        self.host._remember()
        self.project.draft_shots, self.project.features = result.shots, result.features
        commit_point_numbers(self.project, result.new_numbers)
        self.project.add_history("Resume polyline", feature=result.selected_id, points=list(result.new_numbers))
        self.cancel()
        self._changed(result.selected_id)
        self._message("Continued the selected polyline.")

    def _next_number(self):
        if self.command is None or self.command.start is None or self.planar:
            return next_point_number(self.project)
        count = len(self.command.control_points()) + 1
        if self._resume is not None:
            count -= 1
        if self.command.second is not None or (self.command.mode == "arc" and self.command.segments):
            count += 1
        return allocate_point_numbers(self.project, count, first=self._polyline_first_number)[-1]

    def refresh_point_number(self):
        if self.photo_survey is not None:
            self.photo_survey.refresh_point_number()
        if self.workspace is not None:
            try:
                number = self._next_number()
            except ValueError:
                number = None
            self.workspace.set_next_point_number(number)

    def cancel(self):
        self.cancel_map_alignment()
        self._end_point_adjustment()
        if self._armed:
            self.entry.clear()
            self.entry.setPlaceholderText(_IDLE)
        self.command = None
        self.frame = None
        self.code = None
        self._editing = None
        self._armed = False
        self._shot_metadata.clear()
        self._polyline_first_number = None
        self.cogo.reset()
        self.bearing_segments.clear()
        self._resume_pending = False
        self._resume = None
        self.host.viewer.pick_mode = self.host._sketch is not None
        self.host.viewer.pick_cloud_3d = False
        self.host.viewer.draft_preview = None
        self.host.viewer.draft_candidate = None
        self.host.viewer.update()
        if self.workspace is not None:
            self.workspace.set_multiple_codes_allowed(True)
            self.workspace.set_editing(False)
            self.refresh_point_number()

    def start_topo(self):
        if self.host.thread or self.host._saving:
            return
        if self._cloud() is None:
            from pix4d_photo import PHOTO_PROJECT_KEY

            if self.project.settings.get(PHOTO_PROJECT_KEY):
                self.start_photo_survey()
                return
            self.host.on_error("Import an LAS or LAZ point cloud to begin TOPO LAS.")
            return
        if self.command and self.planar:
            self._message("Finish the plan polyline before starting TOPO LAS.")
            return
        if not self.command:
            self.mode_3d(orbit=False)
        self._armed = True
        self._arm_map_pick()
        self._message("Pick a point in the main view to open TOPO LAS.")

    def start_photo_survey(self):
        from photo_survey import start_photo_survey

        start_photo_survey(self.host)

    def prepare_gaussian_preview(self, source_ids, anchor, *, trained=False):
        if self.ortho_drawing:
            raise ValueError("Turn off Draw on ortho to resume the TOPO previews.")
        if self.workspace is None or self.workspace.sample is None:
            from topo_render import TopoSource

            sources = [item for item in self.project.datasets if item.id in source_ids and not item.missing]
            if not sources:
                raise ValueError("Import a LAS or LAZ cloud to prepare the Gaussian preview.")
            source = next((item for item in sources if item.visible), sources[0])
            if anchor is None:
                view = self.host.viewer
                points, _ = view.display_cloud(source.id)
                if len(points):
                    index = np.argmin(np.square(points[:, :2] - view.center[:2]).sum(axis=1))
                    anchor = points[index]
                else:
                    survey_source = self.host.cloud_detail.sources.get(source.id)
                    if survey_source is None:
                        survey_source = TopoSource(source, CoordinateFrame(self.project, self.project.primary or source),
                                                   ram_cache=self.host.cloud_ram)
                    anchor = survey_source.center()
            self._open_topo(source, anchor, source_ids=source_ids)
            self.workspace.set_candidate_record_pending(False)
        self.workspace.show()
        self.workspace.raise_()
        self.workspace.enable_gaussian_preview(trained=trained)

    def _arm_map_pick(self):
        cloud_picking = not self.planar and self._cloud() is not None
        if not cloud_picking:
            self.host.viewer.set_view("Top")
        self.host.viewer.pick_cloud_3d = cloud_picking
        self.host.viewer.pick_mode = True

    def _continue_topo_picking(self):
        if self.workspace is None or self.ortho_drawing or self._cloud() is None:
            return False
        if self.planar or not self.host.viewer.show_points:
            self.mode_3d(orbit=False)
        self._armed = True
        self._arm_map_pick()
        return True

    def _cloud(self):
        ids = self.host.active_las_ids()
        return next((item for item in self.project.datasets if item.id in ids and item.visible and not item.missing), None)

    def _seed(self, source, x, y, *, measured_xy=False):
        z = self.host.viewer.center[2]
        if measured_xy:
            screen = self.host.viewer.project([[x, y, z]])[0]
            picked = self.host.viewer.nearest_visible_point(screen, keys=set(self.host.active_las_ids()) or {source.id})
            if picked is not None:
                return picked[1].tolist()
        best = np.inf
        for key in self.host.active_las_ids() or [source.id]:
            points, _ = self.host.viewer.display_cloud(key)
            if len(points):
                distance = np.square(points[:, :2] - [x, y]).sum(axis=1)
                closest = int(np.argmin(distance))
                if distance[closest] < best:
                    best, z = distance[closest], points[closest, 2]
        return [x, y, float(z)]

    def pick(self, x, y):
        if self._map_alignment is not None:
            view = self.host.viewer
            if view.mode == "Top":
                self._pick_alignment(view.project([[x, y, view.center[2]]])[0])
            else:
                view.set_view("Top")
                self._message(self.workspace._alignment_prompt())
            return True
        if not (self.command or self._armed or self._editing):
            return False
        try:
            if self._editing and self._editing[1] is None:
                self._pick_edit_vertex(x, y)
            elif self.planar:
                self._apply_edit([x, y, self._plan_elevation()]) if self._editing else self._add([x, y, self._plan_elevation()])
            else:
                source = self._cloud()
                metric = self._editing is not None
                if source is None:
                    raise ValueError("Import LAS/LAZ for a cloud pick or enter XYZ in the command field.")
                target = self._editable_point() if metric else self._seed(source, x, y, measured_xy=self._armed and not self.command)
                provenance = None
                if self._learning_config():
                    provenance = {"method": "recorded survey point" if metric else "map crosshair placement", "view": "map top",
                                  "source": source.id, "screen_px": self.host.viewer.project([target])[0].tolist()}
                self._open_topo(source, target, provenance=provenance, from_map=True)
        except (OSError, ValueError) as error:
            self._message(str(error))
        return True

    def pick_3d(self, x, y):
        if self._map_alignment is not None:
            self.host.viewer.set_view("Top")
            self._message(self.workspace._alignment_prompt())
            return
        try:
            if self._editing and self._editing[1] is None:
                self._pick_edit_vertex(x, y, screen=True)
                return
            source = self._cloud()
            if source is None:
                raise ValueError("Import LAS/LAZ to pick a cloud observation in 3D.")
            hit = self.host.viewer.nearest_visible_point((x, y), keys=set(self.host.active_las_ids()))
            if hit is None:
                raise ValueError(f"Pick a visible observation from {source.name} or switch to Top to place the candidate by XY.")
            provenance = None
            if self._learning_config():
                provenance = {"method": "displayed LAS observation", "view": "map 3d", "source": hit[0], "screen_px": [x, y]}
            self._open_topo(source, hit[1], provenance=provenance, from_map=True)
        except (OSError, ValueError) as error:
            self._message(str(error))

    def _prompt_map_alignment(self, message):
        view = self.host.viewer
        if self._map_alignment is None:
            self._map_alignment = (view.mode, view.heading, view.pitch, view.center.copy(), view.scale,
                                   view.show_points, view.pick_mode, view.pick_cloud_3d, self.prompt.text())
            view.show_points = True
            view.pick_mode = True
            view.pick_cloud_3d = False
            view.set_view("Top")
        self._message(message)

    def _pick_alignment(self, screen):
        keys = {source.id for source in self.project.datasets if source.kind in {"LAS", "LAZ"}}
        hit = self.host.viewer.nearest_visible_point(screen, keys=keys)
        if hit is None:
            message = "No visible cloud return near that click. Zoom in or pick a displayed point. Esc cancels."
            self._message(message)
            self.workspace.statusBar().showMessage(message)
            return
        self.workspace.align_to_observation(hit[1])

    def cancel_map_alignment(self):
        if self._map_alignment is None:
            return False
        self.workspace._cancel_alignment()
        return True

    def _end_map_alignment(self, message):
        if self._map_alignment is None:
            return
        view = self.host.viewer
        (mode, heading, pitch, center, scale, view.show_points, view.pick_mode, view.pick_cloud_3d,
         prompt) = self._map_alignment
        self._map_alignment = None
        if mode != "Top":
            view.heading, view.pitch, view.center, view.scale = heading, pitch, center, scale
        view.mode = mode
        view.update()
        view.navigationChanged.emit()
        self.prompt.setText(prompt)
        self.host.status.setText(message or prompt)

    def sync_tin_contours(self):
        window = self.workspace
        if window is not None:
            window.set_project_contours(self.host.site_tins.stored_contours())

    def _open_topo(self, source, candidate, source_ids=None, provenance=None, *, from_map=False):
        from topo_render import TopoSource
        from topo_workspace import TOPO_LAYOUT_STATE_VERSION, TopoWorkspace
        from survey_targets import GroupedTopoSource

        frame = CoordinateFrame(self.project, self.project.primary or source)
        keys = set(source_ids if source_ids is not None else self.host.active_las_ids()) | {source.id}
        source_items = [item for item in self.project.datasets if item.id in keys and item.visible and not item.missing]
        def tile_key(item):
            return (item.id, item.path, item.crs, item.coordinate_mode, item.coordinate_scales, item.horizontal_unit,
                    item.vertical_unit, item.space, repr(item.geoid), repr(item.registrations))

        coordinate_key = repr(self.host._coordinate_log(self.project))
        key = tile_key(source), coordinate_key
        shared = self.host.cloud_detail.sources.get(source.id)
        if len(source_items) > 1:
            members = [(item, self.host.cloud_detail.sources.get(item.id))
                       for item in sorted(source_items, key=lambda item: item.id)]
            group_key = source.group, coordinate_key, tuple((tile_key(item), loaded) for item, loaded in members)
            if self.cloud_key != group_key:
                tile_sources = [loaded or TopoSource(replace(item, classification="all"), frame, ram_cache=self.host.cloud_ram)
                                for item, loaded in members]
                self.cloud_source = GroupedTopoSource(tile_sources, key=f"group:{source.group.casefold()}", label=source.group)
                self.cloud_key = group_key
        elif shared is not None and shared.dataset.path == source.path:
            self.cloud_source = shared
            self.cloud_key = key
        elif self.cloud_key != key:
            self.cloud_source = TopoSource(replace(source, classification="all"), frame, ram_cache=self.host.cloud_ram)
            self.cloud_key = key
        self.current_source_ids = {item.id for item in source_items}
        if self.workspace is None:
            window = TopoWorkspace(self.host)
            from pix4d_workflow import TopoFlightTools

            window.flight_tools = TopoFlightTools(self.host, window)
            window.suggested_shot_code = self._current_code
            window.forward_command_text = self._forward_topo_command_text
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.shotAccepted.connect(self.accept_shot)
            window.abandonShotRequested.connect(self.abandon_topo_shot)
            window.cloudMatchAccepted.connect(self.host.georeference.match_accepted)
            window.geometryPointAccepted.connect(self.host.cad_edit.accept)
            window.pointAdjustmentCancelled.connect(self.cancel_point_adjustment)
            window.pointLineControlsRequested.connect(self.edit_adjusted_point_controls)
            window.pointFeatureCodeRequested.connect(self.edit_adjusted_point_code)
            window.learning_capture_enabled = lambda: bool(self._learning_config())
            if learner := getattr(self.host, "feature_learning", None):
                window.featureLearningRequested.connect(learner.show)
            window.cad_controller = self.host.cad_edit
            window.render_targets.changed.connect(self.host._render_target_changed)
            window.endFigureRequested.connect(self._end_active_figure)
            window.mainProfilesChanged.connect(self.host.viewer.set_temporary_profiles)
            window.mainSurfaceChanged.connect(self.host.viewer.set_temporary_surface)
            window.mainSurfaceOpacityChanged.connect(self.host.viewer.set_temporary_surface_opacity)
            self.host.viewer.set_temporary_surface_opacity(1.)
            window.promoteProfilesRequested.connect(self.promote_profiles)
            window.promoteGroundRequested.connect(self.promote_ground_points)
            window.recent_code = self._recent_code
            window.recent_point_only = self._recent_point_only
            window.candidateChanged.connect(self._candidate_changed)
            window.codesChanged.connect(self._apply_workspace_standards)
            window.keymapImportRequested.connect(lambda: self.edit_keymap(import_now=True))
            window.referenceHelpRequested.connect(self.show_reference)
            window.codeFavoriteChanged.connect(self._toggle_code_favorite)
            window.codeRemarkRequested.connect(self._edit_code_remark)
            window.pointBudgetChanged.connect(self.host.set_point_budget)
            window.elevationBandChanged.connect(self.host.set_elevation_band_m)
            prefs = self.host.prefs
            controls = window.render_controls
            radii, span, swath = controls.low_pick_settings_m()
            controls.set_low_pick_settings_m(prefs.value("topoLowPickInitialM", radii[0], type=float),
                                             prefs.value("topoLowPickSpanM", span, type=float),
                                             prefs.value("topoLowPickSliceM", swath, type=float))
            controls.refine_pick.setChecked(prefs.value("topoRefineMapPicks", True, type=bool))
            controls.low_pick_profile.setChecked(prefs.value("topoShowLowPickProfile", True, type=bool))
            controls.set_low_pick_style(prefs.value("topoLowPickProfileMode", "mid_average", type=str),
                                        prefs.value("topoLowPickTransparency", 40, type=int))
            controls.lowPickChanged.connect(self._save_low_pick_settings)
            controls.lowPickDisplayChanged.connect(self._save_low_pick_settings)
            window.set_overlay_style(prefs.value("topoFullCrosshair", False, type=bool),
                                     prefs.value("topoCrosshairWidth", 1., type=float),
                                     prefs.value("topoLineworkWidth", 1.6, type=float))
            window.overlaySettingsChanged.connect(self._save_overlay_style)
            window.use_main_map_alignment = True
            window.mapAlignmentPrompt.connect(self._prompt_map_alignment)
            window.mapAlignmentEnded.connect(self._end_map_alignment)
            window.layoutReset.connect(lambda: self.host.prefs.remove("topoDockLayout"))
            render_reason = f"TOPO LAS render {id(window)}"
            window.renderBusyChanged.connect(lambda busy: self.host.cloud_detail.set_work_paused(render_reason, busy))
            window.closed.connect(self._workspace_closed)
            self.workspace = window
            window.set_point_budget(self.host.point_budget)
            window.set_elevation_band_m(self.host.elevation_band_m)
            window.setStyleSheet(self.host.styleSheet())
            size = self.host.prefs.value("topoGeometry")
            arrangement = self.host.prefs.value("topoDockLayout")
            if size is not None:
                window.restoreGeometry(size)
            if arrangement is not None and window.restoreState(arrangement, TOPO_LAYOUT_STATE_VERSION):
                window._laid_out = True
        self.workspace.render_targets.set_project(self.project)
        standards = standards_for(self.project)
        self.workspace.set_standards(standards)
        self.workspace.set_multiple_codes_allowed(self.command is None)
        adjusting_point = self._point_adjustment.staged if self._point_adjustment is not None else None
        self.workspace.set_editing(self._editing is not None or adjusting_point is not None,
                                   point_number=adjusting_point.point_number if adjusting_point else None,
                                   line_controls=bool(adjusting_point and line_assignments(adjusting_point, standards)),
                                   feature_codes=bool(adjusting_point and adjusting_point.feature_assignments))
        refine_pick = from_map and not (self.command or self._editing or adjusting_point)
        self.workspace.set_survey(self.cloud_source, candidate, units=_UNIT[frame.horizontal_unit],
                                  vertical_units=_UNIT[frame.vertical_unit], provenance=provenance, refine_pick=refine_pick)
        self.sync_tin_contours()
        if self._learning_config():
            self.workspace.set_initial_pick(candidate, provenance, camera=camera_context(self.host.viewer))
        command_input = from_map and self.topo_code_pending
        self.workspace.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, command_input)
        self.workspace.show()
        self.workspace.raise_()
        self.sync_scene()
        self._candidate_changed(self.workspace.candidate)
        if command_input:
            self.entry.clear()
            self.entry.setPlaceholderText("Feature code and linework controls")
            self.host.activateWindow()
            self.focus()
            self._message(f"TOPO point {self.workspace.orbit_point_number.value()} · Type code and controls. "
                          "Enter records. Esc abandons.")

    def _candidate_changed(self, position):
        self.host.viewer.draft_candidate = position
        self.host.viewer.update()

    def _learning_config(self):
        learner = getattr(self.host, "feature_learning", None)
        source = self.workspace.sample if self.workspace is not None else None
        return learner.capture_config(source) if learner is not None else None

    def _capture_shot(self, shot, standards, placement=None, *, training_config=None, ground_template=None):
        config = training_config or self._learning_config()
        if not config or self.workspace is None:
            return
        from automated_training import is_automated

        target = self._editing or self._resume
        feature_id = target[0] if target is not None else shot.feature_id
        if feature_id or self._point_adjustment is not None:
            if any(is_automated(self.project, item) for item in self.project.features
                   if item.id == feature_id or shot.id in item.draft_shot_ids):
                return
        provenance = dict(shot.provenance) if isinstance(shot.provenance, dict) else {"method": shot.provenance}
        prior = provenance.get(LEARNING_KEY, {})
        if not isinstance(prior, dict) or prior.get("library_id") != config["library_id"]:
            prior = None
        try:
            if ground_template is None:
                context = capture_training_context(config, self.workspace, self.host.viewer, shot, standards,
                                                   prior=prior, placement=placement, project=self.project)
            else:
                context = ground_batch_training_context(ground_template, shot.xyz, placement or provenance)
        except (OSError, TypeError, ValueError) as error:
            self.host.log(f"Could not capture feature learning context · {error}")
        else:
            if context is not None:
                layout = KeymapProfile.from_project(self.project, standards).layout
                codes = ground_point_codes(self.project, standards, layout) if provenance.get("low_pick") else ()
                local_ground = any(item.code in codes for item in shot.feature_assignments)
                if provenance.get("method") == GROUND_POINT_METHOD or local_ground:
                    grid = provenance.get("ground_grid", {"sampling": "single"})
                    provenance["ground_grid"] = context["ground_grid"] = grid
                    if ground_template is None:
                        if not codes:
                            codes = ground_point_codes(self.project, standards, layout)
                        context["labels"] = [{**label, "canonical_feature_id": GROUND_FEATURE}
                                             if label["geometry"] == "point" and label["code"] in codes else label
                                             for label in context["labels"]]
                shot.provenance = {**provenance, LEARNING_KEY: context}
                return context

    def _save_overlay_style(self, extended, crosshair_width, linework_width):
        prefs = self.host.prefs
        prefs.setValue("topoFullCrosshair", extended)
        prefs.setValue("topoCrosshairWidth", crosshair_width)
        prefs.setValue("topoLineworkWidth", linework_width)

    def _save_low_pick_settings(self, *_):
        if self.workspace is not None:
            controls = self.workspace.render_controls
            radii, span, swath = controls.low_pick_settings_m()
            prefs = self.host.prefs
            prefs.setValue("topoLowPickInitialM", radii[0])
            prefs.setValue("topoLowPickSpanM", span)
            prefs.setValue("topoLowPickSliceM", swath)
            prefs.setValue("topoLowPickProfileMode", controls.low_pick_mode.currentData())
            prefs.setValue("topoLowPickTransparency", controls.low_pick_transparency.value())
            prefs.setValue("topoRefineMapPicks", controls.refine_pick.isChecked())
            prefs.setValue("topoShowLowPickProfile", controls.low_pick_profile.isChecked())

    def quick_record(self):
        if self._point_adjustment is None and (self.cogo.active or self._resume_pending or self.ortho_drawing):
            return False
        return self.workspace.quick_record() if self.workspace is not None else False

    def _workspace_closed(self):
        from topo_workspace import TOPO_LAYOUT_STATE_VERSION

        self.host.cad_edit.cancel()
        self._end_point_adjustment(restore_view=False)
        self.host.prefs.setValue("topoGeometry", self.workspace.saveGeometry())
        self.host.prefs.setValue("topoDockLayout", self.workspace.saveState(TOPO_LAYOUT_STATE_VERSION))
        self.workspace = None
        if self._armed:
            self.entry.clear()
            self.entry.setPlaceholderText(_IDLE)
        self.current_source_ids.clear()
        self.host.viewer.draft_candidate = None
        self.host.viewer.set_temporary_profiles(())
        self.host.viewer.set_temporary_surface(None)

    def promote_ground_points(self, samples):
        """Record TIN brush samples in a single undoable edit."""
        if (self.host.thread is not None or self.host._saving or self.command is not None
                or self._editing is not None or self._point_adjustment is not None or self._map_alignment is not None
                or self.host.cad_edit.active):
            self._message("Finish the active operation before recording ground samples.")
            return
        title = "Record ground samples"
        try:
            positions = ground_sample_positions(samples)
            label = "ground sample" if len(positions) == 1 else "ground samples"
            try:
                suggested = self._next_number()
            except ValueError:
                suggested = 1
            standards = standards_for(self.project)
            source_ids = tuple(sorted(self.current_source_ids))
            while True:
                first, accepted = QInputDialog.getInt(self.workspace or self.host, title,
                                                      f"Start point number for {len(positions):,} {label}",
                                                      suggested, 1, MAX_POINT_NUMBER)
                if not accepted:
                    return
                try:
                    shots, numbers, proposed = prepare_ground_shots(self.project, standards, positions,
                                                                    first=first, source_ids=source_ids)
                except ValueError as error:
                    self.host.on_error(str(error), title)
                    suggested = first
                else:
                    break
            if self.workspace is not None:
                brush = self.workspace.ground_brush.training_settings()
                grid = {key: brush[key] for key in ("spacing_m", "max_angle_deg", "brush_radius_m") if key in brush}
                grid.update(sampling="brush", session_id=uuid4().hex)
                config = self._learning_config()
                template = None
                for shot in shots:
                    shot.provenance["ground_grid"] = grid.copy()
                    if config:
                        context = self._capture_shot(shot, proposed, training_config=config, ground_template=template)
                        if template is None:
                            template = context
            recorded = [*self.project.draft_shots, *shots]
            drafts = linework_from_shots(recorded, proposed, CoordinateFrame(self.project))
            added_codes = standards != proposed
            self.host._remember(include_standards=added_codes)
            if added_codes:
                self.project.settings["draft_standards"] = proposed.to_dict()
            self.project.draft_shots = recorded
            commit_point_numbers(self.project, numbers)
            self._install_drafts(drafts)
            if added_codes:
                self.update_codes()
            code = shots[0].code
            self.project.add_history("Record fitted TOPO ground points", points=len(shots), code=code,
                                     first=numbers[0], last=numbers[-1])
            self._changed()
            message = f"Recorded {len(shots):,} {label} with code {code}."
            if self.workspace is not None:
                self.workspace.ground_brush.stored()
                self.workspace.statusBar().showMessage(message, 8000)
            self._message(message)
        except (OSError, TypeError, ValueError) as error:
            self.host.on_error(str(error), title)

    def promote_profiles(self, paths):
        """Record selected fitted vertices as one undoable survey edit."""
        if (self.host.thread is not None or self.host._saving or self.command is not None
                or self._editing is not None or self._point_adjustment is not None or self._map_alignment is not None
                or self.host.cad_edit.active):
            self._message("Finish the active operation before creating grade breaks.")
            return
        try:
            runs = profile_runs(paths)
            try:
                suggested = self._next_number()
            except ValueError:
                suggested = 1
            standards = standards_for(self.project)
            count = sum(map(len, runs))
            while True:
                first, accepted = QInputDialog.getInt(self.workspace, "Create grade breaks",
                                                      f"Start point number for {count:,} fitted vertices",
                                                      suggested, 1, MAX_POINT_NUMBER)
                if not accepted:
                    return
                try:
                    shots, numbers, proposed = prepare_profile_shots(self.project, standards, runs, first=first,
                                                                     source_ids=sorted(self.current_source_ids))
                except ValueError as error:
                    self.host.on_error(str(error), "Create grade breaks")
                    suggested = first
                else:
                    break
            recorded = [*self.project.draft_shots, *shots]
            drafts = linework_from_shots(recorded, proposed, CoordinateFrame(self.project))
            added_codes = standards != proposed
            self.host._remember(include_standards=added_codes)
            if added_codes:
                self.project.settings["draft_standards"] = proposed.to_dict()
            self.project.draft_shots = recorded
            commit_point_numbers(self.project, numbers)
            self._install_drafts(drafts)
            if added_codes:
                self.update_codes()
            figures = sum(len(run) > 1 for run in runs)
            self.project.add_history("Record fitted TOPO profile vertices", grade_breaks=figures, points=len(shots),
                                     first=numbers[0], last=numbers[-1], codes=sorted({shot.code for shot in shots}))
            self._changed(next((shot.feature_id for shot in shots if shot.feature_id), None))
            message = f"Recorded {len(shots):,} fitted vertices"
            if figures:
                message += f" with {figures:,} grade-break figures"
            message += "."
            self._message(message)
            if self.workspace is not None:
                self.workspace.statusBar().showMessage(message, 8000)
        except (OSError, TypeError, ValueError) as error:
            self.host.on_error(str(error), "Create grade breaks")

    def accept_shot(self, payload):
        if self._map_alignment is not None:
            self.workspace.shot_rejected("Finish or cancel cube alignment before recording a shot.")
            return
        try:
            values = dict(payload)
            first = values.pop("point_number", None)
            keyboard_input = values.pop("keyboard_input", False)
            recent = None
            if self._point_adjustment is not None:
                self._apply_point_adjustment(values["xyz"], values.get("provenance"))
                return
            if self._editing:
                if first is not None:
                    raise ValueError("Editing an existing vertex keeps its point number.")
                self._apply_edit(values["xyz"], values.get("provenance"), capture=True)
            else:
                standards = standards_for(self.project)
                shot = self._validated_survey_shot(values, standards)
                self._capture_shot(shot, standards)
                if self.command:
                    if len(shot.feature_assignments) != 1 or shot.controls:
                        raise ValueError("A PL or ARC vertex takes one code. Use the CAD command to control its linework.")
                    if shot.feature_assignments[0].point_only or standards.code_for(shot.code).geometry == "point":
                        raise ValueError("Choose a line or area code for the PL or ARC vertex.")
                    self._add(shot.xyz, {"code": shot.code, "provenance": shot.provenance}, point_number=first)
                else:
                    self._commit_survey_shot(shot, standards, first, "TOPO LAS shot")
                    if keyboard_input:
                        recent = shot.feature_assignments[-1]
            if self.workspace is not None:
                self._recent_code = (self.workspace.shot_committed(recent=recent) if recent is not None else
                                     self.workspace.shot_committed())
                self._recent_point_only = self.workspace.recent_point_only
                self.refresh_point_number()
            if keyboard_input:
                self.entry.clear()
                self.entry.setPlaceholderText(_IDLE)
        except (ValueError, OSError) as error:
            self._message(str(error))
            if self.workspace is not None:
                self.workspace.shot_rejected(str(error))

    @staticmethod
    def _validated_survey_shot(values, standards):
        shot = DraftShot(**values)
        if not shot.feature_assignments:
            raise ValueError("Choose a code before recording a survey shot.")
        position = np.asarray(shot.xyz, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Enter finite easting, northing and elevation.")
        for assignment in shot.assignments:
            standards.validate_assignment(assignment)
        return shot

    def _commit_survey_shot(self, shot, standards, first, operation):
        numbers = allocate_point_numbers(self.project, first=first)
        shot.point_number = numbers[0]
        recorded = [*self.project.draft_shots, shot]
        drafts = linework_from_shots(recorded, standards, CoordinateFrame(self.project))
        self.host._remember()
        self.project.draft_shots = recorded
        commit_point_numbers(self.project, numbers)
        self._install_drafts(drafts)
        codes = [assignment.code for assignment in shot.feature_assignments]
        self.project.add_history(operation, number=shot.point_number, code=shot.code, codes=codes)
        self._changed(shot.feature_id or None)
        self._message(f"Recorded shot {shot.point_number} · {', '.join(codes)}")

    def record_photo_shot(self, payload):
        if self.host.thread is not None or self.host._saving or self.command or self._editing or self._point_adjustment or self._map_alignment:
            raise ValueError("Finish the active operation before recording a photo survey shot.")
        values = dict(payload)
        first = values.pop("point_number", None)
        standards = standards_for(self.project)
        shot = self._validated_survey_shot(values, standards)
        self._commit_survey_shot(shot, standards, first, "PIX4D photo survey shot")
        return shot

    def start_point_adjustment(self, point, *, code_change=None):
        if self.host.thread is not None or self.host._saving:
            return
        source = self._cloud()
        if source is None:
            return
        original = next((shot for shot in self.project.draft_shots if shot.id == point.id), None)
        if original is None:
            self._message("The selected point is no longer in the project.")
            return
        self._end_point_adjustment()
        self.cancel_map_alignment()
        self.host.georeference.cancel_pick()
        self.host.cad_edit.cancel()
        self.cancel_subcommand()
        workspace, view = self.workspace, self.host.viewer
        previous = None if workspace is None or workspace.candidate is None else workspace.candidate.copy()
        previous_provenance = {} if workspace is None else dict(workspace.candidate_provenance)
        self._point_adjustment = _PointAdjustment(replace(original), point, (view.pick_mode, view.pick_cloud_3d),
                                                  previous, previous_provenance,
                                                  None if workspace is None else workspace.initial_pick,
                                                  workspace is not None and workspace.candidate_record_pending,
                                                  workspace is not None and workspace.isVisible(), code_change=code_change)
        view.pick_mode = view.pick_cloud_3d = False
        try:
            self._open_topo(source, point.xyz, provenance={"method": "Recorded survey point", "point_number": point.point_number})
        except (OSError, ValueError) as error:
            self._end_point_adjustment()
            self._message(str(error))
            return
        message = f"Adjust point {point.point_number} in TOPO LAS, then choose Apply point edit. Esc cancels."
        self._message(message)
        self.workspace.statusBar().showMessage(message)

    def cancel_point_adjustment(self):
        if not self._end_point_adjustment():
            return False
        self._message("Point adjustment cancelled.")
        if self.workspace is not None:
            self.workspace.statusBar().showMessage("Point adjustment cancelled.", 4500)
        return True

    def edit_adjusted_point_controls(self):
        adjustment = self._point_adjustment
        if adjustment is None or self.workspace is None or self.host.thread is not None or self.host._saving:
            return
        standards = standards_for(self.project)
        if not line_assignments(adjustment.staged, standards):
            return
        editor = SurveyPointEditor(adjustment.staged, standards, controls_only=True, parent=self.workspace)
        if (editor.exec() == QDialog.DialogCode.Accepted and editor.result_shot is not None
                and self._point_adjustment is adjustment):
            adjustment.staged = editor.result_shot
            self.workspace.statusBar().showMessage("Linework controls staged. Choose Apply point edit to update the point.", 4500)

    def edit_adjusted_point_code(self):
        adjustment = self._point_adjustment
        if adjustment is None or self.workspace is None or self.host.thread is not None or self.host._saving:
            return
        editor = SurveyPointEditor(adjustment.staged, standards_for(self.project), code_only=True,
                                   code_change=adjustment.code_change, parent=self.workspace,
                                   figure_point_count=lambda code: connected_figure_point_count(
                                       self.project, adjustment.original.id, code))
        if editor.exec() == QDialog.DialogCode.Accepted and self._point_adjustment is adjustment:
            adjustment.code_change = editor.code_change
            message = ("Code change staged. Choose Apply point edit to save it." if editor.code_change is not None
                       else "Recorded feature code retained.")
            self.workspace.statusBar().showMessage(message, 4500)

    def _end_point_adjustment(self, *, applied=False, restore_view=True):
        adjustment = self._point_adjustment
        if adjustment is None:
            return False
        self._point_adjustment = None
        view = self.host.viewer
        view.pick_mode, view.pick_cloud_3d = adjustment.pick_mode
        if self.workspace is not None:
            self.workspace.set_editing(self._editing is not None)
            pending = False
            resume_draft = (self.command is not None or self._editing is not None
                            or (self._armed and adjustment.previous_pending))
            if restore_view and (not applied or resume_draft):
                candidate, provenance = adjustment.previous_candidate, adjustment.previous_provenance
                pending = adjustment.previous_pending
                if candidate is None and not applied:
                    candidate = adjustment.original.xyz
                    provenance = {"method": "Recorded survey point", "point_number": adjustment.original.point_number}
                self.workspace.set_candidate(candidate, provenance=provenance)
                self.workspace.initial_pick = adjustment.previous_initial_pick
                self._candidate_changed(candidate)
            self.workspace.set_candidate_record_pending(pending)
            if restore_view and self.ortho_drawing and not adjustment.workspace_visible:
                self.workspace.hide()
            self.refresh_point_number()
        return True

    def _apply_point_adjustment(self, xyz, placement):
        adjustment = self._point_adjustment
        if self.host.thread is not None or self.host._saving:
            raise ValueError("Wait for the active operation before applying the point edit.")
        original = next((shot for shot in self.project.draft_shots if shot.id == adjustment.original.id), None)
        if original != adjustment.original:
            raise ValueError("This point changed while it was open. Cancel the adjustment and reopen it.")
        position = np.asarray(xyz, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Enter finite easting, northing and elevation.")
        provenance = original.provenance
        if not np.array_equal(position, original.xyz):
            provenance = dict(provenance) if isinstance(provenance, dict) else {"method": provenance}
            provenance["position_edit"] = {"previous_xyz": list(original.xyz), "placement": dict(placement or {})}
        updated = replace(adjustment.staged, xyz=position.tolist(), provenance=provenance)
        changed = updated != original or adjustment.code_change is not None
        capture = (updated.id, placement) if not np.array_equal(position, original.xyz) else None
        if changed and not self.host._apply_point_edits(replacements=[updated], code_change=adjustment.code_change,
                                                        position_capture=capture):
            return
        resume_topo = not (self.command or self._armed or self._editing)
        self._end_point_adjustment(applied=True)
        message = f"Updated recorded point {updated.point_number}." if changed else f"Point {updated.point_number} is unchanged."
        if resume_topo and self._continue_topo_picking():
            message += " Pick the next point in the main view."
        self._message(message)
        if self.workspace is not None:
            self.workspace.statusBar().showMessage(message, 4500)

    def regenerate(self):
        drafts = linework_from_shots(self.project.draft_shots, standards_for(self.project), CoordinateFrame(self.project))
        self._install_drafts(drafts)

    def _end_active_figure(self, code):
        from topo_standards import end_active_figure

        try:
            if self._map_alignment is not None:
                raise ValueError("Finish or cancel cube alignment before ending a line.")
            if self.host.thread is not None or self.host._saving:
                raise ValueError("Wait for the active operation before ending a line.")
            standards = standards_for(self.project)
            updated, point = end_active_figure(self.project.draft_shots, standards, code)
            drafts = linework_from_shots(updated, standards, CoordinateFrame(self.project))
            self.host._remember()
            self.project.draft_shots = updated
            self._install_drafts(drafts)
            self.project.add_history("End TOPO LAS figure", code=code, number=point)
            self._changed()
            message = f"Ended {code} at shot {point}."
            self.host.status.setText(message)
            if self.workspace is not None:
                self.workspace.show_shot_status(message)
            if self.photo_survey is not None:
                self.photo_survey.popup.status.setText(message)
        except (ValueError, OSError) as error:
            self.host.status.setText(str(error))
            if self.workspace is not None:
                self.workspace.show_shot_status(str(error))
            if self.photo_survey is not None:
                self.photo_survey.popup.shot_rejected(str(error))

    def _install_drafts(self, drafts):
        retained = [item for item in self.project.features if item.source != "TOPO shots"]
        previous = {item.id: item for item in self.project.features if item.source == "TOPO shots"}
        shots = {shot.id: shot for shot in self.project.draft_shots}
        manual = {key for item in retained if item.source == "Polyline" for key in item.draft_shot_ids}
        for key, shot in shots.items():
            if key not in manual:
                shot.feature_id = ""
        for item in drafts:
            if item.id in previous:
                item.status = previous[item.id].status
                item.locked = previous[item.id].locked
            for shot_id in item.draft_shot_ids:
                if not shots[shot_id].feature_id and any(
                        entry.code == item.draft_code for entry in shots[shot_id].feature_assignments):
                    shots[shot_id].feature_id = item.id
        self.project.features = retained + drafts

    def _changed(self, selected=None):
        self.host._refresh_features(selected)
        self.host._changed()

    def start_vertex_edit(self):
        feature = self.host._feature()
        if self.host.thread or self.command:
            return
        if feature is None:
            self._message("Select a polyline before editing a vertex.")
            return
        self.cancel()
        self._editing = (feature.id, None)
        self._arm_map_pick()
        self._message("Pick the vertex to edit.")

    def _pick_edit_vertex(self, x, y, *, screen=False):
        feature_id = self._editing[0]
        feature = next(item for item in self.project.features if item.id == feature_id)
        candidates = np.asarray(feature.xyz)
        shot_ids = set(feature.draft_shot_ids)
        authored = np.asarray([shot.xyz for shot in self.project.draft_shots if shot.id in shot_ids])
        positions = authored if len(authored) else candidates
        coordinates = self.host.viewer.project(positions) if screen else positions[:, :2]
        nearest_index = int(np.argmin(np.square(coordinates - [x, y]).sum(axis=1)))
        if len(authored):
            nearest = authored[nearest_index]
            index = int(np.argmin(np.square(candidates - nearest).sum(axis=1)))
        else:
            index = nearest_index
        self._editing = (feature.id, index)
        if not self.planar and (source := self._cloud()) is not None:
            self._open_topo(source, candidates[index])
            self._message("Adjust XYZ in TOPO LAS and accept the edit.")
        else:
            self.focus()
            self._message("Pick the new position or enter its coordinates." if self.planar else "Enter the new easting, northing and elevation.")

    def _editable_point(self):
        feature_id, index = self._editing
        return next(item.xyz[index] for item in self.project.features if item.id == feature_id)

    def _apply_edit(self, xyz, provenance=None, *, capture=False):
        feature_id, index = self._editing
        feature = next((item for item in self.project.features if item.id == feature_id), None)
        if not feature or index is None:
            raise ValueError("Pick the vertex to edit.")
        before = feature.xyz[index]
        position = np.asarray(xyz, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Enter finite easting, northing and elevation.")
        if feature.draft_planar or self.planar:
            position[2] = before[2]
        if capture and np.array_equal(position, before):
            self.cancel()
            continued = self._continue_topo_picking()
            self._message("Vertex is unchanged. Pick the next point in the main view." if continued else "Vertex is unchanged.")
            return
        matching = [shot for shot in self.project.draft_shots if shot.id in feature.draft_shot_ids
                    and np.allclose(shot.xyz, before, rtol=0, atol=1e-8)]
        if feature.source == "TOPO shots" and not matching:
            raise ValueError("Choose one of the recorded shots to edit a coded curve.")
        self.host._remember()
        for shot in matching:
            shot.xyz = position.tolist()
            if not isinstance(shot.provenance, dict):
                shot.provenance = {"method": shot.provenance} if shot.provenance else {}
            shot.provenance.update(provenance or {"method": "Edited coordinates"})
            if capture and not np.array_equal(position, before):
                self._capture_shot(shot, standards_for(self.project), provenance)
        closed = feature.xyz[0] == feature.xyz[-1]
        if feature.source == "TOPO shots":
            self.regenerate()
        elif matching and feature.source == "Polyline":
            linked = {shot.id: shot for shot in self.project.draft_shots}
            ordered = [linked[key] for key in feature.draft_shot_ids if key in linked]
            feature.xyz = _figure_positions(ordered, standards_for(self.project), CoordinateFrame(self.project))
            if closed and feature.xyz[-1] != feature.xyz[0]:
                feature.xyz.append(feature.xyz[0].copy())
        else:
            feature.xyz[index] = position.tolist()
            if closed and index in {0, len(feature.xyz) - 1}:
                feature.xyz[0 if index else -1] = position.tolist()
        self.project.add_history("Edit draft vertex", feature=feature_id, vertex=index, xyz=position.tolist())
        self.cancel()
        self._changed(feature_id)
        continued = capture and self._continue_topo_picking()
        self._message("Vertex updated. Pick the next point in the main view." if continued else "Vertex updated.")

    def import_codes(self):
        paths, _ = QFileDialog.getOpenFileNames(self.host, "Import survey drafting standards", self.host._project_folder(),
                                                "Survey standards (*.fxl *.fdb_xdef *.f2f_xdef *.dxf *.json *.csv *.tsv *.txt)")
        if not paths:
            return
        try:
            import json

            options = {}
            code_tables = []
            suffixes = {".fxl": "fxl", ".fdb_xdef": "fdb", ".f2f_xdef": "f2f", ".dxf": "dxf"}
            standards = standards_for(self.project)
            for value in paths:
                path = Path(value)
                if path.suffix.lower() == ".json":
                    standards = DraftStandards.from_dict(json.loads(path.read_text(encoding="utf-8-sig")))
                elif path.suffix.lower() in suffixes:
                    options[suffixes[path.suffix.lower()]] = path
                elif path.suffix.lower() in {".csv", ".tsv", ".txt"}:
                    code_tables.append(path)
            for path in code_tables:
                standards = read_survey_code_table(path, base=standards)
            if options:
                standards = read_standards(base=standards, **options)
            self._standards_changed(standards.to_dict())
        except (OSError, ValueError, ParseError) as error:
            self.host.on_error(str(error))

    def _apply_workspace_standards(self, standards):
        try:
            self._standards_changed(standards)
        except ValueError as error:
            if self.workspace is not None:
                self.workspace.set_standards(standards_for(self.project))
            self.host.on_error(str(error), "Survey standards")

    def _reference_items(self, *, refresh=False):
        if refresh or self._survey_reference is None:
            from survey_feature_library import load_feature_library, load_library_settings

            self._survey_reference = load_feature_library(load_library_settings(self.host.prefs))
        return self._survey_reference

    def _sync_keymap(self, standards):
        if self.workspace is None and self.photo_survey is None:
            return
        profile = KeymapProfile.from_project(self.project, standards)
        counts = Counter()
        for shot in self.project.draft_shots:
            for assignment in shot.feature_assignments:
                code = assignment.code
                definition = (standards.point_code_for(code) if assignment.point_only else None) or standards.code_for(code)
                if code not in standards.codes:
                    code = re.sub(r"\d+$", "", code) or code
                counts[role_key(code, definition.geometry)] += 1
        context = (profile.layout, self._reference_items(), self.project.settings.get(FAVORITES_KEY, ()),
                   [key for key, _ in counts.most_common(9)])
        if self.workspace is not None:
            self.workspace.set_keymap_context(*context)
        if self.photo_survey is not None:
            self.photo_survey.popup.set_keymap(*context)

    def _toggle_code_favorite(self, key, pinned):
        favorites = list(self.project.settings.get(FAVORITES_KEY, ()))
        if pinned == (key in favorites):
            return
        self.host._remember(include_standards=True)
        if pinned:
            favorites.append(key)
        else:
            favorites.remove(key)
        self.project.settings[FAVORITES_KEY] = favorites
        self._sync_keymap(standards_for(self.project))
        self.host._changed()

    def _edit_code_remark(self, key):
        standards = standards_for(self.project)
        profile = KeymapProfile.from_project(self.project, standards)
        parent = self.photo_survey.popup if self.photo_survey is not None and self.photo_survey.popup.isVisible() else self.workspace
        remark, ok = QInputDialog.getMultiLineText(parent or self.host, "Profile remark", "Personal remark for this code",
                                                  profile.layout.remarks.get(key, ""))
        if ok:
            self.host._remember(include_standards=True)
            remarks = {**profile.layout.remarks, key: remark.strip()}
            profile = replace(profile, layout=replace(profile.layout, remarks=remarks))
            if profile.id and profile.name:
                try:
                    KeymapStore(self.host.prefs).save(profile)
                except OSError as error:
                    self.host.on_error(str(error), "Save profile remark")
            self.project.settings[PROJECT_KEY] = profile.project_data()
            self._sync_keymap(standards)
            self.host._changed()

    def show_reference(self, key="", *, parent=None):
        from survey_feature_browser import SurveyFeatureBrowser

        standards = standards_for(self.project)
        profile = KeymapProfile.from_project(self.project, standards)
        library = self._reference_items(refresh=True)
        identity = profile.layout.bindings.get(key)
        if not identity and key:
            try:
                code, geometry = key.rsplit(":", 1)
                definition = standards.point_code_for(code) if geometry == "point" else standards.code_for(code)
                if definition is not None:
                    binding = profile.layout.binding_key(definition, code)
                    identity = (profile.layout.bindings[binding] if binding in profile.layout.bindings
                                else suggest_feature(definition, library)[0])
            except ValueError:
                pass
        browser = SurveyFeatureBrowser(self.host.prefs, identity, parent or self.workspace or self.host)
        def refresh():
            self._reference_items(refresh=True)
            self._sync_keymap(standards_for(self.project))
        browser.libraryChanged.connect(refresh)
        browser.exec()

    def edit_keymap(self, *, import_now=False, parent=None):
        from survey_keymap_dialog import SurveyKeymapDialog
        from survey_keymaps import preserve_used_codes

        current = KeymapProfile.from_project(self.project, standards_for(self.project))
        dialog = SurveyKeymapDialog(parent or self.workspace or self.host, current, self.host.prefs, folder=self.host._project_folder())
        if import_now:
            dialog.import_files()
        result = dialog.exec()
        self._reference_items(refresh=True)
        self._sync_keymap(standards_for(self.project))
        if result == QDialog.DialogCode.Accepted:
            try:
                profile = preserve_used_codes(current, dialog.result_profile, self.project)
                self._standards_changed(profile.standards.to_dict(), keymap=profile.project_data())
            except ValueError as error:
                self.host.on_error(str(error), "Firm survey codes")

    def _standards_changed(self, standards, *, keymap=None):
        previous = standards_for(self.project)
        settings = {**self.project.settings, "draft_standards": standards}
        if keymap is not None:
            settings[PROJECT_KEY] = keymap
        candidate = replace(self.project, settings=settings)
        proposed = standards_for(candidate)
        shots = self.project.draft_shots
        if any(item.also_point for item in proposed.codes.values()):
            shots = [_preserve_standalone_roles(shot, previous, proposed) for shot in shots]
        if proposed.controls != previous.controls:
            shots = [_remap_shot_controls(shot, previous, proposed) for shot in shots]
        figures = linework_from_shots(shots, proposed, CoordinateFrame(candidate))

        self.host._remember(include_standards=True)
        self.project.settings["draft_standards"] = proposed.to_dict()
        if keymap is not None:
            self.project.settings[PROJECT_KEY] = keymap
        self.project.draft_shots = shots
        self._install_drafts(figures)
        self.project.add_history("Update drafting standards", sources=proposed.sources, codes=len(proposed.codes))
        self.update_codes()
        self._changed()

    def export_points(self):
        from survey_number_review import review_figure_numbers

        if self.host.thread or self.host._saving:
            return
        project = self.project
        if not project.draft_shots:
            self._message("Record a coded TOPO LAS shot before exporting survey points.")
            return
        original_shots, original_features = project.draft_shots, project.features
        try:
            figure_numbers = review_figure_numbers(self.host, project)
        except ValueError as error:
            self.host.on_error(str(error), "Audit PNEZD figure order")
            return
        if figure_numbers is None:
            return
        selected, _ = QFileDialog.getSaveFileName(self.host, "Export Civil 3D PNEZD points", self.host._project_folder(), "PNEZD CSV (*.csv)")
        if selected:
            try:
                if (self.project is not project or project.draft_shots is not original_shots
                        or project.features is not original_features or self.host.thread or self.host._saving):
                    raise ValueError("The project changed during review. Run Export PNEZD again.")
                path = Path(selected)
                if not path.suffix:
                    path = path.with_suffix(".csv")
                report = write_pnezd(path, project, figure_numbers=figure_numbers)
                count = self.host._apply_figure_number_repair(figure_numbers, export_path=path)
                summary = f"Exported coded survey points · {path.name}"
                if count:
                    summary += f" · {count:,} point numbers updated in the project. Save to keep the repair."
                self._message(summary)
                self.host.log(summary)
                project.add_history("Export PNEZD", path=str(path), report=report)
                self.host._changed()
            except (OSError, ValueError) as error:
                self.host.on_error(str(error))
