"""Route CAD context menus, point placement, and object snaps across the views."""

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QMenu

from cad_snap_dialog import CadSnapPopup, DEFAULT_SNAP_MODES, SNAP_MODE_KEYS
from geo_io import CoordinateFrame


SNAP_NAMES = dict(endpoint="Endpoint", midpoint="Midpoint", intersection="Plan intersection",
                  near="Near", perpendicular="Perpendicular", node="Survey node")


class CadEditing:
    def __init__(self, host):
        self.host = host
        self.enabled = host.prefs.value("cadSnapping", False, type=bool)
        self.modes = frozenset(str(host.prefs.value("cadSnapModes", ",".join(sorted(DEFAULT_SNAP_MODES)))).split(",")) & set(SNAP_MODE_KEYS)
        self.popup = None
        self.operation = None
        self.feature_id = None
        self.edge = None
        self.seed = None
        self.saved_pick = None
        self.circle_points = None

    @property
    def active(self):
        return self.operation is not None

    def _message(self, text):
        self.host.status.setText(text)
        workspace = self.host.drafting.workspace
        if workspace is not None:
            workspace.statusBar().showMessage(text, 5000)

    def settings(self):
        if self.popup is None:
            self.popup = CadSnapPopup(self.host)
            self.popup.changed.connect(self._set_snaps)
            self.popup.toggleRequested.connect(self.toggle)
        self.popup.set_state(self.enabled, self.modes)
        self.popup.show()
        self.popup.raise_()

    def _set_snaps(self, enabled, modes):
        self.enabled, self.modes = bool(enabled), frozenset(modes)
        self.host.prefs.setValue("cadSnapping", self.enabled)
        self.host.prefs.setValue("cadSnapModes", ",".join(sorted(self.modes)))
        if self.popup is not None:
            self.popup.set_state(self.enabled, self.modes)

    def toggle(self):
        self._set_snaps(not self.enabled, self.modes)
        self._message(f"CAD object snaps {'on' if self.enabled else 'off'} (F3).")

    def _features(self):
        return self.host.viewer._visible_lines()

    def _frame_options(self, view, workspace=None):
        main = self.host.viewer
        if view == "main":
            axes = (0, 1) if main.mode == "Top" else () if main.mode == "Perspective" else (0,)
            return main.project, 11., axes
        if view == "orbit":
            orbit = workspace.orbit_view
            return lambda xyz: orbit.project(orbit._local(xyz)), 11., ()
        plot = workspace.plots[view]
        ratio = plot._target().width() / max(1, plot.image.width())
        return plot.project, 11. / max(ratio, .001), (0, 1) if view in {"top", "bottom"} else (0,)

    def _near_shots(self, screen, projector, tolerance, workspace=None):
        shots = self.host.project.draft_shots if workspace is None else workspace.visible_survey_shots
        if not shots:
            return []
        pix = projector([item.xyz for item in shots])
        distance = np.linalg.norm(pix - screen, axis=1)
        nearby = np.flatnonzero(np.isfinite(distance) & (distance <= tolerance))
        return [shots[row] for row in sorted(nearby, key=lambda row: (distance[row], shots[row].point_number))]

    def _cube_filters(self, view, workspace):
        if workspace is None or workspace._clip_bounds is None:
            return {}
        frame = workspace.orbit_view.frame if view == "orbit" else workspace.plots[view].frame
        low, high = workspace._clip_bounds
        rotated = frame is not None and bool(frame.rotation_deg)

        def clip(start, end):
            from topo_workspace import _clip_pairs

            if rotated:
                first, last, indices = _clip_pairs(frame.to_local(start), frame.to_local(end), (low, high))
                return frame.from_local(first), frame.from_local(last), indices
            return _clip_pairs(start, end, (low, high))

        def visible(xyz):
            coordinates = frame.to_local(xyz) if rotated else xyz
            return ((coordinates >= low) & (coordinates <= high)).all(axis=1)

        return dict(clip=clip, visible=visible)

    def _snap(self, screen, view, workspace=None):
        if not self.enabled or not self.modes:
            return None
        from cad_feature_edits import snap_spans
        from cad_snapping import snap_point
        from topo_standards import standards_for

        project, tolerance, axes = self._frame_options(view, workspace)
        if project is None:
            return None
        drafting = self.host.drafting
        anchor = None
        if drafting.command is not None and drafting.command.start is not None:
            command = drafting.command
            metric = command.segments[-1].path[-1] if command.segments else command.start
            anchor = drafting.frame.from_metric([metric])[0]
        if self.active and (feature := self._active_feature()) is not None:
            if self.operation in {"append", "prepend"}:
                anchor = feature.xyz[-1 if self.operation == "append" else 0]
            elif self.edge is not None:
                anchor = feature.xyz[self.edge]
        shots = self.host.project.draft_shots if workspace is None else workspace.visible_survey_shots
        project_data = self.host.project
        frame = CoordinateFrame(project_data)
        factors = (frame.horizontal_factor, frame.horizontal_factor, frame.vertical_factor)
        standards = standards_for(project_data)
        shot_index = {shot.id: shot for shot in project_data.draft_shots}
        return snap_point(screen, project, self._features(), shots, modes=self.modes, tolerance_px=tolerance,
                          anchor=anchor, intersection_axes=axes, metric_factors=factors,
                          spans=lambda feature: snap_spans(project_data, feature, shot_index=shot_index, standards=standards),
                          **self._cube_filters(view, workspace))

    def _hit_segment(self, screen, view, workspace=None, feature=None):
        from cad_snapping import closest_segment

        projector, tolerance, _ = self._frame_options(view, workspace)
        if projector is None:
            return None
        return closest_segment(screen, projector, [feature] if feature is not None else self._features(),
                               tolerance_px=tolerance, clip=self._cube_filters(view, workspace).get("clip"))

    def viewport_menu(self, screen, global_position, view="main", workspace=None):
        tin = getattr(self.host, "site_tins", None)
        if view == "main" and tin is not None and tin.map_editor.context_menu(screen, global_position):
            return
        projector, tolerance, _ = self._frame_options(view, workspace)
        if projector is None:
            return
        points = self._near_shots(screen, projector, tolerance, workspace)
        parent = workspace if workspace is not None else self.host
        if len(points) > 1 and self.host.thread is None and not self.host._saving:
            from dialogs import UNIT_SUFFIX
            from survey_point_editor import choose_nearby_point

            frame = CoordinateFrame(self.host.project)
            selected = choose_nearby_point(points, UNIT_SUFFIX[frame.vertical_unit], parent)
            if selected is not None:
                self.host.edit_draft_point(selected, parent=parent)
            return
        point = points[0] if len(points) == 1 else None
        hit = self._hit_segment(screen, view, workspace)
        menu = QMenu(parent)
        if workspace is not None and point is None:
            workspace.add_low_pick_context_action(menu, view)
        if point is not None:
            self.host.add_point_context_actions(menu, [point])
        if hit is not None:
            if point is not None:
                menu.addSeparator()
            self.add_feature_actions(menu, hit.feature, hit.edge, hit.xyz)
        codes = self._open_figure_codes()
        nearest = None
        if view == "main" and (codes or (point is None and hit is None)):
            nearest = self.host.viewer.nearest_visible_point(screen, keys=set(self.host.active_las_ids()))
            if nearest and point is None and hit is None:
                menu.addAction("Open return in TOPO LAS", lambda: self._open_return(*nearest))
        if codes and (workspace is not None or nearest is not None or
                      (self.host.viewer.mode == "Top" and self.host.drafting._cloud() is not None)):
            figures = menu.addMenu("Continue open figure")
            for code in codes:
                figures.addAction(code, lambda _checked=False, selected=code:
                                  self._continue_open_figure(selected, screen, view, workspace, nearest))
        if view == "top" and workspace is not None and workspace.candidate is not None:
            menu.addAction("Draw circle here…", lambda: self.begin_circle(workspace, screen))
        if view == "top" and workspace is not None and hasattr(workspace, "profile_tools"):
            workspace.profile_tools.add_menu(menu, pixel=screen)
        if view == "main":
            self.host.viewer.add_orbit_actions(menu, QPointF(*screen))
        elif view == "orbit":
            workspace.orbit_view.add_orbit_actions(menu, QPointF(*screen))
        if menu.actions():
            menu.addSeparator()
        if workspace is not None and view != "orbit":
            menu.addAction("Save plot PNG…", lambda: workspace._save_png(view))
        menu.addAction("Object snap settings…", self.settings)
        menu.exec(global_position)

    def _open_figure_codes(self):
        drafting = self.host.drafting
        if (self.active or self.host.thread is not None or self.host._saving or self.host.georeference.phase is not None or
                drafting.command is not None or drafting._editing or drafting._point_adjustment is not None or
                drafting._map_alignment or drafting.ortho_drawing):
            return ()
        from topo_standards import active_figure_codes, standards_for

        return active_figure_codes(self.host.project.draft_shots, standards_for(self.host.project))

    def _continue_open_figure(self, code, screen, view, workspace, nearest):
        if code not in self._open_figure_codes():
            return
        drafting = self.host.drafting
        if workspace is None:
            if nearest is not None:
                self._open_return(*nearest)
            else:
                source = drafting._cloud()
                if source is None or self.host.viewer.mode != "Top":
                    return
                xy = self.host.viewer.world(*screen)
                drafting._open_topo(source, drafting._seed(source, *xy), provenance={"method": "map plan placement"}, from_map=True)
            workspace = drafting.workspace
            if workspace is not None:
                workspace.stage_open_figure(code)
        elif view == "orbit":
            if workspace._orbit_pick(workspace.orbit_view.nearest(QPointF(*screen))):
                workspace.stage_open_figure(code)
        elif workspace._plot_edit(view, screen, False):
            workspace.stage_open_figure(code)

    def _open_return(self, key, xyz):
        source = next((item for item in self.host.project.datasets if item.id == key), None)
        if source is not None:
            self.host.drafting._open_topo(source, xyz, provenance={"method": "displayed LAS observation", "source": key},
                                         from_map=True)

    def add_feature_actions(self, menu, feature, edge=None, xyz=None):
        if feature.status == "Rejected" or len(feature.xyz) < 2:
            return
        options = (("Convert segment to arc…", "arc"), ("Convert segment to straight…", "line"),
                   ("Insert vertex…", "insert"), ("Extend line at start…", "prepend"),
                   ("Extend line at end…", "append"), ("Trim to boundary…", "trim"),
                   ("Extend to boundary…", "extend"), ("Segment properties…", "dimensions"))
        for label, operation in options:
            menu.addAction(label, lambda _checked=False, op=operation: self.begin(op, feature, edge, xyz))

    def begin(self, operation, feature, edge=None, xyz=None):
        if not self._activate(operation, feature):
            return
        if operation in {"trim", "extend"} and edge is not None:
            self.edge, self.seed = edge, np.asarray(xyz)
            self._message("Pick the cutting boundary." if operation == "trim" else "Pick the boundary to extend to.")
        elif operation in {"append", "prepend"}:
            endpoint = feature.xyz[-1 if operation == "append" else 0]
            self._place(None, endpoint)
        elif edge is None:
            self._message("Click the segment to edit in the map or TOPO view. Esc cancels.")
        else:
            self._place(edge, xyz)

    def _activate(self, operation, feature=None):
        if self.host.thread is not None or self.host._saving:
            return False
        self.cancel()
        self.host.drafting.cancel_point_adjustment()
        self.host.georeference.cancel_pick()
        self.host.drafting.cancel_map_alignment()
        self.host.drafting.cancel_subcommand()
        view = self.host.viewer
        self.saved_pick = view.pick_mode, view.pick_cloud_3d
        self.operation, self.feature_id = operation, feature.id if feature is not None else None
        if self.host.drafting.workspace is not None:
            self.host.drafting.workspace.set_geometry_cancel_enabled(True)
        view.pick_mode, view.pick_cloud_3d = True, view.mode != "Top"
        return True

    def begin_boundary_command(self, operation):
        selected = self.host._selected()
        self.begin(operation, selected[0] if len(selected) == 1 else None)

    def _boundary_pick(self, pixel, view, workspace=None):
        from cad_line_tools import plan_extend, plan_trim
        from cad_snapping import closest_segment

        feature = self._active_feature()
        if self.edge is None:
            hit = self._hit_segment(pixel, view, workspace, feature)
            if hit is None:
                self._message("Pick the portion to trim or the end to extend.")
                return True
            self.feature_id, self.edge, self.seed = hit.feature.id, hit.edge, hit.xyz
            self._message("Pick the cutting boundary." if self.operation == "trim" else "Pick the boundary to extend to.")
            return True
        project, tolerance, _ = self._frame_options(view, workspace)
        hit = closest_segment(pixel, project, [line for line in self._features() if line is not feature], tolerance_px=tolerance,
                              clip=self._cube_filters(view, workspace).get("clip"))
        if hit is None:
            self._message("Pick a different visible polyline for the boundary.")
            return True
        try:
            if self.operation == "trim":
                result = plan_trim(self.host.project, feature, hit.feature, edge=self.edge, xyz=self.seed)
            else:
                frame = CoordinateFrame(self.host.project)
                ends = frame.project_to_metric([feature.xyz[0], feature.xyz[-1], self.seed])
                nearby = int(np.argmin(np.linalg.norm(ends[:2] - ends[2], axis=1)))
                result = plan_extend(self.host.project, feature, hit.feature, endpoint="start" if nearby == 0 else "end")
        except ValueError as error:
            self._message(str(error))
            return True
        self._publish(result, feature.id)
        return True

    def _segment_properties(self, feature, edge):
        from cad_segment_dialog import SegmentProperties
        from PySide6.QtWidgets import QDialog

        if feature is None:
            return
        try:
            dialog = SegmentProperties(self.host.project, feature, edge, self.host)
        except ValueError as error:
            self._message(str(error))
            self.cancel()
            return
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._publish(dialog.edit_result, feature.id)
        else:
            self.cancel()

    def begin_circle(self, workspace, pixel):
        if not self._activate("circle"):
            return
        plot = workspace.plots["top"]
        nearest = plot.nearest(pixel) if plot.nearest is not None else None
        if nearest is not None:
            candidate = nearest[0]
        elif plot.unproject is not None:
            candidate = plot.unproject(pixel, workspace.candidate)
        else:
            candidate = workspace.candidate
        workspace._change_candidate(candidate, {"method": "Circle center placement"})
        workspace.set_geometry_pick_mode("Use circle center")
        self._message("Adjust the circle center and elevation in TOPO, then choose Use circle center.")

    def _circle_accept(self, xyz):
        from cad_circle import CircleOptions
        from dialogs import UNIT_SUFFIX
        from PySide6.QtWidgets import QDialog

        if xyz is None:
            return
        workspace = self.host.drafting.workspace
        if self.circle_points is not None:
            self._message("Pick three perimeter points in the Top pane.")
            return
        self.seed = np.asarray(xyz, dtype=float)
        frame = CoordinateFrame(self.host.project)
        panel = CircleOptions(UNIT_SUFFIX[frame.horizontal_unit], workspace)
        if panel.exec() != QDialog.DialogCode.Accepted:
            self.cancel()
            return
        if panel.mode == "radius":
            self._record_circle(self.seed, panel.radius)
        else:
            self.circle_points = []
            workspace.set_geometry_pick_mode("Fit circle with 3 Top picks")
            self._message("Pick perimeter point 1 of 3 in the TOPO Top pane.")

    def _circle_perimeter(self, view, pixel, workspace):
        from cad_circle import fit_circle

        if view != "top":
            self._message("Pick all three perimeter points in the TOPO Top pane.")
            return True
        plot = workspace.plots["top"]
        if plot.unproject is None:
            return True
        hit = self._snap(pixel, view, workspace)
        use = hit.xyz if hit is not None else plot.unproject(pixel, self.seed)
        self.circle_points.append([*use[:2], self.seed[2]])
        plot.circle_picks = tuple(self.circle_points)
        plot.update()
        if len(self.circle_points) < 3:
            self._message(f"Pick perimeter point {len(self.circle_points) + 1} of 3 in Top.")
            return True
        try:
            center, radius = fit_circle(self.circle_points, self.seed[2])
        except ValueError as error:
            self.circle_points.pop()
            plot.circle_picks = tuple(self.circle_points)
            plot.update()
            self._message(f"{error} Pick a different third point.")
            return True
        self._record_circle(center, radius)
        return True

    def _record_circle(self, center, radius):
        from cad_circle import circle_path
        from project_data import Feature

        try:
            path = circle_path(center, radius)
        except ValueError as error:
            self._message(str(error))
            return
        feature = Feature(kind="Draft linework", xyz=path.tolist(), status="Accepted", locked=True, source="CAD circle",
                          draft_code=self.host.drafting._current_code(), cad_circle=dict(center=list(center), radius=float(radius)))
        self.host._remember()
        self.host.project.features.append(feature)
        self.host.project.add_history("Draft survey circle", feature=feature.id, center=list(center), radius=float(radius))
        self.cancel()
        self.host._refresh_features(feature.id)
        self.host._changed()
        self._message(f"Stored the circle at elevation {center[2]:,.3f}.")

    def _active_feature(self):
        return next((item for item in self.host.project.features if item.id == self.feature_id), None)

    def _place(self, edge, xyz):
        self.edge, self.seed = edge, np.asarray(xyz, dtype=float)
        if self.operation == "line":
            self.accept(None)
            return
        feature = self._active_feature()
        if self.operation == "dimensions":
            self._segment_properties(feature, edge)
            return
        source = self.host.drafting._cloud() if not self.host.drafting.ortho_drawing else None
        if source is not None and feature is not None and not feature.draft_planar:
            drafting = self.host.drafting
            drafting._open_topo(source, self.seed, provenance={"method": "CAD segment placement"})
            drafting.workspace.set_geometry_pick_mode("Use arc point" if self.operation == "arc" else "Use vertex")
            drafting.workspace.set_geometry_cancel_enabled(True)
            self._message("Place the arc point in TOPO views and choose Use arc point." if self.operation == "arc"
                          else "Place the point in TOPO views and choose Use vertex.")
        else:
            self.host.viewer.set_view("Top")
            self._message("Click the new point in the Top view or enter its coordinates in the Command field.")

    def _move_to(self, hit, screen, *, world_xy=None):
        if self.edge is None and self.operation not in {"append", "prepend"}:
            feature = self._active_feature()
            chosen = self._hit_segment(screen, "main", feature=feature) if feature is not None else None
            if chosen is None:
                self._message("Click a visible segment of the selected line.")
            else:
                self._place(chosen.edge, chosen.xyz)
            return True
        workspace = self.host.drafting.workspace
        if hit is not None:
            xyz = hit.xyz
        else:
            nearest = self.host.viewer.nearest_visible_point(screen, keys=set(self.host.active_las_ids()))
            if workspace is not None and workspace.geometry_pick_active and nearest is not None:
                xyz = nearest[1]
            elif world_xy is not None:
                xyz = [*world_xy, self.seed[2]]
            else:
                self._message("Click a measured return, switch to Top, or place the point in TOPO.")
                return True
        if workspace is not None and workspace.geometry_pick_active:
            workspace._change_candidate(xyz, {"method": "CAD object snap" if hit is not None else "CAD point placement"})
        else:
            provenance = {"method": "CAD object snap", "snap": hit.mode} if hit is not None else {"method": "Map placement"}
            self.accept(xyz, provenance=provenance)
        return True

    def map_pick(self, x, y, *, screen=False):
        drafting = self.host.drafting
        relevant = self.active or (self.enabled and (drafting._armed or drafting.command is not None or drafting._editing))
        if not relevant or drafting._map_alignment is not None:
            return False
        view = self.host.viewer
        pixel = np.asarray([x, y]) if screen else view.project([[x, y, view.center[2]]])[0]
        if self.operation in {"trim", "extend"}:
            return self._boundary_pick(pixel, "main")
        if self.operation == "circle":
            self._message("Place the circle in the TOPO views.")
            return True
        hit = self._snap(pixel, "main")
        if hit is not None:
            self._message(f"{SNAP_NAMES[hit.mode]} snap")
        if self.active:
            return self._move_to(hit, pixel, world_xy=None if screen else (x, y))
        if hit is None or (drafting._editing and drafting._editing[1] is None):
            return False
        if drafting.planar:
            return drafting.pick(*hit.xyz[:2])
        if drafting._editing:
            drafting._apply_edit(hit.xyz, {"method": "CAD object snap", "snap": hit.mode})
        elif (source := drafting._cloud()) is not None:
            drafting._open_topo(source, hit.xyz, provenance={"method": "CAD object snap", "snap": hit.mode})
        elif drafting.command is not None:
            drafting._add(hit.xyz)
        else:
            return False
        return True

    def plot_pick(self, view, pixel, workspace):
        if self.host.drafting.capture_topo_subcommand(view, pixel, workspace):
            return True
        if self.operation in {"trim", "extend"}:
            return self._boundary_pick(pixel, view, workspace)
        if self.operation == "circle":
            return self._circle_perimeter(view, pixel, workspace) if self.circle_points is not None else False
        if self.active and self.edge is None and self.operation not in {"append", "prepend"}:
            feature = self._active_feature()
            chosen = self._hit_segment(pixel, view, workspace, feature) if feature is not None else None
            if chosen is None:
                self._message("Click a visible segment of the selected line.")
            else:
                self._place(chosen.edge, chosen.xyz)
            return True
        hit = self._snap(pixel, view, workspace)
        if hit is None:
            return False
        xyz = hit.xyz
        if (axis := workspace.axes.currentData()) >= 0 and workspace.candidate is not None:
            from topo_workspace import _constrain_axes

            plot = workspace.orbit_view if view == "orbit" else workspace.plots[view]
            xyz = _constrain_axes(plot.frame, workspace.candidate, xyz, [axis])
        workspace._change_candidate(xyz, {"method": "CAD object snap", "snap": hit.mode, "view": view})
        self._message(f"{SNAP_NAMES[hit.mode]} snap")
        return True

    def command_coordinates(self, text):
        if not self.active:
            return False
        if self.operation in {"trim", "extend", "dimensions", "circle"}:
            self._message("Complete this edit with the view controls. Esc cancels.")
            return True
        if self.seed is None:
            self._message("Choose the segment in the map or TOPO view first.")
            return True
        fields = text.replace(",", " ").split()
        if len(fields) not in (2, 3):
            self._message("Enter easting, northing and elevation. Two values keep the suggested elevation.")
            return True
        try:
            xyz = [float(field) for field in fields]
            if len(xyz) == 2:
                xyz.append(float(self.seed[2]))
            if not np.isfinite(xyz).all():
                raise ValueError
        except ValueError:
            self._message("Enter finite numeric coordinates.")
            return True
        self.accept(xyz, provenance={"method": "Entered coordinates"})
        return True

    def accept(self, xyz, *, provenance=None):
        if not self.active or self.host.thread is not None or self.host._saving:
            return
        if self.operation == "circle":
            self._circle_accept(xyz)
            return
        from cad_feature_edits import plan_feature_edit

        feature = self._active_feature()
        if feature is None:
            self.cancel()
            self._message("The selected line is no longer available.")
            return
        try:
            workspace = self.host.drafting.workspace
            if provenance is None and xyz is not None and workspace is not None and workspace.geometry_pick_active:
                provenance = workspace.candidate_provenance
            result = plan_feature_edit(self.host.project, feature, self.operation, self.edge, xyz, provenance=provenance)
        except ValueError as error:
            self._message(str(error))
            return
        self._publish(result, feature.id)

    def _publish(self, result, feature_id):
        project = self.host.project
        changes = {}
        if result.new_numbers:
            from survey_point_edits import plan_numbered_feature_edit, point_number_changes

            try:
                result = plan_numbered_feature_edit(project, result)
            except ValueError as error:
                self._message(str(error))
                return
            changes = point_number_changes(project.draft_shots, result.shots)
        self.host._remember()
        project.draft_shots = result.shots
        project.features = result.features
        if result.new_numbers:
            from survey_numbering import commit_point_numbers

            commit_point_numbers(project, result.new_numbers)
        renumbered = [{"from": previous, "to": current} for previous, current in changes.items() if current is not None]
        details = {"renumbered": renumbered} if renumbered else {}
        project.add_history("Edit CAD geometry", feature=feature_id, action=self.operation,
                            points=list(result.new_numbers), **details)
        self.cancel()
        self.host._refresh_features(result.selected_id)
        self.host._changed()
        self._message("Updated survey linework.")

    def cancel(self):
        active = self.active
        self.operation = self.feature_id = self.edge = self.seed = None
        self.circle_points = None
        if self.saved_pick is not None:
            self.host.viewer.pick_mode, self.host.viewer.pick_cloud_3d = self.saved_pick
            self.saved_pick = None
        workspace = self.host.drafting.workspace
        if workspace is not None:
            workspace.plots["top"].circle_picks = ()
            workspace.plots["top"].update()
            workspace.set_geometry_cancel_enabled(False)
            if workspace.geometry_pick_active:
                workspace.set_geometry_pick_mode(None)
        return active
