"""Select temporary fitted vertices in the Top preview without moving the survey candidate."""

import numpy as np


def selected_profile_paths(paths, project, polygon):
    """Keep contiguous runs of fitted vertices inside an inclusive plan window."""
    from shapely import Polygon, intersects_xy

    zone = Polygon(polygon)
    if not zone.is_valid or zone.area <= 0:
        raise ValueError("Draw a simple selection window with a positive area.")
    selected = []
    for path in paths:
        pixels = project(path)
        rows = np.flatnonzero(intersects_xy(zone, pixels[:, 0], pixels[:, 1]))
        if len(rows):
            runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
            selected.extend(path[run].copy() for run in runs)
    return tuple(selected)


class ProfileTools:
    def __init__(self, workspace):
        self.workspace = workspace
        self.surface = None
        self.mode = None
        self.frame = None
        self.corners = []
        self.map_paths = ()
        self.map_mesh = None

    @property
    def active(self):
        return self.mode is not None

    def install(self, frame):
        surface = frame.terrain_surface if frame is not None else None
        if self.active and self.surface is not surface:
            self.cancel()
        self.surface = surface
        self.display()

    def display(self):
        workspace = self.workspace
        controls = workspace.render_controls
        surface = self.surface
        paths = surface.paths if surface is not None and controls.profile_lines.isChecked() else ()
        for plot in workspace.plots.values():
            if plot.profile_paths is not paths:
                plot.profile_paths = paths
                plot.update()
        map_paths = paths if controls.map_profiles.isChecked() else ()
        if self.map_paths is not map_paths:
            self.map_paths = map_paths
            workspace.mainProfilesChanged.emit(map_paths)
        show_mesh = controls.main_surface.isChecked()
        mesh = surface.viewport_mesh if surface is not None and show_mesh else None
        if self.map_mesh is not mesh:
            self.map_mesh = mesh
            workspace.mainSurfaceChanged.emit(mesh)

    def add_menu(self, menu, *, pixel=None):
        if pixel is not None and not (self.surface and self.surface.paths):
            return
        commands = menu.addMenu("Record cross sections")
        if pixel is not None:
            commands.addAction("Record this profile…", lambda: self.record_nearest(pixel))
        else:
            commands.addAction("Choose one profile…", lambda: self.begin("profile"))
        commands.addAction("Select vertices by rectangle…", lambda: self.begin("rectangle"))
        commands.addAction("Select vertices by polygon…", lambda: self.begin("polygon"))
        commands.addSeparator()
        finish = commands.addAction("Finish window", self.finish)
        finish.setEnabled(self.mode == "polygon")

    def _ready(self):
        workspace = self.workspace
        if workspace.editing or workspace.geometry_pick_active or workspace._alignment is not None or workspace._cloud_match:
            workspace.statusBar().showMessage("Finish the active point or geometry edit first.", 5000)
            return None
        if not workspace.render_controls.profile_lines.isChecked():
            workspace.render_controls.profile_lines.setChecked(True)
        workspace.docks["top"].show()
        top = workspace.plots["top"]
        if top.frame is None or top.frame.terrain_surface is not self.surface or not self.surface or not self.surface.paths:
            workspace.statusBar().showMessage("Wait for supported cross sections in the Top preview.", 5000)
            return None
        return top

    def begin(self, mode):
        top = self._ready()
        if top is None:
            return
        self.cancel()
        self.mode, self.frame = mode, top.frame
        self.workspace._cancel_profile_action.setEnabled(True)
        top.setFocus()
        prompt = {
            "profile": "Click a fitted profile in Top.",
            "rectangle": "Click opposite corners of the rectangle in Top.",
            "polygon": "Click the polygon corners in Top. Press Enter or right-click to finish.",
        }
        self.workspace.statusBar().showMessage(f"{prompt[mode]} Esc cancels.")

    def _path_at(self, pixel):
        best = None
        distance = 12. ** 2
        for path in self.surface.paths:
            points = self.frame.project(path)
            step = points[1:] - points[:-1]
            length = np.einsum("ij,ij->i", step, step)
            offset = pixel - points[:-1]
            along = np.divide(np.einsum("ij,ij->i", step, offset), length, out=np.zeros(len(step)), where=length > 0)
            nearest = points[:-1] + step * np.clip(along, 0., 1.)[:, None]
            squared = np.square(nearest - pixel).sum(axis=1).min(initial=np.inf)
            if squared < distance:
                best, distance = path, squared
        return best

    def record_nearest(self, pixel):
        self.begin("profile")
        if self.mode == "profile":
            self.pick(pixel)

    def pick(self, pixel):
        point = np.asarray(pixel, dtype=float)
        if self.mode == "profile":
            path = self._path_at(point)
            if path is None:
                self.workspace.statusBar().showMessage("Pick closer to a fitted cross section.", 5000)
            else:
                self._record((path.copy(),))
            return
        self.corners.append(point)
        if self.mode == "rectangle" and len(self.corners) == 2:
            self.finish()
        else:
            self.cursor(pixel)

    def _polygon(self, corners):
        if self.mode != "rectangle" or len(corners) < 2:
            return corners
        ((x0, y0), (x1, y1)) = corners[:2]
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))

    def cursor(self, pixel):
        if self.mode not in {"rectangle", "polygon"} or not self.corners:
            return
        outline = self._polygon([*self.corners, pixel])
        top = self.workspace.plots["top"]
        top.profile_window = tuple(self.frame.unproject(point, self.frame.reference_xyz) for point in outline)
        top.update()

    def finish(self):
        if self.mode not in {"rectangle", "polygon"}:
            return False
        if len(self.corners) < (2 if self.mode == "rectangle" else 3):
            self.workspace.statusBar().showMessage("Add more corners to finish the window.", 5000)
            return True
        try:
            paths = selected_profile_paths(self.surface.paths, self.frame.project, self._polygon(self.corners))
        except ValueError as error:
            self.workspace.statusBar().showMessage(str(error), 5000)
            if self.mode == "rectangle":
                self.corners = self.corners[:1]
            return True
        if paths:
            self._record(paths)
        else:
            self.cancel()
            self.workspace.statusBar().showMessage("The window contains no fitted profile vertices.", 5000)
        return True

    def _record(self, paths):
        self.cancel()
        self.workspace.promoteProfilesRequested.emit(paths)

    def cancel(self, announce=False):
        if not self.active:
            return
        self.mode = self.frame = None
        self.corners.clear()
        self.workspace._cancel_profile_action.setEnabled(False)
        top = self.workspace.plots["top"]
        top.profile_window = ()
        top.update()
        if announce:
            self.workspace.statusBar().showMessage("Cross section selection cancelled.", 4500)
