"""Perspective view of the measured neighborhood shared by the TOPO LAS plots."""

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from point_styles import POINT_STYLES
from viewport import SurveyViewport, paint_cloud_pixels
from topo_overlay import paint_candidate


class TopoOrbitView(SurveyViewport):
    observationPicked = Signal(object)
    zoomRequested = Signal(float, object)

    def __init__(self):
        super().__init__()
        self.setObjectName("topoPlot_orbit")
        self.setMinimumSize(250, 190)
        self.setAccessibleName("TOPO LAS 3D perspective")
        self.setToolTip("Click a return to snap the candidate. " + self.toolTip())
        self.set_view("Perspective")
        self.pick_mode = self.pick_cloud_3d = True
        self.screenPicked.connect(self._pick_screen)
        self.frame = None
        self.candidate = None
        self.linework = ()
        self.survey_nodes = ()
        self.overlay_style = (False, 1., 1.6)
        self.cad_pick = None
        self.color_mode = "elevation"
        self.point_size = 2
        self._camera_fitted = False
        self._camera_state = None
        self._projection = None
        self._image = QImage()
        self._point_colors = None

    def set_frame(self, frame, *, point_size=2):
        previous = self.frame
        self.frame = frame
        self._camera_state = None
        self._point_colors = None if frame is None else frame.point_colors
        self._image = QImage()
        self._projection = None
        self.point_size = point_size
        if frame is not None:
            mode = frame.stats["mode"]
            self.color_mode = mode if mode in POINT_STYLES else "elevation"
            if self.orbit_pivot is not None:
                self._rebase_pinned_camera(previous, frame)
            elif previous is None or not np.array_equal(previous.reference_xyz, frame.reference_xyz):
                self.fit_cube()
            elif self._camera_fitted:
                self.scale *= previous.stats["cube_width_m"] / frame.stats["cube_width_m"]
                if previous.rotation_deg != frame.rotation_deg:
                    self.center = frame.to_local(previous.from_local(self.center))
        else:
            self._camera_fitted = False
            self.clear_orbit_pivot(notify=False)
        self.update()

    def _rebase_pinned_camera(self, previous, frame):
        # The cube can move or rotate while the pinned return keeps its project coordinates.
        world = previous.from_local([self.center, self.orbit_pivot])
        self.center, self.orbit_pivot = frame.to_local(world)
        turn = frame.rotation_deg - previous.rotation_deg
        zoom = previous.stats["cube_width_m"] / frame.stats["cube_width_m"]
        self.heading = (self.heading + turn) % 360
        self.scale *= zoom

    def fit_cube(self):
        self.center[:] = 0.0
        self._camera_fitted = False
        if self.frame is not None and self.isVisible():
            self._fit_on_first_show()
        self.update()

    def _fit_on_first_show(self):
        if self.frame is not None and not self._camera_fitted:
            self.scale = 0.76 * min(self.width(), self.height()) / (self.frame.stats["cube_width_m"] * np.sqrt(3))
            self._camera_fitted = True

    def _local(self, xyz):
        return self.frame.to_local(xyz)

    def _camera_key(self):
        return self.width(), self.height(), self.mode, self.heading, self.pitch, self.scale, *self.center

    def _project_observations(self):
        self._fit_on_first_show()
        state = self._camera_key()
        if self._camera_state != state or self._projection is None:
            self._camera_state = state
            self._projection = self.project_with_depth(self._local(self.frame.observations.xyz))
            self._image = QImage()
        return self._projection

    def _cloud_image(self):
        pixels, depths = self._project_observations()
        if self._image.isNull():
            if self._point_colors is None:
                from topo_render import observation_colors

                self._point_colors = observation_colors(self.frame.observations, self.color_mode)
            self._image = QImage(self.width(), self.height(), QImage.Format.Format_RGB32)
            self._image.fill(QColor("#101d27"))
            visible = self._cloud_camera().contains_pixels(pixels, depths)
            painter = QPainter(self._image)
            paint_cloud_pixels(painter, (self.width(), self.height()), pixels[visible], self._point_colors[visible],
                               depths[visible], self.point_size)
            painter.end()
        return self._image

    def paintEvent(self, _event):
        painter = QPainter(self)
        if self.frame is None or not len(self.frame.observations.xyz):
            painter.fillRect(self.rect(), QColor("#101d27"))
            painter.setPen(QColor("#b6c9d5"))
            message = "No points in this cube" if self.frame is not None else "No point cloud loaded for this view"
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)
        else:
            painter.drawImage(0, 0, self._cloud_image())
        if self.frame is not None:
            self._paint_overlay(painter)
        self._paint_orbit_pivot(painter)
        painter.end()

    def _paint_overlay(self, painter):
        self._fit_on_first_show()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        extended, crosshair_width, line_width = self.overlay_style
        for segments, color in self.linework:
            pixels = self.project(self._local(segments.reshape(-1, 3))).reshape(-1, 2, 2)
            painter.setPen(QPen(color, line_width))
            painter.drawLines([QLineF(x1, y1, x2, y2) for (x1, y1), (x2, y2) in pixels])
        if self.survey_nodes:
            painter.setPen(QPen(QColor("#68cfe7"), 1.5))
            for x, y in self.project(self._local(self.survey_nodes)):
                painter.drawEllipse(QPointF(x, y), 3, 3)
        if self.candidate is not None:
            pixels, depths = self.project_with_depth(self._local([self.candidate]))
            if self._cloud_camera().contains_pixels(pixels, depths)[0]:
                x, y = pixels[0]
                paint_candidate(painter, QRectF(self.rect()), x, y, extended=extended, width=crosshair_width)

    def nearest(self, position):
        if self.frame is None or not len(self.frame.observations.xyz):
            return None
        pixels, depths = self._project_observations()
        # Use screen cells, as the cloud renderer resolves each cell to its nearest point.
        screen = np.rint(pixels)
        target = np.array([position.x(), position.y()])
        delta = screen - target
        distance = np.einsum("ij,ij->i", delta, delta)
        visible = self._cloud_camera().contains_pixels(screen, depths)
        rows = np.flatnonzero(visible & (distance <= 9**2))
        if not len(rows):
            return None
        row = rows[np.lexsort((-depths[rows], distance[rows]))[0]]
        return self.frame.observation(row, float(np.sqrt(distance[row])), view="3d")

    def _orbit_point_at(self, position):
        measured = self.nearest(position)
        return None if measured is None else self._local(measured[0])

    def _pick_screen(self, x, y):
        if self.cad_pick is None or not self.cad_pick(np.array([x, y])):
            self.observationPicked.emit(self.nearest(QPointF(x, y)))

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if self.frame is None or not delta:
            event.ignore()
            return
        nearest = self.nearest(event.position())
        focus = nearest[0] if nearest is not None else self.frame.from_local(self.center)
        self.zoomRequested.emit(1.18 ** (-delta / 120), focus)
        event.accept()
