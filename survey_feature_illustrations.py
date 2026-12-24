"""Original orthographic survey-reference drawings built from visible geometry."""

from functools import lru_cache
from math import cos, pi, sin

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF


def _box(x, y, z, width, depth, height):
    return "box", (x, y, z, width, depth, height)


def _cylinder(x, y, z, diameter, height, depth=None):
    return "cylinder", (x, y, z, diameter, depth or diameter, height)


def _wire(*vertices):
    return "wire", vertices


def _face_ring(x, y, z, radius, plane="front"):
    return "ring", (x, y, z, radius, plane)


def _flat_grate(x, y, width, depth, z=.14):
    bars = tuple(_wire((x + width * fraction, y - .43 * depth, z), (x + width * fraction, y + .43 * depth, z))
                 for fraction in (-.4, -.27, -.13, 0, .13, .27, .4))
    return (_box(x, y, 0, width, depth, z), *bars)


def _cabinet(width, depth, height, double=False):
    detail_y = -depth / 2 - .015
    panel = _wire((-.42 * width, detail_y, .31), (.42 * width, detail_y, .31),
                  (.42 * width, detail_y, height), (-.42 * width, detail_y, height), (-.42 * width, detail_y, .31))
    split = (_wire((0, detail_y, .31), (0, detail_y, height)),) if double else ()
    return (_box(0, 0, 0, width + .3, depth + .28, .14), _box(0, 0, .14, width, depth, height),
            panel, _wire((.22 * width, detail_y, .7), (.34 * width, detail_y, .7)), *split)


def _pole(height, arm, diameter=.28):
    return (_cylinder(0, 0, 0, diameter, height), _box(0, 0, height - .65, arm, .27, .22),
            *(_cylinder(x * arm, 0, height - .45, .14, .35) for x in (-.4, 0., .4)))


_HYDRANT = (_cylinder(0, 0, 0, .8, .13), _cylinder(0, 0, .13, .56, 1.26),
            _cylinder(0, 0, 1.39, .67, .12), _cylinder(0, 0, 1.51, .47, .2),
            _cylinder(0, 0, 1.71, .19, .12), _box(0, -.29, .73, .38, .37, .4),
            _face_ring(0, -.49, .93, .21), _box(.34, 0, .69, .42, .35, .31),
            _face_ring(.55, 0, .845, .18, "left"), _box(-.34, 0, .69, .42, .35, .31),
            _face_ring(-.55, 0, .845, .18, "left"))
_BACKFLOW = (_cylinder(-.85, 0, 0, .2, 1.22), _cylinder(.85, 0, 0, .2, 1.22),
             _box(0, 0, 1.05, 1.9, .21, .24), _cylinder(0, 0, 1.13, .53, .4),
             _cylinder(-.54, 0, 1.24, .42, .12), _cylinder(.54, 0, 1.24, .42, .12))
_HANDHOLE = (_box(0, 0, 0, 1.5, .95, .11), _box(0, 0, .105, 1.28, .74, .015),
             _box(-.47, 0, .12, .17, .12, .019), _box(.47, 0, .12, .17, .12, .019))
_MANHOLE = (_cylinder(0, 0, 0, 1.52, .13), _cylinder(0, 0, .13, 1.27, .029),
            _wire((-.45, .18, .159), (.46, .18, .159)), _wire((-.45, -.18, .159), (.46, -.18, .159)))
_MARKER = (_cylinder(0, 0, 0, .16, 1.35), _box(0, -.045, 1.15, .57, .075, .49),
           _wire((-.2, -.091, 1.28), (.2, -.091, 1.28)), _wire((-.13, -.091, 1.39), (.13, -.091, 1.39)))
_CULVERT = (_face_ring(0, -.72, .54, .52), _face_ring(0, -.73, .54, .4),
            _wire((-.52, -.72, .54), (-.52, .85, .54)), _wire((.52, -.72, .54), (.52, .85, .54)),
            _wire((0, -.72, 1.06), (0, .85, 1.06)))
_CURB_INLET = (_box(0, .35, 0, 2.6, .53, .71), _box(0, -.03, 0, 2.6, .22, .09),
               _box(.92, -.04, .09, .76, .24, .62), _box(-.92, -.04, .09, .76, .24, .62),
               _box(0, -.04, .49, 1.18, .24, .22),
               _wire((-.54, -.185, .115), (.54, -.185, .115), (.54, -.185, .47), (-.54, -.185, .47), (-.54, -.185, .115)))
_FENCE_RUN = tuple(_box(x, 0, 0, .14, .14, 1.4) for x in (-1.4, 0, 1.4)) + tuple(
    _wire((-1.4, 0, z), (1.4, 0, z)) for z in (.43, .83, 1.19)
)


_SKETCHES = {
    "hydrant": _HYDRANT,
    "valve_lid": (_cylinder(0, 0, 0, .95, .105), _cylinder(0, 0, .103, .73, .032),
                  _box(0, 0, .135, .23, .085, .02)),
    "meter_box": (_box(0, 0, 0, 1.55, .89, .115), _box(0, 0, .111, 1.31, .7, .025),
                  _cylinder(.37, 0, .138, .21, .02), _box(-.45, 0, .138, .16, .09, .017)),
    "backflow": _BACKFLOW,
    "fire_connection": (_cylinder(0, 0, 0, .23, 1.04), _box(0, -.16, .8, .74, .44, .33),
                        _face_ring(-.22, -.39, .98, .18), _face_ring(.22, -.39, .98, .18)),
    "air_release": (_cylinder(0, 0, 0, .28, .67), _cylinder(0, 0, .08, .43, .35),
                    _wire((0, 0, .65), (0, 0, .83), (0, -.07, .93), (0, -.24, .93), (0, -.32, .85), (0, -.32, .71)),
                    _face_ring(0, -.32, .71, .1, "top")),
    "service": (_cylinder(0, 0, 0, .23, .31), _cylinder(0, 0, .31, .28, .08),
                _box(0, 0, .39, .13, .12, .045)),
    "pipe_line": (_box(0, 0, .13, 2.4, .22, .22), _cylinder(-1.19, 0, 0, .22, .37),
                  _cylinder(1.19, 0, 0, .22, .37), _box(0, 0, .095, .38, .31, .3)),
    "gas_meter": (_cylinder(-.64, 0, 0, .17, .95), _cylinder(.64, 0, 0, .17, .95),
                  _box(0, 0, .77, 1.45, .18, .22), _box(0, -.06, .44, .68, .43, .52),
                  _box(0, -.307, .71, .39, .07, .15), _face_ring(-.55, -.31, .94, .19)),
    "marker": _MARKER,
    "tank": (_box(0, 0, .31, 2.6, 1.06, .93), _face_ring(-1.3, 0, .76, .49, "left"),
             _face_ring(1.3, 0, .76, .49, "left"), _box(-.84, 0, 0, .26, .82, .36),
             _box(.84, 0, 0, .26, .82, .36), _box(.3, 0, 1.24, .43, .36, .25)),
    "pole_crossarm": _pole(4.4, 2.15),
    "pole_transformer": (*_pole(4.4, 1.9), _cylinder(.43, .04, 2.65, .56, .85),
                         _cylinder(.43, .04, 3.5, .18, .19), _wire((.43, .04, 3.69), (.72, 0, 4.17))),
    "transformer_cabinet": _cabinet(1.79, 1.26, 1.05, double=True),
    "switch_cabinet": (*_cabinet(2.57, 1.2, 1.32, double=True), _box(.68, -.621, .84, .27, .05, .21)),
    "anchor": (_box(-.64, -.12, 0, .31, .33, .09), _wire((-.64, -.12, .09), (1.2, .42, 1.9)),
               _wire((-.64, -.16, .09), (.12, .05, .83)), _wire((-.64, -.079, .09), (.12, .13, .83))),
    "electrical_meter": (_box(0, 0, 0, .18, .25, .72), _box(0, 0, .72, .51, .29, .7),
                         _face_ring(0, -.16, 1.15, .19), _face_ring(0, -.24, 1.15, .16)),
    "handhole": _HANDHOLE,
    "electric_pedestal": (*_cabinet(.71, .55, 1.4), _face_ring(.08, -.31, 1.16, .13)),
    "transmission_pole": (*_pole(5.1, 2.66, .48), _box(0, 0, 3.6, 1.93, .31, .2),
                          *(_wire((x, 0, 4.48), (x, 0, 3.95)) for x in (-1.09, 1.09))),
    "h_frame": (_cylinder(-1, 0, 0, .26, 4.6), _cylinder(1, 0, 0, .26, 4.6), _box(0, 0, 3.84, 3.1, .29, .24),
                _wire((-1, 0, 2.6), (0, 0, 3.84), (1, 0, 2.6)),
                *(_wire((x, 0, 3.83), (x, 0, 3.3)) for x in (-1.28, 0, 1.28))),
    "tower": (_box(0, 0, 3.66, 3.2, .37, .32), _box(0, 0, 3.03, 2.42, .29, .3),
              *(_wire((sx, sy, 0), (.42 * sx, .38 * sy, 3.04), (.33 * sx, .3 * sy, 4.25),
                      (0, 0, 4.8)) for sx in (-1, 1) for sy in (-1, 1)),
              *(_wire((-.78, sy * .72, 1), (.6, sy * .52, 1.98), (-.42, sy * .38, 3.04),
                      (.33, sy * .3, 4.25)) for sy in (-1, 1)),
              *(_box(x, y, 0, .36, .36, .13) for x in (-1, 1) for y in (-1, 1))),
    "catenary": tuple(_wire(*((n / 8, y, 1.5 + n * n / 290) for n in range(-16, 17))) for y in (-.31, 0., .31)),
    "light_pole": (_cylinder(0, 0, 0, .28, 3.73), _box(0, 0, 0, .52, .48, .13),
                   _wire((0, 0, 3.63), (.36, 0, 4.02), (.76, 0, 4.11)), _box(.99, 0, 4.02, .56, .37, .2)),
    "traffic_signal": (_cylinder(-1.22, 0, 0, .34, 3.9), _box(0, 0, 3.68, 2.55, .14, .13),
                        *(_box(x, -.17, 3., .26, .19, .64) for x in (-.38, .75)),
                        *(_face_ring(x, -.28, z, .089) for x in (-.38, .75) for z in (3.14, 3.32, 3.5))),
    "comms_pedestal": (_box(0, 0, 0, .55, .48, .24), _box(0, 0, .24, .49, .43, 1.12),
                       _box(0, -.23, 1., .28, .04, .16), _wire((-.24, -.224, .4), (.24, -.224, .4))),
    "comms_cabinet": (*_cabinet(1.48, .72, 1.58, double=True), _box(0, -.394, 1.35, .28, .065, .19)),
    "manhole": _MANHOLE,
    "cleanout": (_cylinder(0, 0, 0, .72, .08), _cylinder(0, 0, .08, .38, .26), _box(0, 0, .34, .17, .17, .059)),
    "large_hatch": (_box(0, 0, 0, 2.05, 1.42, .12), _box(0, 0, .12, 1.85, 1.22, .06),
                    _wire((0, -.61, .18), (0, .61, .18)), _box(-.16, 0, .18, .14, .31, .04),
                    _box(.16, 0, .18, .14, .31, .04)),
    "curb_inlet": _CURB_INLET,
    "grate": _flat_grate(0, 0, 1.9, 1.22),
    "combo_inlet": (*_CURB_INLET, *_flat_grate(0, -.71, 1.31, 1.15)),
    "trench": _flat_grate(0, 0, 3.7, .57),
    "culvert": _CULVERT,
    "headwall": (*_CULVERT, _box(-1.04, 0, 0, .94, .2, 1.31), _box(1.04, 0, 0, .94, .2, 1.31),
                 _box(0, 0, 1.08, 1.28, .2, .25), _wire((1.48, 0, 1.3), (1.95, -.9, .55), (1.95, -.9, 0)),
                 _wire((-1.48, 0, 1.3), (-1.95, -.9, .55), (-1.95, -.9, 0))),
    "yard_drain": (_cylinder(0, 0, 0, .95, .12), _cylinder(0, 0, .12, .77, .13),
                   _cylinder(0, 0, .25, .53, .16), _wire((-.29, -.13, .26), (.29, -.13, .26)),
                   _wire((-.29, .13, .26), (.29, .13, .26))),
    "bollard": (_cylinder(0, 0, 0, .43, 1.22), _cylinder(0, 0, 1.22, .39, .09)),
    "sign": (_cylinder(0, 0, 0, .14, 1.75), _box(0, -.09, 1.53, .93, .08, .62),
             _wire((-.34, -.144, 1.74), (.33, -.144, 1.74)), _wire((-.24, -.144, 1.9), (.25, -.144, 1.9))),
    "tree": (_cylinder(0, 0, 0, .31, 1.81), _cylinder(0, 0, 1.5, 1.6, 1.33),
             _cylinder(-.36, .11, 1.66, .98, 1.33), _cylinder(.34, -.21, 1.63, 1.02, 1.02),
             _cylinder(.05, 0, 2.61, 1.08, .75)),
    "monument": (_cylinder(0, 0, 0, .5, .11), _cylinder(0, 0, .11, .54, .065),
                 _wire((-.11, -.11, .177), (.11, .11, .177)), _wire((-.11, .11, .177), (.11, -.11, .177))),
    "flagpole": (_cylinder(0, 0, 0, .21, 3.9), _cylinder(0, 0, 3.9, .27, .1),
                 _wire((0, 0, 3.75), (.56, 0, 3.83), (1.04, -.13, 3.73), (1.04, -.13, 3.26),
                       (.56, 0, 3.36), (0, 0, 3.3))),
    "fence_post": (_box(0, 0, 0, .23, .24, 1.68), _wire((-.94, .075, .44), (.94, .075, .44)),
                   _wire((-.94, .075, .86), (.94, .075, .86)), _wire((-.94, .075, 1.3), (.94, .075, 1.3))),
    "fence_line": _FENCE_RUN,
    "building_corner": (_box(.83, 0, 0, 1.81, .15, 1.59), _box(-.077, .79, 0, .148, 1.58, 1.59),
                        _wire((0, 0, 0), (0, 0, 1.6), (1.76, 0, 1.6))),
    "dock": (_box(0, .35, 0, 2.78, .74, .65), _box(-.99, .72, .65, .8, .25, 1.92),
             _box(.99, .72, .65, .8, .25, 1.92), _box(0, .72, 2.3, 2.78, .25, .27),
             _box(-.67, -.09, .4, .19, .12, .31), _box(.67, -.09, .4, .19, .12, .31)),
    "terrain": (_wire((-.98, -.62, 0), (-.64, -.2, .12), (0, 0, .29), (.55, .2, .35), (1.03, .63, .23)),
                _wire((-.84, .62, .2), (-.41, .35, .3), (0, 0, .29), (.53, -.31, .17), (.91, -.53, .06)),
                _cylinder(0, 0, .29, .15, .14)),
    "grade_line": (_wire((-1.67, -.35, .74), (-.42, -.1, .85), (.85, .22, .9), (1.61, .38, .72)),
                   *(_wire((x, y - .72, .03), (x, y, z), (x, y + .72, z - .13))
                     for x, y, z in ((-1.67, -.35, .74), (-.42, -.1, .85), (.85, .22, .9), (1.61, .38, .72)))),
    "pavement": (_box(0, .32, 0, 3.45, 1.13, .16), _wire((-1.72, -.17, .18), (-.52, -.27, .2),
                  (.46, -.38, .19), (1.68, -.47, .18)),
                 _wire((-1.6, -.51, .02), (0, -.58, .055), (1.6, -.69, .038))),
}


def _ellipse(x, y, radius_x, radius_y):
    return tuple((x + radius_x * cos(step * pi / 12), y + radius_y * sin(step * pi / 12)) for step in range(25))


def _outline(left, top, width, height):
    return ((left, top), (left + width, top), (left + width, top + height), (left, top + height), (left, top))


def _projection(point, view):
    x, y, z = point
    if view == "top":
        return x, -y
    return (y if view == "left" else x), -z


def _project_component(component, view):
    kind, data = component
    if kind == "wire":
        return (tuple(_projection(point, view) for point in data),)
    if kind == "ring":
        x, y, z, radius, plane = data
        horizontal, vertical = _projection((x, y, z), view)
        if plane == view:
            return (_ellipse(horizontal, vertical, radius, radius),)
        in_plane = {"top": {0, 1}, "left": {1, 2}, "front": {0, 2}}[plane]
        direction_is_visible = (1 if view == "left" else 0) in in_plane
        points = (((horizontal - radius, vertical), (horizontal + radius, vertical)) if direction_is_visible
                  else ((horizontal, vertical - radius), (horizontal, vertical + radius)))
        return (points,)
    x, y, z, width, depth, height = data
    if view == "top":
        if kind == "cylinder":
            return (_ellipse(x, -y, width / 2, depth / 2),)
        return (_outline(x - width / 2, -y - depth / 2, width, depth),)
    horizontal, span = (y, depth) if view == "left" else (x, width)
    return (_outline(horizontal - span / 2, -(z + height), span, height),)


@lru_cache(maxsize=192)
def sketch_paths(sketch, view):
    """Project the visible geometry into an engineering plan or side view."""
    return tuple(path for component in _SKETCHES[sketch] for path in _project_component(component, view))


def sketch_pixmap(sketch, view, width=228, height=164):
    paths = sketch_paths(sketch, view)
    points = [point for path in paths for point in path]
    minimum_x, maximum_x = min(x for x, _ in points), max(x for x, _ in points)
    minimum_y, maximum_y = min(y for _, y in points), max(y for _, y in points)
    span_x, span_y = maximum_x - minimum_x, maximum_y - minimum_y
    scale = min((width - 14) / max(span_x, .05), (height - 14) / max(span_y, .05))
    center_x, center_y = (minimum_x + maximum_x) / 2, (minimum_y + maximum_y) / 2
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor("#f3f7fa"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    def point(x, y):
        return QPointF(width / 2 + (x - center_x) * scale, height / 2 + (y - center_y) * scale)

    if view != "top" and minimum_y < 0 <= maximum_y + .005:
        painter.setPen(QPen(QColor("#73909c"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(3, point(0, 0).y()), QPointF(width - 3, point(0, 0).y()))
    painter.setPen(QPen(QColor("#215a6b"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    for path in paths:
        painter.drawPolyline(QPolygonF([point(x, y) for x, y in path]))
    painter.end()
    return pixmap


def sketch_icon(sketch):
    """Use the most recognizable projection as the compact browse thumbnail."""
    def area(view):
        vertices = [point for path in sketch_paths(sketch, view) for point in path]
        x, y = zip(*vertices, strict=True)
        return (max(x) - min(x)) * (max(y) - min(y))

    view = max(("front", "top", "left"), key=area)
    return QIcon(sketch_pixmap(sketch, view, 76, 53))
