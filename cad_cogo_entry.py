"""Command-line prompts and live elevation checks for survey COGO drafting."""

from math import isfinite

import numpy as np

from cad_cogo import bearing_distance_point, bearing_from_xy, parse_bearing, parse_grade


class CogoEntry:
    def __init__(self, session):
        self.session = session
        self.kind = None
        self.stage = None
        self.values = {}

    @property
    def active(self):
        return self.kind is not None

    @property
    def picking_bearing(self):
        return self.stage == "bearing" and not self.session.planar

    def reset(self):
        self.kind = self.stage = None
        self.values.clear()

    def begin(self, kind):
        command = self.session.command
        if command is None or command.current_vertex is None:
            raise ValueError("Set the first polyline vertex before entering survey dimensions.")
        if self.active:
            raise ValueError("Finish or cancel the current survey dimensions first.")
        self.kind = kind
        self.stage = "radius" if kind == "TC" else "quadrant"
        self._show_prompt()

    def _unit(self):
        from drafting_controls import _UNIT

        return _UNIT[self.session.frame.horizontal_unit]

    def prompt(self):
        unit = self._unit()
        if self.stage == "quadrant":
            caption = "Chord quadrant" if self.kind == "NTC" else "Bearing quadrant"
            return f"{caption} · Enter NE, SE, SW or NW."
        if self.stage == "bearing":
            suffix = " or click a point for the direction" if self.picking_bearing else ""
            return f"{self.values['quadrant']} · Enter bearing DD.MMSS.SSSS{suffix}."
        if self.stage == "distance":
            return f"Enter {'chord' if self.kind == 'NTC' else 'horizontal'} distance ({unit})."
        if self.stage == "radius":
            return f"Enter the curve radius ({unit})."
        if self.stage == "side":
            return "Enter L or R for the turn, viewed in the direction of travel."
        if self.stage == "length":
            return f"Enter the arc length ({unit})."
        if self.stage == "grade":
            check = self.values.get("cloud_grade")
            hint = f" Nearby return suggests {100 * check:.3f}%. Enter G to use it." if check is not None else ""
            return f"Enter grade (2%, -2% or 3:1). Enter alone keeps it level.{hint}"
        return "Enter survey dimensions."

    def _show_prompt(self):
        self.session._message(self.prompt())

    def _distance(self, text):
        try:
            value = float(text)
        except ValueError as error:
            raise ValueError("Enter a positive numeric distance.") from error
        if not isfinite(value) or value <= 0:
            raise ValueError("Enter a positive numeric distance.")
        return value * self.session.frame.horizontal_factor

    def enter(self, text):
        try:
            self._enter(text.strip().upper())
        except ValueError as error:
            if self.active:
                self.session._message(f"{error} {self.prompt()}")
            else:
                raise

    def _enter(self, text):
        if self.stage == "quadrant":
            quadrants = {"1": "NE", "2": "SE", "3": "SW", "4": "NW"}
            text = quadrants.get(text, text)
            if text not in quadrants.values():
                raise ValueError("Choose one of the four bearing quadrants.")
            self.values["quadrant"] = text
            self.stage = "bearing"
        elif self.stage == "bearing":
            if text in {"P", "PICK"} and self.picking_bearing:
                self._show_prompt()
                return
            self.values["bearing"] = parse_bearing(text, self.values["quadrant"])
            self.stage = "distance"
        elif self.stage == "distance":
            self.values["distance"] = self._distance(text)
            if self.kind == "NTC":
                self.stage = "radius"
            elif self.session.planar:
                self._commit_bearing(0.)
                return
            else:
                self.stage = "grade"
                self._sample_grade()
                self.live(text="")
        elif self.stage == "radius":
            value = self._distance(text)
            if self.kind == "NTC" and value * 2 < self.values["distance"] - 1e-9:
                raise ValueError("The radius must be at least half the chord length.")
            self.values["radius"] = value
            self.stage = "side"
        elif self.stage == "side":
            if text not in {"L", "LEFT", "R", "RIGHT"}:
                raise ValueError("Choose left or right.")
            self.values["side"] = text[0]
            if self.kind == "NTC":
                self._commit_curve()
                return
            self.stage = "length"
        elif self.stage == "length":
            self.values["length"] = self._distance(text)
            self._commit_curve()
            return
        elif self.stage == "grade":
            self._commit_bearing(self._grade(text))
            return
        self._show_prompt()

    def pick_bearing(self, xyz):
        if not self.picking_bearing:
            return False
        try:
            command = self.session.command
            target = self.session.frame.project_to_metric([xyz])[0]
            bearing = bearing_from_xy(command.current_vertex, target)
            quadrant = self.values["quadrant"]
            ranges = dict(NE=(0., 90.), SE=(90., 180.), SW=(180., 270.), NW=(270., 360.))
            low, high = ranges[quadrant]
            if not low - 1e-7 <= (360. if bearing < 1e-7 and quadrant == "NW" else bearing) <= high + 1e-7:
                raise ValueError(f"The picked direction is outside the {quadrant} quadrant.")
            self.values["bearing"] = bearing
            self.stage = "distance"
            self._show_prompt()
        except ValueError as error:
            self.session._message(f"{error} {self.prompt()}")
        return True

    def _sample_grade(self):
        session = self.session
        start = session.command.current_vertex
        endpoint = bearing_distance_point(start, self.values["bearing"], self.values["distance"])
        xy = session.frame.from_metric([endpoint])[0][:2]
        radius = .3048 / session.frame.horizontal_factor
        best = radius ** 2
        z = None
        for key in session.host.active_las_ids():
            points, _ = session.host.viewer.display_cloud(key)
            if len(points):
                distances = np.square(points[:, :2] - xy).sum(axis=1)
                nearest = distances.argmin()
                if distances[nearest] <= best:
                    best, z = distances[nearest], float(points[nearest, 2])
        if z is not None:
            self.values["cloud_z"] = z
            self.values["cloud_grade"] = float((session.frame.project_to_metric([[*xy, z]])[0, 2] - start[2]) /
                                                self.values["distance"])

    def _grade(self, text):
        if text in {"G", "GROUND"}:
            if "cloud_grade" not in self.values:
                raise ValueError("No displayed cloud return is within one foot of the calculated endpoint.")
            return self.values["cloud_grade"]
        return parse_grade(text) if text else 0.

    def live(self, text):
        if self.stage != "grade":
            return
        try:
            grade = self._grade(text.strip().upper())
        except ValueError:
            return
        session = self.session
        target = bearing_distance_point(session.command.current_vertex, self.values["bearing"], self.values["distance"], grade=grade)
        points = np.vstack((session.command.coordinates(preview=True), target))
        view = session.host.viewer
        view.draft_preview = session.frame.from_metric(points)
        view.update()
        if "cloud_z" in self.values:
            delta = view.draft_preview[-1, 2] - self.values["cloud_z"]
            from drafting_controls import _UNIT

            unit = _UNIT[session.frame.vertical_unit]
            session._message(f"{self.prompt()} Preview is {delta:+.3f} {unit} from the nearby return.")

    def _commit_bearing(self, grade):
        command = self.session.command
        command.add_bearing_distance(self.values["bearing"], self.values["distance"], grade=grade)
        self.session.bearing_segments.append(command.segments[-1])
        self.session._shot_metadata[tuple(command.current_vertex)] = {"method": "Bearing and distance", "grade_percent": 100 * grade}
        self.reset()
        self.session._preview()

    def _commit_curve(self):
        command = self.session.command
        radius, side = self.values["radius"], self.values["side"]
        if self.kind == "TC":
            command.add_tangent_curve(radius, self.values["length"], side, grade=0. if self.session.planar else None)
        else:
            command.add_nontangent_curve(self.values["bearing"], self.values["distance"], radius, side)
        self.session._shot_metadata[tuple(command.current_vertex)] = {"method": "Tangent curve" if self.kind == "TC" else "Chord and radius"}
        self.reset()
        self.session._preview()
