"""Record coded survey observations directly from a saved, calibrated flight."""

from PySide6.QtCore import Qt

from geo_io import CoordinateFrame
from pix4d_photo import PHOTO_PROJECT_KEY, photo_counts
from pix4d_verification import verification_keys, verified_on_disk
from survey_numbering import next_point_number
from topo_codes_dialog import ShotCodesPopup
from topo_standards import active_figure_codes, standards_for


_MINIMUM_PREF = "pix4dMinimumSurveyPhotos"
_DEFAULT_MINIMUM = 5
_SYM = {"meter": "m", "foot": "ft", "us_survey_foot": "ft US"}


def start_photo_survey(host):
    from pix4d_workflow import open_flight_verification

    if host.thread is not None or host._saving:
        return
    manifest = host.project.settings.get(PHOTO_PROJECT_KEY)
    if not verified_on_disk(host.project, manifest):
        open_flight_verification(host)
        manifest = host.project.settings.get(PHOTO_PROJECT_KEY)
        if not verified_on_disk(host.project, manifest):
            host.status.setText("Save a verified PIX4D flight to survey from its photos.")
            return
    if photo_counts(manifest)["matched"] < 2:
        host.status.setText("Match at least two calibrated photos to survey from a flight.")
        return
    try:
        current = host.drafting.photo_survey
        key = verification_keys(host.project, manifest)[1]
        if current is not None and current.key != key:
            current.view.close()
            current = None
        if current is None:
            current = host.drafting.photo_survey = PhotoSurvey(host, manifest, key)
        current.show()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        host.on_error(str(error), "Survey from flight photos")


class PhotoSurvey:
    def __init__(self, host, manifest, verification_key):
        from pix4d_workflow import _configured_photo_view

        self.host = host
        self.drafting = host.drafting
        self.key = verification_key
        self._pending = None
        minimum = host.prefs.value(_MINIMUM_PREF, _DEFAULT_MINIMUM, type=int)
        self.view = _configured_photo_view(host, host.project, manifest, photo_only=True, minimum_marks=minimum)
        self.view.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.view.finished.connect(self._closed)
        self.view.minimum_marks.valueChanged.connect(lambda value: host.prefs.setValue(_MINIMUM_PREF, value))
        self.view.candidateRefined.connect(self._review)
        self.view.marksChanged.connect(self._marks_changed)
        self.popup = ShotCodesPopup(self.view, standards_for(host.project), recent_code=self.drafting._recent_code,
                                   recent_point_only=self.drafting._recent_point_only)
        self.popup.shotRequested.connect(self._record)
        self.popup.endFigureRequested.connect(self.drafting._end_active_figure)
        self.popup.importRequested.connect(lambda: self.drafting.edit_keymap(import_now=True, parent=self.popup))
        self.popup.helpRequested.connect(lambda key: self.drafting.show_reference(key, parent=self.popup))
        self.popup.favoriteChanged.connect(self.drafting._toggle_code_favorite)
        self.popup.remarkRequested.connect(self.drafting._edit_code_remark)

    def show(self):
        standards = standards_for(self.host.project)
        self.sync_codes(standards)
        self.drafting._sync_keymap(standards)
        self.view.show()
        self.view.raise_()
        self.view.activateWindow()

    def sync_codes(self, standards):
        if self.popup.standards != standards:
            self.popup.set_standards(standards)
        shots = self.host.project.draft_shots
        codes = {assignment.code for shot in shots for assignment in shot.feature_assignments}
        self.popup.set_active_figures(active_figure_codes(shots, standards), used_codes=codes)
        self.refresh_point_number()

    def refresh_point_number(self):
        if self.popup.point_number_override() is None:
            try:
                self.popup.set_point_number(next_point_number(self.host.project))
            except ValueError:
                self.popup.set_point_number(None)

    def _flight_is_current(self):
        manifest = self.host.project.settings.get(PHOTO_PROJECT_KEY)
        return verified_on_disk(self.host.project, manifest) and verification_keys(self.host.project, manifest)[1] == self.key

    def _closed(self):
        self.popup.close()
        if self.drafting.photo_survey is self:
            self.drafting.photo_survey = None

    def _marks_changed(self, record):
        if not record.get("applied") and self._pending is not None:
            self._pending = None
            self.popup.hide()

    def _review(self, xyz):
        if not self._flight_is_current():
            self.view.status.setText("Flight placement changed. Save it and reopen the photo survey.")
            return
        marks = self.view.snapshot()
        if not marks.get("applied") or marks.get("fitted_xyz") != list(xyz):
            return
        self._pending = {**marks, "verification_key": self.key}
        frame = CoordinateFrame(self.host.project)
        self.popup.set_position(xyz, (_SYM[frame.horizontal_unit], _SYM[frame.vertical_unit]))
        self.sync_codes(standards_for(self.host.project))
        self.popup.set_suggested_code(self.drafting._current_code())
        self.popup.set_compact(True)
        self.popup.setWindowTitle("Record photo survey point")
        self.popup.show()
        self.popup.raise_()
        self.popup.activateWindow()

    def _record(self, assignments, description):
        if self._pending is None:
            return
        try:
            if not self._flight_is_current():
                raise ValueError("Flight placement changed. Save it and reopen the photo survey.")
            shot = self.drafting.record_photo_shot({"xyz": self._pending["fitted_xyz"], "assignments": assignments,
                                                  "description": description,
                                                  "point_number": self.popup.point_number_override(),
                                                  "use_as_control": self.popup.use_as_control.isChecked(),
                                                  "provenance": {"method": "calibrated PIX4D photo survey",
                                                                 "flight_photo_marks": self._pending}})
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            self.popup.shot_rejected(str(error))
            return
        self.drafting._recent_code = self.popup.shot_committed()
        self.drafting._recent_point_only = self.popup.recent_point_only
        self.refresh_point_number()
        self._pending = None
        self.popup.hide()
        self.view.clear_survey_marks()
        self.view.status.setText(f"Recorded shot {shot.point_number}. Mark the next feature.")
        self.view.activateWindow()
