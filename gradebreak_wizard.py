"""Guide the operator from a survey workflow to its input data and settings."""

from collections.abc import Mapping
from dataclasses import asdict, replace
from html import escape
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QLabel,
                               QPushButton, QScrollArea, QVBoxLayout, QWizard, QWizardPage)

from geo_io import CoordinateFrame
from processing import gradebreak_sources, terrain_sources
from setting_widgets import SettingFields
from terrain_estimate import SiteAnswers, estimate_gradebreak_settings
from terrain_questions import TerrainQuestions
from tool_settings import EXTRACTION_FIELDS, STRATEGIES, TOOLS, fields_for, project_setting, validate_tiles


SURVEY_FILTER = "Survey surfaces (*.las *.laz *.tif *.tiff *.csv *.xyz *.txt);;All files (*.*)"
UNIT_SUFFIX = {"meter": "m", "foot": "ft", "us_survey_foot": "ftUS"}


def _paragraph(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _research_links():
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setWordWrap(True)
    label.setOpenExternalLinks(True)
    return label


def _set_links(label, strategy):
    links = " · ".join(f'<a href="{escape(url, quote=True)}">{escape(title)}</a>'
                       for title, url in TOOLS[strategy].references)
    label.setVisible(bool(links))
    label.setText(f"Research and method notes · {links}" if links else "")


class GradebreakWizard(QWizard):
    """Collect settings and dispatch one of the desktop's existing workflows.

    ``import_sources(paths, finished)`` uses the normal project import command.
    The caller invokes ``finished`` on the GUI thread after success, cancellation,
    or failure. ``load_guide`` uses the normal guide import for the active project.
    ``analyze(visible_area, finished)`` optionally inspects the survey data and
    passes ``(analysis, error)`` to ``finished`` on the GUI thread.
    """

    runRequested = Signal(str, dict, bool)

    def __init__(self, parent, *, get_project, get_settings, import_sources, load_guide, guide_ready,
                 strategy=None, visible_area=False, analyze=None):
        super().__init__(parent)
        self.setObjectName("gradebreakWizard")
        self.setWindowTitle("Gradebreak Wizard")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage)
        self.setButtonText(QWizard.WizardButton.FinishButton, "Run gradebreaks")
        self.setMinimumSize(585, 490)
        self.resize(720, 660)
        self.get_project = get_project
        self.get_settings = get_settings
        self.import_sources = import_sources
        self.load_guide = load_guide
        self.guide_ready = guide_ready
        self.analyze = analyze
        self.importing = False
        self.estimating = False
        self.workflow_page = _WorkflowPage(strategy, visible_area)
        self.data_page = _InputPage(self)
        self.settings_page = _SettingsPage(self)
        self.review_page = _ReviewPage(self)
        for page in (self.workflow_page, self.data_page, self.settings_page, self.review_page):
            self.addPage(page)
        self.currentIdChanged.connect(self._refresh_context)

    @property
    def strategy(self):
        return self.workflow_page.tools.currentData()

    @property
    def visible_area(self):
        return self.strategy != "guided" and self.workflow_page.area.isChecked()

    @property
    def terrain_estimate(self):
        page = self.settings_page
        if page.estimate_context != page.estimate_key():
            return None
        estimate = page.estimate
        if page.has_multiple_passes() and not page.use_passes.isChecked():
            return replace(estimate, passes=())
        return estimate

    def primary(self):
        sources = self.sources()
        return sources[0] if sources and not sources[0].missing else None

    def sources(self):
        try:
            return self._resolve_sources()
        except ValueError:
            return ()

    def _resolve_sources(self):
        source_picker = terrain_sources if self.strategy == "guided" else gradebreak_sources
        return source_picker(self.get_project())

    def readiness_error(self):
        project = self.get_project()
        try:
            sources = self._resolve_sources()
        except ValueError as error:
            return str(error)
        if not sources:
            return "Import or locate a primary survey surface before continuing."
        missing = [source.name for source in sources if source.missing]
        if missing:
            return "Locate the missing terrain sources before continuing: " + ", ".join(missing)
        if self.strategy == "guided" and not self.guide_ready():
            return "Import a roadway guide CSV before continuing with guided cross sections."
        try:
            CoordinateFrame(project, project.primary or sources[0])
        except ValueError as error:
            return str(error)
        return ""

    def project_directory(self):
        project = self.get_project()
        return str(project.path.parent) if project.path else ""

    def set_importing(self, importing):
        self.importing = importing
        self.button(QWizard.WizardButton.CancelButton).setEnabled(not importing)
        self.button(QWizard.WizardButton.BackButton).setEnabled(not importing and self.currentPage() is not self.workflow_page)
        self.data_page.refresh()

    def set_estimating(self, estimating):
        self.estimating = estimating
        self.settings_page.setEnabled(not estimating)
        for action in (QWizard.WizardButton.CancelButton, QWizard.WizardButton.BackButton):
            self.button(action).setEnabled(not estimating)
        self.settings_page.completeChanged.emit()

    def _refresh_context(self, _page_id):
        if self.currentPage() is self.settings_page:
            self.settings_page.refresh_context()

    def reject(self):
        if not self.importing and not self.estimating:
            super().reject()

    def accept(self):
        if self.currentPage() is not self.review_page or not self.review_page.validatePage():
            return
        values = self.settings_page.settings()
        strategy, visible_area = self.strategy, self.visible_area
        super().accept()
        self.runRequested.emit(strategy, values, visible_area)


class _WorkflowPage(QWizardPage):
    def __init__(self, strategy, visible_area):
        super().__init__()
        self.setTitle("Choose a gradebreak workflow")
        self.setSubTitle("Select the evidence to use for tracing the breaklines.")
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        form = QFormLayout()
        self.tools = QComboBox(objectName="gradebreakWorkflow")
        for key in (*STRATEGIES, "guided"):
            self.tools.addItem(TOOLS[key].label, key)
        self.tools.setCurrentIndex(max(0, self.tools.findData(strategy or "automatic")))
        form.addRow("Workflow", self.tools)
        layout.addLayout(form)
        self.description = _paragraph()
        layout.addWidget(self.description)
        self.area = QCheckBox("Limit processing to the area visible in the map")
        self.area.setChecked(visible_area)
        self.area.setToolTip("Uses the bounds of the map in Top view when you run this workflow.")
        layout.addWidget(self.area)
        self.references = _research_links()
        layout.addWidget(self.references)
        layout.addStretch()
        self.tools.currentIndexChanged.connect(self._show_workflow)
        self._show_workflow()

    def _show_workflow(self):
        strategy = self.tools.currentData()
        self.description.setText(TOOLS[strategy].description)
        self.area.setVisible(strategy != "guided")
        _set_links(self.references, strategy)


class _InputPage(QWizardPage):
    def __init__(self, wizard):
        super().__init__()
        self.host = wizard
        self.setTitle("Prepare the survey data")
        self.setSubTitle("The wizard checks the active project's sources before running the selected workflow.")
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        source_group = QGroupBox("Terrain source")
        source_layout = QVBoxLayout(source_group)
        self.source = _paragraph()
        self.import_button = QPushButton("Import terrain data…", objectName="wizardImportSource")
        self.import_button.clicked.connect(self._import)
        source_layout.addWidget(self.source)
        source_layout.addWidget(self.import_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(source_group)
        self.guide_group = QGroupBox("Roadway guide")
        guide_layout = QVBoxLayout(self.guide_group)
        self.guide_status = _paragraph()
        guide_layout.addWidget(self.guide_status)
        self.guide_button = QPushButton("Import guide CSV…", objectName="wizardImportGuide")
        self.guide_button.clicked.connect(self._load_guide)
        guide_layout.addWidget(self.guide_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.guide_group)
        self.notice = _paragraph()
        layout.addWidget(self.notice)
        layout.addStretch()

    def initializePage(self):
        self.refresh()

    def refresh(self):
        sources = self.host.sources()
        if not sources:
            self.source.setText("Add a LAS or LAZ point cloud, an XYZ point table, or a GeoTIFF elevation model. "
                                "The project import opens coordinate, scaling, and classification settings for the file.")
        elif len(sources) > 1:
            primary = sources[0]
            self.source.setText(f"{primary.group.strip()} · {len(sources)} terrain tiles\nPrimary tile · {primary.name}")
        else:
            primary = sources[0]
            self.source.setText(f"{primary.name} ({primary.kind})\n{primary.path}")
        self.guide_group.setVisible(self.host.strategy == "guided")
        self.guide_status.setText("Ready · a roadway guide is loaded." if self.host.guide_ready() else
                                  "Use a CSV with easting and northing columns in project coordinates, ordered along the route.")
        self.import_button.setEnabled(not self.host.importing)
        self.guide_button.setEnabled(not self.host.importing)
        error = self.host.readiness_error()
        if self.host.importing:
            self.notice.setText("Import in progress. Use Cancel in the main window to stop loading data.")
        else:
            self.notice.setText(error)
        self.completeChanged.emit()

    def isComplete(self):
        return not self.host.importing and not self.host.readiness_error()

    def _import(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Import survey terrain", self.host.project_directory(), SURVEY_FILTER)
        if not files:
            return
        self.host.set_importing(True)
        try:
            self.host.import_sources([Path(path) for path in files], lambda: self.host.set_importing(False))
        except (OSError, ValueError) as error:
            self.host.set_importing(False)
            self.notice.setText(str(error))

    def _load_guide(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Import roadway guide", self.host.project_directory(), "Guide CSV (*.csv)")
        if not filename:
            return
        try:
            self.host.load_guide(Path(filename))
        except (OSError, ValueError) as error:
            self.notice.setText(str(error))
        else:
            self.refresh()


class _SettingsPage(QWizardPage):
    def __init__(self, wizard):
        super().__init__()
        self.host = wizard
        self.setTitle("Review the gradebreak settings")
        self.setSubTitle("Edit the settings for this workflow in the project's coordinate units.")
        self.editor = None
        self.drafts = {}
        self.strategy = None
        self.context = None
        self.estimate_context = None
        self.estimate = None
        self.answers = {}
        layout = QVBoxLayout(self)
        self.estimate_button = QPushButton("Estimate settings…", objectName="wizardEstimateSettings")
        self.estimate_button.setToolTip("Estimate settings from site conditions and optionally inspect the survey data.")
        self.estimate_button.clicked.connect(self._estimate_settings)
        layout.addWidget(self.estimate_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.estimate_summary = _paragraph()
        self.estimate_summary.setVisible(False)
        layout.addWidget(self.estimate_summary)
        self.use_passes = QCheckBox("Run suggested passes", objectName="wizardUseEstimatedPasses")
        self.use_passes.setVisible(False)
        layout.addWidget(self.use_passes)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        layout.addWidget(self.scroll, stretch=1)
        self.references = _research_links()
        layout.addWidget(self.references)
        self.error = _paragraph()
        layout.addWidget(self.error)

    def initializePage(self):
        self.strategy = self.host.strategy
        project = self.host.get_project()
        _set_links(self.references, self.strategy)
        self.error.clear()
        old_editor = self.scroll.takeWidget()
        if old_editor is not None:
            old_editor.deleteLater()
        self.editor = None
        try:
            source = self.host.primary()
            frame = CoordinateFrame(project, project.primary or source)
            self.context = self.project_context(project, frame)
            definitions = fields_for(self.strategy, scope=None)
            self.extraction = self.host.get_settings(self.strategy) if self.strategy != "guided" else None
            extraction_values = (dict(self.extraction) if isinstance(self.extraction, Mapping) else
                                 asdict(self.extraction) if self.extraction is not None else {})
            values = {**project.settings, **extraction_values, **self.drafts.get((id(project), self.strategy), {})}
            self.editor = SettingFields(definitions, values, horizontal=(frame.horizontal_factor, UNIT_SUFFIX[frame.horizontal_unit]),
                                        vertical=(frame.vertical_factor, UNIT_SUFFIX[frame.vertical_unit]), show_help=True)
        except (KeyError, ValueError) as error:
            self.error.setText(str(error))
        else:
            self.scroll.setWidget(self.editor)
        self.estimate_button.setEnabled(self.editor is not None)
        if self.estimate_context != self.estimate_key():
            self.estimate = None
            self.estimate_context = None
            self.estimate_summary.hide()
            self.use_passes.hide()
        self.completeChanged.emit()

    def cleanupPage(self):
        self._store_draft()
        super().cleanupPage()

    def _store_draft(self):
        if self.editor is not None and self.context is not None:
            self.drafts[self.context[0], self.strategy] = self.settings()

    def refresh_context(self):
        if self.editor is None:
            return
        project, source = self.host.get_project(), self.host.primary()
        try:
            frame = CoordinateFrame(project, project.primary or source)
        except ValueError:
            changed = True
        else:
            changed = self.context != self.project_context(project, frame)
        if changed:
            self._store_draft()
            self.initializePage()

    def isComplete(self):
        return self.editor is not None and not self.host.estimating

    def settings(self):
        return self.editor.values() if self.editor is not None else {}

    def estimate_key(self):
        return self.context, self.host.strategy, self.host.visible_area

    def has_multiple_passes(self):
        return self.estimate is not None and sum(stage.strategy is not None for stage in self.estimate.passes) > 1

    def _estimate_settings(self):
        self.error.clear()
        self.refresh_context()
        if self.editor is None or self.host.estimating:
            return
        project_id = self.context[0]
        answers, inspect_source = self.answers.get(project_id, (SiteAnswers(), False))
        dialog = TerrainQuestions(self, horizontal=self.editor.axis_units["horizontal"],
                                  vertical=self.editor.axis_units["vertical"], answers=answers,
                                  offer_analysis=self.host.analyze is not None, inspect_source=inspect_source)
        accepted = dialog.exec() == QWizard.DialogCode.Accepted
        if accepted:
            answers, inspect_source = dialog.answers(), dialog.inspect_source.isChecked()
        dialog.deleteLater()
        if not accepted:
            return
        self.answers[project_id] = answers, inspect_source
        context = self.estimate_key()
        if not inspect_source:
            self._finish_estimate(context, answers, None, None)
            return
        self.host.set_estimating(True)
        self.error.setText("Inspecting the survey source. Use Cancel in the main window to stop the scan.")
        try:
            self.host.analyze(self.host.visible_area, lambda analysis, error: self._finish_estimate(context, answers, analysis, error))
        except (OSError, ValueError) as error:
            self._finish_estimate(context, answers, None, str(error))

    def _finish_estimate(self, context, answers, analysis, error):
        if self.host.estimating:
            self.host.set_estimating(False)
        self.refresh_context()
        if self.editor is None or self.estimate_key() != context:
            self.error.setText("The survey source or coordinate units changed. Start the estimate again.")
            return
        if error:
            self.error.setText(str(error))
            return
        self.error.clear()
        try:
            estimate = estimate_gradebreak_settings(answers, self.strategy, self.settings(), analysis=analysis)
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.editor.reset(fields_for(self.strategy, scope=None), estimate.values,
                          horizontal=self.editor.axis_units["horizontal"], vertical=self.editor.axis_units["vertical"])
        self.estimate_context, self.estimate = context, estimate
        multiple_passes = self.has_multiple_passes()
        self.use_passes.setVisible(multiple_passes)
        self.use_passes.setChecked(multiple_passes)
        notes = (*estimate.notes, *(analysis.summary if analysis is not None else ()))
        steps = [stage.label for stage in estimate.passes if stage.strategy is not None]
        if len(steps) > 1:
            notes = (*notes, "Suggested order · " + " → ".join(steps))
        notes = (*notes, *(stage.label for stage in estimate.passes if stage.strategy is None))
        self.estimate_summary.setText("\n".join(notes))
        self.estimate_summary.setVisible(bool(notes))

    def project_context(self, project, frame):
        sources = tuple((item.id, item.path, item.missing, item.coordinate_mode, item.effective_crs, item.space,
                         item.horizontal_unit, item.vertical_unit, item.horizontal_scale, item.vertical_scale,
                         repr(item.classification), repr(item.geoid), repr(item.registrations), item.metadata.get("modified_ns"))
                        for item in self.host.sources())
        return (id(project), sources, frame.project_crs, frame.horizontal_factor, frame.vertical_factor,
                repr(project.settings.get("grid_ground")))

    def validatePage(self):
        if not self.isComplete():
            return False
        values = self.settings()
        project_values = {**self.host.get_project().settings, **values}
        tile_size = project_setting(project_values, "tile_size_m")
        try:
            if self.strategy == "guided":
                from processing import roadway_options

                validate_tiles(tile_size)
                roadway_options(project_values)
            else:
                overlap = project_setting(project_values, "tile_overlap_m")
                validate_tiles(tile_size, overlap, values["fit_radius"])
            if self.extraction is not None and not isinstance(self.extraction, Mapping):
                replace(self.extraction, **{key: value for key, value in values.items() if key in EXTRACTION_FIELDS})
        except ValueError as error:
            self.error.setText(str(error))
            return False
        self.error.clear()
        return True


class _ReviewPage(QWizardPage):
    def __init__(self, wizard):
        super().__init__()
        self.host = wizard
        self.setTitle("Run gradebreaks")
        self.setSubTitle("Confirm the workflow and source before starting processing.")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.project = _paragraph()
        self.source = _paragraph()
        self.method = _paragraph()
        self.area = _paragraph()
        self.passes = _paragraph()
        for name, label in (("Project", self.project), ("Terrain source", self.source), ("Workflow", self.method),
                            ("Area", self.area), ("Suggested passes", self.passes)):
            form.addRow(name, label)
        self.form = form
        layout.addLayout(form)
        self.error = _paragraph()
        layout.addWidget(self.error)
        layout.addStretch()

    def initializePage(self):
        project, source, strategy = self.host.get_project(), self.host.primary(), self.host.strategy
        sources = self.host.sources()
        self.project.setText(project.name)
        if len(sources) > 1:
            self.source.setText(f"{sources[0].group.strip()} · {len(sources)} terrain tiles")
        else:
            self.source.setText(source.name if source else "Primary survey surface needed")
        self.method.setText(TOOLS[strategy].label)
        self.area.setText("Along the roadway guide" if strategy == "guided" else
                          "Current map in Top view" if self.host.visible_area else "Full terrain source")
        estimate = self.host.terrain_estimate
        steps = [stage.label for stage in estimate.passes if stage.strategy is not None] if estimate is not None else []
        self.passes.setText(" → ".join(steps))
        self.form.setRowVisible(self.passes, len(steps) > 1)
        self.error.clear()

    def validatePage(self):
        reason = self.host.readiness_error()
        if reason:
            self.error.setText(f"{reason} Use Back to review the required data.")
            return False
        project, source = self.host.get_project(), self.host.primary()
        frame = CoordinateFrame(project, project.primary or source)
        if self.host.settings_page.context != self.host.settings_page.project_context(project, frame):
            self.error.setText("The project, coordinate units, or terrain sources changed. Use Back to review the settings before running.")
            return False
        self.error.clear()
        return True
