"""WYLAS Terrain Vision desktop application and project workflows."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from math import isfinite
from time import monotonic
import traceback
from uuid import uuid4

import numpy as np
import psutil
from PySide6.QtCore import QItemSelectionModel, QObject, QSettings, QSignalBlocker, QStandardPaths, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QBrush, QColor, QImage, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDockWidget, QFileDialog,
                               QFormLayout, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton, QStyle,
                               QScrollArea, QSizePolicy, QSpinBox, QTabBar, QTabWidget, QTableWidget, QTableWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

import dialogs
from automated_training import carry_join_origin, is_automated, mark_run, origin_for, record_corrections, record_decision, restore_reviews, reviews
from cad_editing import CadEditing
from cloud_detail import CloudDetail, allocate_point_budget
from cloud_ram import CloudRamCache
from draft_imagery import (IMAGERY_FILTER, IMAGERY_KIND, IMAGERY_SUFFIXES, inspect_imagery, prepare_imagery,
                           prepare_survey_tiff, read_image_preview)
from drafting_controls import DraftingSession
from feature_learning import FeatureLearning
import geo_io
from geo_io import CoordinateFrame, inspect_dataset, read_vectors
from georeference_ui import control_point_name
from gradebreak_wizard import GradebreakWizard
from presets import DETAILS, ENVIRONMENTS, SENSORS, make_settings
from point_budget import PointBudgetControl, normalize_point_budget
from point_styles import DEFAULT_BAND_M, POINT_STYLES
from processing import (GRADEBREAK_TERRAIN_IDS, gradebreak_sources, guided_extraction, is_point_source, preview_observations,
                        register, run_extraction, terrain_for_area, terrain_sources)
from project_data import FEATURE_CLASSES, LEGACY_PROJECT_SUFFIX, PROJECT_SUFFIX, UNITS, UNIT_LABELS, Feature, Project, write_json
from project_import import (ImportCancelled, commit_import, discard_import, prepare_guide, prepare_import,
                            relocate_managed_import, remove_managed_import, validate_import)
from source_tree import SourcesTree
from terrain_engine import ExtractionCancelled
from terrain_resources import DEFAULT_GRAPHICS_POINTS, GIB, GRAPHICS_KEY, GRAPHICS_POINTS_KEY, TerrainHardware
from survey_store import available_controls, survey_point_file_kind
from survey_targets import CLOUD_KINDS, CLOUD_TARGET_SETTING, IMAGERY_TARGET_SETTING, RenderTargets, grouped_targets
from survey_workflow import SurveyWorkflow, is_initial_survey_import
from tool_settings import EXTRACTION_FIELDS, PROJECT_FIELDS, STRATEGIES, project_setting
from topo_render import TopoSource
from topo_standards import remove_figure_assignments, standards_for
from viewport import SurveyViewport


VERSION = "0.3.89"
HERE = Path(__file__).resolve().parent
INPUT_FILTER = "Survey data (*.las *.laz *.tif *.tiff *.ecw *.csv *.xyz *.txt *.pnezd *.dxf *.gpkg *.shp *.xml);;All files (*.*)"
PROJECT_FILTER = "WYLAS project (*.wylas)"
OPEN_PROJECT_FILTER = "WYLAS projects (*.wylas *.wylasterrain)"
PROJECT_EXTENSIONS = {PROJECT_SUFFIX, LEGACY_PROJECT_SUFFIX}
DATA_ROLE = Qt.ItemDataRole.UserRole
OVERVIEW_LIMIT = 200_000
OVERVIEW_PER_SOURCE = 50_000


def _elevation_band(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return DEFAULT_BAND_M
    return min(1000., max(.000001, value)) if isfinite(value) else DEFAULT_BAND_M


def _dataset_extent(project, dataset):
    bounds = np.asarray(dataset.metadata.get("bounds", ()), dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        return None
    low, high = bounds
    east, north = (np.linspace(low[axis], high[axis], 17) for axis in (0, 1))
    edges = np.vstack((np.column_stack((east, np.full_like(east, low[1]))),
                      np.column_stack((east, np.full_like(east, high[1]))),
                      np.column_stack((np.full_like(north, low[0]), north)),
                      np.column_stack((np.full_like(north, high[0]), north))))
    corners = np.vstack([np.column_stack((edges, np.full(len(edges), elevation))) for elevation in bounds[:, 2]])
    frame = CoordinateFrame(project, project.primary or dataset)
    return frame.to_project(corners, dataset, horizontal_only=dataset.kind in {IMAGERY_KIND, "Roadway guide"})


STYLES = """
QMainWindow, QDialog { background: #eef3f5; color: #152e3d; }
QWidget { font-family: 'Segoe UI'; font-size: 10pt; }
QFrame#masthead { background: #142b39; }
QLabel#brand { color: #f1f7fa; font-size: 18pt; font-weight: 700; }
QLabel#projectName { color: #b3cfdb; font-size: 10pt; }
QLabel#projectStatus { color: #85dec3; background: #1c3e48; border-radius: 4px; padding: 5px 9px; }
QFrame#masthead QToolButton { color: #f1f7fa; background: #223e4d; border-color: #526e7c; }
QFrame#masthead QToolButton:hover { background: #315364; border-color: #85a8b6; }
QFrame#masthead QToolButton:disabled { color: #91a9b3; background: #1b3442; border-color: #2e4a59; }
QTabBar#ribbonTabs { background: #223e4d; }
QTabBar#ribbonTabs::tab { color: #b7cbd3; border: 0; padding: 9px 16px; background: #223e4d; }
QTabBar#ribbonTabs::tab:selected { color: #152f3b; background: #f8fafb; border-top: 2px solid #3ba38d; font-weight: 600; }
QFrame#commandBar { background: #f8fafb; border-bottom: 1px solid #c9d7de; }
QFrame#ribbonCommandGroup { border-right: 1px solid #d8e2e7; }
QLabel#ribbonCommandGroupName { color: #415f70; font-size: 9pt; padding: 1px 5px; }
QToolButton { color: #163240; background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 5px 8px; }
QToolButton#ribbonCommand { padding: 2px 6px; }
QToolButton:hover { background: #e1f0ec; border-color: #bbdfd3; }
QToolButton[primary=true], QPushButton[primary=true] { color: white; background: #246956; border: 1px solid #246956; font-weight: 600; }
QToolButton[primary=true]:hover, QPushButton[primary=true]:hover { background: #1a5746; }
QToolButton:disabled, QPushButton:disabled { color: #81929a; background: #edf2f4; border-color: #e1e9ed; }
QFrame#profileBar { background: #e5edf1; border: 0; border-bottom: 1px solid #cddce2; }
QLabel#fieldLabel { color: #415f70; font-size: 9pt; font-weight: 600; }
QDockWidget::title { background: #dce8ed; color: #183847; padding: 6px 9px; font-weight: 600; }
QMainWindow::separator { background: #c6d6df; width: 4px; height: 4px; }
QListWidget, QTreeWidget#sourceLineage, QTableWidget, QPlainTextEdit, QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
  border: 1px solid #c7d7df; border-radius: 4px; color: #193746; background: #fbfdfe; }
QPlainTextEdit { selection-background-color: #2c7764; }
QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox { padding: 4px 6px; min-height: 17px; }
QListWidget::item, QTreeWidget#sourceLineage::item { padding: 6px 3px; }
QListWidget::item:selected, QTreeWidget#sourceLineage::item:selected, QTableWidget::item:selected {
  color: #163c35; background: #c9e9de; }
QHeaderView::section { background: #e6eff3; color: #395d6e; padding: 5px; border: 0; }
QPushButton { color: #193746; background: #fbfdfe; border: 1px solid #bed2db; border-radius: 4px; padding: 5px 9px; }
QPushButton:hover { background: #e1f0ec; border-color: #9fcdbf; }
QPushButton#lineworkAutomated:checked, QPushButton#lineworkManual:checked { background: #c9e9de; border-color: #78ac9a; }
QStatusBar { background: #dce8ed; color: #2f5667; }
QProgressBar { color: #163a4a; background: #e9f0f3; border: 1px solid #bdcfd7; border-radius: 3px; text-align: center; }
QProgressBar::chunk { background: #73bcaa; border-radius: 3px; }
"""


class Worker(QObject):
    progress = Signal(float, str)
    finished = Signal(object, str)

    def __init__(self, task, cancel_event):
        super().__init__()
        self.task, self.cancel_event = task, cancel_event

    @Slot()
    def execute(self):
        try:
            result = self.task(self.progress.emit, self.cancel_event.is_set)
            self.finished.emit(result, "")
        except (ExtractionCancelled, ImportCancelled):
            self.finished.emit(None, "Cancelled")
        except Exception as error:
            self.finished.emit(None, f"{error}\n\n{traceback.format_exc()}")


class MainWindow(QMainWindow):
    def __init__(self, initial=None, settings=None, *, setup_on_open=False):
        super().__init__()
        self.prefs = settings or QSettings("WYLAS", "Terrain Vision")
        self.point_budget = normalize_point_budget(self.prefs.value("pointBudget"))
        self.cloud_ram = CloudRamCache(self.prefs.value("cloudRamGiB", 0, type=int) * (1 << 30))
        self._budget_dialog = self._budget_control = None
        style = self.prefs.value("pointRenderStyle", "elevation")
        self.point_render_style = style if style in POINT_STYLES else "elevation"
        self.elevation_band_m = _elevation_band(self.prefs.value("pointElevationBandM", DEFAULT_BAND_M))
        self._vertical_factor, self._vertical_suffix = 1.0, "m"
        self._render_dialog = self._style_combo = self._band_input = None
        self.project = self._new_project()
        self.dirty = False
        self.thread = self.worker = self.cancel_event = None
        self.on_result = self.on_stop = None
        self._working_folder = None
        self._pending_copies = {}
        self._saving = False
        self._wizard = None
        self.models = None
        self.extra_view = set()
        self.undo_stack, self.redo_stack = [], []
        self._review_baseline = None
        self.guide = None
        self._sketch = None
        self._last_stage = ""
        self.setObjectName("terrainVision")
        self.resize(1430, 900)
        self.setMinimumSize(1030, 660)
        self.setAcceptDrops(True)
        self.setDockOptions(QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AllowTabbedDocks)
        self.setStyleSheet(STYLES)
        self.viewer = SurveyViewport(point_size_controls=True)
        self.viewer.show_bearing_labels = self.prefs.value("bearingLabels", True, type=bool)
        self.viewer.point_budget = self.point_budget
        self.viewer.point_style = self.point_render_style
        self.viewer.elevation_band = self.elevation_band_m
        self.cloud_detail = CloudDetail(self.viewer)
        self.cloud_detail.set_budget(self.point_budget)
        self.cloud_detail.warning.connect(self.log)
        self.cloud_detail.activity.connect(self._cloud_activity)
        self.viewer.featurePicked.connect(self._picked_feature)
        self.viewer.positionPicked.connect(self._picked_position)
        self.viewer.cursorMoved.connect(self._cursor_moved)
        self.render_targets = RenderTargets()
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.render_targets)
        layout.addWidget(self.viewer, 1)
        self.setCentralWidget(central)
        self.drafting = DraftingSession(self)
        self._deferred_cloud_preview = False
        self.georeference = SurveyWorkflow(self)
        self.cad_edit = CadEditing(self)
        self.feature_learning = FeatureLearning(self)
        self.render_targets.changed.connect(self._render_target_changed)
        self.render_targets.refreshRequested.connect(self.refresh_cloud_display)
        self.viewer.screenPicked.connect(self._picked_screen)
        self.viewer.contextRequested.connect(self.cad_edit.viewport_menu)
        self._build_ribbon()
        self._build_docks()
        self._build_status()
        self.viewer.orbitFeedback.connect(lambda message: self.statusBar().showMessage(message, 4500))
        self.metrics = QTimer(self)
        self.metrics.setInterval(1000)
        self.metrics.timeout.connect(self._update_metrics)
        self.metrics.start()
        layout = self.prefs.value("dockLayout")
        geometry = self.prefs.value("windowGeometry")
        if layout is not None:
            self.restoreState(layout, 1)
        if geometry is not None:
            self.restoreGeometry(geometry)
        self.drafting.update_codes()
        self._refresh_all()
        self.log("CAD workspace ready. Import a point cloud or drafting imagery.")
        if initial is not None or setup_on_open:
            QTimer.singleShot(0, lambda: self._open_initial(initial, setup_on_open))

    def _open_initial(self, initial, setup_on_open):
        if initial is not None and initial.suffix.lower() in PROJECT_EXTENSIONS:
            self.open_project(initial)
            return
        if setup_on_open:
            self.new_project()
        if initial is not None:
            self.import_paths([initial])

    def _new_project(self):
        project = Project()
        project.settings.update(sensor=self.prefs.value("defaultSensor", SENSORS[0]),
                                environment=self.prefs.value("defaultEnvironment", ENVIRONMENTS[0]), detail="Standard", strategy="automatic",
                                horizontal_unit=self.prefs.value("defaultHorizontal", "auto"),
                                vertical_unit=self.prefs.value("defaultVertical", "auto"))
        return project

    def _shortcut(self, name, keys, action, *, application=False):
        shortcut = QAction(name, self)
        shortcut.setShortcut(QKeySequence(keys))
        if application:
            shortcut.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        shortcut.triggered.connect(action)
        self.addAction(shortcut)
        return shortcut

    def _build_ribbon(self):
        menu = QWidget()
        root = QVBoxLayout(menu)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        masthead = QFrame(objectName="masthead")
        line = QHBoxLayout(masthead)
        line.setContentsMargins(18, 10, 18, 10)
        line.setSpacing(16)
        brand = QLabel("WYLAS Terrain Vision", objectName="brand")
        self.project_name = QLabel(objectName="projectName")
        self.project_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.project_status = QLabel("SURVEY WORKSPACE", objectName="projectStatus")
        line.addWidget(brand)
        line.addWidget(self.project_name, 1)
        history = QHBoxLayout()
        history.setSpacing(6)
        self.undo_action = self._shortcut("Undo", "Ctrl+Z", self.undo)
        self.redo_action = self._shortcut("Redo", "Ctrl+Y", self.redo)
        for name, action in (("projectUndo", self.undo_action), ("projectRedo", self.redo_action)):
            button = QToolButton(objectName=name)
            action.setToolTip(f"{action.text()} ({action.shortcut().toString()})")
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            history.addWidget(button)
        line.addLayout(history)
        line.addWidget(self.project_status)
        self._refresh_history_actions()
        root.addWidget(masthead)
        self.ribbon = QTabBar(objectName="ribbonTabs")
        self.ribbon.setExpanding(False)
        self.ribbon.setDrawBase(False)
        self.ribbon.currentChanged.connect(self._show_ribbon)
        root.addWidget(self.ribbon)
        self.command_bar = QFrame(objectName="commandBar")
        self.command_layout = QHBoxLayout(self.command_bar)
        self.command_layout.setContentsMargins(10, 3, 10, 3)
        self.command_layout.setSpacing(5)
        self.command_scroll = QScrollArea(objectName="commandRibbonScroll")
        self.command_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.command_scroll.setWidgetResizable(True)
        self.command_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.command_scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.command_scroll.setWidget(self.command_bar)
        self.command_scroll.horizontalScrollBar().rangeChanged.connect(self._size_ribbon_commands)
        root.addWidget(self.command_scroll)
        profile = QFrame(objectName="profileBar")
        form = QHBoxLayout(profile)
        form.setContentsMargins(14, 6, 14, 7)
        self.sensor = dialogs.choice(SENSORS)
        self.environment = dialogs.choice(ENVIRONMENTS)
        self.detail = dialogs.choice(DETAILS)
        self.strategy = dialogs.choice({label: key for key, label in STRATEGIES.items()})
        for name, combo in (("Sensor", self.sensor), ("Environment", self.environment), ("Detail", self.detail), ("Strategy", self.strategy)):
            col = QVBoxLayout()
            col.setSpacing(2)
            label = QLabel(name, objectName="fieldLabel")
            label.setBuddy(combo)
            col.addWidget(label)
            col.addWidget(combo)
            form.addLayout(col, 1)
            combo.currentIndexChanged.connect(self._profile_changed)
        advanced = QPushButton("Advanced…")
        advanced.clicked.connect(self.advanced)
        form.addWidget(advanced, alignment=Qt.AlignmentFlag.AlignBottom)
        self.profile_bar = profile
        root.addWidget(profile)
        self.setMenuWidget(menu)
        for name in self._ribbon_defs():
            self.ribbon.addTab(name)
        self._show_ribbon(0)
        self._shortcut("New project", "Ctrl+N", self.new_project)
        self._shortcut("Open", "Ctrl+O", self.open_project)
        self._shortcut("Save", "Ctrl+S", self.save_project)
        self._shortcut("Import", "Ctrl+I", self.import_files)
        self._shortcut("Focus CAD command", "Ctrl+L", self.drafting.focus)
        self._shortcut("Cancel CAD command", "Escape", self._cancel_cad)
        self._shortcut("Toggle CAD object snaps", "F3", self.cad_edit.toggle, application=True)
        self._shortcut("Refresh cloud", "F5", self.refresh_cloud_display)

    def _ribbon_defs(self):
        s = QStyle.StandardPixmap
        return {
            "Home": {
                "Project": [("New", self.new_project, s.SP_FileIcon), ("Open…", self.open_project, s.SP_DialogOpenButton),
                            ("Save", self.save_project, s.SP_DialogSaveButton)],
                "Data and results": [("Import data…", self.import_files, s.SP_DirOpenIcon),
                                     ("Export results…", self.export_results, s.SP_DialogApplyButton)],
                "Drafting": [("TOPO LAS", self.drafting.start_topo, s.SP_CommandLink)],
            },
            "CAD": {
                "Drafting": [("TOPO LAS", self.drafting.start_topo, s.SP_CommandLink),
                             ("Draw on ortho", self.drafting.draw_on_ortho, s.SP_FileDialogContentsView),
                             ("Polyline", self.drafting.start_polyline, s.SP_DialogResetButton),
                             ("Move vertex", self.drafting.start_vertex_edit, s.SP_ArrowRight),
                             ("Survey from flight photos…", self.drafting.start_photo_survey, s.SP_FileDialogContentsView)],
                "Survey setup": [("Georeference…", self.georeference.open, s.SP_CommandLink),
                                 ("Point numbering…", self.set_point_number_range, s.SP_FileDialogDetailedView),
                                 ("Import coded points…", self.georeference.import_coded_points, s.SP_DirOpenIcon),
                                 ("Import imagery…", self.import_imagery, s.SP_DirOpenIcon)],
                "View": [("Plan 2D", self.drafting.mode_2d, s.SP_DesktopIcon),
                         ("Cloud 3D", self.drafting.mode_3d, s.SP_ComputerIcon)],
                "Coding": [("Survey codes…", self.drafting.import_codes, s.SP_FileDialogDetailedView),
                           ("Firm keymaps…", self.drafting.edit_keymap, s.SP_FileDialogDetailedView),
                           ("Feature reference…", self.drafting.show_reference, s.SP_DialogHelpButton)],
                "Export": [("Export PNEZD…", self.drafting.export_points, s.SP_DialogSaveButton),
                           ("Export drawing…", self.export_results, s.SP_DialogSaveButton)],
            },
            "Data": {
                "Import": [("Import data…", self.import_files, s.SP_DirOpenIcon),
                           ("Import PIX4D flight…", self.open_pix4d_photos, s.SP_FileDialogContentsView),
                           ("Import control points…", self.georeference.import_controls, s.SP_DirOpenIcon)],
                "Sources": [("Dataset properties…", self.edit_dataset, s.SP_FileDialogInfoView),
                            ("Set primary", self.set_primary, s.SP_DialogYesButton),
                            ("Reload or locate…", self.reload_dataset, s.SP_BrowserReload),
                            ("Remove", self.remove_dataset, s.SP_TrashIcon)],
                "Alignment": [("Register secondary…", self.register_secondary, s.SP_CommandLink)],
            },
            "Terrain": {
                "Build": [("Calculate terrain model…", self.build_site_tin, s.SP_DialogApplyButton),
                          ("Compute normals and sample points…", self.compute_terrain_sample_points, s.SP_ArrowForward),
                          ("Add TIN base file…", lambda: self.site_tins.construction.choose_base(), s.SP_DirOpenIcon)],
                "Models and output": [("Edit TIN on map", lambda: self.site_tins.map_editor.toggle.toggle(),
                                      s.SP_FileDialogDetailedView),
                                      ("Terrain brush", self.toggle_terrain_brush, s.SP_DialogApplyButton),
                                      ("Rolling-ball drainage…", self.review_terrain_drainage, s.SP_ArrowDown),
                                      ("Retrace TIN contours", lambda: self.site_tins.retrace_contours(), s.SP_BrowserReload),
                                      ("Export LandXML…", lambda: self.site_tins.export_landxml(), s.SP_DialogSaveButton)],
                "Performance": [("Resource limits…", self.terrain_resource_options, s.SP_ComputerIcon)],
            },
            "Breaklines": {
                "Extraction": [("Gradebreak Wizard…", self.open_gradebreak_wizard, s.SP_CommandLink),
                               ("Terrain input…", self.choose_gradebreak_terrain, s.SP_FileDialogContentsView),
                               ("Run extraction", self.extract_all, s.SP_MediaPlay),
                               ("Extract visible area", self.extract_area, s.SP_FileDialogDetailedView),
                               ("Clear automated features…", self.clear_automated_features, s.SP_TrashIcon)],
                "Drafting": [("Draw breakline", self.draw_feature, s.SP_DialogResetButton),
                             ("Finish drawing", self.finish_sketch, s.SP_DialogApplyButton),
                             ("Join selected", self.join_features, s.SP_ArrowRight),
                             ("Undo", self.undo, s.SP_ArrowBack)],
            },
            "Learning": {
                "Training inputs": [("Feature learning…", self.feature_learning.show, s.SP_CommandLink),
                                    ("Pix4D flight photos…", self.open_pix4d_photos, s.SP_FileDialogContentsView)],
                "Learned extraction": [("Suggest site ground grid…", self.suggest_site_ground_grid, s.SP_FileDialogDetailedView)],
            },
            "Roadway": {
                "Guide": [("Load guide CSV…", self.load_guide, s.SP_DialogOpenButton),
                          ("Pick guide on map", self.draw_guide, s.SP_DialogResetButton),
                          ("Finish guide", self.finish_sketch, s.SP_DialogApplyButton)],
                "Cross sections": [("Run guided cross sections", self.run_guided, s.SP_MediaPlay),
                                   ("Selected feature profile…", self.show_profile, s.SP_FileDialogDetailedView)],
            },
            "View": {
                "Camera": [("Top", lambda: self.viewer.set_view("Top"), s.SP_ArrowUp),
                           ("Isometric", lambda: self.viewer.set_view("Isometric"), s.SP_DesktopIcon),
                           ("Perspective", lambda: self.viewer.set_view("Perspective"), s.SP_ComputerIcon),
                           ("Zoom extents", self.viewer.fit, s.SP_TitleBarMaxButton),
                           ("Zoom to selection", self.zoom_selection, s.SP_FileDialogListView)],
                "Drafting display": [("Object snaps…", self.cad_edit.settings, s.SP_DialogApplyButton),
                                     ("Bearing labels", self.toggle_bearing_labels, s.SP_FileDialogDetailedView)],
                "Rendering": [("Refresh cloud", self.refresh_cloud_display, s.SP_BrowserReload),
                              ("Point budget…", self.point_budget_options, s.SP_FileDialogDetailedView),
                              ("Cloud RAM cache…", self.cloud_ram_options, s.SP_ComputerIcon),
                              ("Render style…", self.point_render_options, s.SP_FileDialogContentsView),
                              ("Display…", self.display_options, s.SP_FileDialogDetailedView)],
            },
            "Settings": {
                "Project": [("Project settings…", self.edit_project, s.SP_FileDialogInfoView),
                            ("Test coordinates…", self.test_coordinates, s.SP_CommandLink)],
                "Drawing standards": [("Layer mapping…", self.edit_mapping, s.SP_FileDialogDetailedView),
                                      ("DXF standards…", self.import_standards, s.SP_DialogOpenButton)],
                "Extraction": [("Environment…", self.environment_settings, s.SP_ComputerIcon),
                               ("Advanced extraction…", self.advanced, s.SP_FileDialogDetailedView),
                               ("Load extraction profile…", self.load_profile, s.SP_DialogOpenButton),
                               ("Save extraction profile…", self.save_profile, s.SP_DialogSaveButton)],
            },
            "Reports": {
                "Reports": [("Georeference reports…", self.georeference.reports, s.SP_FileDialogDetailedView),
                            ("Processing history…", self.show_history, s.SP_FileDialogDetailedView)],
                "Exports": [("Export adjusted TIFF…", self.export_adjusted_imagery, s.SP_DialogSaveButton)],
            },
            "Help": {
                "Getting started": [("User guide", lambda: self.open_document("README.md"), s.SP_DialogHelpButton),
                                    ("Example project", self.open_example, s.SP_DirOpenIcon)],
                "Application": [("Processing history…", self.show_history, s.SP_FileDialogDetailedView),
                                ("About…", self.about, s.SP_MessageBoxInformation),
                                ("Third-party notices", lambda: self.open_document("THIRD_PARTY_NOTICES.txt"), s.SP_FileIcon)],
            },
        }

    def _show_ribbon(self, index):
        self._draw_ortho_button = None
        while self.command_layout.count():
            item = self.command_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.hide()
                widget.deleteLater()
        name = self.ribbon.tabText(index)
        self.profile_bar.setVisible(name in {"Terrain", "Breaklines", "Roadway"})
        for group_name, commands in self._ribbon_defs().get(name, {}).items():
            group = QFrame(objectName="ribbonCommandGroup")
            group.setAccessibleName(group_name)
            column = QVBoxLayout(group)
            column.setContentsMargins(2, 1, 7, 0)
            column.setSpacing(0)
            grid = QGridLayout()
            grid.setHorizontalSpacing(3)
            grid.setVerticalSpacing(1)
            command_height = 0
            for command_index, (title, handler, icon) in enumerate(commands):
                button = QToolButton(objectName="ribbonCommand")
                button.setText(title)
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setIcon(self.style().standardIcon(icon))
                button.setProperty("primary", title in {"TOPO LAS", "Gradebreak Wizard…"})
                if title == "Draw on ortho":
                    self._draw_ortho_button = button
                    button.setCheckable(True)
                    button.setChecked(self.drafting.ortho_drawing)
                if title == "Bearing labels":
                    button.setCheckable(True)
                    button.setChecked(self.viewer.show_bearing_labels)
                button.clicked.connect(lambda _checked=False, fn=handler: fn())
                grid.addWidget(button, command_index % 2, command_index // 2, Qt.AlignmentFlag.AlignLeft)
                command_height = max(command_height, button.sizeHint().height())
            grid.setRowMinimumHeight(0, command_height)
            grid.setRowMinimumHeight(1, command_height)
            column.addLayout(grid)
            caption = QLabel(group_name, objectName="ribbonCommandGroupName")
            caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            column.addWidget(caption)
            self.command_layout.addWidget(group)
            group.show()
        self.command_layout.addStretch(1)
        self._size_ribbon_commands()

    def _size_ribbon_commands(self, *_):
        slider_height = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        extra = slider_height if self.command_scroll.horizontalScrollBar().maximum() > 0 else 0
        self.command_scroll.setFixedHeight(self.command_bar.sizeHint().height() + extra)

    def _update_ortho_button(self):
        if self._draw_ortho_button is not None:
            self._draw_ortho_button.setChecked(self.drafting.ortho_drawing)

    def toggle_bearing_labels(self):
        self.viewer.show_bearing_labels = not self.viewer.show_bearing_labels
        self.prefs.setValue("bearingLabels", self.viewer.show_bearing_labels)
        self.viewer.update()

    def _build_docks(self):
        from cloud_classification import CloudClassificationPanel

        self.dataset_list = SourcesTree()
        self.dataset_list.itemSelectionChanged.connect(self._refresh_properties)
        self.dataset_list.itemDoubleClicked.connect(lambda _item, _column: self.edit_dataset())
        self.dataset_list.itemChanged.connect(self._toggle_dataset)
        self.dataset_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.dataset_list.customContextMenuRequested.connect(self._dataset_menu)
        self.feature_list = QListWidget(objectName="manualLineworkList")
        self.automated_feature_list = QListWidget(objectName="automatedLineworkList")
        for rows in (self.feature_list, self.automated_feature_list):
            rows.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            rows.itemSelectionChanged.connect(self._selection_changed)
            rows.itemDoubleClicked.connect(lambda _item: self.edit_feature_vertices())
            rows.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            rows.customContextMenuRequested.connect(lambda point, view=rows: self._feature_menu(point, view))
        self.linework_page = self.feature_list
        self._active_linework_rows = self.feature_list
        self.automated_linework_page = QWidget()
        linework_layout = QVBoxLayout(self.automated_linework_page)
        linework_layout.setContentsMargins(5, 5, 5, 5)
        linework_layout.setSpacing(5)
        self.clear_automated_button = QPushButton("Clear automated features…", objectName="clearAutomatedFeatures")
        self.clear_automated_button.clicked.connect(self.clear_automated_features)
        linework_layout.addWidget(self.clear_automated_button)
        linework_layout.addWidget(self.automated_feature_list, 1)
        self.point_list = QListWidget(objectName="draftPoints")
        self.point_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.point_list.itemSelectionChanged.connect(self._point_selection_changed)
        self.point_list.itemDoubleClicked.connect(lambda _item: self.zoom_points())
        self.point_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.point_list.customContextMenuRequested.connect(self._point_menu)
        self.point_list.setToolTip("Select recorded survey shots to see their XYZ. Double-click a shot to zoom to it.")
        self.control_list = QListWidget(objectName="surveyControlPoints")
        self.control_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.control_list.itemSelectionChanged.connect(self._control_selection_changed)
        self.control_list.itemDoubleClicked.connect(lambda _item: self.zoom_controls())
        self.control_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.control_list.customContextMenuRequested.connect(self._control_menu)
        self.control_list.setToolTip("Select survey control points to see their coordinates. Double-click a point to zoom to it.")
        self.explorer_tabs = QTabWidget()
        self.cloud_classifications = CloudClassificationPanel(self.cloud_detail)
        self.sources_page = self.cloud_classifications.sources_page(self.dataset_list)
        self.explorer_tabs.addTab(self.sources_page, "Sources")
        manual_index = self.explorer_tabs.addTab(self.linework_page, "Linework")
        automated_index = self.explorer_tabs.addTab(self.automated_linework_page, "Automated")
        self.explorer_tabs.setTabToolTip(manual_index, "Drafted and imported linework")
        self.explorer_tabs.setTabToolTip(automated_index, "Automated grade breaks and other extraction results")
        self.explorer_tabs.addTab(self.point_list, "Points")
        from site_tin_ui import SiteTinExplorer

        self.site_tins = SiteTinExplorer(self)
        self.site_tins.displayChanged.connect(self._display_site_tin)
        self.explorer_tabs.addTab(self.site_tins.page, "TIN")
        control_index = self.explorer_tabs.addTab(self.control_list, "Control")
        self.explorer_tabs.setTabToolTip(control_index, "Survey control and GCPs")
        self.project_dock = self._dock("Project Explorer", "projectExplorer", self.explorer_tabs, Qt.DockWidgetArea.LeftDockWidgetArea)
        properties = QWidget()
        content = QVBoxLayout(properties)
        content.setContentsMargins(8, 8, 8, 8)
        self.properties = QTableWidget(0, 2)
        self.properties.setHorizontalHeaderLabels(["Property", "Value"])
        self.properties.horizontalHeader().setStretchLastSection(True)
        self.properties.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.properties.verticalHeader().hide()
        content.addWidget(self.properties, 1)
        from terrain_control_review import TerrainControlReview

        self.tin_control_review = TerrainControlReview()
        content.addWidget(self.tin_control_review)
        selection = QHBoxLayout()
        accept = QPushButton("Accept")
        accept.setProperty("primary", True)
        reject = QPushButton("Reject")
        accept.clicked.connect(lambda: self.set_review("Accepted"))
        reject.clicked.connect(lambda: self.set_review("Rejected"))
        selection.addWidget(accept)
        selection.addWidget(reject)
        content.addLayout(selection)
        self.property_dock = self._dock("Properties and Review", "properties", properties, Qt.DockWidgetArea.RightDockWidgetArea)
        console = QWidget()
        pane = QVBoxLayout(console)
        pane.setContentsMargins(8, 4, 8, 6)
        row = QHBoxLayout()
        self.current_stage = QLabel("Ready")
        self.telemetry = QLabel("")
        row.addWidget(self.current_stage, 1)
        row.addWidget(self.telemetry)
        pane.addLayout(row)
        pane.addWidget(self.drafting.bar)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(800)
        self.console.setMinimumHeight(64)
        pane.addWidget(self.console)
        self.console_dock = self._dock("Processing and Results", "processing", console, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.resizeDocks([self.project_dock, self.property_dock], [255, 310], Qt.Orientation.Horizontal)
        self.resizeDocks([self.console_dock], [175], Qt.Orientation.Vertical)
        self.explorer_tabs.currentChanged.connect(self._explorer_page_changed)

    def _dock(self, name, key, widget, area):
        dock = QDockWidget(name, self, objectName=key)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _build_status(self):
        self.status = QLabel("Ready")
        self.coords = QLabel("E —   N —")
        self.crs_label = QLabel("Local engineering")
        self.budget_button = QToolButton(objectName="pointBudgetButton")
        self.budget_button.setText(f"Point budget {self.point_budget:,}")
        self.budget_button.clicked.connect(self.point_budget_options)
        self.render_button = QToolButton(objectName="pointRenderButton")
        self.render_button.setText(POINT_STYLES[self.point_render_style])
        self.render_button.setToolTip("Point-cloud render style")
        self.render_button.clicked.connect(self.point_render_options)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(137)
        self.progress.hide()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.hide()
        self.statusBar().addWidget(self.status, 1)
        for item in (self.coords, self.crs_label, self.render_button, self.budget_button, self.progress, self.cancel_button):
            self.statusBar().addPermanentWidget(item)

    def _cloud_activity(self, message):
        if self.thread is None and not self._saving and hasattr(self, "current_stage"):
            self.current_stage.setText(message or "Ready")

    def _cursor_moved(self, easting, northing):
        if self.viewer.mode != "Top":
            self.coords.setText("Orbit view")
            return
        position = f"E {easting:,.3f}   N {northing:,.3f}"
        primary = self.project.primary
        if self.viewer.show_points and primary and primary.visible and primary.id in self.viewer.clouds:
            points, _ = self.viewer.display_cloud(primary.id)
            if len(points):
                points = points[::max(1, (len(points) + 199_999) // 200_000)]
                distance = (points[:, 0] - easting) ** 2 + (points[:, 1] - northing) ** 2
                nearest = distance.argmin()
                if distance[nearest] <= (7 / self.viewer.scale) ** 2:
                    position += f"   Sample Z {points[nearest, 2]:,.3f}"
        self.coords.setText(position)

    def log(self, message):
        from datetime import datetime
        self.console.appendPlainText(f"{datetime.now():%H:%M:%S}  {message}")

    def on_error(self, message, title="WYLAS Terrain Vision"):
        self.log(message)
        QMessageBox.warning(self, title, message.split("\n\n", 1)[0])

    def _update_metrics(self):
        if self.thread is not None:
            elapsed = max(0, int(monotonic() - self.started))
            progress = self.progress.value()
            eta = int(elapsed * (100 - progress) / progress) if 3 <= progress < 100 else None
            memory = psutil.Process().memory_info().rss / 1024**2
            cpu = psutil.cpu_percent()
            phase = f"{elapsed // 60:02}:{elapsed % 60:02} elapsed"
            if eta is not None:
                phase += f"  ·  ≈ {eta // 60:02}:{eta % 60:02} remaining"
            self.telemetry.setText(f"{phase}   |   CPU {cpu:.0f}%   RAM {memory:,.0f} MiB")

    def _start(self, label, task, callback, modal_errors=True, on_stop=None, *, protect_graphics=False,
               preview_points=DEFAULT_GRAPHICS_POINTS):
        if self.thread is not None or self._saving:
            self.status.setText("Wait for the current operation or cancel it.")
            return False
        self.started = monotonic()
        self._last_stage = ""
        self.cancel_event = Event()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.status.setText(label)
        self.current_stage.setText(label)
        self.command_bar.setEnabled(False)
        self.profile_bar.setEnabled(False)
        self.explorer_tabs.setEnabled(False)
        self.log(label)
        self.on_result = callback
        self.on_stop = on_stop
        self.modal_errors = modal_errors
        thread = QThread(self)
        self.thread = thread
        self._refresh_history_actions()
        self.worker = Worker(task, self.cancel_event)
        self.worker.moveToThread(thread)
        thread.started.connect(self.worker.execute)
        self.worker.progress.connect(self._processing_progress)
        self.worker.finished.connect(self._finished)
        self.worker.finished.connect(thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self.cloud_detail.set_work_paused("project operation", True)
        if protect_graphics:
            self.viewer.set_terrain_preview(True, preview_points)
        thread.start()
        return True

    @Slot(float, str)
    def _processing_progress(self, fraction, stage):
        self.progress.setValue(max(0, min(100, int(100 * fraction))))
        self.current_stage.setText(stage)
        if stage != self._last_stage:
            self.log(stage)
            self._last_stage = stage

    @Slot(object, str)
    def _finished(self, result, error):
        thread, callback, stopped = self.thread, self.on_result, self.on_stop
        if thread:
            thread.quit()
            thread.wait()
        self.thread = self.worker = self.on_result = self.on_stop = None
        self.viewer.set_terrain_preview(False)
        self._refresh_history_actions()
        self.progress.hide()
        self.cancel_button.hide()
        self.command_bar.setEnabled(True)
        self.profile_bar.setEnabled(True)
        self.explorer_tabs.setEnabled(True)
        self.current_stage.setText("Ready" if not error else "Operation stopped")
        try:
            if error == "Cancelled":
                self.log("Cancelled. Pending results were discarded.")
                self.status.setText("Cancelled")
            elif error:
                self.status.setText("Operation stopped")
                if self.modal_errors:
                    self.on_error(error)
                else:
                    self.log(error.split("\n\n", 1)[0])
            else:
                self.status.setText("Ready")
                try:
                    callback(result)
                except Exception as failure:
                    self.on_error(str(failure))
                    if stopped is not None:
                        stopped()
            if error and stopped is not None:
                stopped()
        finally:
            if self.thread is None:
                self.cloud_detail.set_work_paused("project operation", False)

    def cancel(self):
        if self.cancel_event and self.thread:
            self.cancel_event.set()
            self.cancel_button.setEnabled(False)
            self.status.setText("Cancelling at the next safe point…")

    def _refresh_all(self):
        self._refresh_profile()
        self._refresh_datasets()
        self._refresh_features()
        self._refresh_title()

    def _refresh_history_actions(self):
        editable = self.thread is None and not self._saving
        self.undo_action.setEnabled(editable and bool(self.undo_stack))
        self.redo_action.setEnabled(editable and bool(self.redo_stack))

    def _refresh_title(self):
        self._refresh_history_actions()
        self.setWindowTitle(f"{self.project.name}{'*' if self.dirty else ''} · WYLAS Terrain Vision")
        self.project_name.setText(f"/  {self.project.name}{'  •' if self.dirty else ''}")
        self.project_name.setToolTip(self.project.name)
        counts = (len(self.project.datasets), len(self.project.features), len(self.project.draft_shots))
        sources = f"{counts[0]} {'source' if counts[0] == 1 else 'sources'}"
        features = f"{counts[1]} {'line' if counts[1] == 1 else 'lines'}"
        points = f"{counts[2]} {'shot' if counts[2] == 1 else 'shots'}"
        self.project_status.setText(f"{sources}   /   {features}   /   {points}" if any(counts) else "SURVEY WORKSPACE")
        try:
            primary = self.project.primary
            frame = CoordinateFrame(self.project, primary)
            self.viewer.horizontal_factor = frame.horizontal_factor
            description = geo_io.crs_description(frame.project_crs)
            name = description.get("authority") or description.get("name") or "Local engineering"
            unit = {"meter": "m", "foot": "ft", "us_survey_foot": "ftUS"}
            self.viewer.unit = unit.get(frame.horizontal_unit, frame.horizontal_unit)
            self.viewer.z_ratio = frame.vertical_factor / frame.horizontal_factor
            self._vertical_factor = frame.vertical_factor
            self._vertical_suffix = unit.get(frame.vertical_unit, frame.vertical_unit)
            self._update_render_control()
            self.crs_label.setText(f"{name}   |   XY {self.viewer.unit} / Z {self._vertical_suffix}")
        except ValueError:
            self.crs_label.setText("Coordinate settings need attention")

    def _changed(self):
        baseline, self._review_baseline = self._review_baseline, None
        if baseline:
            record_corrections(self.project, baseline, self.feature_learning.automated_capture_config)
        self.dirty = True
        self._refresh_title()
        if hasattr(self, "site_tins"):
            self.site_tins.survey_features_changed()

    def _refresh_profile(self):
        defaults = (SENSORS[0], ENVIRONMENTS[0], "Standard", "automatic")
        for combo, key, default in zip((self.sensor, self.environment, self.detail, self.strategy),
                                       ("sensor", "environment", "detail", "strategy"), defaults):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(self.project.settings.get(key, default))))
            combo.blockSignals(False)

    def _profile_changed(self):
        self.project.settings.update(sensor=self.sensor.currentData(), environment=self.environment.currentData(),
                                     detail=self.detail.currentData(), strategy=self.strategy.currentData())
        self._changed()

    def _effective_settings(self):
        return make_settings(self.sensor.currentData(), self.environment.currentData(), self.detail.currentData(),
                             self.strategy.currentData(), self.project.settings.get("extraction_overrides"))

    def _refresh_scene(self):
        managed = {*self.active_las_ids(), *self.active_imagery_ids()}
        shown = {dataset.id for dataset in self.project.datasets if dataset.visible and
                 (dataset.kind not in {"LAS", "LAZ", IMAGERY_KIND} or dataset.id in managed)} | self.extra_view
        self.viewer.control_points = available_controls(self.project)
        self._refresh_control_points()
        self.drafting.sync_scene()
        self.viewer.set_scene(self.project.features, shown)
        self.cloud_classifications.refresh(self.project, shown, self.point_render_style)
        self.cloud_detail.queue()

    def _dataset(self):
        selected = self.dataset_list.currentItem()
        if selected is None:
            return None
        key = selected.data(0, DATA_ROLE)
        return next((item for item in self.project.datasets if item.id == key), None)

    def _refresh_datasets(self, prefer=None):
        self.render_targets.set_project(self.project)
        self.dataset_list.rebuild(self.project, prefer)
        self._refresh_scene()
        self._refresh_properties()
        self.georeference.refresh_targets()
        self.site_tins.refresh()

    def _display_site_tin(self, vertices, triangles, contours, show_contours, show_edges, show_points, show_surface):
        self.viewer.set_site_tin_display(vertices, triangles, contours if show_contours else (),
                                         show_edges=show_edges, show_points=show_points, show_surface=show_surface)
        self.drafting.sync_tin_contours()

    def active_las_ids(self):
        cloud, _ = self.render_targets.selected_ids()
        return cloud

    def active_imagery_ids(self):
        _, imagery = self.render_targets.selected_ids()
        return imagery

    def select_survey_cloud(self, ids):
        self.render_targets.set_selection(cloud_ids=ids)

    def refresh_cloud_display(self):
        if self.drafting.ortho_drawing:
            self.status.setText("Switch to Cloud 3D to resume rendering point returns.")
        elif not self.viewer.show_points:
            self.status.setText("Turn on point clouds under View → Display to refresh the cloud.")
        elif not self.viewer.visible.intersection(self.active_las_ids()):
            self.status.setText("Choose a visible point cloud to refresh.")
        else:
            self.cloud_detail.refresh_display()

    def _render_target_changed(self, cloud_key, image_key):
        self.project.settings.update(survey_cloud_target=cloud_key, survey_imagery_target=image_key)
        self.render_targets.set_project(self.project)
        self._refresh_scene()
        self.cloud_detail.refresh_overviews()
        workspace = self.drafting.workspace
        if workspace is not None:
            workspace.render_targets.set_project(self.project)
            source = self.drafting._cloud()
            keys = set(self.active_las_ids())
            if source is not None and workspace.candidate is not None and keys != self.drafting.current_source_ids:
                self.drafting._open_topo(source, workspace.candidate, source_ids=keys)
            elif source is None and workspace.sample is not None:
                workspace.set_survey(None, candidate=None)
                self.drafting.current_source_ids.clear()

    def _selected(self):
        ids = {item.data(DATA_ROLE) for item in self._active_linework_rows.selectedItems()}
        return [feature for feature in self.project.features if feature.id in ids]

    def _feature(self):
        selected = self._selected()
        return selected[0] if selected else None

    def _refresh_features(self, prefer=None):
        self._refresh_linework_list(prefer)
        self._refresh_points()
        self._refresh_scene()
        self._selection_changed()

    def _explorer_page_changed(self, _index):
        page = self.explorer_tabs.currentWidget()
        if page is self.linework_page:
            self._active_linework_rows = self.feature_list
        elif page is self.automated_linework_page:
            self._active_linework_rows = self.automated_feature_list
        self._selection_changed()

    def _refresh_linework_list(self, prefer=None):
        groups = {True: [], False: []}
        preferred_page = None
        for feature in self.project.features:
            automatic = is_automated(self.project, feature)
            groups[automatic].append(feature)
            if feature.id == prefer:
                preferred_page = self.automated_linework_page if automatic else self.linework_page
        self.clear_automated_button.setEnabled(bool(groups[True]))
        pages = ((False, "Linework", self.linework_page, self.feature_list),
                 (True, "Automated", self.automated_linework_page, self.automated_feature_list))
        for automatic, title, page, rows in pages:
            features = groups[automatic]
            existing = {prefer} if page is preferred_page else {item.data(DATA_ROLE) for item in rows.selectedItems()}
            previous = rows.currentItem()
            current = prefer if page is preferred_page else previous.data(DATA_ROLE) if previous else None
            with QSignalBlocker(rows):
                rows.clear()
                for feature in features:
                    if feature.draft_code:
                        label = f"{feature.draft_code}   ·   {'Plan polyline' if feature.draft_planar else '3D linework'}"
                    elif "dip_deg" in feature.automated_origin:
                        label = f"{feature.kind}   ·   {'Closed path' if feature.automated_origin.get('closed') else 'Line'}"
                    else:
                        label = f"{feature.kind}   ·   {feature.confidence:.0%}"
                    if feature.locked and not feature.draft_code:
                        label += "  ·  Locked"
                    if feature.status != "Candidate":
                        label += f"  ·  {feature.status}"
                    item = QListWidgetItem(label)
                    item.setData(DATA_ROLE, feature.id)
                    item.setToolTip(f"{feature.status} | {len(feature.xyz)} vertices")
                    if feature.status == "Rejected":
                        item.setForeground(QBrush(QColor("#936073")))
                    rows.addItem(item)
                    if current == feature.id:
                        rows.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
                    item.setSelected(feature.id in existing)
            self.explorer_tabs.setTabText(self.explorer_tabs.indexOf(page), f"{title} ({len(features):,})")
        if preferred_page is not None:
            self.explorer_tabs.setCurrentWidget(preferred_page)

    def _selected_points(self):
        ids = {item.data(DATA_ROLE) for item in self.point_list.selectedItems()}
        return [point for point in self.project.draft_shots if point.id in ids]

    def _selected_controls(self):
        ids = {item.data(DATA_ROLE) for item in self.control_list.selectedItems()}
        return [point for point in self.viewer.control_points if point["id"] in ids]

    def _refresh_control_points(self):
        selected = {item.data(DATA_ROLE) for item in self.control_list.selectedItems()}
        points = self.viewer.control_points
        with QSignalBlocker(self.control_list):
            self.control_list.clear()
            for point in points:
                item = QListWidgetItem(control_point_name(point))
                item.setData(DATA_ROLE, point["id"])
                axes = "ENh" if point.get("height_reference") == "ellipsoid" else "ENZ"
                coordinates = "   ".join(f"{axis} {value:,.3f}" for axis, value in zip(axes, point["xyz"]))
                item.setToolTip("\n".join(filter(None, (coordinates, point.get("source")))))
                self.control_list.addItem(item)
                item.setSelected(point["id"] in selected)
        self.explorer_tabs.setTabText(self.explorer_tabs.indexOf(self.control_list), f"Control ({len(points)})")
        self.viewer.selected_controls = {point["id"] for point in points if point["id"] in selected}

    def _refresh_points(self):
        selected = {point.id for point in self._selected_points()}
        standards = standards_for(self.project)
        self.point_list.blockSignals(True)
        self.point_list.clear()
        for point in sorted(self.project.draft_shots, key=lambda point: point.point_number):
            code = standards.field_description(point)
            title = "    ".join(filter(None, (str(point.point_number), point.source_point_name, code)))
            item = QListWidgetItem(title)
            item.setData(DATA_ROLE, point.id)
            item.setToolTip("  ".join(f"{axis} {value:,.3f}" for axis, value in zip("ENZ", point.xyz)))
            self.point_list.addItem(item)
            if point.id in selected:
                item.setSelected(True)
        self.point_list.blockSignals(False)
        self.explorer_tabs.setTabText(self.explorer_tabs.indexOf(self.point_list), f"Points ({len(self.project.draft_shots)})")
        self._point_selection_changed()

    def _point_selection_changed(self):
        self.viewer.selected_shots = {point.id for point in self._selected_points()}
        self.viewer.update()
        self._refresh_properties()

    def _control_selection_changed(self):
        self.viewer.selected_controls = {point["id"] for point in self._selected_controls()}
        self.viewer.update()
        self._refresh_properties()

    def _selection_changed(self):
        selected = self._feature()
        self.viewer.selected = selected.id if selected else ""
        self.viewer.update()
        self._refresh_properties()

    def _picked_feature(self, token):
        if not token:
            self._active_linework_rows.clearSelection()
            return
        for page, rows in ((self.linework_page, self.feature_list),
                           (self.automated_linework_page, self.automated_feature_list)):
            for index in range(rows.count()):
                item = rows.item(index)
                if item.data(DATA_ROLE) == token:
                    self.explorer_tabs.setCurrentWidget(page)
                    rows.setCurrentItem(item, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                    return
        self._refresh_linework_list(token)
        self._selection_changed()

    def _refresh_properties(self, *_unused):
        if not hasattr(self, "properties"):
            return
        info = {}
        page = self.explorer_tabs.currentWidget()
        if page is self.site_tins.page:
            model, data, preview = self.site_tins.review_surface()
            if model:
                unit = dialogs.UNIT_SUFFIX[model.vertical_unit]
                info = {"Terrain TIN": model.name, "Vertices": f"{model.vertex_count:,}",
                        "Faces": f"{model.face_count:,}", "Contours": f"{model.contour_count:,}"}
                if model.edge_alignment_limit_m is not None:
                    shift = model.edge_alignment_actual_shift_m / UNITS[model.vertical_unit]
                    info.update({"Aligned edges": f"{model.edge_aligned_count:,}",
                                 "Maximum edge-swap Z change": f"{shift:.4g} {unit}"})
                self.tin_control_review.update_surface(model, data, available_controls(self.project), unit, preview=preview)
            else:
                self.tin_control_review.hide()
        else:
            self.tin_control_review.hide()
        if page in (self.linework_page, self.automated_linework_page):
            feature = self._feature()
            if feature:
                coords = np.asarray(feature.xyz)
                length = np.linalg.norm(np.diff(coords[:, :2], axis=0), axis=1).sum()
                dataset = next((dataset for dataset in self.project.datasets if dataset.id == feature.source), None)
                info.update(Feature=feature.kind, Review=feature.status, Vertices=len(coords),
                            **{"2D length": f"{length:,.3f} {getattr(self.viewer, 'unit', '')}"})
                if feature.draft_code:
                    settings = standards_for(self.project).code_for(feature.draft_code)
                    info.update(Code=f"{feature.draft_code} · {settings.name}", **{"CAD layer": settings.layer})
                else:
                    info.update(Confidence=f"{feature.confidence:.1%}", Algorithms=", ".join(feature.algorithms),
                                **{"CAD layer": self.project.rule_for(feature.kind).layer, "Locked": "Yes" if feature.locked else "No"})
                info["Source"] = dataset.name if dataset else feature.source or "Manual / imported"
        elif self.explorer_tabs.currentWidget() is self.point_list:
            selected = self._selected_points()
            if selected:
                point = selected[0]
                description = standards_for(self.project).field_description(point)
                info = {"Point number": point.point_number, "Field codes": description,
                        "Description": point.description, **{label: f"{value:,.6f}" for label, value in
                        zip(("Easting", "Northing", "Elevation"), point.xyz)}}
                if point.source_point_name:
                    info = {"Source point name": point.source_point_name, **info}
        elif self.explorer_tabs.currentWidget() is self.control_list:
            selected = self._selected_controls()
            if selected:
                point = selected[0]
                height = "Ellipsoid height" if point.get("height_reference") == "ellipsoid" else "Elevation"
                info = {"Point number": point["label"], "Code": point.get("feature_code", ""),
                        "Description": point.get("description", ""),
                        "Use": "Checkpoint" if point.get("use") == "holdout" else "Control",
                        "Source": point.get("source", ""),
                        **{label: f"{value:,.6f}" for label, value in zip(("Easting", "Northing", height), point["xyz"])}}
        elif page is not self.site_tins.page:
            dataset = self._dataset()
            if dataset:
                details = geo_io.crs_description(dataset.effective_crs)
                project_mode = dataset.coordinate_mode in {"project", "project_units"}
                unit_default = "Same as project" if project_mode else "Automatic from source"
                source_units = [UNIT_LABELS[unit] if dataset.coordinate_mode != "project" and unit in UNIT_LABELS and unit != "auto"
                                else unit_default for unit in (dataset.horizontal_unit, dataset.vertical_unit)]
                coordinates = {"project": "Same as project", "project_units": "Project CRS with source unit overrides"}
                info = {"Dataset": dataset.name, "Format": dataset.kind, "Role": "Primary" if self.project.primary is dataset else "Secondary",
                        "Status": "Missing source" if dataset.missing else "Ready", "Path": str(dataset.path),
                        "Coordinates": coordinates.get(dataset.coordinate_mode, "Embedded or assigned source CRS"),
                        "Detected CRS": dialogs.detected_crs_label(dataset),
                        "Effective source CRS": "Project frame" if project_mode else details.get("authority") or details.get("name"),
                        "Source XY units": source_units[0],
                        "XY scale": f"{dataset.horizontal_scale:g}", "Z scale": f"{dataset.vertical_scale:g}",
                        "Storage": "Managed copy" if dataset.storage == "copy" else "Source reference", "Filter": str(dataset.classification)}
                if dataset.kind != IMAGERY_KIND:
                    info["Source Z units"] = source_units[1]
                if capture_sensor := dataset.metadata.get("capture_sensor"):
                    info["Drone or sensor"] = capture_sensor
                stage = dataset.metadata.get("terrain_stage", {})
                if stage.get("kind") == "ground":
                    info["Filter"] = "CSF ground selection"
                    info["Virtual class"] = "7"
                if dataset.metadata.get("feature_count") is not None and stage:
                    info["Features"] = f"{dataset.metadata['feature_count']:,}"
                count = dataset.metadata.get("point_count")
                if count is not None:
                    info["Observations"] = f"{count:,}"
                bounds = dataset.metadata.get("bounds")
                if bounds:
                    low, high = np.asarray(bounds)
                    info.update({f"{axis} extent": f"{start:,.3f} to {end:,.3f}" for axis, start, end in zip("ENZ", low, high)})
        self.properties.setRowCount(len(info))
        for row, (key, detail) in enumerate(info.items()):
            self.properties.setItem(row, 0, QTableWidgetItem(str(key)))
            value = QTableWidgetItem(str(detail))
            value.setToolTip(str(detail))
            self.properties.setItem(row, 1, value)

    def _toggle_dataset(self, item, column):
        from terrain_source_layers import terrain_stage

        dataset = next((value for value in self.project.datasets if value.id == item.data(0, DATA_ROLE)), None)
        state = item.checkState(0)
        if column == 0 and dataset and dataset.visible != (state == Qt.CheckState.Checked):
            dataset.visible = state == Qt.CheckState.Checked
            model = dataset.metadata.get("double_grid_model")
            stage = terrain_stage(dataset)
            if model:
                member_ids = set()
                for member in self.project.datasets:
                    if member.metadata.get("double_grid_model", {}).get("id") == model["id"]:
                        member.visible = dataset.visible
                        member_ids.add(member.id)
                with QSignalBlocker(self.dataset_list):
                    for sibling in self.dataset_list.items():
                        if sibling.data(0, DATA_ROLE) in member_ids:
                            sibling.setCheckState(0, state)
                if dataset.visible:
                    self.select_survey_cloud([dataset.id])
                elif dataset.id in self.active_las_ids():
                    originals = self.double_grid_build_source_ids()
                    self.select_survey_cloud(originals)
            elif stage.get("kind") == "ground":
                members = [member for member in self.project.datasets if member is dataset or
                           (dataset.group and member.group == dataset.group and terrain_stage(member).get("kind") == "ground")]
                member_ids = {member.id for member in members}
                for member in members:
                    member.visible = dataset.visible
                with QSignalBlocker(self.dataset_list):
                    for sibling in self.dataset_list.items():
                        if sibling.data(0, DATA_ROLE) in member_ids:
                            sibling.setCheckState(0, state)
                if dataset.visible:
                    self.select_survey_cloud(list(member_ids))
                elif member_ids.intersection(self.active_las_ids()):
                    self.select_survey_cloud([terrain_stage(member)["source_id"] for member in members])
            elif stage and dataset.visible and dataset.id not in (self.viewer.clouds | self.viewer.references):
                self._preview_terrain_stage(dataset)
            self._refresh_scene()
            self.cloud_detail.refresh_overviews()
            self._changed()

    def _dataset_menu(self, point):
        from terrain_source_layers import terrain_stage

        index = self.dataset_list.indexAt(point)
        if not index.data(DATA_ROLE):
            return
        selection = self.dataset_list.selectionModel()
        change = QItemSelectionModel.SelectionFlag
        selection.setCurrentIndex(index, change.NoUpdate if selection.isSelected(index) else change.ClearAndSelect)
        datasets = self._selected_datasets()
        if not datasets:
            return
        menu = QMenu(self)
        if len(datasets) == 1:
            menu.addAction("Zoom to extent", self.zoom_source)
            if terrain_stage(datasets[0]):
                menu.addAction("Export terrain layer…", self.export_selected_terrain_stage)
            else:
                for text, handler in (("Properties…", self.edit_dataset), ("Set as primary", self.set_primary),
                                      ("Reload or locate source…", self.reload_dataset)):
                    menu.addAction(text, handler)
        label = "Remove from project…" if len(datasets) == 1 else f"Remove {len(datasets)} selected sources…"
        menu.addAction(label, self.remove_dataset)
        menu.exec(self.dataset_list.viewport().mapToGlobal(point))

    def _selected_datasets(self):
        keys = {index.data(DATA_ROLE) for index in self.dataset_list.selectionModel().selectedIndexes()}
        return [dataset for dataset in self.project.datasets if dataset.id in keys]

    def export_selected_terrain_stage(self):
        from terrain_source_layers import (export_terrain_stage, linked_terrain_stage, terrain_stage,
                                           terrain_stage_export_filters)

        dataset = self._dataset()
        if dataset is None or dataset.missing or not terrain_stage(dataset) or self.thread is not None:
            return
        dataset = linked_terrain_stage(self.project, dataset)
        filters = terrain_stage_export_filters(dataset)
        path, selected = QFileDialog.getSaveFileName(self, "Export terrain layer",
                                                     str(Path(self._project_folder()) / dataset.name), filters)
        if not path:
            return
        path = Path(path)
        suffix = selected.partition("*.")[2].split(")", 1)[0]
        if suffix and not path.suffix:
            path = path.with_suffix(f".{suffix}")
        owns = {Path(value).resolve() for item in self.project.datasets
                for value in (item.path, item.original_path, terrain_stage(item).get("mask_path")) if value}
        if path.resolve() in owns:
            self.on_error("Choose a separate export file to preserve the project sources.")
            return
        frame = CoordinateFrame(self.project, self.project.primary or dataset)

        def commit(count):
            message = f"Exported {count:,} terrain layer records to {path.name}"
            self.status.setText(message)
            self.log(message)

        self.start_terrain_build("Exporting terrain layer", lambda progress, cancelled, resources:
                                 export_terrain_stage(dataset, path, frame, progress, cancelled, resources=resources), commit)

    def _preview_terrain_stage(self, dataset):
        from terrain_source_layers import linked_terrain_stage, terrain_stage, terrain_stage_preview

        project = self.project
        dataset = linked_terrain_stage(project, dataset)
        frame = CoordinateFrame(project, project.primary or dataset)

        def prepare(_progress, cancelled):
            if cancelled():
                raise ExtractionCancelled()
            return terrain_stage_preview(dataset, frame)

        def commit(preview):
            if terrain_stage(dataset)["kind"] == "points":
                self.viewer.clouds[dataset.id] = (preview, "#7da5d7")
            else:
                self.viewer.references[dataset.id] = preview
            self._refresh_scene()

        self._start("Preparing terrain layer", prepare, commit, modal_errors=False)

    def refresh_linked_terrain_contours(self, model, contours=None):
        from terrain_source_layers import linked_terrain_stage, terrain_stage, terrain_stage_preview

        layers = [layer for layer in self.project.datasets if layer.visible
                  and terrain_stage(layer).get("tin_id") == model.id]
        if not layers:
            return
        if contours is None:
            source = linked_terrain_stage(self.project, layers[0])
            contours = terrain_stage_preview(source, CoordinateFrame(self.project))
        for layer in layers:
            self.viewer.references[layer.id] = contours
        self._refresh_scene()

    def _feature_menu(self, point, rows):
        if (item := rows.itemAt(point)) is not None and not item.isSelected():
            rows.setCurrentItem(item)
        selected = self._selected()
        if not selected:
            return
        menu = QMenu(self)
        menu.addAction("Zoom to linework", self.zoom_lines)
        if len(selected) == 1:
            self.cad_edit.add_feature_actions(menu, selected[0])
            index = self.site_tins.breakline_index(selected[0].id)
            if index is not None:
                menu.addAction("Raise or lower this TIN breakline…",
                               lambda: self.site_tins._adjust_elevations(index))
            menu.addSeparator()
        if any(feature.draft_shot_ids for feature in selected):
            if len(selected) == 1:
                menu.addAction("Move vertex", self.edit_feature_vertices)
        else:
            for label, handler in (("Reclassify…", self.reclassify), ("Edit vertices…", self.edit_feature_vertices),
                                   ("Split at vertex…", self.split_feature), ("Join selected", self.join_features),
                                   ("Reverse vertices", self.reverse_feature)):
                menu.addAction(label, handler)
        for label, handler in (("Toggle lock", self.toggle_lock), ("Elevation profile…", self.show_profile),
                               ("Delete feature", self.delete_features)):
            menu.addAction(label, handler)
        menu.exec(rows.viewport().mapToGlobal(point))

    def _point_menu(self, point):
        if (item := self.point_list.itemAt(point)) is not None and not item.isSelected():
            self.point_list.setCurrentItem(item)
        selected = self._selected_points()
        menu = QMenu(self)
        menu.addAction("Import coded points…", self.georeference.import_coded_points)
        menu.addAction("Set next point number…", self.set_point_number_range)
        menu.addAction("Repair figure point order", self.repair_figure_point_order)
        self.add_point_context_actions(menu, selected)
        menu.exec(self.point_list.mapToGlobal(point))

    def _control_menu(self, point):
        if (item := self.control_list.itemAt(point)) is not None and not item.isSelected():
            self.control_list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        menu = QMenu(self)
        menu.addAction("Import control points…", self.georeference.import_controls)
        if self.control_list.selectedItems():
            menu.addAction("Zoom to control", self.zoom_controls)
        menu.exec(self.control_list.mapToGlobal(point))

    def add_point_context_actions(self, menu, selected):
        from survey_point_editor import line_assignments

        if selected:
            menu.addAction("Zoom to points", lambda: self.viewer.fit_xyz([item.xyz for item in selected]))
            if len(selected) == 1:
                point = selected[0]
                parent = menu.parentWidget()
                menu.addAction(f"Edit point {point.point_number}…", lambda: self.edit_draft_point(point, parent=parent))
                adjust = menu.addAction("Adjust point in TOPO LAS…", lambda: self.adjust_draft_point(point))
                adjust.setEnabled(self.drafting._cloud() is not None)
                standards = standards_for(self.project)
                if line_assignments(point, standards):
                    menu.addAction("Start line here…", lambda: self.set_point_line_control("B", point, parent=parent))
                    menu.addAction("Continue line here…", lambda: self.set_point_line_control("C", point, parent=parent))
                    menu.addAction("End line here…", lambda: self.set_point_line_control("E", point, parent=parent))
                if line_assignments(point, standards, ending_only=True):
                    menu.addAction("Reopen figure here…", lambda: self.set_point_line_control("reopen", point, parent=parent))
            menu.addAction("Use as survey control", lambda: self._mark_controls(True, selected))
            menu.addAction("Remove manual survey control flag", lambda: self._mark_controls(False, selected))
            menu.addSeparator()
            menu.addAction("Delete points…", lambda: self.delete_draft_points(selected))

    def set_point_number_range(self):
        from survey_numbering import MAX_POINT_NUMBER, next_point_number, set_next_point_number

        if self.thread is not None or self._saving:
            return
        if self.drafting.command is not None and self.drafting.command.start is not None:
            self.status.setText("Finish the current polyline before starting a numbering sequence.")
            return
        try:
            suggested = next_point_number(self.project)
        except ValueError:
            suggested = 1
        number, ok = QInputDialog.getInt(self, "Start a point numbering sequence", "Next point number", suggested,
                                         1, MAX_POINT_NUMBER)
        if not ok:
            return
        try:
            set_next_point_number(self.project, number)
        except ValueError as error:
            self.on_error(str(error), "Point numbering")
            return
        self.project.add_history("Set next survey point number", first_number=number)
        self._changed()
        self.drafting.refresh_point_number()
        self.status.setText(f"Next survey point {number}.")

    def repair_figure_point_order(self):
        from survey_number_review import review_figure_numbers

        if self.thread is not None or self._saving or self.drafting.command is not None:
            return
        try:
            result = review_figure_numbers(self, self.project, for_export=False)
        except ValueError as error:
            self.on_error(str(error), "Repair figure point order")
            return
        if result is None:
            return
        count = self._apply_figure_number_repair(result)
        if count:
            self.status.setText(f"Updated {count:,} survey point numbers. Save to keep the repair.")
        else:
            self.status.setText("Survey point numbers are unique and in figure order.")

    def _apply_figure_number_repair(self, result, *, export_path=None):
        from survey_numbering import preserve_point_sequence

        shots, features, changes = result
        if not changes:
            return 0
        preserve_point_sequence(self.project)
        self._remember()
        self.project.draft_shots, self.project.features = shots, features
        details = {"changes": [{"point_id": item.shot_id, "from": item.before, "to": item.after} for item in changes]}
        if export_path is not None:
            details.update(source="PNEZD export", path=str(export_path))
        self.project.add_history("Repair figure point order", **details)
        self._refresh_features()
        self.georeference.refresh_targets()
        self.drafting.refresh_point_number()
        self._changed()
        return len(changes)

    def edit_draft_point(self, point=None, *, parent=None):
        from survey_point_edits import connected_figure_point_count
        from survey_point_editor import SurveyPointEditor

        selected = [point] if point is not None else self._selected_points()
        if len(selected) != 1 or self.thread is not None or self._saving:
            return
        point = selected[0]
        used = (item.point_number for item in self.project.draft_shots if item.id != point.id)
        frame = CoordinateFrame(self.project)
        editor = SurveyPointEditor(point, standards_for(self.project), used_numbers=used,
                                   units=(dialogs.UNIT_SUFFIX[frame.horizontal_unit], dialogs.UNIT_SUFFIX[frame.vertical_unit]),
                                   figure_point_count=lambda code: connected_figure_point_count(self.project, point.id, code),
                                   can_reposition=self.drafting._cloud() is not None, parent=parent if parent is not None else self)
        if editor.exec() != QDialog.DialogCode.Accepted:
            return
        if editor.delete_selected:
            self.delete_draft_points(selected)
        elif editor.reposition_requested:
            self.adjust_draft_point(editor.result_shot, code_change=editor.code_change)
        elif editor.result_shot is not None and (editor.result_shot != point or editor.code_change is not None):
            self._apply_point_edits(replacements=[editor.result_shot], code_change=editor.code_change)

    def adjust_draft_point(self, point, *, code_change=None):
        if self.thread is not None or self._saving:
            return
        if self.drafting._cloud() is None:
            self.edit_draft_point(point)
            return
        self.drafting.start_point_adjustment(point, code_change=code_change)

    def set_point_line_control(self, role, point=None, *, parent=None):
        from survey_point_editor import line_assignments, set_figure_lifecycle

        selected = [point] if point is not None else self._selected_points()
        if len(selected) != 1 or self.thread is not None or self._saving:
            return
        point = selected[0]
        standards = standards_for(self.project)
        figures = [entry.code for entry in line_assignments(point, standards, ending_only=role == "reopen")]
        if not figures:
            return
        code = figures[0]
        if len(figures) > 1:
            code, ok = QInputDialog.getItem(parent if parent is not None else self,
                                          "Choose line code", "Figure on this point", figures, 0, False)
            if not ok:
                return
        try:
            updated = set_figure_lifecycle(point, standards, code, role)
        except ValueError as error:
            self.on_error(str(error), "Point linework")
            return
        if updated != point and self._apply_point_edits(replacements=[updated]) and role == "reopen":
            from topo_standards import active_figure_codes

            if code in active_figure_codes(self.project.draft_shots, standards):
                self.status.setText(f"Reopened {code}. Select it under Continue open figure to add another point.")
            else:
                self.status.setText(f"Removed End/Close from {code} at point {point.point_number}. The figure is still closed.")

    def delete_draft_points(self, selected):
        if not selected or self.thread is not None or self._saving:
            return
        names = ", ".join(str(item.point_number) for item in selected[:8])
        if len(selected) > 8:
            names += f" and {len(selected) - 8} more"
        if QMessageBox.question(self, "Delete recorded points?", f"Delete points {names} and update their connected linework?") == QMessageBox.StandardButton.Yes:
            self._apply_point_edits(deleted=[item.id for item in selected])

    def _apply_point_edits(self, *, replacements=(), deleted=(), code_change=None, position_capture=None):
        from survey_numbering import preserve_point_sequence
        from survey_point_edits import plan_point_edits, point_number_changes

        replacements, deleted = tuple(replacements), tuple(deleted)
        try:
            shots, features, rebuilt = plan_point_edits(self.project, replacements=replacements, deleted=deleted,
                                                        code_change=code_change)
        except ValueError as error:
            self.on_error(str(error), "Edit recorded points")
            return False
        original = self.project.draft_shots
        changes = point_number_changes(original, shots)
        if position_capture is not None:
            shot_id, placement = position_capture
            captured = next(shot for shot in shots if shot.id == shot_id)
            self.drafting._capture_shot(captured, standards_for(self.project), placement)
        details = {"updated": [point.point_number for point in replacements], "deleted": list(deleted)}
        if code_change is not None:
            before = {shot.id: shot.feature_assignments for shot in original}
            details.update(code_change=asdict(code_change),
                           updated=[shot.point_number for shot in shots if shot.feature_assignments != before[shot.id]])
        preserve_point_sequence(self.project)
        self._remember()
        self.project.draft_shots, self.project.features = shots, features
        self.drafting._install_drafts(rebuilt)
        self.project.add_history("Edit recorded points", **details,
                                 renumbered=[{"from": before, "to": after} for before, after in changes.items() if after is not None])
        self._refresh_features()
        self.georeference.refresh_targets()
        if changes:
            self.drafting.refresh_point_number()
        self._changed()
        return True

    def _mark_controls(self, enabled, points=None):
        points = self._selected_points() if points is None else points
        if not points or self.thread is not None or self._saving:
            return
        self._remember()
        for point in points:
            point.use_as_control = enabled
        self.project.add_history("Set draft control flag", points=[point.point_number for point in points], enabled=enabled)
        self._changed()
        self._refresh_scene()
        self.georeference.refresh_targets()

    def _leave_project(self):
        if self.thread is not None or self._saving or (self._wizard and self._wizard.importing):
            return False
        if not self.dirty:
            return True
        buttons = QMessageBox.StandardButton
        result = QMessageBox.question(self, "Save project changes?", "Project changes will be lost if you discard them. Files you already exported stay where you saved them.",
                                      buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save)
        return result == buttons.Discard or (result == buttons.Save and self.save_project())

    def _replace_project(self, project):
        self._review_baseline = None
        self.feature_learning.reset_view()
        self.cad_edit.cancel()
        self.georeference.close()
        if self.drafting.workspace is not None:
            self.drafting.workspace.close()
        self.site_tins.brush.reset()
        self.site_tins.drainage_review.reset()
        self.site_tins.map_editor.toggle.setChecked(False)
        self._discard_workspace()
        self.project, self.dirty = project, False
        automated_only = project.features and all(is_automated(project, feature) for feature in project.features)
        self._active_linework_rows = self.automated_feature_list if automated_only else self.feature_list
        if self.explorer_tabs.currentWidget() in (self.linework_page, self.automated_linework_page):
            page = self.automated_linework_page if automated_only else self.linework_page
            self.explorer_tabs.setCurrentWidget(page)
        self._deferred_cloud_preview = False
        self.models = self.guide = self._sketch = None
        self.viewer.clear_orbit_pivot(notify=False)
        self.viewer.pick_mode = False
        self.viewer.clouds.clear()
        self.viewer.cloud_channels.clear()
        self.cloud_detail.set_sources({})
        self.cloud_ram.clear()
        self.viewer.source_extents.clear()
        self.viewer.images.clear()
        self.viewer.references.clear()
        self.extra_view.clear()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.drafting.load_project()
        self._refresh_all()
        self.feature_learning.refresh()
        self._restore_guide()
        if project.datasets:
            self._refresh_preview()

    def new_project(self):
        if not self._leave_project():
            return
        project = self._new_project()
        project.settings["project_crs"] = "local"
        result = dialogs.project_settings(self, project, creating=True, preferences=self.prefs)
        if result is None:
            return
        project.name = result.pop("name").strip() or "Untitled"
        project.settings.update(result)
        frame = CoordinateFrame(project)
        project.settings.update(horizontal_unit=frame.horizontal_unit, vertical_unit=frame.vertical_unit)
        project.add_history("Set up project", name=project.name, coordinates=self._coordinate_log(project))
        self._replace_project(project)
        self._changed()
        if not self.save_project():
            self.status.setText("Unsaved project · Import and process using temporary storage")

    def open_project(self, path=None):
        if not self._leave_project():
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", self._project_folder(), OPEN_PROJECT_FILTER)
        if not path:
            return
        try:
            self._replace_project(Project.load(path))
            self.log(f"Opened project {self.project.name}")
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.on_error(str(error))

    def _temporary_workspace(self):
        if self._working_folder is None:
            self._working_folder = TemporaryDirectory(prefix="wylas-session-", dir=self._cache())
        return Path(self._working_folder.name)

    def _source_workspace(self):
        if self.project.path is not None:
            return self.project
        return replace(self.project, path=self._temporary_workspace() / f"Session{PROJECT_SUFFIX}")

    def _discard_workspace(self):
        if self._wizard is not None:
            self._wizard.close()
        for dataset, store in self._pending_copies.values():
            try:
                remove_managed_import(dataset, store)
            except (OSError, ValueError) as error:
                self.log(f"Could not remove a provisional source copy · {error}")
        self._pending_copies.clear()
        self._clean_temp()

    def _clean_temp(self):
        if self._working_folder is not None:
            try:
                self._working_folder.cleanup()
            except OSError as error:
                self.log(f"Could not remove temporary project files · {error}")
            self._working_folder = None

    @staticmethod
    def _coordinate_log(project):
        return {key: project.settings.get(key) for key in ("project_crs", "horizontal_unit", "vertical_unit",
                                                             "output_crs", "output_horizontal_unit", "output_vertical_unit",
                                                             "output_space", "grid_ground")}

    def save_project(self):
        if self.thread is not None or self._saving:
            return False
        path = self.project.path
        if not path or (path.suffix.lower() == LEGACY_PROJECT_SUFFIX and path.with_suffix(PROJECT_SUFFIX).exists()):
            selected, _ = QFileDialog.getSaveFileName(self, "Save project or cancel to keep working temporarily",
                                                       str(Path(self._project_folder()) / self.project.name), PROJECT_FILTER)
            if not selected:
                return False
            path = Path(selected)
            if path.suffix.lower() != PROJECT_SUFFIX:
                path = path.with_suffix(PROJECT_SUFFIX)
                if path.exists() and QMessageBox.question(self, "Replace project file?", f"Replace {path.name}?") != QMessageBox.StandardButton.Yes:
                    return False
        return self._save_to(path)

    def _save_to(self, path):
        from terrain_source_layers import terrain_stage

        if self.thread is not None or self._saving:
            return False
        path = Path(path).resolve().with_suffix(PROJECT_SUFFIX)
        if self.site_tins.sync_before_save(path):
            return False
        target = Project(path=path)
        snapshot = deepcopy(self.project)
        moves = [(index, dataset, self._pending_copies[dataset.id][1]) for index, dataset in enumerate(snapshot.datasets)
                 if dataset.id in self._pending_copies and self._pending_copies[dataset.id][1].path.with_suffix(PROJECT_SUFFIX) != path]
        copies = []
        progress = None
        learning_target = None
        self._saving = True
        self._refresh_history_actions()
        self.cloud_detail.set_work_paused("project save", True)
        try:
            if moves:
                progress = QProgressDialog("Preparing project source files…", "Cancel", 0, 100, self)
                progress.setWindowModality(Qt.WindowModality.ApplicationModal)
                progress.setMinimumDuration(500)
                progress.setAutoClose(False)
                progress.setValue(0)

            for position, (index, dataset, origin) in enumerate(moves):
                def update(fraction, stage, step=position):
                    progress.setLabelText(stage)
                    progress.setValue(round(100 * (step + fraction) / len(moves)))
                    QApplication.processEvents()

                moved = relocate_managed_import(dataset, origin, target, report=update, cancelled=progress.wasCanceled)
                snapshot.datasets[index] = moved
                copies.append(moved)
            learning_target = self.feature_learning.prepare_save(snapshot)
            snapshot.add_history("Save project", filename=path.name, coordinates=self._coordinate_log(snapshot))
            snapshot.save(path)
        except (OSError, ValueError, TypeError) as error:
            for item in copies:
                try:
                    remove_managed_import(item, target)
                except (OSError, ValueError) as cleanup_error:
                    self.log(str(cleanup_error))
            if isinstance(error, ImportCancelled):
                self.status.setText("Save cancelled · Unsaved work is still available")
            else:
                self.on_error(str(error))
            return False
        finally:
            if progress is not None:
                progress.close()
            self._saving = False
            self._refresh_history_actions()
            self.cloud_detail.set_work_paused("project save", False)

        previous = {dataset.id: dataset for dataset in self.project.datasets}
        self.project = snapshot
        rebind = [item for item in snapshot.datasets if terrain_stage(item).get("kind") == "ground"
                  and (previous[item.id].path != item.path or terrain_stage(previous[item.id]) != terrain_stage(item))]
        if copies or rebind:
            sources = self.cloud_detail.sources.copy()
            for item in (*copies, *rebind):
                if item.id in sources:
                    frame = CoordinateFrame(snapshot, snapshot.primary or item)
                    sources[item.id] = TopoSource(replace(item, classification="all"), frame, ram_cache=self.cloud_ram)
            self.cloud_detail.set_sources(sources)
        saved_paths = {dataset.path for dataset in snapshot.datasets}
        for item, origin in self._pending_copies.values():
            if item.path not in saved_paths:
                try:
                    remove_managed_import(item, origin)
                except (OSError, ValueError) as error:
                    self.log(f"Could not remove temporary source copy · {error}")
        self._pending_copies.clear()
        self._clean_temp()
        self.dirty = False
        self._refresh_datasets()
        self._refresh_title()
        self.log(f"Saved {path.name}")
        self.feature_learning.saved(snapshot, learning_target)
        return True

    def _project_folder(self):
        return str(self.project.path.parent) if self.project.path else self.prefs.value("projectFolder", str(Path.home() / "Documents"))

    def dragEnterEvent(self, event):
        if self.thread is None and event.mimeData().hasUrls() and all(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if len(paths) == 1 and paths[0].suffix.lower() in PROJECT_EXTENSIONS:
            self.open_project(paths[0])
        elif paths:
            drafting_tab = self.ribbon.tabText(self.ribbon.currentIndex()) == "CAD"
            self.import_paths(paths, imagery=drafting_tab or self.drafting.planar)
        event.acceptProposedAction()

    def import_files(self):
        if self.thread is not None:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Import survey data", self._project_folder(), INPUT_FILTER)
        if paths:
            self.import_paths(paths)

    def import_imagery(self):
        if self.thread is not None or self.drafting.command:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Import georeferenced or plan imagery", self._project_folder(),
                                                IMAGERY_FILTER)
        if paths:
            self.import_paths(paths, imagery=True)

    def import_paths(self, paths, finished=None, *, configure=True, imagery=False):
        finished = finished or (lambda: None)
        if self.thread is not None or self._saving:
            self.status.setText("Wait for the current operation or cancel it.")
            finished()
            return
        dataset_paths = []
        for path in dict.fromkeys(Path(path).resolve() for path in paths):
            suffix = path.suffix.casefold()
            point_kind = survey_point_file_kind(path) if suffix in {".csv", ".txt", ".xyz", ".pnezd"} else None
            if point_kind or suffix == ".pnezd":
                self.georeference.import_points(path, as_control=point_kind == "ellipsoid", configure=configure)
            else:
                dataset_paths.append(path)
        existing = {item.path for item in self.project.datasets if not item.missing}
        existing.update(Path(item.original_path).resolve() for item in self.project.datasets if item.original_path and not item.missing)
        existing.update(Path(item.metadata["decoded_ecw"]).resolve() for item in self.project.datasets
                        if item.metadata.get("decoded_ecw") and not item.missing)
        candidates = [path for path in dataset_paths if path not in existing]
        if not candidates:
            finished()
            return
        try:
            store = self._source_workspace()
        except OSError as error:
            self.on_error(str(error))
            finished()
            return
        parent = self._wizard if self._wizard and self._wizard.isVisible() else self

        def task(progress, cancelled):
            outputs, errors = [], []
            try:
                for index, path in enumerate(candidates):
                    if cancelled():
                        raise ImportCancelled()
                    try:
                        def report(fraction, stage, step=index):
                            progress((step + fraction) / len(candidates), stage)

                        if path.suffix.lower() in IMAGERY_SUFFIXES:
                            prepare = prepare_imagery if imagery or path.suffix.lower() == ".ecw" else prepare_survey_tiff
                            outputs.append(prepare(path, store, report=report, cancelled=cancelled))
                        else:
                            outputs.append(prepare_import(path, store, storage="copy", report=report, cancelled=cancelled))
                    except ImportCancelled:
                        raise
                    except (ValueError, OSError) as error:
                        errors.append(f"{path.name} · {error}")
            except Exception:
                for item in outputs:
                    discard_import(item, store)
                raise
            return outputs, errors

        def commit(result):
            datasets, errors = result
            accepted = []
            for dataset in datasets:
                try:
                    if configure:
                        values = dialogs.source_settings(parent, dataset, self.project, importing=True, preferences=self.prefs,
                                                         validate=lambda item: validate_import(item, self.project))
                        if values is None:
                            continue
                        for key, value in values.items():
                            setattr(dataset, key, value)
                    validate_import(dataset, self.project)
                    imported = commit_import(dataset, replace(self.project, path=store.path))
                    accepted.append(imported)
                    self._pending_copies[imported.id] = (imported, store)
                except (OSError, ValueError) as error:
                    errors.append(f"{dataset.name} · {error}")
                finally:
                    discard_import(dataset, store)
            for error in errors:
                self.log(error)
            if not accepted:
                if errors:
                    self.on_error("No datasets could be imported.\n\n" + "\n".join(errors))
                finished()
                return
            fit = is_initial_survey_import(self.project)
            previous = self.project.primary
            had_cloud = any(item.kind in CLOUD_KINDS and not item.missing for item in self.project.datasets)
            had_imagery = any(item.kind == IMAGERY_KIND and not item.missing for item in self.project.datasets)
            for kinds, label in ((CLOUD_KINDS, "point-cloud"), ({IMAGERY_KIND}, "imagery")):
                tiles = [item for item in accepted if item.kind in kinds]
                if len(tiles) > 1:
                    name, keep = QInputDialog.getText(parent, "Group imported tiles",
                        f"Enter a name to combine these {len(tiles)} {label} tiles. Leave blank for separate targets.")
                    if keep and name.strip():
                        for tile in tiles:
                            tile.group = name.strip()
            las = next((item for item in accepted if item.kind in CLOUD_KINDS), None)
            image = next((item for item in reversed(accepted) if item.kind == IMAGERY_KIND), None)
            _, current_image = self.render_targets.selection()
            if image and current_image:
                self.project.settings.setdefault(IMAGERY_TARGET_SETTING, current_image)
            if self.project.settings.get("pix4d_photos"):
                from pix4d_verification import preserve_photo_references

                preserve_photo_references(self.project)
            self.project.datasets.extend(accepted)
            for item in accepted:
                if item.geoid:
                    self.project.settings["survey_geoid_model"] = item.geoid["model"]
            primary = next((item for item in accepted if is_point_source(item)), None)
            if primary and (previous is None or previous.missing or previous.role != "primary"):
                self.project.set_primary(primary.id)
            self.project.add_history("Import", sources=[self._source_log(item) for item in accepted], errors=errors)
            self.explorer_tabs.setCurrentIndex(0)
            self._refresh_datasets(accepted[0].id)
            self.render_targets.set_selection(cloud_ids=las.id if las and not had_cloud else None,
                                              imagery_ids=image.id if image and not had_imagery else None)
            if fit and image:
                self.drafting.mode_2d()
            for item in accepted:
                if item.kind == IMAGERY_KIND and item.metadata.get("pixel_grid"):
                    self.log(f"{item.name} uses image pixel coordinates. No georeference was found.")
            self._changed()
            self._refresh_preview(fit=fit, finished=finished)

        if not self._start("Copying survey datasets", task, commit, on_stop=finished):
            finished()

    def open_pix4d_photos(self):
        from pix4d_workflow import open_flight_verification

        open_flight_verification(self)

    def export_adjusted_imagery(self):
        from draft_imagery import write_adjusted_imagery

        if self.thread is not None:
            return
        choices = [item for item in self.project.datasets if item.kind == IMAGERY_KIND and item.registrations and not item.missing]
        if not choices:
            self.status.setText("No adjusted imagery is available. Select a TIFF target when applying an adjustment.")
            return
        names = [f"{index + 1}. {item.name}" for index, item in enumerate(choices)]
        selected, ok = QInputDialog.getItem(self, "Export adjusted TIFF", "Adjusted image tile", names, 0, False)
        if not ok:
            return
        item = choices[names.index(selected)]
        path, _ = QFileDialog.getSaveFileName(self, "Export adjusted TIFF", item.name + "-adjusted.tif", "GeoTIFF (*.tif)")
        if path:
            target = Path(path).with_suffix(".tif")
            if target.resolve() == item.path:
                self.on_error("Choose a different file from the imported TIFF.")
                return
            project = deepcopy(self.project)
            self._start("Writing adjusted TIFF", lambda _progress, cancelled: write_adjusted_imagery(target, item, project,
                                                                                                    cancelled=cancelled),
                        lambda _result: self.status.setText(f"Exported {target.name}."))

    @staticmethod
    def _source_log(dataset):
        return dict(id=dataset.id, name=dataset.name, source=str(dataset.metadata.get("decoded_ecw") or dataset.original_path or dataset.path),
                    coordinate_mode=dataset.coordinate_mode, detected_crs=dataset.embedded_crs, assigned_crs=dataset.crs,
                    horizontal_unit=dataset.horizontal_unit, vertical_unit=dataset.vertical_unit,
                    horizontal_scale=dataset.horizontal_scale, vertical_scale=dataset.vertical_scale, storage=dataset.storage,
                    geoid=dataset.geoid, group=dataset.group, capture_sensor=dataset.metadata.get("capture_sensor", ""))

    def _refresh_preview(self, fit=True, finished=None):
        from terrain_source_layers import linked_terrain_stage, terrain_stage, terrain_stage_preview

        project = deepcopy(self.project)
        if not project.datasets:
            if finished is not None:
                finished()
            return

        ortho_only = self.drafting.ortho_drawing
        budget = self.point_budget
        visible_las = set(self.active_las_ids())
        limits = allocate_point_budget({dataset.id: min(OVERVIEW_PER_SOURCE, int(dataset.metadata.get("point_count") or budget))
                                        for dataset in project.datasets if dataset.visible and not dataset.missing and
                                        is_point_source(dataset) and (dataset.kind not in {"LAS", "LAZ"} or dataset.id in visible_las)},
                                       min(budget, OVERVIEW_LIMIT))

        def task(progress, cancelled):
            clouds, channels, refs, images, extents, sources, warnings = {}, {}, {}, {}, {}, {}, []
            for index, dataset in enumerate(project.datasets):
                if cancelled():
                    raise ExtractionCancelled()
                if dataset.kind == "Roadway guide":
                    continue
                if ortho_only and is_point_source(dataset):
                    continue
                if dataset.missing:
                    warnings.append(f"Locate missing source from the Data tab · {dataset.name}")
                    continue
                progress(index / len(project.datasets), f"Preparing viewport for {dataset.name}")
                try:
                    if dataset.kind == IMAGERY_KIND:
                        images[dataset.id] = read_image_preview(dataset, project)
                    else:
                        extent = _dataset_extent(project, dataset)
                        if extent is not None:
                            extents[dataset.id] = extent
                        frame = CoordinateFrame(project, project.primary or dataset)
                        if dataset.kind in {"LAS", "LAZ"}:
                            source = TopoSource(replace(dataset, classification="all"), frame, ram_cache=self.cloud_ram)
                            limit = limits.get(dataset.id, 0)
                            points, attributes = (source.overview_with_channels(cancelled, limit=limit)
                                                  if limit else (np.empty((0, 3)), {}))
                            clouds[dataset.id] = (points, None if project.primary is dataset else "#7da5d7")
                            channels[dataset.id] = attributes
                            sources[dataset.id] = source
                        elif stage := terrain_stage(dataset):
                            if dataset.visible:
                                preview = terrain_stage_preview(linked_terrain_stage(project, dataset), frame)
                                if stage["kind"] == "points":
                                    clouds[dataset.id] = (preview, "#7da5d7")
                                else:
                                    refs[dataset.id] = preview
                        elif is_point_source(dataset):
                            points = preview_observations(project, dataset, cancelled, limit=100_000)
                            clouds[dataset.id] = (points, None if project.primary is dataset else "#7da5d7")
                        else:
                            refs[dataset.id] = [frame.to_project(line, dataset) for line in read_vectors(dataset, max_features=1500)]
                except ExtractionCancelled:
                    raise
                except Exception as error:
                    warnings.append(f"{dataset.name} · {error}")
            if cancelled():
                raise ExtractionCancelled()
            return clouds, channels, refs, images, extents, sources, warnings

        def commit(result):
            clouds, channels, refs, images, extents, sources, warnings = result
            items = {dataset.id for dataset in project.datasets}
            if not ortho_only:
                self.viewer.clouds = {**{k: v for k, v in self.viewer.clouds.items() if k not in items}, **clouds}
                self.viewer.cloud_channels = channels
                self.viewer.source_extents = extents
                self.cloud_detail.set_sources(sources)
                self.viewer.preview_active = bool(clouds)
            self._deferred_cloud_preview = ortho_only
            self.viewer.references = {**{k: v for k, v in self.viewer.references.items() if k not in items}, **refs}
            self.viewer.images = {k: v for k, v in self.viewer.images.items() if k not in items}
            for key, preview in images.items():
                rgba = preview.rgba
                height, width = rgba.shape[:2]
                image = QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
                self.viewer.images[key] = (image, preview.corners)
            for warning in warnings:
                self.log(warning)
            self._refresh_scene()
            if fit:
                self.viewer.fit()
            self.cloud_detail.refresh_overviews()
            if finished is not None:
                finished()

        if not self._start("Preparing survey viewport", task, commit, modal_errors=False, on_stop=finished) and finished is not None:
            finished()

    def edit_dataset(self):
        dataset = self._dataset()
        if dataset is not None and self.thread is None and not dataset.metadata.get("terrain_stage"):
            if result := dialogs.source_settings(self, dataset, self.project, preferences=self.prefs,
                                                 validate=lambda item: validate_import(item, self.project)):
                coordinate_keys = ("coordinate_mode", "crs", "horizontal_unit", "vertical_unit", "space",
                                   "horizontal_scale", "vertical_scale", "geoid")
                changed_frame = any(key in result and getattr(dataset, key) != result[key] for key in coordinate_keys)
                if changed_frame and dataset.registrations:
                    self.on_error("The accepted control adjustment uses this source coordinate interpretation. Import the original as a separate source to use a different interpretation.")
                    return
                active = self.drafting.cloud_source
                if (changed_frame and self.drafting.workspace is not None
                        and (dataset is self.project.primary or (active and dataset.id in self.drafting.current_source_ids))):
                    self.drafting.workspace.close()
                for key, value in result.items():
                    setattr(dataset, key, value)
                self.project.add_history("Dataset properties", source=dataset.id, settings=result)
                self._refresh_datasets(dataset.id)
                self._changed()
                if dataset.kind == "Roadway guide":
                    self._restore_guide()
                self._refresh_preview()

    def set_primary(self):
        dataset = self._dataset()
        if dataset and self.thread is None:
            if self.project.features and self.project.primary is not dataset and not self.project.settings.get("project_crs"):
                self.on_error("Assign the project CRS before changing the primary dataset in a project with stored breaklines.")
                return
            try:
                self.project.set_primary(dataset.id)
                self._refresh_datasets(dataset.id)
                self._changed()
                self._refresh_preview()
            except ValueError as error:
                self.on_error(str(error))

    def reload_dataset(self):
        dataset = self._dataset()
        if dataset is None or self.thread is not None or dataset.metadata.get("terrain_stage"):
            return
        path = dataset.path
        if dataset.missing:
            filters = IMAGERY_FILTER if dataset.kind == IMAGERY_KIND else INPUT_FILTER
            path, _ = QFileDialog.getOpenFileName(self, f"Locate {dataset.path.name}", self._project_folder(), filters)
        if not path:
            return

        def commit(replacement):
            if replacement.kind != dataset.kind:
                raise ValueError(f"The replacement must be a {dataset.kind} dataset.")
            if replacement.path != dataset.path:
                dataset.storage = "reference"
                dataset.original_path = str(replacement.path)
                dataset.copied_files = []
            dataset.path = replacement.path
            capture_sensor = dataset.metadata.get("capture_sensor")
            dataset.metadata, dataset.embedded_crs = dict(replacement.metadata), replacement.embedded_crs
            if capture_sensor:
                dataset.metadata["capture_sensor"] = capture_sensor
            self.project.add_history("Reload source", source=self._source_log(dataset))
            self._refresh_datasets(dataset.id)
            self._changed()
            if dataset.kind == "Roadway guide":
                self._restore_guide()
            self._refresh_preview()

        def inspect(progress, cancelled):
            if dataset.kind == "Roadway guide":
                return prepare_guide(path, self.project, report=progress, cancelled=cancelled)[0]
            if dataset.kind == IMAGERY_KIND:
                return inspect_imagery(path)
            return inspect_dataset(path, cancelled=cancelled)

        self._start("Reading source metadata", inspect, commit)

    def remove_dataset(self):
        from source_lineage import source_descendants
        from terrain_source_layers import terrain_stage

        if self.thread is not None or self._saving:
            return
        selected = {dataset.id for dataset in self._selected_datasets()}
        if not selected:
            return
        project = self.project
        removed_ids = source_descendants(project, selected)
        removed_tins = []
        for model in project.tins:
            recipe = model.raster_recipe
            stages = recipe.get("stage_ids", {})
            required = (*recipe.get("source_ids", ()), recipe.get("base_layer_id"),
                        stages.get("WYLAS_Class2_Min_3XAve_9XMin"))
            if removed_ids.intersection(required):
                removed_tins.append(model)
        removed_tin_ids = {model.id for model in removed_tins}
        if removed_tin_ids:
            contours = (dataset.id for dataset in project.datasets
                        if terrain_stage(dataset).get("tin_id") in removed_tin_ids)
            removed_ids.update(source_descendants(project, contours))
        removed = [dataset for dataset in project.datasets if dataset.id in removed_ids]
        names = [dataset.name for dataset in removed]
        summary = "\n".join(f"• {name}" for name in names[:8])
        if len(names) > 8:
            summary += f"\n• {len(names) - 8:,} more"
        count = "this source" if len(names) == 1 else f"these {len(names):,} sources"
        prompt = f"Remove {count} from the project?\n\n{summary}"
        if dependents := len(removed_ids - selected):
            label = "layer" if dependents == 1 else "layers"
            prompt += f"\n\nThis also removes {dependents:,} downstream {label}."
        if removed_tins:
            prompt += "\n\nDependent TINs " + ", ".join(model.name for model in removed_tins)
        prompt += "\n\nSource files stay on disk."
        choice = QMessageBox.question(self, "Remove project sources", prompt,
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if choice != QMessageBox.StandardButton.Yes or self.thread is not None or self._saving or self.project is not project:
            return
        active_removed = removed_ids.intersection((*self.active_las_ids(), *self.active_imagery_ids()))
        project.datasets = [dataset for dataset in project.datasets if dataset.id not in removed_ids]
        project.tins = [model for model in project.tins if model.id not in removed_tin_ids]
        if removed_ids.intersection(project.settings.get(GRADEBREAK_TERRAIN_IDS, ())):
            project.settings.pop(GRADEBREAK_TERRAIN_IDS, None)
            self.log("Grade-break terrain input returned to the project primary after a source was removed.")
        for key, imagery in ((CLOUD_TARGET_SETTING, False), (IMAGERY_TARGET_SETTING, True)):
            target = project.settings.get(key)
            if target and all(target != option for option, _, _ in grouped_targets(project, imagery=imagery)):
                project.settings.pop(key)
        for collection in (self.viewer.clouds, self.viewer.cloud_channels, self.viewer.images,
                           self.viewer.references, self.viewer.source_extents):
            for key in removed_ids:
                collection.pop(key, None)
        self.extra_view.difference_update(removed_ids)
        self.cloud_detail.set_sources({key: value for key, value in self.cloud_detail.sources.items() if key not in removed_ids})
        if project.settings.get("roadway_guide_id") in removed_ids:
            project.settings.pop("roadway_guide_id", None)
            self.guide = None
            self.viewer.references.pop("guide", None)
            self.extra_view.discard("guide")
        project.add_history("Remove dataset references", sources=[self._source_log(dataset) for dataset in removed],
                            selected_ids=[dataset.id for dataset in removed if dataset.id in selected],
                            tin_ids=[model.id for model in removed_tins])
        self._refresh_datasets()
        if active_removed:
            self._render_target_changed(*self.render_targets.selection())
        self._changed()

    def _cache(self):
        root = self.prefs.value("cacheFolder", "")
        if not root:
            root = str(Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)) / "Processing")
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def open_gradebreak_wizard(self, *, strategy=None, visible_area=False):
        if self.thread is not None or self._saving:
            return
        if self._wizard is not None:
            self._wizard.raise_()
            self._wizard.activateWindow()
            return
        wizard = GradebreakWizard(self, get_project=lambda: self.project, get_settings=self._settings_for_strategy,
                                  import_sources=self.import_paths, load_guide=self._import_road_guide,
                                  guide_ready=lambda: self.guide is not None,
                                  strategy=strategy or self.project.settings.get("last_gradebreak_workflow", self.strategy.currentData()),
                                  visible_area=visible_area, analyze=self._inspect_gradebreak_input)
        self._wizard = wizard
        wizard.finished.connect(lambda _result: self._wizard_finished(wizard))
        wizard.runRequested.connect(lambda workflow, values, area: self._run_from_wizard(
            workflow, values, area, wizard.terrain_estimate))
        wizard.show()

    def _wizard_finished(self, wizard):
        if self._wizard is wizard:
            self._wizard = None
        wizard.deleteLater()

    def _settings_for_strategy(self, strategy):
        return make_settings(self.sensor.currentData(), self.environment.currentData(), self.detail.currentData(), strategy,
                             self.project.settings.get("extraction_overrides"))

    def _inspect_gradebreak_input(self, visible_area, finished):
        from terrain_estimate import analyze_terrain

        bounds = None
        if visible_area:
            view = self.viewer
            offsets = np.array([view.width(), view.height()]) / (2 * view.scale)
            bounds = tuple(np.r_[view.center[:2] - offsets, view.center[:2] + offsets])
        project = deepcopy(self.project)
        use_gradebreak_input = self._wizard is None or self._wizard.strategy != "guided"

        def inspect(progress, cancelled):
            try:
                return analyze_terrain(project, progress, cancelled, bounds, gradebreak_input=use_gradebreak_input), None
            except (OSError, ValueError) as error:
                return None, str(error)

        if not self._start("Inspecting terrain observations", inspect, lambda result: finished(*result),
                           modal_errors=False, on_stop=lambda: finished(None, "Terrain inspection stopped.")):
            finished(None, "Wait for the current operation before inspecting terrain.")

    def _run_from_wizard(self, strategy, values, visible_area, estimate=None):
        bounds = None
        if visible_area:
            try:
                self.viewer.set_view("Top")
                bounds = self.viewer.bounds()
            except ValueError as error:
                self.on_error(str(error))
                return
        self.project.settings.update({key: value for key, value in values.items() if key in PROJECT_FIELDS})
        if strategy in STRATEGIES:
            existing = self.project.settings.get("extraction_overrides", {})
            prefs = {**existing, **{key: value for key, value in values.items() if key in EXTRACTION_FIELDS}}
            base = asdict(make_settings(self.sensor.currentData(), self.environment.currentData(), self.detail.currentData(), strategy))
            self.project.settings["extraction_overrides"] = {key: value for key, value in prefs.items() if value != base.get(key)}
            self.project.settings["strategy"] = strategy
        self.project.settings["last_gradebreak_workflow"] = strategy
        self._refresh_profile()
        self._changed()
        if strategy == "guided":
            self.run_guided()
        else:
            self._extract(bounds, estimate=estimate)

    def extract_all(self):
        self._extract(None)

    def extract_area(self):
        if self.project.primary is None:
            self.open_gradebreak_wizard(strategy=self.strategy.currentData(), visible_area=True)
            return
        try:
            self._extract(self.viewer.bounds())
        except ValueError as error:
            self.on_error(str(error))

    def _extract(self, bounds, *, estimate=None):
        if self.thread is not None:
            return
        project = deepcopy(self.project)
        try:
            sources = gradebreak_sources(project)
            if not sources or any(source.missing for source in sources):
                self.open_gradebreak_wizard(strategy=self.strategy.currentData(), visible_area=bounds is not None)
                return
            settings = self._effective_settings()
            cache = self._cache()
        except (OSError, ValueError) as error:
            self.on_error(str(error))
            return
        project.settings["profile"] = f"{self.sensor.currentData()} / {self.environment.currentData()} / {self.detail.currentData()}"
        self._start("Extracting 3D breaklines",
                    lambda progress, cancelled: run_extraction(project, settings, progress, cancelled, bounds, cache, estimate=estimate),
                    lambda result: self._commit_features(result, {source.id for source in sources}, bounds))

    def _commit_features(self, result, sources, bounds=None, guided=False):
        found, details = result
        self._remember()
        if found:
            self._pin_project_frame()

        def preserve(feature):
            if feature.locked or feature.source not in sources or not is_automated(self.project, feature):
                return True
            if guided != ("Guided cross sections" in feature.algorithms):
                return True
            if bounds is None or not feature.xyz:
                return False
            coordinates = np.asarray(feature.xyz)[:, :2]
            return not ((coordinates >= bounds[:2]) & (coordinates <= bounds[2:])).all()

        run = mark_run(self.project, found, sources, details, guided=guided, fallback_sensor=self.feature_learning.sensor)
        self.project.features = [feature for feature in self.project.features if preserve(feature)] + found
        self.project.add_history("Guided roadway extraction" if guided else "3D breakline extraction", automated_run=run, **details)
        self.explorer_tabs.setCurrentWidget(self.automated_linework_page)
        self._refresh_features(found[0].id if found else None)
        self._changed()
        summary = f"{len(found):,} candidate breaklines · {sum(len(feature.xyz) for feature in found):,} 3D vertices"
        self.status.setText(summary)
        self.log(summary)

    def _pin_project_frame(self):
        frame = CoordinateFrame(self.project)
        settings = self.project.settings
        if not settings.get("project_crs"):
            crs = frame.project_crs
            settings["project_crs"] = (geo_io.crs_description(crs)["authority"] or crs.to_wkt()) if crs else "local"
        if settings.get("horizontal_unit", "auto") == "auto":
            settings["horizontal_unit"] = frame.horizontal_unit
        if settings.get("vertical_unit", "auto") == "auto":
            settings["vertical_unit"] = frame.vertical_unit

    def terrain_resource_options(self):
        from terrain_resource_dialog import open_terrain_resources

        open_terrain_resources(self)

    def start_terrain_build(self, label, task, callback, *, on_stop=None):
        hardware = TerrainHardware.detect()
        resources = hardware.plan(*hardware.budgets(self.prefs))
        graphics_points = self.prefs.value(GRAPHICS_POINTS_KEY, DEFAULT_GRAPHICS_POINTS, type=int)
        started = self._start(label, lambda progress, cancelled: task(progress, cancelled, resources), callback,
                              on_stop=on_stop,
                              protect_graphics=self.prefs.value(GRAPHICS_KEY, True, type=bool),
                              preview_points=graphics_points)
        if started:
            self.log(f"Terrain resource limits · {resources.cpu_workers:,} CPU workers · "
                     f"{resources.memory_bytes / GIB:,.2f} GiB usable RAM")
        return started

    def build_terrain(self, local=False):
        if self.thread is not None:
            return
        try:
            bounds = self.viewer.bounds() if local else None
            project = deepcopy(self.project)
            settings, cache = self._effective_settings(), self._cache()
        except (OSError, ValueError) as error:
            self.on_error(str(error))
            return

        def commit(result):
            self.models = result
            self.project.add_history("Terrain models", area=list(bounds) if bounds else None,
                                     effective_settings=asdict(settings), resolutions={key: model.resolution for key, model in result[1].items()})
            self._changed()
            self._display_model("intermediate")

        self.start_terrain_build("Building terrain models", lambda progress, cancelled, resources:
                                 terrain_for_area(project, settings, bounds, progress, cancelled, cache,
                                                  resources=resources), commit)

    def double_grid_build_source_ids(self):
        original = {item.id for item in self.project.datasets if item.kind in CLOUD_KINDS and not item.missing
                    and not item.metadata.get("double_grid_model") and not item.metadata.get("terrain_stage")}
        active = set(self.active_las_ids())
        parents = [item.metadata.get("terrain_stage", {}).get("source_id")
                   or item.metadata.get("double_grid_model", {}).get("source_id", item.id)
                   for item in self.project.datasets if item.id in active]
        selected = [item_id for item_id in parents if item_id in original]
        return selected or [item.id for item in terrain_sources(self.project) if item.id in original]

    def build_double_grid_terrain(self):
        from site_profile_export_dialog import open_site_profile_export

        open_site_profile_export(self, build_model=True)

    def start_double_grid_model(self, source_ids, settings, distance_m, *, run_gradebreaks=True):
        from double_grid_model import prepare_double_grid_model

        if self.thread is not None or self._saving:
            return
        try:
            project = deepcopy(self.project)
            store = self._source_workspace()
            cache = self._cache()
            final_low_cell_m = self._effective_settings().coarse_resolution
        except (OSError, ValueError) as error:
            self.on_error(str(error))
            return

        def commit(result):
            staged, report = result
            published = []
            try:
                if self.cancel_event.is_set():
                    self.status.setText("Cancelled")
                    return
                frame = CoordinateFrame(self.project)
                for dataset in staged:
                    published.append(commit_import(dataset, replace(self.project, path=store.path)))
            except Exception:
                for dataset in published:
                    try:
                        remove_managed_import(dataset, store)
                    except (OSError, ValueError) as error:
                        self.log(f"Could not remove a provisional terrain copy · {error}")
                raise
            finally:
                for dataset in staged:
                    discard_import(dataset, store)

            for dataset in published:
                self._pending_copies[dataset.id] = (dataset, store)
                self.cloud_detail.sources[dataset.id] = TopoSource(dataset, frame, ram_cache=self.cloud_ram)
            self.project.datasets.extend(published)
            ids = [dataset.id for dataset in published]
            self.project.settings[GRADEBREAK_TERRAIN_IDS] = ids
            self.project.add_history("Build double-grid terrain", model_id=report["model_id"],
                                     inputs=list(source_ids), outputs=ids, settings=asdict(settings),
                                     class_distance_m=distance_m, class_7_returns=report["qualified_count"],
                                     meshed_tiles=report["meshed_tiles"])
            self._refresh_datasets()
            self._changed()
            summary = f"{report['group']} · {report['qualified_count']:,} class 7 returns · hidden in viewer"
            self.status.setText(summary)
            self.log(summary)
            if run_gradebreaks:
                self.extract_all()

        self.start_terrain_build("Building double-grid terrain", lambda progress, cancelled, resources: prepare_double_grid_model(
            project, source_ids, store, settings, distance_m, progress, cancelled, cache_dir=cache,
            final_low_cell_m=final_low_cell_m, resources=resources), commit)

    def choose_gradebreak_terrain(self):
        models = {}
        for dataset in self.project.datasets:
            model = dataset.metadata.get("double_grid_model")
            if model:
                models.setdefault(model["id"], []).append(dataset)
            elif dataset.metadata.get("terrain_stage", {}).get("kind") == "ground":
                models.setdefault(dataset.group or dataset.id, []).append(dataset)
        choices = {"Project primary terrain": []}
        for members in models.values():
            if any(dataset.missing for dataset in members):
                continue
            label = members[0].group or members[0].name
            method = "CSF ground" if members[0].metadata.get("terrain_stage") else "class 7"
            choices[f"{label} · {method}"] = [dataset.id for dataset in members]
        current = self.project.settings.get(GRADEBREAK_TERRAIN_IDS, [])
        options = list(choices)
        index = next((i for i, ids in enumerate(choices.values()) if ids == current), 0)
        choice, accepted = QInputDialog.getItem(self, "Grade-break terrain input", "Source for automated extraction",
                                                options, index, False)
        if not accepted or choices[choice] == current:
            return
        if choices[choice]:
            self.project.settings[GRADEBREAK_TERRAIN_IDS] = choices[choice]
        else:
            self.project.settings.pop(GRADEBREAK_TERRAIN_IDS, None)
        self.project.add_history("Grade-break terrain input", source=choice, datasets=choices[choice])
        self._changed()
        self.status.setText(f"Grade-break terrain input · {choice}")

    def export_site_profile_points(self):
        from site_profile_export_dialog import open_site_profile_export

        open_site_profile_export(self)

    def build_site_tin(self):
        from terrain_csf_ui import open_csf_raster_build

        open_csf_raster_build(self)

    def compute_terrain_sample_points(self):
        from terrain_dip_ui import open_terrain_sample_points

        open_terrain_sample_points(self)

    def toggle_terrain_brush(self):
        self.site_tins.map_editor.toggle.setChecked(False)
        self.site_tins.drainage_review.close()
        self.site_tins.brush.toggle()

    def review_terrain_drainage(self):
        self.site_tins.map_editor.toggle.setChecked(False)
        self.site_tins.drainage_review.toggle()

    def suggest_site_ground_grid(self):
        from ground_grid_learning_ui import open_learned_ground_grid

        open_learned_ground_grid(self)

    def _model_options(self):
        if self.models is None:
            self.on_error("Build ground models for the project or visible area first.")
            return []
        return list(self.models[1]) + [key for key in self.models[2] if key != "elevation"]

    def _display_model(self, key):
        for item in tuple(self.extra_view):
            if item.startswith("model:"):
                self.viewer.clouds.pop(item, None)
                self.extra_view.discard(item)
        if key != "Source observations":
            from terrain_raster_tiles import TiledRaster

            frame, models, derivatives = self.models
            model = models.get(key, models["intermediate"])
            if isinstance(model, TiledRaster):
                from terrain_raster_products import raster_preview

                point, values = raster_preview(model, derivatives.get(key, model))
            else:
                values = derivatives.get(key, model.elevation)
                row, col = np.nonzero(np.isfinite(values) & model.valid)
                sample = np.linspace(0, len(row) - 1, min(len(row), 55_000), dtype=int)
                row, col = row[sample], col[sample]
                point = np.column_stack((model.origin[0] + col * model.resolution,
                                         model.origin[1] + row * model.resolution, model.elevation[row, col]))
                values = values[row, col]
            if not len(point):
                self.log(f"{key} has no valid cells to display.")
                self._refresh_scene()
                return
            lo, hi = np.quantile(values, [0.05, .95])
            level = np.rint(np.clip((values - lo) / max(hi - lo, 1e-10), 0, 1) * 7).astype(int)
            token = f"model:{key}"
            self.viewer.clouds[token] = (frame.from_metric(point), level)
            self.extra_view.add(token)
        self._refresh_scene()
        self.status.setText(f"Terrain display · {key.replace('_', ' ').title()}")

    def view_terrain(self):
        options = self._model_options()
        if options:
            result, ok = QInputDialog.getItem(self, "Terrain display", "Model or terrain derivative", ["Source observations", *options], 1, False)
            if ok:
                self._display_model(result)

    def export_terrain(self):
        from terrain_raster_tiles import TiledRaster

        options = self._model_options()
        if not options:
            return
        key, ok = QInputDialog.getItem(self, "GeoTIFF export", "Ground model", list(self.models[1]), 0, False)
        if not ok:
            return
        path, selected = QFileDialog.getSaveFileName(self, "Export ground model", str(Path(self._project_folder()) / f"terrain-{key}.tif"),
                                                      "GeoTIFF (*.tif);;LAS (*.las);;LAZ (*.laz)")
        if not path:
            return
        frame, models, _ = self.models
        model = models[key]
        suffix = {"LAS (*.las)": ".las", "LAZ (*.laz)": ".laz"}.get(selected, ".tif")
        target = Path(path).with_suffix(suffix)
        project = self.project

        def write(progress, cancelled):
            if isinstance(model, TiledRaster):
                from terrain_raster_products import write_tiled_geotiff, write_tiled_las

                if suffix == ".tif":
                    return write_tiled_geotiff(target, model, frame, progress, cancelled)
                return write_tiled_las(target, model, frame, progress, cancelled, output_frame=CoordinateFrame(project))
            if suffix == ".tif":
                return geo_io.write_grid_geotiff(target, model.elevation, *model.origin, model.resolution, frame)
            from terrain_products import model_points

            frame_out = CoordinateFrame(project)
            xyz = frame_out.to_output(frame.from_metric(model_points(model)))
            return geo_io.write_las(target, xyz, crs=geo_io._tagged_output_crs(frame_out),
                                    scale=1e-8 if frame_out.output_units[0] == "degree" else .001)

        self._start("Writing ground model", write, lambda _output: self.log(f"Exported {target}"))

    def generate_contours(self):
        from terrain_contour_spacing import DEFAULT_MIN_CONTOUR_SPACING_M
        from terrain_products import DEFAULT_CONTOUR_ISLAND_AREA_M2, DEFAULT_RASTER_CONTOUR_MIN_VERTICES, model_contours
        from terrain_raster_tiles import TiledRaster

        if self.thread or not self._model_options():
            return
        frame, models, _ = self.models
        settings = self.project.settings
        default_interval = 1.0 if frame.vertical_unit != "meter" else .3048
        result = dialogs.raster_contour_settings(
            self, list(models), frame, settings.get("contour_interval", default_interval),
            settings.get("raster_contour_min_vertices", DEFAULT_RASTER_CONTOUR_MIN_VERTICES),
            settings.get("raster_contour_min_island_area_m2", DEFAULT_CONTOUR_ISLAND_AREA_M2),
            settings.get("raster_contour_min_spacing_m", DEFAULT_MIN_CONTOUR_SPACING_M),
        )
        if result is None:
            return
        model_key, interval, min_vertices, min_island_area_m2, min_spacing_m = result
        source = self.project.primary.id if self.project.primary else ""

        def commit(contours):
            self._remember()
            if contours:
                self._pin_project_frame()
            self.project.features = [feature for feature in self.project.features if feature.locked or feature.kind != "Contour" or feature.source != source]
            self.project.features.extend(contours)
            self.project.settings["contour_interval"] = interval
            self.project.settings["raster_contour_min_vertices"] = min_vertices
            self.project.settings["raster_contour_min_island_area_m2"] = min_island_area_m2
            self.project.settings["raster_contour_min_spacing_m"] = min_spacing_m
            self.project.add_history("Terrain contours", count=len(contours), model=model_key, interval=interval,
                                     units=frame.vertical_unit, min_vertices=min_vertices,
                                     min_island_area_m2=min_island_area_m2, min_spacing_m=min_spacing_m)
            self._refresh_features()
            self._changed()
            self.log(f"Traced {len(contours):,} contours from the {model_key} ground model")

        model = models[model_key]
        trace = model_contours
        if isinstance(model, TiledRaster):
            from terrain_raster_products import tiled_model_contours

            trace = tiled_model_contours
        self._start("Tracing terrain contours",
                    lambda progress, cancelled: trace(model, frame, interval, progress, cancelled, source,
                                                       min_vertices=min_vertices,
                                                       min_island_area_m2=min_island_area_m2,
                                                       min_spacing_m=min_spacing_m), commit)

    def load_guide(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open roadway guide", self._project_folder(), "Guide CSV (*.csv)")
        if not path:
            return
        try:
            self._import_road_guide(Path(path))
        except (OSError, ValueError) as error:
            self.on_error(str(error))

    def _import_road_guide(self, path):
        from legacy_roadway import read_guide

        path = Path(path).resolve()
        for item in self.project.datasets:
            if item.kind == "Roadway guide" and not item.missing and path in {item.path, Path(item.original_path)}:
                self._set_guide(CoordinateFrame(self.project).to_project_xy(read_guide(item.path), item), source_id=item.id)
                return
        store = self._source_workspace()
        prepared, guide = prepare_guide(path, store, storage="copy")
        try:
            imported = commit_import(prepared, store)
        finally:
            discard_import(prepared, store)
        self.project.datasets.append(imported)
        self._pending_copies[imported.id] = (imported, store)
        self._set_guide(guide, source_id=imported.id)
        self._refresh_datasets(imported.id)

    def _restore_guide(self):
        from legacy_roadway import read_guide

        self.guide = None
        self.viewer.references.pop("guide", None)
        self.extra_view.discard("guide")
        key = self.project.settings.get("roadway_guide_id")
        values = self.project.settings.get("roadway_guide_xy")
        try:
            if key:
                item = next((dataset for dataset in self.project.datasets if dataset.id == key), None)
                if item is None or item.missing:
                    raise ValueError("Locate the missing roadway guide or import another guide.")
                values = CoordinateFrame(self.project).to_project_xy(read_guide(item.path), item)
            if values is not None:
                self._set_guide(values, remember=False)
        except (OSError, ValueError) as error:
            self.log(str(error))
        self._refresh_scene()

    def _set_guide(self, coordinates, *, source_id=None, remember=True):
        self.guide = np.asarray(coordinates, dtype=float)
        z = np.full(len(self.guide), self.viewer.center[2])
        self.viewer.references["guide"] = [np.column_stack((self.guide, z))]
        self.extra_view.add("guide")
        self._refresh_scene()
        if remember:
            if source_id:
                self.project.settings["roadway_guide_id"] = source_id
                self.project.settings.pop("roadway_guide_xy", None)
            else:
                self.project.settings.pop("roadway_guide_id", None)
                self.project.settings["roadway_guide_xy"] = self.guide.tolist()
            self.project.add_history("Set roadway guide", source=source_id or "Drawn in project coordinates", vertices=len(self.guide))
            self._changed()
        self.log(f"Roadway guide loaded · {len(self.guide)} vertices")

    def run_guided(self):
        if self.thread is not None:
            return
        if self.guide is None or self.project.primary is None or self.project.primary.missing:
            self.open_gradebreak_wizard(strategy="guided")
            return
        try:
            cache = self._cache()
        except OSError as error:
            self.on_error(str(error))
            return
        project, guide = deepcopy(self.project), self.guide.copy()
        sources = {item.id for item in terrain_sources(project)}
        self._start("Extracting guided roadway cross sections", lambda progress, cancelled: guided_extraction(project, guide, progress, cancelled, cache),
                    lambda result: self._commit_features(result, sources, guided=True))

    def draw_guide(self):
        self._begin_sketch("guide")

    def draw_feature(self):
        self._begin_sketch("feature")

    def _begin_sketch(self, kind):
        if self.thread is not None:
            return
        sources = [item for item in self.project.datasets if item.id in self.viewer.clouds]
        if not sources:
            self.on_error("Load a point cloud or terrain model to use as your drawing reference.")
            return
        self.viewer.set_view("Top")
        self.viewer.pick_mode = True
        self._sketch = (kind, [])
        self.status.setText("Click map vertices, then choose Finish Drawing or Finish Guide.")

    def _picked_position(self, x, y):
        if self.site_tins.map_editor.pick(x, y):
            return
        if self.georeference.map_pick(x, y):
            return
        if self.drafting.capture_map_subcommand(x, y):
            return
        if self.cad_edit.map_pick(x, y):
            return
        if self.drafting.pick(x, y):
            return
        if self._sketch is None:
            return
        key, points = self._sketch
        source = self.project.primary
        observations = self.viewer.clouds.get(source.id, (np.empty((0, 3)), None))[0] if source else np.empty((0, 3))
        if key == "feature" and not len(observations):
            self.status.setText("The primary preview has no sampled elevations.")
            return
        if key == "feature":
            distance = np.hypot(observations[:, 0] - x, observations[:, 1] - y)
            point = observations[np.argmin(distance)].copy().tolist()
        else:
            point = [x, y, float(self.viewer.center[2])]
        if not points or point != points[-1]:
            points.append(point)
        self.viewer.references["sketch"] = [np.asarray(points)]
        self.extra_view.add("sketch")
        self._refresh_scene()
        self.status.setText(f"Drawing · {len(points)} vertices")

    def _picked_screen(self, x, y):
        if (not self.site_tins.map_editor.pick(x, y, screen=True)
                and not self.georeference.map_pick(x, y, screen=True) and not self.drafting.capture_map_subcommand(x, y, screen=True)
                and not self.cad_edit.map_pick(x, y, screen=True)):
            self.drafting.pick_3d(x, y)

    def finish_sketch(self):
        if self._sketch is None:
            return
        kind, points = self._sketch
        self._sketch = None
        self.viewer.pick_mode = False
        self.extra_view.discard("sketch")
        self.viewer.references.pop("sketch", None)
        self._refresh_scene()
        if len(points) < 2:
            self.status.setText("Drawing discarded · at least two vertices are required")
            return
        if kind == "guide":
            self._set_guide(np.asarray(points)[:, :2])
        else:
            self._remember()
            self._pin_project_frame()
            feature = Feature(xyz=points, algorithms=["Manual · snapped to sampled observations"], status="Accepted", locked=True)
            self.project.features.append(feature)
            self._refresh_features(feature.id)
            self._changed()

    def register_secondary(self):
        dataset = self._dataset()
        if dataset is None or self.thread is not None:
            return
        if self.project.primary is None or self.project.primary.id == dataset.id:
            self.on_error("Select a secondary LAS or LAZ dataset in Project Explorer.")
            return
        available = ["Global sampled overlap", "Local window at map center"]
        scope, okay = QInputDialog.getItem(self, "Register secondary dataset", "Analysis area", available, 0, False)
        if not okay:
            return
        bounds = None
        if scope == available[1]:
            try:
                frame = CoordinateFrame(self.project)
                half = project_setting(self.project.settings, "registration_neighborhood_m") / (2 * frame.horizontal_factor)
                e, n = self.viewer.center[:2]
                bounds = float(e - half), float(n - half), float(e + half), float(n + half)
            except ValueError as error:
                self.on_error(str(error))
                return
        project, secondary = deepcopy(self.project), deepcopy(dataset)

        def commit(result):
            report, primary, before, after = result
            self.project.add_history("Secondary translation registration", **report)
            self._changed()
            for key in ("registration:before", "registration:after"):
                self.viewer.clouds.pop(key, None)
                self.extra_view.discard(key)
            self.viewer.clouds["registration:before"] = (before, "#ca8860")
            self.extra_view.add("registration:before")
            if after is not None:
                self.viewer.clouds["registration:after"] = (after, "#73c9ed")
                self.extra_view.add("registration:after")
            self._refresh_scene()
            if report["accepted"]:
                translation = ", ".join(f"{value:.3f}" for value in report["translation_feet"])
                value = report.get("withheld_agreement", {}).get("rmse_ft", 0)
                self.log(f"Accepted secondary translation (ft) {translation}. Withheld RMSE {value:.3f} ft. Orange samples are before alignment, blue samples after.")
            else:
                self.on_error(f"Registration rejected for {secondary.name}. {report.get('rejection_reason', '')} Primary extraction remains available.", "Registration rejected")

        self._start("Validating secondary dataset alignment", lambda progress, cancelled: register(project, secondary, progress, cancelled, bounds), commit)

    def import_standards(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import CAD layer and linetype standards", self._project_folder(), "DXF drawings (*.dxf)")
        if not path:
            return

        def commit(result):
            layers, linetypes = result
            self.project.cad_layers.update(layers)
            self.project.cad_linetypes.update(linetypes)
            self.project.add_history("Import CAD standards", source=str(path), layers=len(layers), linetypes=len(linetypes))
            self._changed()
            self.log(f"Imported {len(layers)} CAD layers and {len(linetypes)} supported linetypes")

        self._start("Reading DXF standards", lambda _progress, _cancelled: geo_io.read_cad_standard(path), commit)

    def edit_mapping(self):
        for item in self.project.features:
            self.project.layers.setdefault(item.kind, self.project.rule_for(item.kind))
        result = dialogs.layer_mapping(self, self.project)
        if result:
            self.project.layers, self.project.cad_layers, self.project.cad_linetypes = result
            self._refresh_properties()
            self._changed()

    def export_results(self):
        if self.thread is not None:
            return
        if not (self.project.features or self.project.draft_shots):
            self.on_error("Draft a line or record a survey shot before exporting.")
            return
        filters = "AutoCAD DXF (*.dxf);;3D GeoPackage (*.gpkg);;XYZ CSV (*.csv);;LandXML 1.2 (*.xml)"
        path, selected = QFileDialog.getSaveFileName(self, "Export drawing", str(Path(self._project_folder()) / f"{self.project.name}.dxf"), filters)
        if not path:
            return
        extensions = {".dxf": geo_io.write_dxf, ".gpkg": geo_io.write_gpkg, ".csv": geo_io.write_csv, ".xml": geo_io.write_landxml}
        target = Path(path)
        suffix = "." + selected.split("(*.", 1)[-1].rstrip(")")
        if suffix in extensions and target.suffix.lower() != suffix:
            target = target.with_suffix(suffix)
        writer = extensions.get(target.suffix.lower())
        if writer is None:
            self.on_error("Choose a supported breakline export format.")
            return
        project = deepcopy(self.project)

        def commit(result):
            self.project.add_history("Export breaklines", path=str(target), report=result)
            self._changed()
            self.log(f"Exported {target.name} · {result.get('entity_count', len(project.features))} features")
            for warning in result.get("warnings", []):
                self.log(warning)

        self._start("Writing survey deliverable", lambda _progress, _cancelled: writer(target, project), commit)

    def _draft_snapshot(self, include_standards):
        snapshot = (self.project.features, self.project.draft_shots)
        if include_standards:
            from survey_keymaps import FAVORITES_KEY, PROJECT_KEY

            snapshot += ({key: self.project.settings.get(key) for key in ("draft_standards", PROJECT_KEY, FAVORITES_KEY)},)
        features, points, *standards = deepcopy(snapshot)
        return (features, points, dict(reviews(self.project)), *standards)

    def _restore_draft_snapshot(self, snapshot):
        self._review_baseline = None
        self.project.features, self.project.draft_shots = snapshot[:2]
        restore_reviews(self.project, snapshot[2])
        if len(snapshot) > 3:
            for key, value in snapshot[3].items():
                if value is None:
                    self.project.settings.pop(key, None)
                else:
                    self.project.settings[key] = value
            self.drafting.update_codes()
        self._refresh_features()
        self._changed()

    def _remember(self, *, include_standards=False):
        snapshot = self._draft_snapshot(include_standards)
        self._review_baseline = snapshot[0]
        self.undo_stack.append(snapshot)
        self.undo_stack = self.undo_stack[-20:]
        self.redo_stack.clear()

    def undo(self):
        if self.thread is None and self.undo_stack:
            snapshot = self.undo_stack.pop()
            self.redo_stack.append(self._draft_snapshot(len(snapshot) > 3))
            self._restore_draft_snapshot(snapshot)

    def redo(self):
        if self.thread is None and self.redo_stack:
            snapshot = self.redo_stack.pop()
            self.undo_stack.append(self._draft_snapshot(len(snapshot) > 3))
            self._restore_draft_snapshot(snapshot)

    def set_review(self, status):
        selected = self._selected()
        if self.thread is not None or not selected:
            return
        self._remember()
        for feature in selected:
            feature.status = status
            record_decision(self.project, feature, status, self.feature_learning.automated_capture_config)
        self._refresh_features()
        self._changed()

    def reclassify(self):
        feature = self._feature()
        if not feature or self.thread:
            return
        kinds = list(dict.fromkeys([*FEATURE_CLASSES, feature.kind]))
        selected, ok = QInputDialog.getItem(self, "Reclassify breaklines", "Feature class", kinds, kinds.index(feature.kind), False)
        if ok:
            self._remember()
            for item in self._selected():
                item.kind = selected
            self._refresh_features()
            self._changed()

    def toggle_lock(self):
        selected = self._selected()
        if selected and self.thread is None:
            self._remember()
            lock = not all(feature.locked for feature in selected)
            for feature in selected:
                feature.locked = lock
            self._refresh_features()
            self._changed()

    def edit_feature_vertices(self):
        feature = self._feature()
        if feature and feature.draft_shot_ids:
            self.drafting.start_vertex_edit()
            return
        if feature and self.thread is None and (vertices := dialogs.edit_vertices(self, feature)):
            self._remember()
            feature.xyz, feature.locked = vertices, True
            self._refresh_features()
            self._changed()

    def reverse_feature(self):
        feature = self._feature()
        if feature and self.thread is None:
            self._remember()
            feature.xyz.reverse()
            feature.locked = True
            self._refresh_features()
            self._changed()

    def split_feature(self):
        feature = self._feature()
        if feature and len(feature.xyz) >= 3 and self.thread is None:
            index, ok = QInputDialog.getInt(self, "Split breakline", "Split at vertex number (first vertex is 1)", 2, 2, len(feature.xyz)-1)
            if ok:
                self._remember()
                other = deepcopy(feature)
                if origin := origin_for(self.project, feature):
                    feature.automated_origin = other.automated_origin = origin
                other.id, other.xyz, other.locked = uuid4().hex, feature.xyz[index-1:], True
                feature.xyz, feature.locked = feature.xyz[:index], True
                self.project.features.append(other)
                self._refresh_features()
                self._changed()

    def join_features(self, *, tolerance=None):
        from cad_line_tools import plan_join

        selected = self._selected()
        if self.thread is not None or self._saving:
            return
        if len(selected) < 2:
            self._message_join("Select at least two lines in Project Explorer, then enter JOIN.")
            return
        frame = CoordinateFrame(self.project)
        if tolerance is None:
            saved = self.project.settings.get("cad_join_tolerance_m", .03048)
            label = f"Maximum 3D endpoint gap ({dialogs.UNIT_SUFFIX[frame.horizontal_unit]})"
            tolerance, accepted = QInputDialog.getDouble(self, "Join selected linework", label,
                                                          saved / frame.horizontal_factor, 0., 1e6, 5)
            if not accepted:
                return
        try:
            result = plan_join(self.project, selected, tolerance=tolerance)
        except ValueError as error:
            self._message_join(str(error))
            return
        self._remember()
        joined = next(item for item in result.features if item.id == result.selected_id)
        carry_join_origin(self.project, selected, joined)
        self.project.draft_shots, self.project.features = result.shots, result.features
        self.project.settings["cad_join_tolerance_m"] = tolerance * frame.horizontal_factor
        self.project.add_history("Join CAD linework", sources=[item.id for item in selected], feature=result.selected_id)
        self._refresh_features(result.selected_id)
        self._changed()
        self._message_join(f"Joined {len(selected)} lines into one polyline.")

    def _message_join(self, text):
        self.drafting._message(text)

    def delete_features(self):
        selected = self._selected()
        if selected and self.thread is None:
            self._remember()
            self.project.draft_shots = remove_figure_assignments(self.project.draft_shots, selected, standards_for(self.project))
            self.project.features = [item for item in self.project.features if item not in selected]
            if any(feature.source == "TOPO shots" for feature in selected):
                self.drafting.regenerate()
            self._refresh_features()
            self._changed()

    def clear_automated_features(self):
        if self.thread is not None or self._saving:
            return
        removed = {feature.id for feature in self.project.features if is_automated(self.project, feature)}
        count = len(removed)
        if not count:
            self.status.setText("There are no automated features to clear.")
            return
        noun = "feature" if count == 1 else "features"
        buttons = QMessageBox.StandardButton
        if QMessageBox.question(self, "Clear automated features",
                                f"Remove {count:,} automated {noun} from this project? This includes edited, reviewed, "
                                "locked and joined extraction results. You can undo this change.",
                                buttons.Yes | buttons.Cancel, buttons.Cancel) != buttons.Yes:
            return
        self._remember()
        if self.cad_edit.feature_id in removed:
            self.cad_edit.cancel()
        if any(state and state[0] in removed for state in (self.drafting._editing, self.drafting._resume)):
            self.drafting.cancel()
        self.project.features = [feature for feature in self.project.features if feature.id not in removed]
        self.project.draft_shots = [replace(shot, feature_id="") if shot.feature_id in removed else shot
                                    for shot in self.project.draft_shots]
        self.project.add_history("Clear automated features", count=count)
        self._refresh_features()
        self._changed()
        message = f"Cleared {count:,} automated {noun}. Ctrl+Z to undo."
        self.status.setText(message)
        self.log(message)

    def zoom_selection(self):
        page = self.explorer_tabs.currentWidget()
        if page is self.point_list:
            self.zoom_points()
        elif page is self.control_list:
            self.zoom_controls()
        elif page in (self.linework_page, self.automated_linework_page):
            self.zoom_lines()
        else:
            self.zoom_source()

    def zoom_points(self):
        shots = self._selected_points()
        if not shots:
            self.status.setText("Select a recorded point in Project Explorer.")
            return
        frame = CoordinateFrame(self.project)
        self.viewer.fit_xyz([shot.xyz for shot in shots], minimum_span=10.0 / frame.horizontal_factor)

    def zoom_controls(self):
        points = self._selected_controls()
        if not points:
            self.status.setText("Select survey control in Project Explorer.")
            return
        frame = CoordinateFrame(self.project)
        self.viewer.fit_xyz([point["xyz"] for point in points], minimum_span=10.0 / frame.horizontal_factor)

    def zoom_lines(self):
        coordinates = [feature.xyz for feature in self._selected() if feature.xyz]
        if not coordinates:
            self.status.setText("Select linework in Project Explorer.")
            return
        self.viewer.fit_xyz(np.concatenate(coordinates))

    def zoom_source(self):
        dataset = self._dataset()
        if dataset is None:
            self.status.setText("Select a source in Project Explorer.")
            return
        if dataset.kind == IMAGERY_KIND:
            self.render_targets.set_selection(imagery_ids=dataset.id)
        elif dataset.kind in {"LAS", "LAZ"}:
            self.render_targets.set_selection(cloud_ids=dataset.id)
        if dataset.id in self.viewer.images:
            _, corners = self.viewer.images[dataset.id]
            self.viewer.set_view("Top")
            coordinates = np.column_stack((corners, np.full(len(corners), self.viewer.center[2])))
        else:
            coordinates = self.viewer.source_extents.get(dataset.id)
            if coordinates is None:
                try:
                    coordinates = _dataset_extent(self.project, dataset)
                except (OSError, ValueError) as error:
                    self.status.setText(str(error))
                    return
            if dataset.kind == IMAGERY_KIND:
                self.viewer.set_view("Top")
            elif is_point_source(dataset):
                self.viewer.show_points = True
                if coordinates is None:
                    coordinates, _ = self.viewer.clouds.get(dataset.id, (np.empty((0, 3)), None))
            elif coordinates is None and dataset.id in self.viewer.references:
                coordinates = np.concatenate(self.viewer.references[dataset.id])
        if coordinates is None or not len(coordinates):
            self.status.setText(f"No extent is available for {dataset.name}.")
            return
        self.viewer.fit_xyz(coordinates)
        self.status.setText(f"Zoomed to {dataset.name}" + (" · Source is hidden" if not dataset.visible else ""))

    def show_profile(self):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QPainter, QPen, QPolygonF

        feature = self._feature()
        if not feature:
            self.on_error("Select a breakline to view its elevation profile.")
            return
        points = np.asarray(feature.xyz, dtype=float)
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
        elevations = points[:, 2]

        class ElevationPlot(QWidget):
            def paintEvent(self, event):
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.fillRect(self.rect(), QColor("#101e28"))
                base, peak = float(elevations.min()), float(elevations.max())
                left, top, width, height = 75, 24, self.width()-93, self.height()-65
                for fraction in np.linspace(0, 1, 5):
                    y = top + height * fraction
                    painter.setPen(QPen(QColor("#314651"), 1))
                    painter.drawLine(QPointF(left, y), QPointF(left+width, y))
                    painter.setPen(QColor("#b7cbd3"))
                    painter.drawText(QPointF(7, y+4), f"{peak-(peak-base)*fraction:.3f}")
                x = left + width * distance / max(distance[-1], 1e-8)
                y = top + height - height * (elevations-base) / max(peak-base, 1e-8)
                painter.setPen(QPen(QColor("#65e3bd"), 2))
                painter.drawPolyline(QPolygonF([QPointF(east, north) for east, north in zip(x, y)]))
                painter.setPen(QColor("#b7cbd3"))
                painter.drawText(left, int(top+height+24), f"Station 0 to {distance[-1]:,.3f}")

        box, root = dialogs.dialog(self, f"Elevation profile · {feature.kind}", 720, 400)
        plot = ElevationPlot()
        root.addWidget(plot, 1)
        close = QPushButton("Close")
        close.clicked.connect(box.accept)
        root.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        box.exec()

    def display_options(self):
        box, root = dialogs.dialog(self, "Viewport display", 410, 315)
        flags = [("Point clouds and terrain model samples", "show_points"), ("Breaklines", "show_features"),
                 ("Rejected breaklines", "show_rejected"), ("Color breaklines by confidence", "confidence"), ("Coordinate grid", "grid")]
        checks = {}
        for label, name in flags:
            check = QCheckBox(label)
            check.setChecked(getattr(self.viewer, name))
            checks[name] = check
            root.addWidget(check)
        panels = {}
        for dock in (self.project_dock, self.property_dock, self.console_dock):
            check = QCheckBox(dock.windowTitle())
            check.setChecked(dock.isVisible())
            panels[dock] = check
            root.addWidget(check)
        dialogs.action_buttons(box, root)
        if box.exec() == QDialog.DialogCode.Accepted:
            for key, item in checks.items():
                setattr(self.viewer, key, item.isChecked())
            for dock, check in panels.items():
                dock.setVisible(check.isChecked())
            self.viewer.update()
            self.cloud_detail.refresh_overviews()

    def point_budget_options(self):
        if self._budget_dialog is None:
            box, root = dialogs.dialog(self, "Point budget", 430, 145)
            text = QLabel("Maximum point cloud returns per view. Changes apply here and in TOPO LAS.")
            text.setWordWrap(True)
            control = PointBudgetControl(box)
            control.set_budget(self.point_budget)
            control.budgetChanged.connect(self.set_point_budget)
            button = QPushButton("Close")
            button.clicked.connect(box.close)
            root.addWidget(text)
            root.addWidget(control)
            root.addWidget(button, alignment=Qt.AlignmentFlag.AlignRight)
            self._budget_dialog, self._budget_control = box, control
        self._budget_dialog.show()
        self._budget_dialog.raise_()
        self._budget_dialog.activateWindow()

    def set_point_budget(self, value):
        value = normalize_point_budget(value)
        if value == self.point_budget:
            return
        self.point_budget = value
        self.prefs.setValue("pointBudget", value)
        self.budget_button.setText(f"Point budget {value:,}")
        self.viewer.point_budget = value
        self.viewer.update()
        self.cloud_detail.set_budget(value)
        if self._budget_control is not None:
            self._budget_control.set_budget(value)
        if self.drafting.workspace is not None:
            self.drafting.workspace.set_point_budget(value)

    def cloud_ram_options(self):
        box, root = dialogs.dialog(self, "Cloud RAM cache", 450, 162)
        text = QLabel("Keep recently read LAS and LAZ blocks in memory for TOPO and exact cloud reads. "
                      "The main viewer uses its own smaller cache for navigation.")
        text.setWordWrap(True)
        root.addWidget(text)
        gib = 1 << 30
        budget = QSpinBox(objectName="cloudRamBudget")
        budget.setSpecialValueText("Off")
        budget.setSuffix(" GiB")
        budget.setRange(0, max(1, round(psutil.virtual_memory().total / gib)))
        budget.setValue(self.cloud_ram.budget_bytes // gib)
        budget.setKeyboardTracking(False)
        form = QFormLayout()
        form.addRow("Cache limit", budget)
        root.addLayout(form)
        usage = QLabel(objectName="cloudRamUsage")
        root.addWidget(usage)

        def refresh():
            info = self.cloud_ram.info()
            usage.setText(f"{info.bytes_used / gib:,.2f} GiB cached · {info.hits:,} block reads reused"
                          if info.budget_bytes else "Cloud RAM cache is off.")

        def change(value):
            self.cloud_ram.set_budget(value * gib)
            self.prefs.setValue("cloudRamGiB", value)
            refresh()

        budget.valueChanged.connect(change)
        timer = QTimer(box, interval=1000)
        timer.timeout.connect(refresh)
        refresh()
        timer.start()
        buttons = QPushButton("Close")
        buttons.clicked.connect(box.accept)
        root.addWidget(buttons, alignment=Qt.AlignmentFlag.AlignRight)
        box.exec()
        timer.stop()
        box.deleteLater()

    def point_render_options(self):
        if self._render_dialog is None:
            box, root = dialogs.dialog(self, "Point-cloud rendering", 408, 177)
            form = QFormLayout()
            self._style_combo = dialogs.choice({label: key for key, label in POINT_STYLES.items()}, self.point_render_style)
            self._style_combo.setObjectName("pointRenderStyle")
            self._style_combo.currentIndexChanged.connect(lambda: self.set_point_render_style(self._style_combo.currentData()))
            self._band_input = dialogs.number(self.viewer.elevation_band, .000001, 1000., 6)
            self._band_input.setObjectName("pointElevationBand")
            self._band_input.valueChanged.connect(lambda value: self.set_elevation_band_m(value * self._vertical_factor))
            form.addRow("Render style", self._style_combo)
            form.addRow("Elevation band height", self._band_input)
            root.addLayout(form)
            hint = QLabel("Clouds missing a selected attribute display by elevation.")
            hint.setWordWrap(True)
            root.addWidget(hint)
            button = QPushButton("Close")
            button.clicked.connect(box.close)
            root.addWidget(button, alignment=Qt.AlignmentFlag.AlignRight)
            self._render_dialog = box
        self._update_render_control()
        self._render_dialog.show()
        self._render_dialog.raise_()
        self._render_dialog.activateWindow()

    def _update_render_control(self):
        self.viewer.elevation_band = self.elevation_band_m / self._vertical_factor
        if self._band_input is not None:
            with QSignalBlocker(self._band_input):
                self._band_input.setRange(.000001 / self._vertical_factor, 1000. / self._vertical_factor)
                self._band_input.setSuffix(f" {self._vertical_suffix}")
                self._band_input.setSingleStep(DEFAULT_BAND_M / self._vertical_factor)
                self._band_input.setValue(self.viewer.elevation_band)
            self._band_input.setEnabled(self.point_render_style == "elevation_bands")

    def set_point_render_style(self, style):
        if style not in POINT_STYLES or style == self.point_render_style:
            return
        self.point_render_style = self.viewer.point_style = style
        self.prefs.setValue("pointRenderStyle", style)
        self.render_button.setText(POINT_STYLES[style])
        if self._style_combo is not None:
            with QSignalBlocker(self._style_combo):
                self._style_combo.setCurrentIndex(self._style_combo.findData(style))
        self._update_render_control()
        self.cloud_classifications.refresh(self.project, self.viewer.visible, style)
        self.viewer.update()

    def set_elevation_band_m(self, value):
        value = _elevation_band(value)
        if value == self.elevation_band_m:
            return
        self.elevation_band_m = value
        self.prefs.setValue("pointElevationBandM", value)
        self._update_render_control()
        self.viewer.update()
        if self.drafting.workspace is not None:
            self.drafting.workspace.set_elevation_band_m(value)

    def edit_project(self):
        if self.thread:
            return
        result = dialogs.project_settings(self, self.project, preferences=self.prefs)
        if result is None:
            return
        frame_keys = ("project_crs", "horizontal_unit", "vertical_unit")
        frame_changed = any(self.project.settings.get(key, "") != result[key] for key in frame_keys)
        if frame_changed and (self.project.features or self.project.draft_shots or self.project.survey_control
                              or self.project.survey_adjustments or self.project.tins):
            self.on_error("Stored survey coordinates use the current project frame. Set a different deliverable CRS in the export settings, or reprocess in a new project.")
            return
        self.project.name = result.pop("name").strip() or "Untitled"
        self.project.settings.update(result)
        self.project.add_history("Update project settings", coordinates=self._coordinate_log(self.project),
                                 workflow_settings={key: self.project.settings[key] for key in PROJECT_FIELDS if key in self.project.settings})
        self._changed()
        if frame_changed or any(dataset.space == "ground" for dataset in self.project.datasets):
            self.models = None
            self._refresh_preview()

    def advanced(self):
        if self.thread:
            return
        try:
            frame = CoordinateFrame(self.project)
            factor = frame.horizontal_factor
            unit = getattr(self.viewer, "unit", "m")
        except ValueError:
            factor, unit = 1, "m"
        current = self._effective_settings()
        values = dialogs.extract_settings(self, current, factor, unit)
        if values is not None:
            base = asdict(make_settings(self.sensor.currentData(), self.environment.currentData(), self.detail.currentData(), self.strategy.currentData()))
            old = self.project.settings.get("extraction_overrides", {})
            keep = {key: value for key, value in old.items() if key not in values}
            keep.update({key: value for key, value in values.items() if abs(float(value) - float(base[key])) > 0.000001})
            self.project.settings["extraction_overrides"] = keep
            self._changed()

    def save_profile(self):
        if self.thread:
            return
        target, _ = QFileDialog.getSaveFileName(self, "Save extraction profile", "WYLAS-Extraction.json", "WYLAS extraction profile (*.json)")
        if target:
            try:
                write_json(Path(target), {"version": 1, "sensor": self.sensor.currentData(), "environment": self.environment.currentData(),
                                          "detail": self.detail.currentData(), "strategy": self.strategy.currentData(),
                                          "extraction_overrides": self.project.settings.get("extraction_overrides", {})})
                self.log(f"Saved extraction profile {Path(target).name}")
            except (ValueError, OSError) as error:
                self.on_error(str(error))

    def load_profile(self):
        import json

        if self.thread:
            return
        target, _ = QFileDialog.getOpenFileName(self, "Load extraction profile", "", "WYLAS extraction profile (*.json)")
        if not target:
            return
        try:
            result = json.loads(Path(target).read_text(encoding="utf-8"))
            if result.get("version") != 1 or result.get("sensor") not in SENSORS or result.get("environment") not in ENVIRONMENTS or result.get("detail") not in DETAILS:
                raise ValueError("This file is not a supported extraction profile.")
            make_settings(result["sensor"], result["environment"], result["detail"], result["strategy"], result.get("extraction_overrides"))
            self.project.settings.update({key: result[key] for key in ("sensor", "environment", "detail", "strategy")},
                                         extraction_overrides=result.get("extraction_overrides", {}))
            self._refresh_profile()
            self._changed()
        except (KeyError, TypeError, ValueError, OSError) as error:
            self.on_error(str(error))

    def environment_settings(self):
        box, root = dialogs.dialog(self, "Application environment", 590, 330)
        form = QFormLayout()
        root.addLayout(form)
        for key, title in (("projectFolder", "Default project folder"), ("cacheFolder", "Temporary processing folder")):
            button = QPushButton(self.prefs.value(key, "") or "Use Windows default")
            button.setProperty("pathKey", key)
            button.setProperty("chosenPath", self.prefs.value(key, ""))

            def choose_path(checked=False, target=button):
                value = QFileDialog.getExistingDirectory(box, "Select folder", target.property("chosenPath") or self._project_folder())
                if value:
                    target.setText(value)
                    target.setProperty("chosenPath", value)

            button.clicked.connect(choose_path)
            form.addRow(title, button)
        sensor = dialogs.choice(SENSORS, self.prefs.value("defaultSensor", SENSORS[0]))
        environment = dialogs.choice(ENVIRONMENTS, self.prefs.value("defaultEnvironment", ENVIRONMENTS[0]))
        horizontal = dialogs.choice(dialogs.UNITS, self.prefs.value("defaultHorizontal", "auto"))
        vertical = dialogs.choice(dialogs.UNITS, self.prefs.value("defaultVertical", "auto"))
        for caption, item in (("Default sensor", sensor), ("Default terrain environment", environment),
                              ("Default horizontal units", horizontal), ("Default vertical units", vertical)):
            form.addRow(caption, item)
        dialogs.action_buttons(box, root)
        if box.exec() == QDialog.DialogCode.Accepted:
            for button in box.findChildren(QPushButton):
                if button.property("pathKey"):
                    self.prefs.setValue(button.property("pathKey"), button.property("chosenPath"))
            for key, widget in (("defaultSensor", sensor), ("defaultEnvironment", environment), ("defaultHorizontal", horizontal), ("defaultVertical", vertical)):
                self.prefs.setValue(key, widget.currentData())
            self.prefs.sync()

    def test_coordinates(self):
        dataset = self._dataset() or self.project.primary
        if dataset is None:
            self.on_error("Import a dataset to test its input coordinates against the project and export settings.")
            return
        box, root = dialogs.dialog(self, "Coordinate transformation test", 620, 355)
        form = QFormLayout()
        root.addLayout(form)
        values = []
        for index, label in zip((1, 0, 2), ("Northing / latitude", "Easting / longitude", "Elevation")):
            default = dataset.metadata.get("bounds", [[0., 0., 0.]])[0][index]
            item = dialogs.number(default, -1e12, 1e12, 9)
            values.append(item)
            form.addRow(label, item)
        output = QLabel()
        output.setWordWrap(True)
        output.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(output)
        run = QPushButton("Transform")
        root.addWidget(run)

        def evaluate():
            try:
                frame = CoordinateFrame(self.project, self.project.primary or dataset)
                n, e, z = [item.value() for item in values]
                point = frame.to_project(np.array([[e, n, z]]), dataset)
                converted = frame.to_output(point)
                fmt = lambda xyz: f"N {xyz[1]:,.8f}    E {xyz[0]:,.8f}    Z {xyz[2]:,.8f}"
                output.setText(f"Project\n{fmt(point[0])}\n\nExport\n{fmt(converted[0])}")
            except ValueError as error:
                output.setText(str(error))

        run.clicked.connect(evaluate)
        evaluate()
        box.exec()

    def open_example(self):
        projects = sorted(path for path in (HERE / "examples").glob("*.wylas*") if path.suffix in PROJECT_EXTENSIONS)
        if projects:
            self.open_project(projects[0])
        else:
            self.on_error("The example project is missing from this application folder.")

    def open_document(self, name):
        path = HERE / name
        if not path.is_file():
            self.on_error(f"{name} is missing from this application folder.")
            return
        box, root = dialogs.dialog(self, path.stem.replace("_", " ").title(), 830, 665)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(path.read_text(encoding="utf-8", errors="replace"))
        root.addWidget(view, 1)
        box.exec()

    def show_history(self):
        import json

        box, root = dialogs.dialog(self, "Project processing history", 780, 560)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(json.dumps(self.project.history, indent=2, ensure_ascii=False))
        root.addWidget(view, 1)
        button = QPushButton("Export report…")

        def save():
            path, _ = QFileDialog.getSaveFileName(box, "Save processing history", str(Path(self._project_folder()) / "Processing History.json"), "JSON (*.json)")
            if path:
                write_json(Path(path), {"project": self.project.name, "history": self.project.history})

        button.clicked.connect(save)
        root.addWidget(button, alignment=Qt.AlignmentFlag.AlignRight)
        box.exec()

    def about(self):
        QMessageBox.about(self, "About WYLAS Terrain Vision", f"<b>WYLAS Terrain Vision {VERSION}</b><br>Terrain breakline extraction and survey CAD export")

    def _cancel_cad(self):
        if self.site_tins.map_editor.cancel():
            return
        if self.georeference.cancel_pick() or self.cad_edit.cancel():
            return
        if self.drafting.cancel_subcommand():
            return
        if self.drafting.cancel_map_alignment():
            return
        if self.drafting.cancel_point_adjustment():
            return
        if self.drafting.abandon_topo_shot():
            return
        self.drafting.cancel()
        self.drafting.prompt.setText("Enter PL for polyline, ARC, TOPO LAS, or EDIT.")

    def keyPressEvent(self, event):
        if self.viewer.hasFocus() and not self.thread:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if self.drafting.topo_code_pending:
                    self.drafting.submit()
                    return
                if self.drafting.quick_record():
                    return
                if self.drafting.command:
                    self.drafting.submit()
                    return
            if event.text().isprintable() and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)):
                self.drafting.focus()
                self.drafting.entry.insert(event.text())
                return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.thread:
            self.cancel()
            event.ignore()
            return
        if not self._leave_project():
            event.ignore()
            return
        self.feature_learning.close()
        self.georeference.close()
        self.cad_edit.cancel()
        if self.drafting.photo_survey is not None:
            self.drafting.photo_survey.view.close()
        if self.drafting.workspace is not None:
            self.drafting.workspace.close()
        self.cloud_classifications.close_inventory()
        self.cloud_detail.set_sources({})
        self._discard_workspace()
        self.prefs.setValue("dockLayout", self.saveState(1))
        self.prefs.setValue("windowGeometry", self.saveGeometry())
        self.prefs.sync()
        super().closeEvent(event)
