"""Configure a whole-site terrain point-cloud export or project terrain model."""

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox,
                               QLabel, QMessageBox, QPushButton, QScrollArea, QSpinBox)

import dialogs
from geo_io import CoordinateFrame
from site_ground_export import SiteGroundSettings, export_site_ground
from site_profile_export import DEFAULT_CLASSIFY_DISTANCE_M, SiteProfileSettings, export_site_profiles
from terrain_breakline_clearance import DEFAULT_BREAKLINE_CLEARANCE_M
from terrain_drainage_ui import TerrainDrainageFields
from terrain_ground_sampling import OCTREE_MAX_LEVEL
from terrain_products import DEFAULT_MIN_CONTOUR_VERTICES
from terrain_site_contours import DEFAULT_SITE_CONTOUR_INTERVAL_M
from tool_settings import project_setting
from topo_profiles import SECTION_PRESETS


_LAS_FILTER = "LAS point cloud (*.las)"
_DXF_FILTER = "DXF points (*.dxf)"
_TIN_FILTERS = {"DXF terrain drawing (*.dxf)": ".dxf", "LandXML TIN (*.xml)": ".xml"}
_FORMATS = {"CSV points (*.csv)": ".csv", _LAS_FILTER: ".las",
            "XYZ text points (*.txt)": ".txt", _DXF_FILTER: ".dxf"}


def _choose_target(host, sources, *, classify, sparse=False, contours=False):
    folder = Path(host._project_folder())
    if classify and len(sources) > 1:
        directory = QFileDialog.getExistingDirectory(host, "Choose a parent folder for the classified LAS files",
                                                     str(folder))
        if not directory:
            return None
        parent = Path(directory)
        name = "terrain-classified-las"
        target = parent / name
        index = 2
        while target.exists():
            target = parent / f"{name}-{index}"
            index += 1
        return target

    if contours:
        title, name, filters = "Export terrain TIN", "terrain-tin", ";;".join(_TIN_FILTERS)
    elif sparse:
        title, name, filters = "Export sparse Civil 3D ground points", "terrain-cleaned-ground.dxf", _DXF_FILTER
    elif classify:
        title, name, filters = "Export classified source LAS", f"{sources[0].path.stem}-classified.las", _LAS_FILTER
    else:
        title, name, filters = "Export terrain model point cloud", "terrain-profile-points", ";;".join(_FORMATS)
    filename, chosen = QFileDialog.getSaveFileName(host, title, str(folder / name), filters)
    if not filename:
        return None
    path = Path(filename)
    extensions = _TIN_FILTERS.values() if contours else {_FORMATS[filters]} if classify or sparse else _FORMATS.values()
    if path.suffix.lower() not in extensions:
        if contours:
            extension = _TIN_FILTERS.get(chosen, ".dxf")
        else:
            extension = _FORMATS[filters] if classify or sparse else _FORMATS.get(chosen, ".csv")
        path = path.with_suffix(extension)
        if path.exists() and QMessageBox.question(host, "Replace terrain export?", f"Replace {path.name}?") != QMessageBox.StandardButton.Yes:
            return None
    return path


class _GroundExportControls(QGroupBox):
    def __init__(self, host, frame, suffix, sources):
        super().__init__("Class 7 cleanup and sampling")
        factor = frame.horizontal_factor
        self.factor, self.suffix = factor, suffix
        self.vertical_factor = frame.vertical_factor
        form = QFormLayout(self)
        self.source = QComboBox(objectName="siteProfile_groundSource")
        self.source.addItem("Read existing class 7 in the selected cloud", "existing")
        self.source.addItem("Fit with Double Grid, then classify before cleaning", "fit")
        self.source.addItem("Run CSF first, then fit Double Grid on cloth ground", "cloth-first")
        managed = any(item.metadata.get("double_grid_model") for item in sources)
        if managed:
            self.source.model().item(1).setEnabled(False)
            self.source.model().item(2).setEnabled(False)
        form.addRow("Class 7 source", self.source)
        defaults = SiteGroundSettings()
        model_sizes = {item.metadata.get("double_grid_model", {}).get("final_low_cell_m") for item in sources}
        if len(model_sizes) == 1 and None not in model_sizes:
            current, = model_sizes
        else:
            try:
                current = host._effective_settings().coarse_resolution
            except ValueError:
                current = defaults.final_low_cell_m
        self.low = self._distance("finalLowCell", current, .0001, 100., digits=5)
        self.low.setToolTip("Use the final low-return cell from the Double Grid workflow. The last-low method keeps "
                            "the lowest measured Class 7 return in each occupied XY cell.")
        form.addRow("Final low-return cell size", self.low)
        self.clearance = self._distance("breaklineClearance", defaults.breakline_clearance_m, 0., 100., digits=5)
        self.clearance.setToolTip("Clear measured ground on each side of an eligible 3D feature line by this "
                                  "horizontal distance. Overhead, planar, and all-zero-elevation lines are excluded.")
        form.addRow("Breakline clearance", self.clearance)
        self.breakline_spacing = self._distance("breaklineSpacing", defaults.breakline_spacing_m, .0001, 100., digits=5)
        self.breakline_spacing.setToolTip("Horizontal interval for inserting vertices along the surveyed line.")
        form.addRow("Insert breakline vertices every", self.breakline_spacing)
        station_note = QLabel("Each inserted vertex takes its XYZ from the surveyed breakline at that station.",
                              wordWrap=True)
        form.addRow(station_note)
        self.support_method = QComboBox(objectName="siteProfile_supportMode")
        self.support_method.addItem("Sparse terrain from the last-low grid", "sparse")
        self.support_method.addItem("Lowest Class 7 return per XY cell", "last_low")
        self.support_method.addItem("Keep cleaned Class 7 returns", "measured")
        self.support_method.setCurrentIndex(self.support_method.findData(defaults.support_mode))
        form.addRow("TIN ground sampling", self.support_method)
        self.method = QComboBox(objectName="siteProfile_sparseMethod")
        self.method.addItem("3× spacing in X and Y", "xy")
        self.method.addItem("Octree level", "octree")
        form.addRow("Sampling", self.method)
        self.level = QSpinBox(objectName="siteProfile_sparseOctreeLevel")
        self.level.setRange(1, OCTREE_MAX_LEVEL)
        self.level.setValue(17)
        form.addRow(f"Octree level (maximum {OCTREE_MAX_LEVEL})", self.level)
        self.resolution = QLabel(objectName="siteProfile_sparseCellPreview")
        self.resolution.setWordWrap(True)
        form.addRow(self.resolution)
        self.align_edges = QCheckBox("Align TIN edges to measured ground", objectName="siteProfile_alignTerrainEdges")
        self.align_edges.setChecked(True)
        self.align_edges.setToolTip("Compare both diagonals to the last-low neighborhood after inserting surveyed breaklines.")
        form.addRow(self.align_edges)
        vertical = self.vertical_factor
        self.edge_shift = dialogs.number(.03048 / vertical, .0001 / vertical, 10. / vertical, digits=4)
        self.edge_shift.setObjectName("siteProfile_maxEdgeSwapShift")
        self.edge_shift.setSuffix(" " + dialogs.UNIT_SUFFIX[frame.vertical_unit])
        self.edge_shift.setToolTip("Maximum local change to interpolated elevation from the edge swaps.")
        form.addRow("Maximum edge-swap Z change", self.edge_shift)

        self.cloth = self._distance("clothResolution", defaults.cloth_resolution_m, .001, 1000.)
        self.threshold = self._distance("clothThreshold", defaults.cloth_threshold_m, .0001, 100.)
        self.iterations = QSpinBox(objectName="siteProfile_clothIterations")
        self.iterations.setRange(1, 10_000)
        self.iterations.setValue(defaults.cloth_iterations)
        self.slope = QCheckBox("Slope processing", objectName="siteProfile_clothSlope")
        self.slope.setChecked(defaults.cloth_slope)
        self.remove_outliers = QCheckBox("Remove statistical outliers", objectName="siteProfile_removeStatisticalOutliers")
        self.remove_outliers.setChecked(defaults.remove_statistical_outliers)
        self.remove_outliers.setToolTip("Remove isolated ground. The sparse TIN filters measured last-low cells before gap fill and thinning.")
        self.neighbors = QSpinBox(objectName="siteProfile_sorNeighbors")
        self.neighbors.setRange(2, 1000)
        self.neighbors.setValue(defaults.sor_neighbors)
        self.sigma = dialogs.number(defaults.sor_sigma, 0., 10., digits=3)
        self.sigma.setObjectName("siteProfile_sorSigma")
        form.addRow("CSF Relief cloth resolution", self.cloth)
        form.addRow("CSF distance threshold", self.threshold)
        form.addRow("CSF maximum iterations", self.iterations)
        form.addRow(self.slope)
        form.addRow(self.remove_outliers)
        form.addRow("Outlier neighbors", self.neighbors)
        form.addRow("Outlier standard deviations", self.sigma)
        self.remove_outliers.toggled.connect(self.neighbors.setEnabled)
        self.remove_outliers.toggled.connect(self.sigma.setEnabled)
        self.contour_interval = dialogs.number(DEFAULT_SITE_CONTOUR_INTERVAL_M / vertical, .0001 / vertical,
                                               100. / vertical, digits=5)
        self.contour_interval.setObjectName("siteProfile_contourInterval")
        self.contour_interval.setSuffix(" " + dialogs.UNIT_SUFFIX[frame.vertical_unit])
        form.addRow("Contour interval", self.contour_interval)
        self.vertex_spacing = dialogs.contour_vertex_spacing(frame, defaults.contour_vertex_spacing_m,
                                                             "siteProfile_contourVertexSpacing")
        form.addRow("Minimum vertex spacing", self.vertex_spacing)
        self.min_contour_vertices = QSpinBox(objectName="siteProfile_minContourVertices")
        self.min_contour_vertices.setRange(DEFAULT_MIN_CONTOUR_VERTICES, 2_147_483_647)
        self.min_contour_vertices.setValue(defaults.min_contour_vertices)
        self.min_contour_vertices.setToolTip(
            "Minimum traced closed-contour vertices before spacing. Also used for isolated contours under 15 ft in a terrain brush blend.")
        form.addRow("Minimum closed contour vertices", self.min_contour_vertices)
        self.min_open_length = self._distance("minOpenContourLength", defaults.min_open_contour_length_m, 0., 10000.)
        self.min_open_length.setSpecialValueText("Keep all open contours")
        form.addRow("Minimum open contour length", self.min_open_length)
        self.min_island_area = dialogs.contour_island_area(frame, defaults.min_island_area_m2,
                                                         "siteProfile_minContourIslandArea")
        form.addRow("Minimum closed contour area", self.min_island_area)
        self.filter_short_contours = QCheckBox("Filter short contours and small closed loops in the output",
                                               objectName="siteProfile_filterShortContours")
        self.filter_short_contours.setChecked(defaults.filter_short_contours)
        self.filter_short_contours.setToolTip("Filters displayed and exported contour lines. Surface elevations do not change.")
        form.addRow(self.filter_short_contours)
        self.clean_contour_islands = QCheckBox("Apply contour island filters to the TIN", objectName="siteProfile_cleanContourIslands")
        self.clean_contour_islands.setChecked(defaults.clean_contour_islands)
        self.clean_contour_islands.setToolTip("Regrade isolated high or low areas that fail a closed-contour filter. Surveyed constraints and coverage edges stay fixed.")
        form.addRow(self.clean_contour_islands)
        self.smooth_class7_ground = QCheckBox("Smooth clean ground and fit contour splines", objectName="siteProfile_smoothClass7Ground")
        self.smooth_class7_ground.setChecked(defaults.smooth_class7_ground)
        self.smooth_class7_ground.setToolTip(
            "Smooth the class 7 surface outside surveyed grade-break clearance. Try contour fits at 15, 10, 5 and "
            "2.25 ft with up to 5° of turn per output vertex."
        )
        form.addRow(self.smooth_class7_ground)
        self.ground_spacing = self._distance("groundSpacing", 0., 0., 100., digits=5)
        self.ground_spacing.setSpecialValueText("Keep all cleaned returns")
        self.ground_spacing.setToolTip("Optional horizontal spacing. Each occupied cell keeps one measured return "
                                       "with its original elevation, nearest the cell center.")
        form.addRow("Measured point spacing", self.ground_spacing)
        self.interpolate_gaps = QCheckBox("Add points in small gaps from the unsmoothed TIN",
                                         objectName="siteProfile_interpolateGaps")
        self.interpolate_gaps.setChecked(defaults.interpolate_gaps)
        form.addRow(self.interpolate_gaps)
        self.max_gap = self._distance("maxGap", 0., 0., 100., digits=5)
        self.max_gap.setSpecialValueText("3× low-return cell")
        self.max_gap.setToolTip("Maximum horizontal span supported by the measured source TIN, including when gap fill is off.")
        form.addRow("Maximum supported gap", self.max_gap)
        self.drainage = TerrainDrainageFields(frame)
        form.addRow(self.drainage)
        self._contours = False

        def update_resolution():
            settings = self.settings(contours=self._contours)
            sparse_tin = self._contours and settings.support_mode == "sparse"
            show_sampling = not self._contours or sparse_tin
            form.setRowVisible(self.breakline_spacing, self._contours)
            form.setRowVisible(station_note, self._contours)
            form.setRowVisible(self.support_method, self._contours)
            form.setRowVisible(self.method, show_sampling)
            form.setRowVisible(self.level, show_sampling and settings.octree_level is not None)
            form.setRowVisible(self.align_edges, sparse_tin)
            form.setRowVisible(self.edge_shift, sparse_tin)
            self.edge_shift.setEnabled(settings.align_edges)
            form.setRowVisible(self.contour_interval, self._contours)
            form.setRowVisible(self.vertex_spacing, self._contours)
            form.setRowVisible(self.min_contour_vertices, self._contours)
            form.setRowVisible(self.min_open_length, self._contours)
            form.setRowVisible(self.min_island_area, self._contours)
            form.setRowVisible(self.filter_short_contours, self._contours)
            form.setRowVisible(self.clean_contour_islands, self._contours)
            form.setRowVisible(self.smooth_class7_ground, self._contours)
            form.setRowVisible(self.ground_spacing, self._contours and settings.support_mode == "measured")
            form.setRowVisible(self.interpolate_gaps, self._contours)
            self.interpolate_gaps.setText("Fill supported gaps before sparse sampling" if sparse_tin
                                          else "Add points in small gaps from the unsmoothed TIN")
            form.setRowVisible(self.max_gap, self._contours)
            form.setRowVisible(self.drainage, self._contours)
            thresholds_enabled = self.filter_short_contours.isChecked() or self.clean_contour_islands.isChecked()
            self.min_contour_vertices.setEnabled(thresholds_enabled)
            self.min_open_length.setEnabled(self.filter_short_contours.isChecked())
            self.min_island_area.setEnabled(thresholds_enabled)
            self.ground_spacing.setEnabled(settings.support_mode == "measured")
            if self._contours:
                if sparse_tin:
                    kind = "Octree XYZ" if settings.octree_level is not None else "3× XY"
                    sampling = (f"{kind} cell {settings.sample_cell_m / factor:.5g}{suffix} "
                                f"· Last-low reference {settings.final_low_cell_m / factor:.5g}{suffix}")
                elif settings.support_mode == "last_low":
                    sampling = f"Lowest Class 7 return per {settings.final_low_cell_m / factor:.5g}{suffix} XY cell"
                elif settings.final_spacing_m is None:
                    sampling = "All cleaned measured returns"
                else:
                    sampling = f"Measured XY cells at {settings.final_spacing_m / factor:.5g}{suffix}"
                if settings.interpolate_gaps:
                    stage = " before sampling" if sparse_tin else ""
                    sampling += f" · Fill gaps up to {settings.ground_gap_m / factor:.5g}{suffix}{stage}"
                sampling += f" · Surveyed vertices every {settings.breakline_spacing_m / factor:.5g}{suffix}"
            else:
                kind = "XYZ" if settings.octree_level is not None else "XY"
                sampling = f"Sample cell {settings.sample_cell_m / factor:.5g}{suffix} in {kind}"
            sampling += f" · Clearance {settings.breakline_clearance_m / factor:.5g}{suffix}"
            self.resolution.setText(sampling)

        self._update_resolution = update_resolution
        self.low.valueChanged.connect(update_resolution)
        self.breakline_spacing.valueChanged.connect(update_resolution)
        self.support_method.currentIndexChanged.connect(update_resolution)
        self.method.currentIndexChanged.connect(update_resolution)
        self.level.valueChanged.connect(update_resolution)
        self.align_edges.toggled.connect(update_resolution)
        self.clean_contour_islands.toggled.connect(update_resolution)
        self.filter_short_contours.toggled.connect(update_resolution)
        self.ground_spacing.valueChanged.connect(update_resolution)
        self.interpolate_gaps.toggled.connect(update_resolution)
        self.max_gap.valueChanged.connect(update_resolution)
        self.clearance.valueChanged.connect(update_resolution)
        update_resolution()

    def set_contours_mode(self, enabled):
        self._contours = enabled
        self._update_resolution()

    def _distance(self, name, value, minimum, maximum, *, digits=4):
        field = dialogs.number(value / self.factor, minimum / self.factor, maximum / self.factor, digits=digits)
        field.setObjectName(f"siteProfile_{name}")
        field.setSuffix(self.suffix)
        return field

    def settings(self, *, contours=False):
        radius, max_raise = self.drainage.values()
        support = self.support_method.currentData()
        sparse_tin = contours and support == "sparse"
        return SiteGroundSettings(final_low_cell_m=self.low.value() * self.factor,
                                  cloth_before_profiles=self.source.currentData() == "cloth-first",
                                  remove_statistical_outliers=self.remove_outliers.isChecked(),
                                  octree_level=self.level.value() if ((not contours or sparse_tin)
                                                                        and self.method.currentData() == "octree") else None,
                                  align_edges=sparse_tin and self.align_edges.isChecked(),
                                  edge_alignment_max_shift_m=self.edge_shift.value() * self.vertical_factor,
                                  cloth_resolution_m=self.cloth.value() * self.factor,
                                  cloth_threshold_m=self.threshold.value() * self.factor,
                                  cloth_iterations=self.iterations.value(), cloth_slope=self.slope.isChecked(),
                                  sor_neighbors=self.neighbors.value(), sor_sigma=self.sigma.value(),
                                  contour_interval_m=self.contour_interval.value() * self.vertical_factor if contours else None,
                                  contour_vertex_spacing_m=self.vertex_spacing.value() * self.factor,
                                  min_contour_vertices=self.min_contour_vertices.value(),
                                  min_open_contour_length_m=self.min_open_length.value() * self.factor,
                                  support_mode=support,
                                  final_spacing_m=(self.ground_spacing.value() * self.factor or None)
                                  if support == "measured" else None,
                                  max_gap_m=self.max_gap.value() * self.factor or None,
                                  min_island_area_m2=self.min_island_area.value() * self.factor**2,
                                  drainage_radius_m=radius if contours else 0., drainage_max_raise_m=max_raise,
                                  clean_contour_islands=contours and self.clean_contour_islands.isChecked(),
                                  filter_short_contours=self.filter_short_contours.isChecked(),
                                  smooth_class7_ground=contours and self.smooth_class7_ground.isChecked(),
                                  breakline_clearance_m=self.clearance.value() * self.factor,
                                  breakline_spacing_m=self.breakline_spacing.value() * self.factor,
                                  interpolate_gaps=contours and self.interpolate_gaps.isChecked())


def open_site_profile_export(host, *, build_model=False, build_tin=False):
    if host.thread is not None or host._saving:
        host.status.setText("Wait for the current operation or cancel it.")
        return
    title = "Build double-grid terrain model" if build_model else "Build terrain model point cloud"
    if build_tin:
        title = "Calculate terrain model"
    ids = tuple(host.double_grid_build_source_ids() if build_model else host.active_las_ids())
    sources = [item for item in host.project.datasets if item.id in ids and item.kind in {"LAS", "LAZ"}]
    if not sources or any(item.missing for item in sources):
        host.on_error("Choose an available LAS or LAZ cloud or group in the rendering targets.", title)
        return
    try:
        frame = CoordinateFrame(host.project, host.project.primary or sources[0])
        horizontal, vertical = frame.output_units
    except (OSError, ValueError) as error:
        host.on_error(str(error), title)
        return

    preview = host.drafting.workspace
    current = preview._read_settings() if preview is not None else {}
    defaults = SiteProfileSettings()
    options = (
        ("tile_size_m", "Tile size", project_setting(host.project.settings, "tile_size_m"), 0.1, 10_000.),
        ("overlap_m", "Overlap on each edge", project_setting(host.project.settings, "tile_overlap_m"), 0., 1000.),
        ("interval_m", "Section interval", current.get("section_interval_m", defaults.interval_m), .001, 1000.),
        ("thickness_m", "Section thickness", current.get("section_thickness_m", defaults.thickness_m), .001, 100.),
        ("tolerance_m", "Fit tolerance", current.get("section_tolerance_m", defaults.tolerance_m), .0001, 10.),
    )
    box, root = dialogs.dialog(host, title, 560, 318)
    label = sources[0].group if len(sources) > 1 and sources[0].group else sources[0].name
    factor = frame.horizontal_factor
    suffix = " " + dialogs.UNIT_SUFFIX[frame.horizontal_unit]
    output_xy, output_z = (dialogs.UNIT_SUFFIX.get(unit, unit) for unit in (horizontal, vertical))
    description = QLabel()
    description.setWordWrap(True)
    root.addWidget(description)
    form = QFormLayout()
    root.addLayout(form)
    if not build_model and not build_tin:
        output_mode = QComboBox(objectName="siteProfile_outputMode")
        output_mode.addItem("Fitted terrain vertices", "vertices")
        output_mode.addItem("Classify source points near the TIN", "classified")
        output_mode.addItem("Clean class 7 and export sparse Civil 3D DXF", "sparse")
        output_mode.addItem("Clean class 7, build TIN and contours", "contours")
        form.addRow("Output", output_mode)
    vertical_factor = frame.vertical_factor
    distance = dialogs.number(DEFAULT_CLASSIFY_DISTANCE_M / vertical_factor, .00001 / vertical_factor,
                              10_000. / vertical_factor, digits=5)
    distance.setObjectName("siteProfile_classifyDistance_m")
    distance.setSuffix(" " + dialogs.UNIT_SUFFIX[frame.vertical_unit])
    distance.setToolTip("Compare each source point with the TIN elevation at the same XY location.")
    form.addRow("Vertical distance to TIN", distance)
    initial_distance = distance.value()
    fields = {}
    for key, caption, value, minimum, maximum in options:
        fields[key] = number = dialogs.number(value / factor, minimum / factor, maximum / factor, digits=4)
        number.setObjectName(f"siteProfile_{key}")
        number.setSuffix(suffix)
        form.addRow(caption, number)
    preset = QComboBox(objectName="siteProfile_preset")
    for key, (name, widths) in SECTION_PRESETS.items():
        preset.addItem(name, key)
        distances = " / ".join(f"{width * .3048 / factor:.4g}" for width in widths)
        preset.setItemData(preset.count() - 1, f"Low-point passes · {distances}{suffix}", Qt.ItemDataRole.ToolTipRole)
    preset.setCurrentIndex(max(0, preset.findData(current.get("section_preset", defaults.preset))))
    form.addRow("Fit preset", preset)
    cleanup = QCheckBox("Remove isolated profile outliers", objectName="siteProfile_removeProfileOutliers")
    cleanup.setChecked(current.get("remove_profile_outliers", defaults.remove_profile_outliers))
    cleanup.setToolTip("Apply one cleanup pass after fitting both directions. Fit tolerance sets the minimum height difference.")
    form.addRow(cleanup)
    if not build_model:
        ground_controls = _GroundExportControls(host, frame, suffix, sources)
        if build_tin:
            ground_controls.support_method.setCurrentIndex(ground_controls.support_method.findData("sparse"))
            ground_controls.interpolate_gaps.setChecked(True)
            if all(not item.metadata.get("double_grid_model") for item in sources):
                ground_controls.source.setCurrentIndex(ground_controls.source.findData("cloth-first"))
        ground_scroll = QScrollArea()
        ground_scroll.setWidgetResizable(True)
        ground_scroll.setMinimumHeight(275)
        ground_scroll.setWidget(ground_controls)
        root.addWidget(ground_scroll, 1)
    seam_note = QLabel(f"Use at least {1.524 / factor:.4g}{suffix} of overlap when continuity across tiles matters.")
    seam_note.setWordWrap(True)
    root.addWidget(seam_note)
    if build_model:
        run_gradebreaks = QCheckBox("Run automated grade breaks after building", objectName="siteProfile_runGradebreaks")
        run_gradebreaks.setChecked(True)
        root.addWidget(run_gradebreaks)
    performance = QPushButton("Resource limits…", objectName="siteProfile_resourceLimits")
    performance.clicked.connect(host.terrain_resource_options)
    root.addWidget(performance, alignment=Qt.AlignmentFlag.AlignLeft)
    buttons = dialogs.action_buttons(box, root)
    if build_model or build_tin:
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Build")

    def selected_mode():
        if build_model:
            return "classified"
        if build_tin:
            return "contours"
        return output_mode.currentData()

    def update_mode():
        mode = selected_mode()
        sparse = mode in {"sparse", "contours"}
        ground_source = ground_controls.source.currentData() if sparse else None
        fit = not sparse or ground_source in {"fit", "cloth-first"}
        form.setRowVisible(distance, mode == "classified" or (sparse and fit))
        for field in (*fields.values(), preset, cleanup):
            form.setRowVisible(field, fit)
        seam_note.setVisible(fit)
        if not build_model:
            ground_scroll.setVisible(sparse)
            ground_controls.set_contours_mode(mode == "contours")
        text = f"Fit a double grid along the project X and Y axes using every LAS return in {label}. "
        if build_model:
            text += ("The project loads the resulting cloud with display off. Points within the threshold get class 7 "
                     "and can feed automated grade breaks.")
        elif mode == "classified":
            text += ("LAS copies keep source coordinates and point attributes. Points within the threshold get class 7 "
                     "(Low Point / Noise). All other points get class 0 (Unclassified).")
            if len(sources) > 1:
                text += " A new folder receives one LAS per source."
        elif sparse:
            use_sparse_tin = mode == "contours" and ground_controls.support_method.currentData() == "sparse"
            if ground_source == "cloth-first":
                text = (f"Run cloth simulation on original returns in {label}. Fit Double Grid using the retained ground. "
                        "Keep measured ground within the selected vertical distance of the fitted profiles. ")
            elif not fit:
                text = f"Read class 7 from {label}. "
            if ground_source != "cloth-first":
                text += "Clean Class 7 with cloth simulation. "
            if ground_controls.remove_outliers.isChecked():
                text += ("Remove statistical outliers from measured last-low cells. " if use_sparse_tin else
                         "Apply statistical outlier removal after classification. ")
            text += ("Use accepted 3D feature lines for breakline clearance and hard TIN edges. Exclude overhead, "
                     "planar, and all-zero-elevation lines. ")
            if mode == "contours":
                if use_sparse_tin:
                    if ground_controls.interpolate_gaps.isChecked():
                        text += "Fill supported gaps up to the selected distance before sampling. "
                        if ground_controls.method.currentData() == "octree":
                            text += "Keep octree-sampled gap support alongside measured octree picks. "
                    text += "Use measured last-low cells as the reference for TIN edge alignment. "
                    if ground_controls.align_edges.isChecked():
                        text += "Align interior edges before tracing contours. "
                else:
                    text += "Keep measured ground elevations and insert vertices along hard surveyed breaklines. "
                if build_tin:
                    text += "The finished surface opens in the TIN tab. Save the project to keep it. "
                else:
                    text += "Choose DXF for contours or LandXML for the TIN vertices and faces. "
            text += f"Project export units are {output_xy} in XY and {output_z} in Z."
        else:
            text += f"Output units are {output_xy} in XY and {output_z} in Z."
        description.setText(text)

    if not build_model and not build_tin:
        output_mode.currentIndexChanged.connect(update_mode)
    if not build_model:
        ground_controls.source.currentIndexChanged.connect(update_mode)
        ground_controls.remove_outliers.toggled.connect(update_mode)
        ground_controls.support_method.currentIndexChanged.connect(update_mode)
        ground_controls.align_edges.toggled.connect(update_mode)
        ground_controls.interpolate_gaps.toggled.connect(update_mode)
        ground_controls.method.currentIndexChanged.connect(update_mode)
    update_mode()
    while box.exec() == QDialog.DialogCode.Accepted:
        settings = SiteProfileSettings(**{key: field.value() * factor for key, field in fields.items()},
                                       preset=preset.currentData(), remove_profile_outliers=cleanup.isChecked())
        mode = selected_mode()
        contours = mode == "contours"
        sparse = mode in {"sparse", "contours"}
        fit = not sparse or ground_controls.source.currentData() in {"fit", "cloth-first"}
        ground = ground_controls.settings(contours=contours) if sparse else None
        try:
            if fit:
                settings.validate()
            if ground is not None:
                ground.validate()
        except ValueError as error:
            host.on_error(str(error), title)
        else:
            break
    else:
        return

    classify = mode == "classified"
    value = distance.value()
    distance_m = DEFAULT_CLASSIFY_DISTANCE_M if value == initial_distance else value * vertical_factor
    if build_model:
        host.start_double_grid_model(ids, settings, distance_m, run_gradebreaks=run_gradebreaks.isChecked())
        return
    path = None if build_tin else _choose_target(host, sources, classify=classify, sparse=sparse, contours=contours)
    if path is None and not build_tin:
        return
    kwargs = {"classify_distance_m": distance_m} if classify else {}
    project = deepcopy(host.project)
    try:
        cache = host._cache()
        tin_folder = host._temporary_workspace() if build_tin else None
    except OSError as error:
        host.on_error(str(error), title)
        return

    def complete(result):
        if sparse:
            points = f"{result['point_count']:,} sampled ground points"
            line_count = result["manual_breakline_count"]
            if line_count:
                points += f" and {line_count:,} terrain breakline{'s' if line_count != 1 else ''}"
            message = f"Exported {points} to {path.name}." if path is not None else ""
            if ground.cloth_before_profiles:
                details = (f" Cloth-first · CSF retained {result['csf_ground_count']:,} of "
                           f"{result['csf_input_count']:,} source returns · Double Grid Class 7 {result['class7_count']:,}.")
            else:
                details = f" Class 7 {result['class7_count']:,} · CSF {result['csf_ground_count']:,}."
            if ground.remove_statistical_outliers and ground.support_mode != "sparse":
                details += f" Outlier filter retained {result['cleaned_count']:,}."
            if result["ground_input_reused"]:
                details += " Reused classified and cleaned ground."
            elif result["classified_input_reused"]:
                details += " Reused the Class 7 input."
            fit_coverage = result["fit_coverage"]
            if fit_coverage:
                details += (f" Double Grid had no covering face for {fit_coverage['fit_no_face_count']:,} returns "
                            f"and rejected {fit_coverage['fit_height_rejected_count']:,} by elevation.")
            if not contours:
                sampling = (f"Octree level {ground.octree_level}" if ground.octree_level is not None else "3× XY sampling")
                details += f" {sampling} at {result['sample_cell_m'] / factor:.5g}{suffix}."
            if line_count:
                clearance = result["breakline_clearance_m"] / factor
                phase = "after last-low sampling" if contours and ground.support_mode == "last_low" else "before sampling"
                details += (f" Cleared {result['breakline_excluded_count']:,} ground points "
                            f"within {clearance:.5g}{suffix} of the breaklines {phase}.")
            if contours:
                details += f" Kept {result['measured_count']:,} measured ground returns."
                if ground.support_mode == "sparse":
                    details += (f" Last-low cells {result['last_low_input_count']:,} · "
                                f"outliers removed {result['last_low_sor_removed_count']:,} · "
                                f"measured reference {result['reference_point_count']:,} · "
                                f"boundary support {result['boundary_support_count']:,}.")
                    if ground.align_edges:
                        shift = result["edge_alignment_max_shift_m"] / vertical_factor
                        details += (f" Aligned {result['edge_aligned_count']:,} edges · "
                                    f"maximum Z change {shift:.4g} {dialogs.UNIT_SUFFIX[frame.vertical_unit]}.")
                        if reason := result.get("edge_alignment_skipped_reason"):
                            details += f" {reason}"
                if line_count:
                    details += f" Hard breakline vertex spacing {result['breakline_spacing_m'] / factor:.5g}{suffix}."
                if ground.interpolate_gaps:
                    gap = result['max_gap_m'] / factor
                    if ground.support_mode == "sparse":
                        details += (f" Gap limit {gap:.5g}{suffix} · generated "
                                    f"{result['last_low_interpolated_count']:,} fill samples before thinning · "
                                    f"kept {result['gap_filled_count']:,} for the final TIN.")
                    else:
                        details += (f" Interpolated {result['gap_filled_count']:,} samples from the unsmoothed source mesh "
                                    f"with a gap limit of {gap:.5g}{suffix}.")
                if ground.drainage_radius_m:
                    raised = result["drainage_actual_raise_m"] / vertical_factor
                    details += (f" Rolling-ball drainage · {result['drainage_conditioned_basins']:,} depressions adjusted "
                                f"· {result['drainage_preserved_basins']:,} kept · "
                                f"highest raise {raised:.5g} {dialogs.UNIT_SUFFIX[frame.vertical_unit]}.")
                if ground.clean_contour_islands:
                    details += (f" TIN island cleanup · {result['islands_removed']:,} islands removed "
                                f"· {result['islands_preserved']:,} preserved.")
                if ground.smooth_class7_ground:
                    details += f" Clean ground smoothing · {result['ground_smoothed_vertices']:,} TIN vertices adjusted."
                if build_tin:
                    model = result["project_tin"]
                    host.project.tins.append(model)
                    host.project.add_history("Build project TIN", tin_id=model.id, name=model.name, sources=list(ids),
                                             **{key: value for key, value in result.items() if key != "project_tin"})
                    host._changed()
                    host.site_tins.refresh(prefer=model.id)
                    host.explorer_tabs.setCurrentWidget(host.site_tins.page)
                    message = f"Built {model.name} with {result['triangle_count']:,} faces. Save to keep the TIN."
                    if model.smooth_class7_ground:
                        details += (f" Contour fits · {model.contour_spline_fitted:,} smoothed "
                                    f"· {model.contour_spline_preserved:,} kept.")
                elif path.suffix.lower() == ".xml":
                    message = f"Exported a LandXML TIN with {result['triangle_count']:,} faces to {path.name}."
                    unit = dialogs.UNIT_SUFFIX[result["landxml_units"][0]]
                    details += f" LandXML coordinates and elevations use {unit}."
                else:
                    message = (f"Exported {result['contour_count']:,} contours and "
                               f"{result['triangle_count']:,} TIN faces to {path.name}.")
                    interval = ground.contour_interval_m / vertical_factor
                    details += f" Contour interval {interval:.5g} {dialogs.UNIT_SUFFIX[frame.vertical_unit]}."
                    if ground.smooth_class7_ground:
                        details += (f" Contour fits · {result['contour_spline_fitted']:,} smoothed "
                                    f"· {result['contour_spline_preserved']:,} kept.")
                if result["tin_notice"]:
                    details += f" {result['tin_notice']}"
            slope = "on" if ground.cloth_slope else "off"
            sor = (f"{ground.sor_neighbors:,} neighbors · {ground.sor_sigma:g} standard deviations"
                   if ground.remove_statistical_outliers else "off")
            host.log(f"CSF Relief · cloth {ground.cloth_resolution_m / factor:.5g}{suffix} "
                     f"· threshold {ground.cloth_threshold_m / factor:.5g}{suffix} · {ground.cloth_iterations:,} "
                     f"max iterations · slope {slope}. Outlier filter · {sor}.")
            host.log("Terrain timings · " + " · ".join(f"{stage} {seconds:.2f} s"
                                                       for stage, seconds in result["timing_seconds"].items()))
        elif classify:
            destination = f"across {result['files']:,} LAS files in {path.name}" if len(sources) > 1 else f"to {path.name}"
            total, matched = result["point_count"], result["qualified_count"]
            message = f"Exported {total:,} source points {destination}. Class 7: {matched:,}. Class 0: {total - matched:,}."
            details = f" TIN available in {result['meshed_tiles']:,} tiles."
        else:
            message = f"Exported {result['point_count']:,} fitted terrain vertices to {path.name}."
            details = ""
        host.status.setText(message)
        tiles = f" across {result['tiles']:,} tiles" if "tiles" in result else ""
        host.log(f"{message}{details} Read {result['returns']:,} returns{tiles}.")

    if sparse:
        label = "Building project TIN from class 7" if build_tin else "Cleaning and exporting class 7 ground"
        host.start_terrain_build(label, lambda progress, cancelled, resources:
                                 export_site_ground(project, ids, path, ground, progress, cancelled, cache,
                                                    fit_settings=settings if fit else None, classify_distance_m=distance_m,
                                                    tin_folder=tin_folder, resources=resources),
                                 complete)
        return
    title = "Classifying and exporting original LAS points" if classify else "Fitting and exporting the site terrain point cloud"
    host.start_terrain_build(title, lambda progress, cancelled, resources:
                             export_site_profiles(project, ids, path, settings, progress, cancelled, cache,
                                                  resources=resources, **kwargs),
                             complete)
