"""Desktop controls for the raster terrain build and its editable construction steps."""

from copy import deepcopy
from dataclasses import asdict
from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMenu, QPushButton, QScrollArea, QSpinBox,
                               QWidget)

import dialogs
from geo_io import CoordinateFrame
from terrain_csf_build import (CsfRasterSettings, OPERATIONS, build_csf_raster_terrain,
                               original_terrain_sources, update_raster_tin_operations)
from terrain_ground_sampling import OCTREE_MAX_LEVEL, terrain_octree_cell_size


_DEFAULTS = "csf_raster_terrain_settings"
_KEY = Qt.ItemDataRole.UserRole
_GROUND_INPUTS = {"Classify with CSF": "csf", "Use LAS ground class 2": "class2",
                  "Use all returns from a ground-only cloud": "all"}
_GROUND_LABELS = {"csf": "CSF ground", "class2": "LAS class 2 ground", "all": "ground-only cloud"}


def _source_choices(project):
    choices, groups = {}, {}
    for item in original_terrain_sources(project):
        key = item.group.strip().casefold()
        if key:
            groups.setdefault(key, []).append(item)
        else:
            label = item.name if item.name not in choices else f"{item.name} · {item.path.name}"
            choices[label] = (item.id,)
    for members in groups.values():
        choices[f"{members[0].group} · {len(members)} tiles"] = tuple(item.id for item in members)
    return choices


def _default_name(project):
    used = {model.name.casefold() for model in project.tins}
    names = [item.name.casefold() for item in project.datasets if item.metadata.get("terrain_stage")]
    index = 1
    while f"tin{index}" in used or any(name.startswith(f"tin{index}_") for name in names):
        index += 1
    return f"Tin{index}"


def _publish_layers(host, layers):
    from topo_render import TopoSource

    replacements = {layer.id: layer for layer in layers}
    host.project.datasets = [replacements.pop(layer.id, layer) for layer in host.project.datasets]
    host.project.datasets.extend(replacements.values())
    frame = CoordinateFrame(host.project)
    for layer in layers:
        if layer.kind in {"LAS", "LAZ"}:
            host.cloud_detail.sources[layer.id] = TopoSource(layer, frame, ram_cache=host.cloud_ram)


def open_csf_raster_build(host):
    if host.thread is not None or host._saving:
        return
    choices = _source_choices(host.project)
    if not choices:
        host.on_error("Import an original LAS or LAZ cloud before building terrain.", "Calculate terrain model")
        return
    try:
        frame = CoordinateFrame(host.project)
        defaults = CsfRasterSettings(**host.project.settings.get(_DEFAULTS, {}))
        defaults.validate()
    except (TypeError, ValueError) as error:
        host.on_error(str(error), "Calculate terrain model")
        return
    active = set(host.active_las_ids())
    active.update(item.metadata.get("terrain_stage", {}).get("source_id")
                  for item in host.project.datasets if item.id in active)
    selected = next((ids for ids in choices.values() if active.intersection(ids)), None)
    xy, z = frame.horizontal_factor, frame.vertical_factor
    xy_unit, z_unit = dialogs.UNIT_SUFFIX[frame.horizontal_unit], dialogs.UNIT_SUFFIX[frame.vertical_unit]
    box, layout = dialogs.dialog(host, "Calculate terrain model", 540, 600)
    box.setObjectName("csfRasterTerrainBuild")
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    fields = QWidget()
    form = QFormLayout(fields)
    scroll.setWidget(fields)
    layout.addWidget(scroll, 1)
    name = QLineEdit(_default_name(host.project), objectName="csfTerrainName")
    source = dialogs.choice(choices, selected)
    source.setObjectName("csfTerrainSource")
    form.addRow("TIN name", name)
    form.addRow("Source cloud", source)
    ground_input = dialogs.choice(_GROUND_INPUTS, defaults.ground_input)
    ground_input.setObjectName("csfTerrainGroundInput")
    ground_input.setToolTip("Use class 2 for a classified source, or all returns when the imported cloud "
                            "already contains only ground.")
    form.addRow("Ground input", ground_input)

    def field(caption, key, value, factor, unit, maximum, *, minimum=.0001, digits=5):
        widget = dialogs.number(value / factor, minimum / factor, maximum / factor, digits=digits)
        widget.setObjectName(key)
        widget.setSuffix(f" {unit}")
        form.addRow(caption, widget)
        return widget

    resolution = field("Starting mesh cell", "csfTerrainResolution", defaults.resolution_m, xy, xy_unit, 100.)
    cloth = field("Cloth cell", "csfTerrainCloth", defaults.cloth_size_m, xy, xy_unit, 10_000.)
    threshold = field("CSF distance threshold", "csfTerrainThreshold", defaults.csf_threshold_m, z, z_unit, 100.)
    linked = QCheckBox("Use the starting mesh cell for the CSF threshold", objectName="csfTerrainLinkedThreshold")
    linked.setChecked(defaults.cloth_threshold_m is None)
    form.addRow(linked)
    slope = QCheckBox("Slope processing", objectName="csfTerrainSlope")
    slope.setChecked(defaults.cloth_slope)
    form.addRow(slope)
    iterations = QSpinBox(objectName="csfTerrainIterations")
    iterations.setRange(1, 10_000)
    iterations.setValue(defaults.cloth_iterations)
    form.addRow("Cloth iterations", iterations)
    limit = field("Maximum raster fill span", "csfTerrainFillLimit", defaults.max_interpolation_m, xy, xy_unit, 100_000.)
    profile_reach = field("Breakline profile reach", "csfTerrainBreaklineProfileReach",
                          defaults.breakline_profile_reach_m, xy, xy_unit, 10_000.)
    profile_reach.setToolTip("Maximum horizontal reach on each side to the next filtered 9× ground point or surveyed edge.")
    wall_faces = QCheckBox("Enforce near-vertical walls", objectName="csfTerrainEnforceWallFaces")
    wall_faces.setChecked(defaults.enforce_wall_faces)
    wall_faces.setToolTip("Hold the surveyed crest of supported walls within 15° of vertical. When pairs compete "
                          "inside a 1 ft gap, prefer the most vertical supported crest and toe.")
    form.addRow(wall_faces)
    wall_cloth = QCheckBox("Filter crest and toe ground separately (CSF)", objectName="csfTerrainWallFlankCsf")
    wall_cloth.setToolTip("Apply the cloth settings separately to the measured ground on either side of a supported "
                          "wall. Surveyed breaklines keep their elevations.")
    form.addRow(wall_cloth)
    wall_cloth_override = defaults.wall_flank_csf
    minimum = QSpinBox(objectName="csfTerrainMinContourVertices")
    minimum.setRange(3, 2_147_483_647)
    minimum.setValue(defaults.min_contour_vertices)
    form.addRow("Minimum contour vertices", minimum)
    repair_spikes = QCheckBox("Repair isolated TIN spikes", objectName="csfTerrainRepairSpikes")
    repair_spikes.setChecked(defaults.repair_spikes)
    repair_spikes.setToolTip("Use nearby ground on the same side of surveyed edges to check sharp peaks and pits before tracing contours.")
    form.addRow(repair_spikes)
    contour_sor = QCheckBox("Filter contour outliers and rebuild TIN", objectName="csfTerrainContourSor")
    contour_sor.setChecked(defaults.contour_sor)
    contour_sor.setToolTip("Run statistical outlier removal on provisional contour samples, then rebuild with the hard surveyed breaklines.")
    form.addRow(contour_sor)
    contour_deflection = QCheckBox("Filter contour deflection and rebuild TIN", objectName="csfTerrainContourDeflection")
    contour_deflection.setChecked(defaults.contour_deflection)
    form.addRow(contour_deflection)
    deflection_limit = field("Maximum contour deflection", "csfTerrainDeflectionLimit",
                             defaults.contour_deflection_m or 0., xy, xy_unit, 100., minimum=0.)
    deflection_limit.setSpecialValueText("Starting mesh cell")
    deflection_limit.setToolTip("Horizontal distance from the arc fitted to the surrounding contour samples.")
    deflection_samples = QSpinBox(objectName="csfTerrainDeflectionSamples")
    deflection_samples.setRange(2, 16)
    deflection_samples.setValue(defaults.deflection_samples)
    form.addRow("Contour samples per side", deflection_samples)
    contour_straightening = QCheckBox("Straighten final contours", objectName="csfTerrainContourStraightening")
    contour_straightening.setChecked(defaults.contour_straightening)
    contour_straightening.setToolTip("Simplify eligible contour runs within the supported TIN. "
                                     "Survey crossings, coverage and contour elevations remain fixed.")
    form.addRow(contour_straightening)
    octree_level = QSpinBox(objectName="csfTerrainOctreeLevel")
    octree_level.setRange(1, OCTREE_MAX_LEVEL)
    octree_level.setValue(defaults.octree_level)
    octree_level.setToolTip("Higher levels give finer sampling when the cell size is linked.")
    form.addRow("Octree level", octree_level)
    linked_octree = QCheckBox("Link the sampling cell size to mesh resolution and level",
                             objectName="csfTerrainLinkedOctreeCell")
    linked_octree.setChecked(defaults.octree_cell_m is None)
    form.addRow(linked_octree)
    linked_cell = terrain_octree_cell_size(defaults.resolution_m, defaults.octree_level)
    octree_cell = field("Octree sampling cell", "csfTerrainOctreeCell",
                        linked_cell if defaults.octree_cell_m is None else defaults.octree_cell_m, xy, xy_unit,
                        terrain_octree_cell_size(100., 1), minimum=.00000001, digits=8)
    octree_cell.setToolTip("The filter keeps one ground point per occupied cubic cell.")
    preview = QLabel(wordWrap=True, objectName="csfTerrainResolutionPreview")
    layout.addWidget(preview)

    def sync():
        factor = resolution.value()
        classify = ground_input.currentData() == "csf"
        wall_cloth.setEnabled(wall_faces.isChecked())
        wall_cloth.setChecked(classify if wall_cloth_override is None else wall_cloth_override)
        use_cloth = classify or (wall_faces.isChecked() and wall_cloth.isChecked())
        if linked.isChecked():
            threshold.setValue(factor * xy / z)
        for control in (cloth, linked, slope, iterations):
            control.setEnabled(use_cloth)
        threshold.setEnabled(use_cloth and not linked.isChecked())
        if linked_octree.isChecked():
            octree_cell.setValue(terrain_octree_cell_size(factor, octree_level.value()))
        octree_cell.setEnabled(not linked_octree.isChecked())
        deflection_limit.setEnabled(contour_deflection.isChecked())
        deflection_samples.setEnabled(contour_deflection.isChecked())
        detail = (f"Min {factor:.5g} · Average {3 * factor:.5g} · Min {9 * factor:.5g} {xy_unit}\n"
                  f"Contour interval {factor * xy / (2 * z):.5g} {z_unit} · Vertex spacing "
                  f"{3 * factor:.5g} {xy_unit}")
        if contour_straightening.isChecked():
            detail += f"\nContour straightening · {3 * factor:.5g} {xy_unit} maximum XY movement"
        preview.setText(detail)

    def set_wall_cloth(enabled):
        nonlocal wall_cloth_override
        wall_cloth_override = enabled
        sync()

    ground_input.currentIndexChanged.connect(sync)
    resolution.valueChanged.connect(sync)
    linked.toggled.connect(sync)
    octree_level.valueChanged.connect(sync)
    linked_octree.toggled.connect(sync)
    contour_deflection.toggled.connect(sync)
    contour_straightening.toggled.connect(sync)
    wall_faces.toggled.connect(sync)
    wall_cloth.clicked.connect(set_wall_cloth)
    sync()
    performance = QPushButton("Resource limits…")
    performance.clicked.connect(host.terrain_resource_options)
    layout.addWidget(performance, alignment=Qt.AlignmentFlag.AlignLeft)
    buttons = dialogs.action_buttons(box, layout)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Build terrain")
    while box.exec() == QDialog.DialogCode.Accepted:
        label = name.text().strip()
        if (not label or any(model.name.casefold() == label.casefold() for model in host.project.tins)
                or any(layer.name.casefold().startswith(label.casefold() + "_") for layer in host.project.datasets
                       if layer.metadata.get("terrain_stage"))):
            host.on_error("Choose a unique name for this TIN and its generated stages.", "Calculate terrain model")
            continue
        settings = CsfRasterSettings(
            ground_input=ground_input.currentData(),
            resolution_m=resolution.value() * xy, cloth_size_m=cloth.value() * xy,
            cloth_threshold_m=None if linked.isChecked() else threshold.value() * z,
            cloth_slope=slope.isChecked(), cloth_iterations=iterations.value(),
            max_interpolation_m=limit.value() * xy, min_contour_vertices=minimum.value(),
            breakline_profile_reach_m=profile_reach.value() * xy,
            repair_spikes=repair_spikes.isChecked(),
            contour_sor=contour_sor.isChecked(),
            enforce_wall_faces=wall_faces.isChecked(), contour_deflection=contour_deflection.isChecked(),
            wall_flank_csf=wall_cloth_override,
            contour_deflection_m=deflection_limit.value() * xy or None,
            deflection_samples=deflection_samples.value(),
            contour_straightening=contour_straightening.isChecked(),
            octree_level=octree_level.value(), octree_cell_m=None if linked_octree.isChecked()
            else octree_cell.value() * xy)
        source_ids = tuple(source.currentData())
        break
    else:
        return
    project = deepcopy(host.project)
    folder = host._temporary_workspace()

    def commit(result):
        _publish_layers(host, result.layers)
        host.project.tins.append(result.model)
        host.project.settings[_DEFAULTS] = asdict(settings)
        host.project.add_history("Build project TIN", tin_id=result.model.id, name=result.model.name,
                                 workflow="Raster terrain", **result.report)
        ground = result.model.raster_recipe["ground_layer_ids"]
        from processing import GRADEBREAK_TERRAIN_IDS

        host.project.settings[GRADEBREAK_TERRAIN_IDS] = list(ground)
        host._refresh_datasets(prefer=ground[0])
        host.select_survey_cloud(ground)
        host.site_tins.refresh(prefer=result.model.id)
        host.explorer_tabs.setCurrentWidget(host.site_tins.page)
        host._changed()
        summary = (f"{result.model.name} · {result.report['ground_count']:,} {_GROUND_LABELS[settings.ground_input]} returns · "
                   f"{result.model.face_count:,} faces · {result.model.contour_count:,} contours")
        host.log(summary)
        if result.report["applied_breakline_count"]:
            host.log(f"Hard breakline stations · {result.report['breakline_spacing_m'] / xy:.5g} {xy_unit} spacing")
        host.log(f"Gap fill · {result.report['added_breakline_fill_points']:,} surveyed breakline fill cells within "
                 f"{result.report['breakline_fill_distance_m'] / xy:.5g} {xy_unit} · "
                 f"{result.report['added_raster_fill_points']:,} raster fallback cells")
        if constrained := result.report.get("added_constrained_breakline_fill_points", 0):
            host.log(f"Hard-station interpolation · {constrained:,} gap cells supported by the surveyed edges and ground.")
        if unresolved := result.report["unresolved_breakline_crossings"]:
            host.log(f"Surveyed crossings to review · {unresolved:,} with conflicting elevations and inconclusive ground support.")
        if walls := result.report["reordered_wall_sections"]:
            host.log(f"Wall connections · {walls:,} modeled sections aligned with the ground on both sides.")
        if settings.filter_wall_flanks:
            host.log(f"Wall cloth filter · {result.report.get('wall_csf_flanks', 0):,} supported flanks checked · "
                     f"{result.report.get('wall_csf_rejected', 0):,} suspect ground cells omitted")
        if skipped := result.report.get("spike_repair_skipped_reason"):
            host.log(skipped)
        elif settings.repair_spikes:
            host.log(f"Final TIN spike check · {result.report['lowered_tin_spikes']:,} peaks lowered · "
                     f"{result.report['raised_tin_pits']:,} pits raised")
        if settings.contour_sor:
            host.log(f"Contour outlier check · {result.report['contour_sor_rejected']:,} of "
                     f"{result.report['contour_sor_samples']:,} contour samples flagged")
        if settings.contour_deflection:
            host.log(f"Contour deflection check · {result.report['contour_deflection_rejected']:,} samples flagged · "
                     f"{settings.max_contour_deflection_m / xy:.5g} {xy_unit} maximum deflection · "
                     f"{settings.deflection_samples} neighbors per side")
        if settings.contour_sor or settings.contour_deflection:
            if replaced := result.report["contour_sor_removed_ground"]:
                host.log(f"Contour rebuild · {replaced:,} ground vertices removed · "
                         f"{result.report['contour_sor_inserted_samples']:,} retained contour samples used · "
                         f"{result.report['contour_sor_rebuilt_regions']:,} patches rebuilt")
            if skipped := result.report.get("contour_sor_skipped_reason"):
                host.log(skipped)
        if straightened := result.report.get("contour_straightened_paths", 0):
            host.log(f"Static contours straightened · {straightened:,} paths")
        if rejected_sectors := result.report.get("rejected_junction_sectors", 0):
            host.log(f"Junction sectors skipped · {rejected_sectors:,} where nearby measured ground disagreed with the surveyed grade.")
        if unfilled := result.report.get("unfilled_cells", 0):
            outside = result.report["unfilled_outside_guide_hull"]
            rejected = result.report["unfilled_inside_guide_hull"]
            host.log(f"Combined ground has {unfilled:,} empty 9× cells · {outside:,} outside the contour guides · "
                     f"{rejected:,} inside the guide extent without an eligible interpolation face.")
        host.log("Terrain stage counts · " + ", ".join(f"{key}: {value:,}" for key, value in result.report.items()
                                                       if isinstance(value, int) and not isinstance(value, bool)))
        host.status.setText("Built " + summary + ". Save to keep the terrain and its stages.")
        host._refresh_preview(fit=False)

    host.start_terrain_build("Building raster terrain", lambda progress, cancelled, resources:
                             build_csf_raster_terrain(project, source_ids, label, folder, settings, progress,
                                                      cancelled, resources), commit)


class TerrainConstructionEdits:
    def __init__(self, explorer, layout):
        self.explorer = explorer
        self.host = explorer.host
        self.rows = QListWidget(objectName="terrainConstructionEdits")
        self.rows.setMaximumHeight(116)
        self.rows.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.rows.customContextMenuRequested.connect(self._menu)
        layout.addWidget(self.rows)
        self.rows.hide()

    def refresh(self, model):
        recipe = model.raster_recipe if model is not None else {}
        self.rows.setVisible(bool(recipe))
        self.rows.clear()
        if not recipe:
            return
        base = next((layer.name for layer in self.host.project.datasets if layer.id == recipe.get("base_layer_id")), "")
        for key, text in OPERATIONS:
            active = bool(recipe[key])
            label = (f"Added {base}" if base else "Add base file…") if key == "base_layer_id" else text
            row = QListWidgetItem(label if active or key == "base_layer_id" else f"{label} · Off")
            row.setData(_KEY, key)
            self.rows.addItem(row)

    def _menu(self, position):
        model = self.explorer.selected()
        if model is None or not model.raster_recipe or self.explorer._busy():
            return
        row = self.rows.itemAt(position)
        key = row.data(_KEY) if row is not None else None
        menu = QMenu(self.rows, objectName="terrainConstructionEditMenu")
        menu.addAction("Add base file…", self.choose_base).setObjectName("terrainAddBaseFile")
        if key and model.raster_recipe[key]:
            empty = "" if key == "base_layer_id" else False
            menu.addAction("Delete edit", partial(self._update, {key: empty})).setObjectName("terrainDeleteBuildEdit")
        elif key and key != "base_layer_id":
            menu.addAction("Apply edit", partial(self._update, {key: True})).setObjectName("terrainApplyBuildEdit")
        if model.brush_versions:
            menu.addSeparator()
            menu.addAction("Undo terrain edit", partial(self._revision, -1)).setEnabled(model.brush_index > 0)
            menu.addAction("Redo terrain edit", partial(self._revision, 1)).setEnabled(
                model.brush_index + 1 < len(model.brush_versions))
        menu.exec(self.rows.viewport().mapToGlobal(position))

    def _revision(self, direction):
        from project_tin import select_tin_version

        model = self.explorer.selected()
        if model is None or self.explorer._busy():
            return
        try:
            revised = select_tin_version(model, model.brush_index + direction)
        except (OSError, ValueError) as error:
            self.host.on_error(str(error), "Terrain construction history")
            return
        self.explorer._replace(revised)
        self.host.project.add_history("Undo terrain edit" if direction < 0 else "Redo terrain edit",
                                      tin_id=model.id, revision=revised.brush_index)
        self.host._changed()
        self.explorer.refresh(prefer=model.id)

    def choose_base(self):
        model = self.explorer.selected()
        if model is None or not model.raster_recipe or self.explorer._busy():
            return
        keys = set(model.raster_recipe["stage_ids"].values())
        candidates = {layer.name: layer.id for layer in self.host.project.datasets if layer.id in keys
                      and not layer.missing and layer.metadata.get("terrain_stage", {}).get("kind") == "points"
                      and layer.metadata.get("point_count", 0) >= 3}
        if not candidates:
            self.host.on_error("No available point stage can be used for this TIN.", "Add terrain base file")
            return
        names = list(candidates)
        current = next((index for index, identifier in enumerate(candidates.values())
                        if identifier == model.raster_recipe["base_layer_id"]), 0)
        selected, accepted = QInputDialog.getItem(self.host, "Add terrain base file", "Raster build stage", names,
                                                  current, False)
        if accepted and candidates[selected] != model.raster_recipe["base_layer_id"]:
            self._update({"base_layer_id": candidates[selected]})

    def _update(self, changes):
        model = self.explorer.selected()
        if model is None or self.explorer._busy():
            return
        host = self.host
        project = deepcopy(host.project)
        folder = host._temporary_workspace()

        def commit(result):
            self.explorer._replace(result.model)
            if result.layers:
                _publish_layers(host, result.layers)
                host._refresh_datasets()
            host.project.add_history("Edit terrain construction", tin_id=model.id, changes=changes, **result.report)
            host._changed()
            self.explorer.refresh(prefer=model.id)
            host.status.setText("Updated terrain construction. Save to keep the edit.")

        host.start_terrain_build("Updating terrain construction", lambda progress, cancelled, resources:
                                 update_raster_tin_operations(project, model, folder, changes, progress, cancelled,
                                                               resources), commit)
