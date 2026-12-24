"""Terrain ribbon entry point for normal and elevation point sampling."""

from copy import deepcopy

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel

import dialogs
from geo_io import CoordinateFrame
from terrain_csf_ui import _default_name, _source_choices
from terrain_dip_workflow import TerrainSamplingSettings, build_terrain_samples
from terrain_source_layers import terrain_stage


def open_terrain_sample_points(host):
    title = "Compute normals and sample points"
    if host.thread is not None or host._saving:
        return
    project = host.project
    datasets = {item.id: item for item in project.datasets if not item.missing}
    saved = {}
    for model in project.tins:
        ids = tuple(model.raster_recipe.get("ground_layer_ids", ()))
        if ids and all(key in datasets and terrain_stage(datasets[key]).get("kind") == "ground" for key in ids):
            saved[model.name] = (ids, model)
    originals = _source_choices(project)
    choices = {f"{name} · saved ground": (keys, name) for name, (keys, _) in saved.items()}
    choices.update({f"{label} · original LAS": (keys, "") for label, keys in originals.items()})
    if not choices:
        host.on_error("Import a LAS or LAZ ground source to sample terrain points.", title)
        return
    try:
        frame = CoordinateFrame(project)
    except ValueError as error:
        host.on_error(str(error), title)
        return
    model = host.site_tins.selected()
    active = set(host.active_las_ids())
    selected = next((data for data in choices.values() if model and data[1] == model.name), None)
    if selected is None:
        selected = next((data for data in choices.values() if active.intersection(data[0])), None)
    box, layout = dialogs.dialog(host, title, 505, 320)
    box.setObjectName("terrainDipDialog")
    form = QFormLayout()
    layout.addLayout(form)
    source = dialogs.choice(choices, selected)
    source.setObjectName("terrainDipSource")
    form.addRow("Source", source)
    ground = dialogs.choice({"LAS ground class 2": "class2", "All returns from a ground-only cloud": "all"})
    ground.addItem("Saved ground returns", "saved")
    saved_index = ground.findData("saved")
    ground.model().item(saved_index).setEnabled(False)
    ground.setObjectName("terrainDipGroundInput")
    form.addRow("Ground records", ground)
    default = TerrainSamplingSettings()
    xy, z = frame.horizontal_factor, frame.vertical_factor
    xy_unit, z_unit = dialogs.UNIT_SUFFIX[frame.horizontal_unit], dialogs.UNIT_SUFFIX[frame.vertical_unit]

    def distance(label, key, meters, factor=xy, unit=xy_unit):
        widget = dialogs.number(meters / factor, .0001 / factor, 1000. / factor, digits=5)
        widget.setObjectName(key)
        widget.setSuffix(f" {unit}")
        form.addRow(label, widget)
        return widget

    disk = distance("Poisson disk spacing", "terrainDipDiskSpacing", default.disk_spacing_m)
    spacing = distance("Shared XY sample spacing", "terrainDipSampleSpacing", default.sample_spacing_m)
    spacing.setToolTip("Controls the horizontal spacing for both Angle Points and Elevation Points.")
    cell = distance("Starting cell / elevation interval", "terrainDipCell", default.starting_cell_m, z, z_unit)
    cell.setToolTip("Sets the elevation band interval and the statistical outlier threshold.")
    elevation_tolerance = .05 * .3048 / z
    note = QLabel("Angle bands span 2° to 90° in 2° steps (±0.25°). Dip direction is measured clockwise from grid north. "
                  f"Elevation bands use the starting cell interval with a ±{elevation_tolerance:.5g} {z_unit} window. "
                  "Both point layers keep their measured XYZ.")
    note.setWordWrap(True)
    layout.addWidget(note)

    def update_source():
        _, name = source.currentData()
        ground.setCurrentIndex(saved_index if name else 0)
        ground.setEnabled(not name)
        model = saved[name][1] if name else None
        settings = (model.raster_recipe.get("settings", {}) if model else
                    project.settings.get("csf_raster_terrain_settings", {}))
        cell.setValue(settings.get("resolution_m", default.starting_cell_m) / z)

    source.currentIndexChanged.connect(update_source)
    update_source()
    buttons = dialogs.action_buttons(box, layout)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Compute")
    if box.exec() != QDialog.DialogCode.Accepted:
        return
    ids, tin_name = source.currentData()
    base_names = (f"{tin_name or _default_name(project)}NormComputed", "Angle Points", "Elevation Points")
    used = {item.name.casefold() for item in project.datasets}
    names, suffix = base_names, 2
    while any(name.casefold() in used for name in names):
        names, suffix = tuple(f"{name} {suffix}" for name in base_names), suffix + 1
    normal_name, angle_name, elevation_name = names
    settings = TerrainSamplingSettings(disk.value() * xy, spacing.value() * xy, cell.value() * z)
    ground_input = ground.currentData()
    snapshot, folder = deepcopy(project), host._temporary_workspace()

    def commit(result):
        layers = [layer for layer in (result.normal_layer, result.angle_layer, result.elevation_layer) if layer is not None]
        for layer in layers:
            layer.visible = False
        host.project.datasets.extend(layers)
        host.project.add_history("Compute terrain normals and sample points", name=normal_name, **result.history)
        preferred = result.angle_layer if result.history["angle_point_count"] else result.elevation_layer
        host.explorer_tabs.setCurrentWidget(host.sources_page)
        host._refresh_datasets(prefer=preferred.id)
        host._changed()
        summary = (f"{result.history['angle_point_count']:,} angle points · "
                   f"{result.history['elevation_point_count']:,} elevation points · "
                   f"{result.history['valid_count']:,} of {result.history['point_count']:,} source rows with normals")
        host.log(summary)
        if result.normal_layer is None:
            host.log("The ground had no supported TIN at the chosen disk spacing. Elevation sampling still ran.")
        host.status.setText(f"{summary}. Save the project to keep these results.")

    host.start_terrain_build(title, lambda progress, cancelled, resources: build_terrain_samples(
        snapshot, ids, ground_input, normal_name, folder, settings, progress, cancelled, resources,
        angle_name=angle_name, elevation_name=elevation_name), commit)
