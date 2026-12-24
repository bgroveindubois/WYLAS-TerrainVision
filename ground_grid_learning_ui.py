"""Offer site ground-grid settings from the saved manual learning profile."""

from copy import deepcopy
from pathlib import Path
from sqlite3 import Error as DatabaseError

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QLabel, QMessageBox

import dialogs
from geo_io import CoordinateFrame
from site_profile_export import SiteProfileSettings
from tool_settings import project_setting
from topo_ground_sampling import DEFAULT_GROUND_ANGLE_DEG, MAX_GROUND_ANGLE_DEG
from topo_profiles import SECTION_PRESETS


_TITLE = "Suggest site ground grid"
_DEFAULT_SPACING_M = .6096
_CSV_FILTER = "Ground point CSV (*.csv)"


def open_learned_ground_grid(host):
    """Preview configurable learned defaults and export a candidate site grid to CSV."""
    if host.thread is not None or host._saving:
        host.status.setText("Wait for the current operation or cancel it.")
        return
    ids = tuple(host.active_las_ids())
    sources = [item for item in host.project.datasets if item.id in ids and item.kind in {"LAS", "LAZ"}]
    if not sources or any(item.missing for item in sources):
        host.on_error("Choose an available LAS or LAZ cloud or group in the rendering targets.", _TITLE)
        return

    from feature_library import ground_grid_profile
    from topo_site_ground_grid import export_site_ground_grid

    learning = host.feature_learning
    sensor = learning.sensor_for_source_ids(ids)
    try:
        frame = CoordinateFrame(host.project, host.project.primary or sources[0])
        learned = ground_grid_profile(learning.path, sensor) if learning.path and learning.library_id else None
    except (OSError, ValueError, DatabaseError) as error:
        host.on_error(str(error), _TITLE)
        return

    workspace = host.drafting.workspace
    current = workspace._read_settings() if workspace is not None else {}
    defaults = SiteProfileSettings()
    fields = (
        ("tile_size_m", "Tile size", project_setting(host.project.settings, "tile_size_m"), .1, 10_000.),
        ("overlap_m", "Overlap on each edge", project_setting(host.project.settings, "tile_overlap_m"), 0., 1000.),
        ("interval_m", "Section interval", current.get("section_interval_m", defaults.interval_m), .001, 1000.),
        ("thickness_m", "Section thickness", current.get("section_thickness_m", defaults.thickness_m), .001, 100.),
        ("tolerance_m", "Fit tolerance", current.get("section_tolerance_m", defaults.tolerance_m), .0001, 10.),
    )
    box, root = dialogs.dialog(host, _TITLE, 520, 370)
    if learned:
        sessions, examples = learned["sessions"], learned["examples"]
        text = f"{sensor} · {examples:,} saved ground points from {sessions:,} brush sessions."
    else:
        text = f"{sensor} · Default grid settings. Save accepted brush examples for this sensor to learn settings."
    info = QLabel(text)
    info.setTextFormat(Qt.TextFormat.PlainText)
    info.setWordWrap(True)
    root.addWidget(info)
    factor = frame.horizontal_factor
    suffix = f" {dialogs.UNIT_SUFFIX[frame.horizontal_unit]}"
    form = QFormLayout()
    root.addLayout(form)
    spacing_m = learned["spacing_m"] if learned else _DEFAULT_SPACING_M
    spacing = dialogs.number(spacing_m / factor, .01 / factor, 1000. / factor, digits=5)
    spacing.setSuffix(suffix)
    spacing.setObjectName("learnedGroundSpacing")
    form.addRow("Point spacing", spacing)
    angle_value = learned["max_angle_deg"] if learned else DEFAULT_GROUND_ANGLE_DEG
    angle = dialogs.number(angle_value, 0., MAX_GROUND_ANGLE_DEG, digits=2)
    angle.setSuffix("°")
    angle.setObjectName("learnedGroundMaxAngle")
    angle.setToolTip("Limit how much the slope angle can change between neighboring terrain triangles.")
    form.addRow("Max. angle change", angle)
    controls = {}
    for field, label, value, minimum, maximum in fields:
        control = dialogs.number(value / factor, minimum / factor, maximum / factor, digits=4)
        control.setObjectName(f"learnedGround_{field}")
        control.setSuffix(suffix)
        form.addRow(label, control)
        controls[field] = control
    preset = QComboBox(objectName="learnedGroundPreset")
    for key, (title, _) in SECTION_PRESETS.items():
        preset.addItem(title, key)
    preset.setCurrentIndex(max(0, preset.findData(current.get("section_preset", defaults.preset))))
    form.addRow("Fit preset", preset)
    cleanup = QCheckBox("Remove isolated profile outliers", objectName="learnedGroundRemoveProfileOutliers")
    cleanup.setChecked(current.get("remove_profile_outliers", defaults.remove_profile_outliers))
    cleanup.setToolTip("Apply one cleanup pass after fitting both directions. Fit tolerance sets the minimum height difference.")
    form.addRow(cleanup)
    hint = QLabel("Export candidate ground points in project XYZ for review or import.")
    hint.setWordWrap(True)
    root.addWidget(hint)
    dialogs.action_buttons(box, root)
    while box.exec() == QDialog.DialogCode.Accepted:
        settings = SiteProfileSettings(**{key: control.value() * factor for key, control in controls.items()},
                                       preset=preset.currentData(), remove_profile_outliers=cleanup.isChecked())
        try:
            settings.validate()
        except ValueError as error:
            host.on_error(str(error), _TITLE)
        else:
            break
    else:
        return
    filename, _ = QFileDialog.getSaveFileName(host, "Export site ground grid",
                                               str(Path(host._project_folder()) / "site-ground-grid.csv"), _CSV_FILTER)
    if not filename:
        return
    path = Path(filename)
    if path.suffix.lower() != ".csv":
        path = path.with_suffix(".csv")
        if path.exists() and QMessageBox.question(
            host, "Replace ground grid?", f"Replace {path.name}?"
        ) != QMessageBox.StandardButton.Yes:
            return
    step, limit = spacing.value() * factor, angle.value()
    project = deepcopy(host.project)
    try:
        cache = host._cache()
    except OSError as error:
        host.on_error(str(error), _TITLE)
        return

    def complete(result):
        note = f"Exported {result['point_count']:,} candidate ground points to {path.name}."
        host.status.setText(note)
        host.log(f"{note} Sampled {result['surfaced_tiles']:,} terrain tiles.")

    host._start("Sampling the site ground grid",
                lambda progress, cancelled: export_site_ground_grid(
                    project, ids, path, settings, spacing_m=step, max_angle_deg=limit,
                    progress=progress, cancelled=cancelled, cache_dir=cache),
                complete)
