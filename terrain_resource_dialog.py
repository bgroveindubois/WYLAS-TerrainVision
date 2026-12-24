"""Terrain hardware and application-wide resource preferences."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QSlider, QSpinBox, QWidget

import dialogs
from terrain_resources import (CPU_KEY, DEFAULT_GRAPHICS_POINTS, GIB, GRAPHICS_KEY, GRAPHICS_POINTS_KEY, RAM_KEY,
                               TerrainHardware)


def _budget_control(name, maximum, value, suffix=""):
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    slider = QSlider(Qt.Orientation.Horizontal, objectName=f"terrain{name}Slider")
    field = QSpinBox(objectName=f"terrain{name}Budget")
    for control in slider, field:
        control.setRange(1, maximum)
        control.setValue(value)
        layout.addWidget(control, 1 if control is slider else 0)
    field.setSuffix(suffix)
    field.setKeyboardTracking(False)
    slider.valueChanged.connect(field.setValue)
    field.valueChanged.connect(slider.setValue)
    return row, slider, field


def open_terrain_resources(host):
    hardware = TerrainHardware.detect()
    cpu_value, ram_value = hardware.budgets(host.prefs)
    box, root = dialogs.dialog(host, "Terrain resource limits", 535, 305)
    box.setObjectName("terrainResourceLimits")
    hardware_label = QLabel(f"{hardware.cpu_count:,} logical processors available  ·  "
                            f"{hardware.total_bytes / GIB:,.1f} GiB installed RAM")
    root.addWidget(hardware_label)
    form = QFormLayout()
    root.addLayout(form)
    cpu_row, cpu_slider, cpu = _budget_control("Cpu", hardware.cpu_count, cpu_value)
    ram_row, ram_slider, ram = _budget_control("Ram", hardware.ram_gib, ram_value, " GiB")
    cpu_slider.setAccessibleName("Terrain CPU worker limit")
    cpu.setAccessibleName("Terrain CPU worker limit")
    ram_slider.setAccessibleName("Terrain RAM limit")
    ram.setAccessibleName("Terrain RAM limit")
    form.addRow("CPU workers", cpu_row)
    form.addRow("RAM budget", ram_row)
    available = QLabel(objectName="terrainEffectiveRam", wordWrap=True)
    root.addWidget(available)

    def refresh_ram():
        plan = hardware.plan(cpu.value(), ram.value())
        available.setText(f"Usable with current memory headroom  ·  {plan.memory_bytes / GIB:,.1f} GiB")

    ram.valueChanged.connect(refresh_ram)
    refresh_ram()
    graphics = QCheckBox("Reduce graphics load during terrain builds", objectName="terrainProtectGraphics")
    graphics.setChecked(host.prefs.value(GRAPHICS_KEY, True, type=bool))
    graphics.setToolTip("Use a lightweight cloud preview and defer drawing the TIN layers while terrain is processing.")
    root.addWidget(graphics)
    graphics_form = QFormLayout()
    graphics_points = QSpinBox(objectName="terrainGraphicsPreviewPointsBudget")
    graphics_points.setRange(1_000, 2_000_000)
    graphics_points.setSingleStep(10_000)
    graphics_points.setGroupSeparatorShown(True)
    graphics_points.setValue(host.prefs.value(GRAPHICS_POINTS_KEY, DEFAULT_GRAPHICS_POINTS, type=int))
    graphics_points.setEnabled(graphics.isChecked())
    graphics_points.setToolTip("Limit the points drawn while terrain work runs. The regular point budget returns afterward.")
    graphics.toggled.connect(graphics_points.setEnabled)
    graphics_form.addRow("Graphics preview points", graphics_points)
    root.addLayout(graphics_form)
    note = QLabel("Builds use up to these limits as work allows. Changes apply to your next build and are saved for future projects.",
                  wordWrap=True)
    root.addWidget(note)
    dialogs.action_buttons(box, root)
    if box.exec() == QDialog.DialogCode.Accepted:
        host.prefs.setValue(CPU_KEY, cpu.value())
        host.prefs.setValue(RAM_KEY, ram.value())
        host.prefs.setValue(GRAPHICS_KEY, graphics.isChecked())
        host.prefs.setValue(GRAPHICS_POINTS_KEY, graphics_points.value())
    box.deleteLater()
