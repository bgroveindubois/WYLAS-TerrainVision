"""Qt forms for extraction, coordinate reference systems, review, and CAD mapping."""

import json
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from pyproj import CRS, database
from pyproj.enums import PJType

from draft_imagery import IMAGERY_KIND
from geo_io import CoordinateFrame, crs_description
from project_data import LayerRule
from setting_widgets import SettingFields
from tool_settings import EXTRACTION_FIELDS, PROJECT_FIELDS


UNITS = {"Automatic": "auto", "Meters": "meter", "International feet": "foot", "US survey feet": "us_survey_foot"}
UNIT_NAMES = {value: label for label, value in UNITS.items()}
UNIT_SUFFIX = {"meter": "m", "foot": "ft", "us_survey_foot": "ftUS"}
CAPTURE_SENSOR_RECENT = "captureSensorRecent"


def choice(items, value=None):
    combo = QComboBox()
    for label, key in items.items() if isinstance(items, dict) else ((item, item) for item in items):
        combo.addItem(label, key)
    index = combo.findData(value)
    if index >= 0:
        combo.setCurrentIndex(index)
    return combo


def number(value, minimum, maximum, digits=4):
    spin = QDoubleSpinBox()
    spin.setDecimals(digits)
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    return spin


def dialog(parent, title, width=490, height=260):
    box = QDialog(parent)
    box.setWindowTitle(title)
    box.resize(width, height)
    root = QVBoxLayout(box)
    root.setContentsMargins(20, 16, 20, 16)
    root.setSpacing(12)
    return box, root


def action_buttons(box, root):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(box.accept)
    buttons.rejected.connect(box.reject)
    root.addWidget(buttons)
    return buttons


def contour_island_area(frame, value_m2, object_name):
    field = number(value_m2 / frame.horizontal_factor**2, 0., 1e12, 4)
    field.setObjectName(object_name)
    field.setSuffix(f" {UNIT_SUFFIX[frame.horizontal_unit]}²")
    field.setSpecialValueText("Off")
    field.setToolTip("Omit closed contours smaller than this horizontal area. Open contours are kept.")
    return field


def contour_vertex_spacing(frame, value_m, object_name):
    field = number(value_m / frame.horizontal_factor, 0., 1_000_000. / frame.horizontal_factor, 6)
    field.setObjectName(object_name)
    field.setSuffix(f" {UNIT_SUFFIX[frame.horizontal_unit]}")
    field.setSpecialValueText("Off")
    field.setToolTip("Reduce close vertices along output contour lines. Enter zero to use the original spacing.")
    return field


def raster_contour_settings(parent, models, frame, interval, min_vertices, min_area_m2, min_spacing_m):
    from terrain_products import DEFAULT_MIN_CONTOUR_VERTICES

    box, root = dialog(parent, "Generate raster contours", 470, 265)
    form = QFormLayout()
    model = choice(models, "smoothed")
    model.setObjectName("contourGroundModel")
    units = UNIT_NAMES.get(frame.vertical_unit, frame.vertical_unit)
    spacing = number(interval, .00001, 10_000, 5)
    spacing.setObjectName("contourInterval")
    vertices = QSpinBox(objectName="minContourVertices")
    vertices.setRange(DEFAULT_MIN_CONTOUR_VERTICES, 2**31 - 1)
    vertices.setValue(min_vertices)
    vertices.setToolTip("Skip joined contour lines with fewer vertices. The closing vertex of a loop counts once.")
    form.addRow("Ground model", model)
    form.addRow(f"Vertical interval ({units.lower()})", spacing)
    form.addRow("Minimum contour vertices", vertices)
    area = contour_island_area(frame, min_area_m2, "minContourIslandArea")
    form.addRow("Minimum closed contour area", area)
    spacing_xy = contour_vertex_spacing(frame, min_spacing_m, "minContourVertexSpacing")
    form.addRow("Minimum contour vertex spacing", spacing_xy)
    root.addLayout(form)
    hint = QLabel("For gap interpolation and surveyed breaklines, use Calculate terrain model.", wordWrap=True)
    root.addWidget(hint)
    action_buttons(box, root).button(QDialogButtonBox.StandardButton.Ok).setText("Generate")
    if box.exec() == QDialog.DialogCode.Accepted:
        return (model.currentData(), spacing.value(), vertices.value(), area.value() * frame.horizontal_factor**2,
                spacing_xy.value() * frame.horizontal_factor)
    return None


@lru_cache(maxsize=1)
def epsg_records():
    entries = database.query_crs_info(auth_name="EPSG", pj_types=[PJType.PROJECTED_CRS, PJType.GEOGRAPHIC_2D_CRS,
                                                                 PJType.GEOGRAPHIC_3D_CRS, PJType.COMPOUND_CRS])
    records = []
    for entry in entries:
        region = entry.area_of_use.name if entry.area_of_use else ""
        name = entry.name.casefold()
        projected = entry.type == PJType.PROJECTED_CRS
        unit = ""
        if projected:
            if "(ftus" in name or "us survey foot" in name:
                unit = "ftus us survey foot feet"
            elif "(ft" in name or "(foot" in name:
                unit = "ftint international foot feet"
            else:
                unit = "metre meter meters"
        region_key = region.casefold()
        state_plane = "spcs" in name or (projected and "united states" in region_key and "nad" in name
                                         and not any(word in name for word in ("utm", "albers", "conus", "us national")))
        terms = f"{entry.code} {name} {region_key} {unit} {'stateplane spcs' if state_plane else ''}"
        records.append((entry.code, entry.name, terms))
    return records


def select_crs(parent, existing="", *, preferences=None):
    if preferences is None:
        preferences = QSettings("WYLAS", "Terrain Vision")
    catalog = {f"EPSG:{code}": (name, keywords) for code, name, keywords in epsg_records()}
    stored = preferences.value("crsFavorites", [])
    if isinstance(stored, str):
        stored = [stored]
    favorites = dict.fromkeys(value for value in stored if isinstance(value, str) and value in catalog) if isinstance(stored, list) else {}

    box, root = dialog(parent, "Select an EPSG coordinate system", 630, 520)
    search = QLineEdit(objectName="crsSearch")
    search.setPlaceholderText("EPSG number, name, datum, State Plane, UTM zone or region")
    search.setClearButtonEnabled(True)
    root.addWidget(search)
    results = QListWidget(objectName="crsResults")
    root.addWidget(results, 1)
    detail = QLabel()
    detail.setWordWrap(True)
    favorite_toggle = QPushButton("Pin favorite", objectName="crsFavoriteToggle")
    favorite_toggle.setAutoDefault(False)
    summary = QHBoxLayout()
    summary.addWidget(detail, 1)
    summary.addWidget(favorite_toggle, alignment=Qt.AlignmentFlag.AlignTop)
    root.addLayout(summary)
    buttons = action_buttons(box, root)
    accept = buttons.button(QDialogButtonBox.StandardButton.Ok)
    accept.setDefault(True)
    clear = buttons.addButton("Use local engineering coordinates", QDialogButtonBox.ButtonRole.ResetRole)
    automatic = buttons.addButton("Use automatic", QDialogButtonBox.ButtonRole.ResetRole)
    selected = [None]

    def update_search(query, keep=None):
        terms = query.casefold().replace("epsg:", "").replace("state plane", "stateplane").replace("us survey feet", "ftus")
        terms = terms.replace("international feet", "ftint").replace("meters", "metre").replace("/", " ").split()
        if keep is None:
            exact = f"EPSG:{query.strip().upper().removeprefix('EPSG:').strip()}"
            if exact in catalog:
                keep = exact

        def matches(value):
            return all(term in catalog[value][1] for term in terms)

        priority = dict.fromkeys(value for value in favorites if matches(value))
        if keep in catalog and matches(keep):
            priority.setdefault(keep)
        selection = 0
        codes = list(priority)
        for value in catalog:
            if len(codes) >= 180:
                break
            if value not in priority and matches(value):
                codes.append(value)

        with QSignalBlocker(results):
            results.clear()
            for index, value in enumerate(codes):
                star = "★ " if value in favorites else ""
                item = QListWidgetItem(f"{star}{value}   {catalog[value][0]}")
                item.setData(Qt.ItemDataRole.UserRole, value)
                results.addItem(item)
                if value == keep:
                    selection = index
            if codes:
                results.setCurrentRow(selection)
        show_detail(results.currentItem())

    def show_detail(current, _prior=None):
        value = current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        selected[0] = value
        favorite_toggle.setEnabled(value is not None)
        favorite_toggle.setText("Unpin favorite" if value in favorites else "Pin favorite")
        accept.setEnabled(value is not None)
        if current is None:
            detail.setText("No coordinate systems match the search.")
            return
        crs = CRS.from_user_input(value)
        units = ", ".join(dict.fromkeys(axis.unit_name for axis in crs.axis_info))
        detail.setText(f"{crs.datum.name if crs.datum else 'Datum unspecified'}  ·  {units}\n{crs.area_of_use.name if crs.area_of_use else ''}")

    def toggle_favorite():
        value = selected[0]
        if value is None:
            return
        if value in favorites:
            del favorites[value]
        else:
            favorites[value] = None
        preferences.setValue("crsFavorites", list(favorites))
        preferences.sync()
        update_search(search.text(), keep=value)

    def use_default(value):
        selected[0] = value
        box.accept()

    search.textChanged.connect(update_search)
    results.currentItemChanged.connect(show_detail)
    results.itemDoubleClicked.connect(lambda _item: box.accept())
    favorite_toggle.clicked.connect(toggle_favorite)
    clear.clicked.connect(lambda: use_default("local"))
    automatic.clicked.connect(lambda: use_default(""))
    current = str(existing).strip().upper()
    if current.startswith("EPSG:") and current not in catalog:
        search.setText(current)
    else:
        update_search("", keep=current)
    search.setFocus()
    return selected[0] if box.exec() == QDialog.DialogCode.Accepted else None


def crs_button(parent, value, default_label="Automatic / local engineering", changed=None, *, preferences=None):
    current = [value or ""]

    def label():
        if not current[0]:
            return default_label
        if current[0] == "local":
            return "Local engineering coordinates"
        try:
            item = CRS.from_user_input(current[0])
            epsg = item.to_epsg()
            return f"EPSG:{epsg} · {item.name}" if epsg else item.name
        except ValueError:
            return str(current[0])

    button = QPushButton(label())

    def select():
        selected = select_crs(parent, current[0], preferences=preferences)
        if selected is not None:
            current[0] = selected
            button.setText(label())
            if changed:
                changed()

    button.clicked.connect(select)
    return button, current


def detected_crs_label(dataset):
    if not dataset.embedded_crs:
        return "No embedded CRS"
    info = crs_description(dataset.embedded_crs)
    name = info["name"] or "Unnamed source CRS"
    if name.casefold() in {"lengthunit", "local_cs"}:
        name = "Local engineering CRS"
    if info["authority"]:
        return f"{info['authority']} · {name}"
    return f"{name} · No EPSG identifier"


def _recent_capture_sensors(preferences):
    stored = preferences.value(CAPTURE_SENSOR_RECENT, []) if preferences is not None else []
    if isinstance(stored, str):
        stored = [stored]
    return [name.strip() for name in stored if isinstance(name, str) and name.strip()] if isinstance(stored, list) else []


def _capture_sensor_picker(dataset, importing, recent):
    existing = dataset.metadata.get("capture_sensor")
    current = existing.strip() if isinstance(existing, str) else ""
    if importing and not current and recent:
        current = recent[0]
    combo = QComboBox(objectName="sourceCaptureSensor")
    combo.setEditable(True)
    combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    combo.addItems(recent)
    if current and not any(name.casefold() == current.casefold() for name in recent):
        combo.addItem(current)
    combo.setCurrentIndex(combo.findText(current))
    combo.setEditText(current)
    combo.lineEdit().setPlaceholderText("Optional drone or sensor name")
    combo.lineEdit().setClearButtonEnabled(True)
    combo.setToolTip("Choose a remembered name or type one for this source. Feature Learning uses the source's sensor name.")
    return combo


def source_settings(parent, dataset, project=None, *, importing=False, validate=None, preferences=None):
    imagery = dataset.kind == IMAGERY_KIND
    is_las = dataset.kind in {"LAS", "LAZ"}
    title = ("Import imagery settings" if imagery else "Import source settings") if importing else "Dataset properties"
    box, root = dialog(parent, title, 625, 540)
    box.setObjectName("sourceSettings")
    form = QFormLayout()
    root.addLayout(form)
    name = QLineEdit(dataset.name)
    form.addRow("Name", name)
    source_path = str(dataset.metadata.get("decoded_ecw") or dataset.original_path or dataset.path)
    source = QLineEdit(source_path)
    source.setReadOnly(True)
    source.setCursorPosition(len(source_path))
    source.setToolTip(source_path)
    form.addRow("Source file", source)
    capture_sensor = None
    if is_las or imagery:
        recent_sensors = _recent_capture_sensors(preferences)
        capture_sensor = _capture_sensor_picker(dataset, importing, recent_sensors)
        form.addRow("Drone or sensor", capture_sensor)
    detected = detected_crs_label(dataset)
    detected_units = [f"{axis} {UNIT_NAMES[unit]}" for axis, key in (("XY", "horizontal_unit"), ("Z", "vertical_unit"))
                      if (unit := dataset.metadata.get(key)) in UNIT_SUFFIX and (axis == "XY" or not imagery)]
    indicator = QLabel(" · ".join([detected, *detected_units]))
    indicator.setWordWrap(True)
    form.addRow("Detected CRS", indicator)
    project_units = (None, None)
    if project is not None:
        try:
            frame = CoordinateFrame(project, project.primary or dataset)
            info = crs_description(frame.project_crs)
            project_units = frame.horizontal_unit, frame.vertical_unit
            project_unit_names = [f"XY {UNIT_NAMES[frame.horizontal_unit]}"]
            if not imagery:
                project_unit_names.append(f"Z {UNIT_NAMES[frame.vertical_unit]}")
            project_info = " · ".join(part for part in (info["authority"], info["name"], *project_unit_names) if part)
        except ValueError:
            project_info = "Review the project coordinate settings"
        summary = QLabel(project_info)
        summary.setWordWrap(True)
        form.addRow("Project frame", summary)
    project_mode = dataset.coordinate_mode in {"project", "project_units"}
    mode = choice({"Use project CRS": "project", "Use embedded or assigned source CRS": "source"},
                  "project" if project_mode else dataset.coordinate_mode)
    mode.setObjectName("sourceCoordinateMode")
    form.addRow("Coordinate handling", mode)
    crs, assignment = crs_button(box, dataset.crs, "Use detected source CRS", preferences=preferences)
    crs.setObjectName("sourceCrsOverride")
    form.addRow("Source CRS override", crs)
    legacy_project_mode = dataset.coordinate_mode == "project"
    horizontal = choice(UNITS, "auto" if legacy_project_mode else dataset.horizontal_unit)
    vertical = choice(UNITS, "auto" if legacy_project_mode else dataset.vertical_unit)
    horizontal.setObjectName("sourceHorizontalUnit")
    vertical.setObjectName("sourceVerticalUnit")
    form.addRow("Source horizontal units", horizontal)
    if not imagery:
        form.addRow("Source vertical units", vertical)
    coords = choice({"Grid / projected": "grid", "Local ground": "ground"}, dataset.space)
    form.addRow("Input coordinate space", coords)
    scale_xy = number(dataset.horizontal_scale, .000000001, 1_000_000, 9)
    scale_z = number(dataset.vertical_scale, .000000001, 1_000_000, 9)
    scale_xy.setObjectName("sourceHorizontalScale")
    scale_z.setObjectName("sourceVerticalScale")
    scales = [("XY scale multiplier", scale_xy)]
    if not imagery:
        scales.append(("Z scale multiplier", scale_z))
    for caption, control in scales:
        control.setSingleStep(.001)
        control.setToolTip("Multiplies source coordinates about zero before any selected conversion. Use 1 to preserve measured values.")
        form.addRow(caption, control)
    classification = choice({"Automatic · ground if available": "auto", "Ground only · class 2": "ground",
                             "Ground and road surface · classes 2 and 11": "ground_road",
                             "Unclassified · classes 0 and 1": "unclassified", "All valid observations": "all"}, dataset.classification)
    if not isinstance(dataset.classification, str):
        classification.addItem("Existing custom classification codes", dataset.classification)
        classification.setCurrentIndex(classification.count() - 1)
    if Path(dataset.path).suffix.lower() in {".las", ".laz"}:
        form.addRow("LAS classification filter", classification)
    if is_las:
        heights = choice({"Use supplied elevations": "supplied", "Ellipsoidal height · no source geoid": "ellipsoid"},
                         "ellipsoid" if dataset.geoid else "supplied")
        heights.setObjectName("lasSourceHeights")
        form.addRow("Source height type", heights)
        models = {"GEOID18 · CONUS (NAVD88)": "geoid18_conus", "GEOID12B · CONUS (NAVD88)": "geoid12b_conus",
                  "GEOID12B · Alaska (NAVD88)": "geoid12b_alaska"}
        model_values = project.settings if project is not None else {}
        model = choice(models, dataset.geoid.get("model", model_values.get("survey_geoid_model", "geoid18_conus")))
        model.setObjectName("lasTargetGeoid")
        form.addRow("Convert Z to project geoid", model)
        geoid_files = {"geoid18_conus": "us_noaa_g2018u0.tif", "geoid12b_conus": "us_noaa_g2012bu0.tif",
                       "geoid12b_alaska": "us_noaa_g2012ba0.tif"}
        grid_path = {}
        if dataset.geoid:
            grid_path[dataset.geoid["model"]] = dataset.geoid["grid"]
        grid = QPushButton()
        grid.setObjectName("lasGeoidGrid")
        form.addRow("Geoid grid", grid)
        downloads = QLabel('<a href="https://cdn.proj.org/">Find official geoid grid files</a>')
        downloads.setOpenExternalLinks(True)
        form.addRow("", downloads)

        def grid_for_model():
            if model.currentData() in grid_path:
                return Path(grid_path[model.currentData()])
            filename = geoid_files[model.currentData()]
            from pyproj.datadir import get_data_dir, get_user_data_dir

            bundled = Path(__file__).resolve().parent / "resources" / filename
            paths = [bundled, Path(get_user_data_dir()) / filename, Path(get_data_dir()) / filename]
            return next((path for path in paths if path.is_file()), None)

        def show_geoid():
            enabled = heights.currentData() == "ellipsoid"
            path = grid_for_model()
            model.setEnabled(enabled)
            grid.setEnabled(enabled)
            downloads.setVisible(enabled)
            grid.setText(f"{path.name} · Browse…" if path else f"Browse for {geoid_files[model.currentData()]}…")
            grid.setToolTip(str(path) if path else "Choose the official grid for this model.")

        def choose_grid():
            name, _ = QFileDialog.getOpenFileName(box, "Choose the geoid model grid", "", "PROJ geoid grid (*.tif *.tiff)")
            if name:
                grid_path[model.currentData()] = name
                show_geoid()

        heights.currentIndexChanged.connect(show_geoid)
        model.currentIndexChanged.connect(show_geoid)
        grid.clicked.connect(choose_grid)
        show_geoid()
    note = QLabel()
    note.setWordWrap(True)
    root.addWidget(note)
    if imagery and dataset.metadata.get("pixel_grid"):
        pixel_grid = QLabel("No map placement was found. The image uses its pixel grid. A georeferenced image or world file is needed to align it to survey coordinates.")
        pixel_grid.setWordWrap(True)
        root.addWidget(pixel_grid)

    def show_mode():
        source_mode = mode.currentData() == "source"
        for field in (crs, coords):
            field.setEnabled(source_mode)
        for field, unit in zip((horizontal, vertical), project_units):
            default = "Automatic (from source)" if source_mode else "Same as project"
            if not source_mode and unit in UNIT_SUFFIX:
                default += f" ({UNIT_SUFFIX[unit]})"
            field.setItemText(field.findData("auto"), default)
        if source_mode:
            note.setText("Confirm the detected CRS or select a source CRS override. Choose the measured units when the source metadata is uncertain.")
        elif imagery:
            note.setText("Use the project’s CRS for the image. Leave XY on Same as project and scale at 1 to preserve placement. Choose the measured XY units to convert them.")
        else:
            note.setText("Use the project’s CRS. Leave units on Same as project and both scales at 1 to preserve coordinates. Choose the measured XY or Z units to convert that axis independently.")

    mode.currentIndexChanged.connect(show_mode)
    show_mode()
    outcome = []
    buttons = action_buttons(box, root)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import" if importing else "Apply")
    buttons.accepted.disconnect(box.accept)

    def accept():
        handling = mode.currentData()
        horizontal_unit, vertical_unit = horizontal.currentData(), vertical.currentData() if not imagery else "auto"
        if handling == "project":
            if (horizontal_unit, vertical_unit) != ("auto", "auto"):
                handling = "project_units"
            elif legacy_project_mode:
                # Earlier projects can retain ignored unit fields used to infer a local frame.
                horizontal_unit, vertical_unit = dataset.horizontal_unit, dataset.vertical_unit
        values = dict(name=name.text().strip() or dataset.name, coordinate_mode=handling, crs=assignment[0],
                      horizontal_unit=horizontal_unit, vertical_unit=vertical_unit,
                      space=coords.currentData() if mode.currentData() == "source" else "grid",
                      horizontal_scale=scale_xy.value(), vertical_scale=scale_z.value(), classification=classification.currentData())
        if capture_sensor is not None:
            sensor = capture_sensor.currentText().strip()
            metadata = dict(dataset.metadata)
            if sensor:
                metadata["capture_sensor"] = sensor
            else:
                metadata.pop("capture_sensor", None)
            values["metadata"] = metadata
        try:
            if is_las:
                values["geoid"] = {}
                if heights.currentData() == "ellipsoid":
                    path = grid_for_model()
                    if not path or not path.is_file():
                        raise ValueError(f"Select the {model.currentText()} grid file before converting ellipsoidal heights.")
                    values["geoid"] = {"model": model.currentData(), "grid": str(path.resolve())}
            if validate is not None:
                validate(replace(dataset, **values))
        except ValueError as error:
            QMessageBox.warning(box, "Source settings", str(error))
            return
        if (capture_sensor is not None and preferences is not None and sensor
                and (importing or sensor != dataset.metadata.get("capture_sensor"))):
            others = [name for name in recent_sensors if name.casefold() != sensor.casefold()]
            preferences.setValue(CAPTURE_SENSOR_RECENT, [sensor, *others])
        outcome.append(values)
        box.accept()

    buttons.accepted.connect(accept)
    box.exec()
    return outcome[0] if outcome else None


def survey_point_settings(parent, path, points, project, *, as_control, preferences=None, zoom_by_default=True):
    box, root = dialog(parent, "Import survey points", 615, 480)
    box.setObjectName("surveyPointImportSettings")
    form = QFormLayout()
    root.addLayout(form)

    source = QLabel(Path(path).name)
    source.setToolTip(str(path))
    source.setWordWrap(True)
    form.addRow("Source file", source)
    form.addRow("Records", QLabel(f"{len(points):,} points"))
    ellipsoid = any(point.get("height_reference") == "ellipsoid" for point in points)
    heights = tuple(dict.fromkeys(point["height_column"] for point in points if point.get("height_column")))
    height_label = QLabel(" · ".join(heights) if heights else ("Ellipsoid height" if ellipsoid else "Elevation"))
    height_label.setWordWrap(True)
    form.addRow("Source height", height_label)

    roles = {"Survey control points": True} if ellipsoid else {"Coded survey points": False, "Survey control points": True}
    role = choice(roles, True if ellipsoid else as_control)
    role.setObjectName("surveyPointImportRole")
    role.setEnabled(not ellipsoid)
    form.addRow("Import as", role)

    project_units = (None, None)
    try:
        frame = CoordinateFrame(project)
        project_units = frame.horizontal_unit, frame.vertical_unit
        info = crs_description(frame.project_crs)
        units = [f"{axis} {UNIT_NAMES[unit]}" for axis, unit in zip(("XY", "Z"), project_units) if unit in UNIT_NAMES]
        frame_label = " · ".join(part for part in (info["authority"], info["name"], *units) if part)
    except ValueError:
        frame_label = "Review the project coordinate settings"
    project_frame = QLabel(frame_label)
    project_frame.setWordWrap(True)
    form.addRow("Project frame", project_frame)

    mode = choice({"Use project CRS": "project", "Use assigned source CRS": "source"}, "project")
    mode.setObjectName("surveyPointCoordinateMode")
    form.addRow("Coordinate handling", mode)
    status = QLabel()
    status.setWordWrap(True)
    crs, assignment = crs_button(box, "", "Choose a source CRS…", changed=status.clear, preferences=preferences)
    crs.setObjectName("surveyPointCrsOverride")
    form.addRow("Source CRS override", crs)

    horizontal, vertical = choice(UNITS, "auto"), choice(UNITS, "auto")
    horizontal.setObjectName("surveyPointHorizontalUnit")
    vertical.setObjectName("surveyPointVerticalUnit")
    form.addRow("Source horizontal units", horizontal)
    form.addRow("Source vertical units", vertical)

    coords = choice({"Grid / projected": "grid", "Local ground": "ground"}, "grid")
    coords.setObjectName("surveyPointCoordinateSpace")
    form.addRow("Input coordinate space", coords)
    scale_xy, scale_z = number(1, .000000001, 1_000_000, 9), number(1, .000000001, 1_000_000, 9)
    scale_xy.setObjectName("surveyPointHorizontalScale")
    scale_z.setObjectName("surveyPointVerticalScale")
    for caption, control in (("XY scale multiplier", scale_xy), ("Z scale multiplier", scale_z)):
        control.setSingleStep(.001)
        control.setToolTip("Leave at 1 to keep the supplied scale.")
        form.addRow(caption, control)

    zoom = QCheckBox("Zoom to imported points", objectName="surveyPointZoom")
    zoom.setChecked(zoom_by_default)
    root.addWidget(zoom)
    if ellipsoid:
        note = QLabel("Ellipsoid heights retain their vertical reference. The selected Z unit and scale still apply.")
        note.setWordWrap(True)
        root.addWidget(note)
    root.addWidget(status)

    def show_mode():
        source_mode = mode.currentData() == "source"
        crs.setEnabled(source_mode)
        coords.setEnabled(source_mode)
        for field, unit in zip((horizontal, vertical), project_units):
            label = "Automatic (from source)" if source_mode else "Same as project"
            if not source_mode and unit in UNIT_SUFFIX:
                label += f" ({UNIT_SUFFIX[unit]})"
            field.setItemText(field.findData("auto"), label)
        status.clear()

    mode.currentIndexChanged.connect(show_mode)
    show_mode()
    outcome = []
    buttons = action_buttons(box, root)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
    buttons.accepted.disconnect(box.accept)

    def accept():
        handling = mode.currentData()
        source_mode = handling == "source"
        if source_mode and not assignment[0]:
            status.setText("Choose the source CRS or Local engineering coordinates.")
            return
        xy_unit, z_unit = horizontal.currentData(), vertical.currentData()
        if not source_mode and (xy_unit, z_unit) != ("auto", "auto"):
            handling = "project_units"
        outcome.append(dict(as_control=role.currentData(), coordinate_mode=handling,
                            crs=assignment[0] if source_mode else "", horizontal_unit=xy_unit, vertical_unit=z_unit,
                            space=coords.currentData() if source_mode else "grid",
                            horizontal_scale=scale_xy.value(), vertical_scale=scale_z.value(), zoom=zoom.isChecked()))
        box.accept()

    buttons.accepted.connect(accept)
    box.exec()
    return outcome[0] if outcome else None


def project_settings(parent, project, *, creating=False, preferences=None):
    box, root = dialog(parent, "New survey project" if creating else "Project settings", 680, 580)
    box.setObjectName("projectSettings")
    pages = QTabWidget()
    general = QWidget()
    form = QFormLayout(general)
    pages.addTab(general, "Coordinates and exports")
    processing = QScrollArea()
    processing.setWidgetResizable(True)
    pages.addTab(processing, "Processing distances")
    surveying = QWidget()
    survey_form = QFormLayout(surveying)
    pages.addTab(surveying, "Survey adjustment")
    root.addWidget(pages, 1)
    settings = project.settings
    survey_settings = dict(settings.get("georeference_options", {}))
    horizontal_factor = [None]
    threshold = number(.2, .000001, 10000, 6)
    threshold.setObjectName("projectGeoreferenceThreshold")
    survey_form.addRow("Maximum 3D control residual", threshold)
    threshold_help = QLabel("Try translation first. The automatic rigid fit tests a vertical-axis rotation if the largest fitting residual exceeds this threshold.")
    threshold_help.setWordWrap(True)
    survey_form.addRow(threshold_help)
    model = choice({"GEOID18 · CONUS": "geoid18_conus", "GEOID12B · CONUS": "geoid12b_conus",
                    "GEOID12B · Alaska": "geoid12b_alaska"}, settings.get("survey_geoid_model", "geoid18_conus"))
    survey_form.addRow("Default LAS geoid model", model)
    widgets = {}

    def add(key, label, field):
        form.addRow(label, field)
        widgets[key] = field

    add("name", "Project name", QLineEdit(project.name, objectName="projectSetupName"))
    add("client", "Client", QLineEdit(str(settings.get("client", ""))))
    add("job_number", "Job number", QLineEdit(str(settings.get("job_number", ""))))
    editor = None
    project_button, project_crs = crs_button(box, settings.get("project_crs", ""), changed=lambda: update_units(),
                                             preferences=preferences)
    output_button, output_crs = crs_button(box, settings.get("output_crs", ""), "Same as project CRS", preferences=preferences)
    project_button.setObjectName("projectCoordinateSystem")
    output_button.setObjectName("projectExportCrs")
    form.addRow("Project CRS", project_button)
    form.addRow("Export CRS", output_button)
    for key, label in (("horizontal_unit", "Project horizontal units"), ("vertical_unit", "Project vertical units"),
                       ("output_horizontal_unit", "Export horizontal units"), ("output_vertical_unit", "Export vertical units")):
        add(key, label, choice(UNITS, settings.get(key, "auto")))
    add("output_space", "Export coordinate space", choice({"Grid / projected": "grid", "Local ground": "ground"}, settings.get("output_space", "grid")))
    grid_ground = dict(settings.get("grid_ground", {}))
    grid_editor = QPushButton("Edit basepoint, scale, rotation and translation")
    form.addRow("Grid-to-ground transform", grid_editor)

    def edit_grid():
        child, layout = dialog(box, "Grid-to-ground transform")
        fields = QFormLayout()
        layout.addLayout(fields)
        spins = {}
        for key, label in {"base_e": "Basepoint easting", "base_n": "Basepoint northing", "base_z": "Basepoint elevation",
                           "scale": "Combined scale factor", "rotation": "Rotation (degrees)", "shift_e": "Easting translation",
                           "shift_n": "Northing translation", "shift_z": "Elevation translation"}.items():
            default = 1 if key == "scale" else 0
            spins[key] = number(grid_ground.get(key, default), 0.000001 if key == "scale" else -1e12, 1e12, 9 if key == "scale" else 6)
            fields.addRow(label, spins[key])
        action_buttons(child, layout)
        if child.exec() == QDialog.DialogCode.Accepted:
            grid_ground.update({key: widget.value() for key, widget in spins.items()})

    grid_editor.clicked.connect(edit_grid)
    if creating:
        intro = QLabel("Define the working coordinate system, units, and export preferences. You can save the project to .wylas or continue working from the temporary workspace.")
        intro.setWordWrap(True)
        root.insertWidget(0, intro)
    note = QLabel()
    note.setWordWrap(True)
    form.addRow(note)

    def read_values():
        values = {key: value.currentData() if isinstance(value, QComboBox) else value.text() for key, value in widgets.items()}
        values.update(project_crs=project_crs[0], output_crs=output_crs[0], grid_ground=grid_ground)
        values["survey_geoid_model"] = model.currentData()
        if horizontal_factor[0] is not None:
            values["georeference_options"] = {**survey_settings, "threshold_m": threshold.value() * horizontal_factor[0]}
        return values

    def update_units():
        nonlocal editor
        values = editor.values() if editor else settings
        units = ((1., "m"), (1., "m"))
        try:
            frame = CoordinateFrame(replace(project, settings={**settings, **read_values()}))
            units = ((frame.horizontal_factor, UNIT_SUFFIX[frame.horizontal_unit]), (frame.vertical_factor, UNIT_SUFFIX[frame.vertical_unit]))
            note.clear()
        except ValueError as error:
            note.setText(str(error))
        prior_factor = horizontal_factor[0]
        factor, unit = units[0]
        metric_threshold = survey_settings.get("threshold_m", .06096) if prior_factor is None else threshold.value() * prior_factor
        horizontal_factor[0] = factor
        threshold.setValue(metric_threshold / factor)
        threshold.setSuffix(f" {unit}")
        if editor is None:
            editor = SettingFields(tuple(PROJECT_FIELDS.values()), values, *units, show_help=False)
            processing.setWidget(editor)
        elif (editor.axis_units["horizontal"], editor.axis_units["vertical"]) != units:
            editor.reset(tuple(PROJECT_FIELDS.values()), values, *units)

    widgets["horizontal_unit"].currentIndexChanged.connect(update_units)
    widgets["vertical_unit"].currentIndexChanged.connect(update_units)
    update_units()
    outcome = []
    buttons = action_buttons(box, root)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Continue" if creating else "Apply")
    buttons.accepted.disconnect(box.accept)

    def accept():
        values = {**read_values(), **editor.values()}
        try:
            frame = CoordinateFrame(replace(project, settings={**settings, **values}))
            frame.output_units
            if values["output_space"] == "ground" and values["output_crs"] and frame.output_crs != frame.project_crs:
                raise ValueError("Ground-coordinate export uses the project grid CRS. Choose Same as project CRS or use grid output.")
        except ValueError as error:
            note.setText(str(error))
            pages.setCurrentIndex(0)
            return
        outcome.append(values)
        box.accept()

    buttons.accepted.connect(accept)
    box.exec()
    return outcome[0] if outcome else None


def extract_settings(parent, settings, factor, suffix):
    box, root = dialog(parent, "Advanced extraction and terrain settings", 660, 575)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    editor = SettingFields(tuple(EXTRACTION_FIELDS.values()), asdict(settings), horizontal=(factor, suffix))
    scroll.setWidget(editor)
    root.addWidget(scroll, 1)
    action_buttons(box, root)
    return editor.values() if box.exec() == QDialog.DialogCode.Accepted else None


def layer_mapping(parent, project):
    box, root = dialog(parent, "Layer Mapping Manager", 865, 640)
    table = QTableWidget(0, 7)
    table.setHorizontalHeaderLabels(["Feature", "CAD layer", "Color", "Linetype", "Lineweight", "Export", "Preview"])
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    root.addWidget(table, 1)
    root.addWidget(QLabel("Color 256 and lineweight −1 use the layer property. The CAD layer can be typed or selected from the imported standards."))
    source = dict(project.layers)
    cad_layers = dict(project.cad_layers)
    cad_linetypes = dict(project.cad_linetypes)

    def rows():
        from ezdxf.colors import aci2rgb

        table.setRowCount(0)
        for kind, rule in sorted(source.items()):
            row = table.rowCount()
            table.insertRow(row)
            name = QTableWidgetItem(kind)
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(row, 0, name)
            layer = QComboBox()
            layer.setEditable(True)
            layer.addItems(sorted(set(cad_layers) | {rule.layer}))
            layer.setCurrentText(rule.layer)
            table.setCellWidget(row, 1, layer)
            table.setItem(row, 2, QTableWidgetItem(str(rule.color)))
            table.setItem(row, 3, QTableWidgetItem(rule.linetype))
            table.setItem(row, 4, QTableWidgetItem(str(rule.lineweight)))
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked if rule.enabled else Qt.CheckState.Unchecked)
            table.setItem(row, 5, check)
            preview = QTableWidgetItem("━━━━")
            layer_color = cad_layers.get(rule.layer, {}).get("color", 7) if rule.color == 256 else rule.color
            if 1 <= abs(layer_color) <= 255:
                preview.setForeground(QColor(*aci2rgb(abs(layer_color))))
            preview.setBackground(QColor("#101e28"))
            preview.setFlags(preview.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(row, 6, preview)

    def collect():
        output = {}
        for row in range(table.rowCount()):
            kind = table.item(row, 0).text()
            layer = table.cellWidget(row, 1).currentText().strip()
            color, weight = int(table.item(row, 2).text()), int(table.item(row, 4).text())
            linetype = table.item(row, 3).text().strip().upper() or "BYLAYER"
            if not layer or not 0 <= color <= 256 or weight not in {-3, -2, -1, 0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100, 106, 120, 140, 158, 200, 211}:
                raise ValueError(f"Check the CAD layer, ACI color or lineweight for {kind}.")
            output[kind] = LayerRule(layer, color, linetype, weight, table.item(row, 5).checkState() == Qt.CheckState.Checked)
        return output

    def load_json():
        path, _ = QFileDialog.getOpenFileName(box, "Load layer mapping", "", "WYLAS layer mapping (*.json)")
        if not path:
            return
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
            if value.get("version") != 1:
                raise ValueError("Unsupported layer mapping version.")
            updated = {key: LayerRule(**rule) for key, rule in value["mapping"].items()}
            source.update(updated)
            cad_layers.update(value.get("layers", {}))
            cad_linetypes.update(value.get("linetypes", {}))
            rows()
        except (OSError, KeyError, TypeError, ValueError) as error:
            QMessageBox.warning(box, "Layer mapping", str(error))

    def save_json():
        try:
            value = {"version": 1, "mapping": {key: asdict(rule) for key, rule in collect().items()},
                     "layers": cad_layers, "linetypes": cad_linetypes}
            path, _ = QFileDialog.getSaveFileName(box, "Save layer mapping", "WYLAS-Layers.json", "WYLAS layer mapping (*.json)")
            if path:
                Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")
        except (OSError, ValueError) as error:
            QMessageBox.warning(box, "Layer mapping", str(error))

    def suggest():
        from difflib import get_close_matches
        import re

        normal = lambda text: re.sub(r"[^a-z0-9]", "", text.lower())
        candidates = {normal(name): name for name in cad_layers}
        for row in range(table.rowCount()):
            match = get_close_matches(normal(table.item(row, 0).text()), candidates, n=1, cutoff=.48)
            if match:
                table.cellWidget(row, 1).setCurrentText(candidates[match[0]])

    buttons = action_buttons(box, root)
    buttons.accepted.disconnect(box.accept)
    result = []

    def accept():
        try:
            result.append((collect(), cad_layers, cad_linetypes))
            box.accept()
        except ValueError as error:
            QMessageBox.warning(box, "Layer mapping", str(error))

    buttons.accepted.connect(accept)
    for title, callback in (("Load profile…", load_json), ("Save profile as…", save_json), ("Suggest from CAD layers", suggest)):
        buttons.addButton(title, QDialogButtonBox.ButtonRole.ActionRole).clicked.connect(callback)
    rows()
    box.exec()
    return result[0] if result else None


def edit_vertices(parent, feature):
    box, root = dialog(parent, "Edit feature vertices", 620, 470)
    original = np.asarray(feature.xyz)
    table = QTableWidget(len(original), 3)
    table.setHorizontalHeaderLabels(["Easting / X", "Northing / Y", "Elevation / Z"])
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    for row, point in enumerate(original):
        for col, coordinate in enumerate(point):
            table.setItem(row, col, QTableWidgetItem(format(coordinate, ".15g")))
    root.addWidget(table)
    buttons = action_buttons(box, root)
    insert = buttons.addButton("Insert vertex", QDialogButtonBox.ButtonRole.ActionRole)
    remove = buttons.addButton("Remove vertex", QDialogButtonBox.ButtonRole.ActionRole)

    def insert_vertex():
        row = max(0, table.currentRow())
        marker = min(row + 1, table.rowCount() - 1)
        try:
            values = [(float(table.item(row, col).text()) + float(table.item(marker, col).text())) / 2 for col in range(3)]
        except (AttributeError, ValueError):
            return
        table.insertRow(row + 1)
        for col, value in enumerate(values):
            table.setItem(row + 1, col, QTableWidgetItem(format(value, ".15g")))

    insert.clicked.connect(insert_vertex)
    remove.clicked.connect(lambda: table.removeRow(table.currentRow()) if table.rowCount() > 2 and table.currentRow() >= 0 else None)
    result = []
    buttons.accepted.disconnect(box.accept)

    def verify():
        try:
            values = np.asarray([[float(table.item(row, col).text()) for col in range(3)] for row in range(table.rowCount())])
            if len(values) < 2 or not np.isfinite(values).all() or (np.linalg.norm(np.diff(values, axis=0), axis=1) <= 0).any():
                raise ValueError("A 3D line requires at least two distinct finite vertices in order.")
            result.extend(values.tolist())
            box.accept()
        except (ValueError, AttributeError) as error:
            QMessageBox.warning(box, "Vertices", str(error))

    buttons.accepted.connect(verify)
    box.exec()
    return result
