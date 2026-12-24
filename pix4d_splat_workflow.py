"""Prepare a verified flight for local Gaussian training and reuse its finished scene."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget)
from shiboken6 import isValid

from pix4d_photo import PHOTO_PROJECT_KEY, export_colmap_camera_setup
from pix4d_verification import verification_keys, verified_on_disk
from project_data import write_json
from survey_targets import CLOUD_KINDS, grouped_targets


_MODEL_RECEIPT = "wylas_gaussian_scene.json"
_TOOLS = (("colmap", "COLMAP command", "pix4dColmapCommand", "COLMAP (*.exe *.bat *.cmd);;All files (*)"),
          ("python", "gsplat Python", "pix4dSplatPython", "Python (*.exe);;All files (*)"),
          ("trainer", "gsplat examples trainer", "pix4dSplatTrainer", "Python scripts (*.py)"))


def seed_cloud_ids(host):
    """Use the active LAS group, or pick the first available cloud target."""
    available = {item.id for item in host.project.datasets if item.kind in CLOUD_KINDS and not item.missing}
    if not available:
        return ()
    selected = set(host.active_las_ids()) & available
    if not selected:
        selected = next((set(ids) & available for _, _, ids in grouped_targets(host.project) if set(ids) & available),
                        {next(item.id for item in host.project.datasets if item.id in available)})
    return tuple(item.id for item in host.project.datasets if item.id in selected)


def request_seed_cloud(host, parent, ready):
    ids = seed_cloud_ids(host)
    if ids:
        ready(ids)
        return
    paths, _ = QFileDialog.getOpenFileNames(parent, "Import a LAS or LAZ for the Gaussian scene", host._project_folder(),
                                            "Point clouds (*.las *.laz)")
    if not paths:
        return

    def imported():
        if ids := seed_cloud_ids(host):
            ready(ids)

    host.import_paths(paths, finished=imported)


def configure_splat_tools(host, parent):
    dialog = QDialog(parent, objectName="pix4dGaussianTools")
    dialog.setWindowTitle("Local Gaussian training tools")
    dialog.resize(650, 260)
    layout = QVBoxLayout(dialog)
    note = QLabel("Choose your local COLMAP command, CUDA-enabled gsplat Python environment, and the gsplat examples trainer script.")
    note.setWordWrap(True)
    layout.addWidget(note)
    form = QFormLayout()
    layout.addLayout(form)
    fields = {}
    for _, label, key, filters in _TOOLS:
        value = fields[key] = QLineEdit(host.prefs.value(key, ""))
        value.setPlaceholderText("Discover automatically")
        choose = QPushButton("Browse…")

        def browse(_checked=False, field=value, caption=label, file_filter=filters):
            path, _ = QFileDialog.getOpenFileName(dialog, caption, field.text() or host._project_folder(), file_filter)
            if path:
                field.setText(path)

        choose.clicked.connect(browse)
        row = QWidget()
        controls = QHBoxLayout(row)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(value, 1)
        controls.addWidget(choose)
        form.addRow(label, row)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return False
    for key, field in fields.items():
        host.prefs.setValue(key, field.text().strip())
    return True


def _find_tools(host):
    from pix4d_splat_training import find_splat_tools

    return find_splat_tools(**{name: host.prefs.value(key, "") or None for name, _, key, _ in _TOOLS})


def _flight_model_folder(project, manifest):
    matched = [row["path"] for row in manifest["images"] if row.get("path")]
    identity = [manifest["calibration_id"], manifest["flights_root"], matched]
    digest = sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:24]
    path = project.path
    return path.parent / f"{path.stem}_data" / "FlightModels" / digest


def _usable_scene(record, manifest):
    return (record.get("calibration_id") == manifest["calibration_id"] and bool(record.get("path"))
            and Path(record["path"]).is_file())


def available_splat(project, manifest):
    """Resolve either a user-provided native PLY or a finished local build receipt."""
    model = manifest.get("verification", {}).get("splat", {})
    if _usable_scene(model, manifest):
        return model
    if not project.path:
        return None
    folder = _flight_model_folder(project, manifest)
    try:
        model = json.loads((folder / _MODEL_RECEIPT).read_text(encoding="utf-8-sig"))
        candidate = (folder / model["path"]).resolve()
        if candidate.is_relative_to(folder.resolve()):
            model["path"] = str(candidate)
            if _usable_scene(model, manifest):
                return model
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _seed_name(project, manifest, ids):
    records = []
    for dataset in project.datasets:
        if dataset.id in ids:
            stat = dataset.path.stat()
            records.append([dataset.id, stat.st_size, stat.st_mtime_ns])
    identity = [verification_keys(project, manifest)[1], records]
    key = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
    return f"COLMAP-{key}"


def _prepare_local_scene(project, manifest, ids, tools, progress, cancelled):
    from pix4d_splat_training import train_splat

    folder = _flight_model_folder(project, manifest)
    folder.mkdir(parents=True, exist_ok=True)
    colmap = folder / _seed_name(project, manifest, ids)
    if not colmap.is_dir():
        export_colmap_camera_setup(manifest, colmap, project=project, source_ids=ids, cancelled=cancelled,
                                  progress=lambda fraction, note: progress(.15 * fraction, note))
    model = train_splat(colmap, folder / "Gaussian", tools, cancelled=cancelled,
                        report=lambda fraction, note: progress(.15 + .85 * fraction, note))
    record = {**model, "calibration_id": manifest["calibration_id"], "seed_source_ids": list(ids)}
    path = Path(record["path"]).resolve()
    write_json(folder / _MODEL_RECEIPT, {**record, "path": path.relative_to(folder.resolve()).as_posix()})
    return record


def request_splat(host, parent, *, ready, notice):
    """Use verified inputs and start or reuse a native-frame trained Gaussian scene."""
    project = host.project
    manifest = project.settings.get(PHOTO_PROJECT_KEY)
    if not manifest or not verified_on_disk(project, manifest):
        notice("Save the verified flight before preparing Gaussian splats.")
        return
    if host.thread is not None or host._saving:
        notice("Wait for the active WYLAS operation before preparing splats.")
        return

    def prepare(ids):
        project = host.project
        manifest = project.settings.get(PHOTO_PROJECT_KEY)
        if not manifest or not verified_on_disk(project, manifest):
            notice("The project coordinate frame changed. Review the flight placement before preparing splats.")
            return
        if available_splat(project, manifest) is not None:
            ready()
            return
        try:
            tools = _find_tools(host)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            notice(str(error))
            if not isValid(parent):
                return
            buttons = QMessageBox.StandardButton
            if QMessageBox.question(parent, "Set up local Gaussian training",
                                    f"{error}\n\nLocate your local Gaussian training tools now?",
                                    buttons.Yes | buttons.Cancel, buttons.Cancel) != buttons.Yes:
                return
            if not configure_splat_tools(host, parent):
                return
            try:
                tools = _find_tools(host)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as setup_error:
                notice(str(setup_error))
                return
        snapshot = deepcopy(project)
        saved = snapshot.settings[PHOTO_PROJECT_KEY]

        def complete(_model):
            if host.project is project:
                notice("Gaussian scene ready.")
                ready()

        if host._start("Preparing Gaussian splats",
                       lambda report, cancelled: _prepare_local_scene(snapshot, saved, ids, tools, report, cancelled),
                       complete, on_stop=lambda: notice("Gaussian preparation stopped. A completed scene can be reused.")):
            notice("Preparing Gaussian splats. See Processing and Results for status.")

    request_seed_cloud(host, parent, prepare)
