"""Prepare and train a local Gaussian scene at the verified PIX4D camera poses."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from uuid import uuid4

from pix4d_splats import splat_header
from project_import import ImportCancelled


class SplatSetupError(RuntimeError):
    """The local COLMAP or gsplat runtime needs configuration or repair."""


@dataclass(frozen=True)
class SplatTools:
    colmap: Path
    python: Path
    trainer: Path


def _tool_path(selected, variable, default):
    value = selected or os.environ.get(variable) or default
    if not value:
        return None
    found = shutil.which(str(value))
    return Path(found or value).expanduser().resolve()


def find_splat_tools(colmap=None, python=None, trainer=None):
    """Resolve configured executables without treating the frozen app as a Python runtime."""
    colmap = _tool_path(colmap, "WYLAS_COLMAP", "colmap")
    python = _tool_path(python, "WYLAS_GSPLAT_PYTHON", "python")
    trainer = _tool_path(trainer, "WYLAS_GSPLAT_TRAINER", None)
    if os.name == "nt" and colmap and (colmap.is_dir() or colmap.suffix.lower() == ".bat"):
        directory = colmap if colmap.is_dir() else colmap.parent
        colmap = next((path for path in (directory / "bin" / "colmap.exe", directory / "colmap.exe")
                       if path.is_file()), None)
    if trainer and trainer.is_dir():
        trainer = next((path for path in (trainer / "examples" / "simple_trainer.py", trainer / "simple_trainer.py")
                        if path.is_file()), None)
    missing = []
    if not colmap or not colmap.is_file():
        missing.append("the COLMAP executable (WYLAS_COLMAP)")
    if not python or not python.is_file() or "WindowsApps" in python.parts:
        missing.append("the CUDA environment's Python executable (WYLAS_GSPLAT_PYTHON)")
    if not trainer or not trainer.is_file() or trainer.suffix.lower() != ".py":
        missing.append("the gsplat checkout or its examples/simple_trainer.py (WYLAS_GSPLAT_TRAINER)")
    if missing:
        raise SplatSetupError("Configure the local Gaussian training tools. Missing " + ", ".join(missing) + ".")
    return SplatTools(colmap, python, trainer)


def _check_cancelled(cancelled):
    if cancelled():
        raise ImportCancelled("Gaussian splat training cancelled.")


def _source_files(setup, cancelled):
    metadata = json.loads((setup / "wylas_camera_setup.json").read_text(encoding="utf-8"))
    source = Path(metadata["source_images"]).resolve()
    model = setup / "sparse" / "0"
    files = tuple(model / name for name in ("cameras.txt", "images.txt", "points3D.txt"))
    count = int(metadata["seed_points"])
    if count < 4 or not files[2].is_file() or not files[2].stat().st_size:
        raise ValueError("Build the known-pose setup with a project LAS containing at least four seed points.")
    names = []
    with files[1].open(encoding="utf-8") as known_images:
        for line in known_images:
            _check_cancelled(cancelled)
            row = line.strip()
            if not row or row.startswith("#"):
                continue
            values = row.split(maxsplit=9)
            if len(values) != 10:
                raise ValueError("The WYLAS known-pose COLMAP image list is invalid. Rebuild the camera setup.")
            image = Path(values[9])
            if image.is_absolute() or image.drive or ".." in image.parts:
                raise ValueError("The known-pose setup contains an invalid relative image path.")
            if not (source / image).is_file():
                raise FileNotFoundError(f"The matched flight image is missing: {source / image}")
            names.append(image)
    if len(names) < 2 or len(set(names)) != len(names) or len(names) != int(metadata["cameras"]):
        raise ValueError("The known-pose setup must contain at least two distinct matched flight photos.")
    return source, model, files, names, count


def _fingerprint(files, image_root, images, image_size, tools, cancelled):
    digest = hashlib.sha256(f"{image_root}\n{image_size}\nknown-pose-gsplat-v2".encode())
    for path in (*files, tools.trainer):
        with path.open("rb") as content:
            while block := content.read(1024 * 1024):
                _check_cancelled(cancelled)
                digest.update(block)
    for path in (tools.colmap, tools.python, *(image_root / name for name in images)):
        _check_cancelled(cancelled)
        info = path.stat()
        digest.update(f"\n{path}\n{info.st_size}\n{info.st_mtime_ns}".encode())
    return digest.hexdigest()[:24]


def _binary_count(path):
    with path.open("rb") as stream:
        header = stream.read(8)
    return struct.unpack("<Q", header)[0] if len(header) == 8 else 0


def _check_prepared(prepared, names, points):
    model = prepared / "sparse"
    seeds = model / "points3D.bin"
    if (_binary_count(model / "cameras.bin") < 1 or _binary_count(model / "images.bin") != len(names)
            or _binary_count(seeds) != points or seeds.stat().st_size < 8 + 51 * points):
        raise ValueError("COLMAP undistortion did not preserve the verified photos and project LAS seed.")
    for name in names:
        if not (prepared / "images" / name).is_file():
            raise ValueError(f"COLMAP did not write the undistorted photo {name}.")


def _image_aliases(names):
    # A flat, ASCII filename per photo avoids slash mismatches in gsplat's Windows parser.
    return {name: Path(f"wylas-image-{index:08d}{name.suffix.lower()}") for index, name in enumerate(names)}


def _flatten_images(prepared, aliases, cancelled):
    """Rename only the undistorted cache copies and their names in the COLMAP model."""
    images = prepared / "images"
    flat = prepared / "flat-images"
    flat.mkdir()
    model = prepared / "sparse" / "images.bin"
    staged = model.with_suffix(".tmp")
    remaining = set(aliases)
    with model.open("rb") as source, staged.open("wb") as target:
        target.write(source.read(8))  # Image count
        for _ in aliases:
            _check_cancelled(cancelled)
            pose = source.read(64)  # Image ID, quaternion, translation, and camera ID
            name_bytes = bytearray()
            while char := source.read(1):
                if char == b"\0":
                    break
                if len(name_bytes) >= 32768:
                    raise ValueError("COLMAP wrote an invalid undistorted image filename.")
                name_bytes.extend(char)
            name = Path(name_bytes.decode("utf-8"))
            if len(pose) != 64 or not char or name not in remaining:
                raise ValueError("COLMAP changed or duplicated a verified image in the undistorted model.")
            remaining.remove(name)
            alias = aliases[name]
            observations = source.read(8)
            if len(observations) != 8 or struct.unpack("<Q", observations)[0]:
                raise ValueError("Expected a WYLAS known-pose model with no image tracks. Rebuild the camera setup.")
            target.write(pose + alias.name.encode("ascii") + b"\0" + observations)
            (images / name).replace(flat / alias)
        if source.read(1):
            raise ValueError("COLMAP wrote extra undistorted image records.")
    staged.replace(model)
    # Keep the empty former image directories outside the trainer's image root.
    images.rename(prepared / "original-layout")
    flat.rename(images)


def _stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill.exe", "/pid", str(process.pid), "/t", "/f"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _log_tail(path, size=16384):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode("utf-8", errors="replace")


def _launch_external(command, cwd, output):
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    environment.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", WANDB_MODE="disabled")
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    bundle = getattr(sys, "_MEIPASS", None)
    dll_directory = None
    if bundle and os.name == "nt":
        import ctypes

        # The CUDA interpreter and COLMAP need their own DLLs, including their Qt and Python builds.
        environment["PATH"] = os.pathsep.join(part for part in environment.get("PATH", "").split(os.pathsep)
                                              if not Path(part.strip('"')).is_relative_to(bundle))
        dll_directory = ctypes.windll.kernel32.SetDllDirectoryW
        if not dll_directory(None):
            raise ctypes.WinError()
    try:
        return subprocess.Popen([str(value) for value in command], cwd=cwd, env=environment,
                                stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **options)
    finally:
        if dll_directory is not None:
            dll_directory(str(bundle))


def _run(command, cwd, log, cancelled, progress=None):
    _check_cancelled(cancelled)
    with log.open("ab") as output:
        output.write(("\n" + subprocess.list2cmdline([str(value) for value in command]) + "\n").encode())
        output.flush()
        try:
            process = _launch_external(command, cwd, output)
        except OSError as error:
            raise SplatSetupError(f"Could not start {command[0]}. {error}") from error
        try:
            while process.poll() is None:
                _check_cancelled(cancelled)
                if progress is not None:
                    progress(_log_tail(log))
                sleep(.2)
            _check_cancelled(cancelled)
        finally:
            _stop_process(process)
    if process.returncode:
        lines = _log_tail(log).strip().splitlines()
        raise SplatSetupError(f"{Path(command[0]).name} exited with code {process.returncode}.\n"
                              + "\n".join(lines[-4:]) + f"\nTraining log: {log}")


def _stage_progress(report, pattern, start, end, title):
    previous = 0

    def update(tail):
        nonlocal previous
        matches = list(re.finditer(pattern, tail))
        if matches:
            step, total = map(int, matches[-1].groups())
            if previous < step <= total:
                previous = step
                report(start + (end - start) * step / total, f"{title} ({step:,}/{total:,})")

    return update


def _result(path, log, count, reused):
    return {"path": str(path), "tool_run": str(log) if log else "", "vertices": count, "reused": reused}


def train_splat(colmap_folder, output_folder, tools, *, report, cancelled, image_size=1600):
    """Undistort with known intrinsics and optimize Gaussians at fixed camera poses."""
    setup = Path(colmap_folder).resolve()
    output = Path(output_folder).resolve()
    source, model, files, names, points = _source_files(setup, cancelled)
    if output.is_relative_to(source) or output.is_relative_to(setup):
        raise ValueError("Choose a project cache outside the raw flights and known-pose setup for Gaussian training.")
    image_size = int(image_size)
    if image_size < 1:
        raise ValueError("The Gaussian training image size must be positive.")
    fingerprint = _fingerprint(files, source, names, image_size, tools, cancelled)
    job = output / fingerprint
    job.mkdir(parents=True, exist_ok=True)
    scene = job / "scene.ply"
    if scene.is_file():
        try:
            _, count, _, _ = splat_header(scene)
        except (OSError, ValueError):
            pass
        else:
            report(1., "Using the trained Gaussian splat for this setup")
            return _result(scene, max(job.glob("training-*.log"), default=None, key=lambda p: p.stat().st_mtime_ns),
                           count, True)

    log = job / f"training-{uuid4().hex[:12]}.log"
    report(.04, "Checking the local CUDA and gsplat runtime")
    _run([tools.python, "-c", "import torch\nimport gsplat\n"
          "if not torch.cuda.is_available():\n"
          "    raise SystemExit('A working CUDA PyTorch installation and NVIDIA GPU are required.')"],
         tools.trainer.parent, log, cancelled)

    with TemporaryDirectory(dir=job, prefix=".training-") as temporary:
        stage = Path(temporary)
        prepared = job / "prepared"
        aliases = _image_aliases(names)
        try:
            _check_prepared(prepared, aliases.values(), points)
        except (OSError, ValueError):
            staged = stage / "prepared"
            staged.mkdir()
            report(.10, "Undistorting drone photos at the verified COLMAP poses")
            _run([tools.colmap, "image_undistorter", "--image_path", source, "--input_path", model,
                  "--output_path", staged, "--output_type", "COLMAP", "--max_image_size", str(image_size)],
                 job, log, cancelled, _stage_progress(report, r"Undistorting image \[(\d+)/(\d+)\]", .10, .34,
                                                      "Undistorting drone photos"))
            _check_prepared(staged, names, points)
            _flatten_images(staged, aliases, cancelled)
            _check_prepared(staged, aliases.values(), points)
            _check_cancelled(cancelled)
            try:
                staged.rename(prepared)
            except OSError:
                if not prepared.exists():
                    raise
                prepared = staged

        report(.35, "Training Gaussian splats from the project LAS seed")
        results = stage / "result"
        _run([tools.python, tools.trainer, "default", "--data-dir", prepared, "--result-dir", results,
              "--data-factor", "1", "--init-type", "sfm", "--no-normalize-world-space", "--no-pose-opt", "--packed", "--disable-viewer",
              "--disable-video", "--save-ply"], tools.trainer.parent, log, cancelled,
             _stage_progress(report, r"\|\s*(\d+)/(\d+)\s*\[", .35, .95, "Training Gaussian splats"))
        ply_files = []
        for path in (results / "ply").glob("point_cloud_*.ply"):
            step = path.stem.removeprefix("point_cloud_")
            if step.isdecimal():
                ply_files.append((int(step), path))
        if not ply_files:
            raise SplatSetupError(f"gsplat did not export a trained point_cloud_*.ply. Training log: {log}")
        _, trained = max(ply_files)
        _, count, _, _ = splat_header(trained)
        _check_cancelled(cancelled)
        trained.replace(scene)

    report(1., f"Trained Gaussian splat ready ({count:,} splats)")
    return _result(scene, log, count, False)
