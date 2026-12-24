"""Prepare source references and publish project-owned copies after confirmation."""

from __future__ import annotations

from dataclasses import replace
import json
from os import utime
from pathlib import Path
import re
from shutil import rmtree
from time import sleep
from typing import Callable
from uuid import uuid4

import numpy as np
from pyproj.exceptions import ProjError

from geo_io import CoordinateFrame, FORMATS, inspect_dataset
from legacy_roadway import read_guide
from project_data import Dataset, Project, UNITS, write_json


_MARKER = ".wylas-managed-source.json"
GENERATED_LAS_TEMP_PREFIX = ".generated-las-"
_COPY_BLOCK = 8 * 1024 * 1024
_SOURCE_SIDECARS = {
    ".shp": (".shx", ".dbf", ".prj", ".qpj", ".cpg", ".sbn", ".sbx", ".qix", ".fix", ".aih", ".ain", ".shp.xml"),
    ".tif": (".tfw", ".tifw", ".tfwx", ".wld", ".prj"),
    ".tiff": (".tfw", ".tiffw", ".tfwx", ".wld", ".prj"),
    ".ecw": (".eww", ".ecww", ".wld", ".prj"),
    ".las": (".lax", ".wdp", ".prj", ".las.xml"),
    ".laz": (".lax", ".wdp", ".prj", ".laz.xml"),
}


class ImportCancelled(InterruptedError):
    """The user interrupted source preparation before committing it."""


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise ImportCancelled("Source import was canceled.")


def _notify(report, fraction: float, stage: str) -> None:
    if report is not None:
        report(fraction, stage)


def managed_source_directory(project: Project) -> Path:
    """Resolve the directory reserved for this project's dataset copies."""
    if project.path is None:
        raise ValueError("Choose a project storage location before copying an import.")
    target = Path(project.path).resolve()
    if not target.parent.is_dir():
        raise ValueError("The project storage folder does not exist.")
    directory = target.parent / f"{target.stem}_data" / "sources"
    if directory.resolve() != directory:
        raise ValueError("A managed source folder cannot be a redirected directory.")
    return directory


def _dataset_directory(root: Path, dataset_id: str, *, stage: bool) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", dataset_id):
        raise ValueError("Managed sources require a valid dataset identifier.")
    return root / (f".stage-{dataset_id}" if stage else dataset_id)


def _source_paths(primary: Path) -> list[Path]:
    suffix = primary.suffix.casefold()
    if suffix == ".gpkg":
        for ending in ("-wal", "-journal"):
            alternate = primary.with_name(primary.name + ending)
            if alternate.is_file() and alternate.stat().st_size > 0:
                raise ValueError("The GeoPackage has an active SQLite journal. Close its editor before copying it.")
        return [primary]
    names = {f"{primary.stem}{ending}".casefold() for ending in _SOURCE_SIDECARS.get(suffix, ())}
    if suffix in {".tif", ".tiff", ".ecw"}:
        names.update(f"{primary.name}{ending}".casefold() for ending in (".aux.xml", ".ovr", ".msk"))
    sidecars = [file for file in primary.parent.iterdir() if file.name.casefold() in names and file.is_file()] if names else []
    return [primary, *sorted(sidecars, key=lambda item: item.name.casefold())]


def _signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _stage_files(primary: Path, directory: Path, dataset_id: str, original_path: str,
                 *, report=None, cancelled=None) -> list[str]:
    _check_cancelled(cancelled)
    sources = _source_paths(primary)
    stamps = {source: _signature(source) for source in sources}
    total = max(1, sum(size for size, _ in stamps.values()))
    copied = 0
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()
    try:
        for source in sources:
            target = directory / source.name
            with source.open("rb") as reader, target.open("xb") as writer:
                while True:
                    _check_cancelled(cancelled)
                    block = reader.read(_COPY_BLOCK)
                    if not block:
                        break
                    writer.write(block)
                    copied += len(block)
                    _notify(report, 0.85 * min(copied / total, 1.0), f"Copying {source.name}")
            modified = stamps[source][1]
            utime(target, ns=(modified, modified))
        _check_cancelled(cancelled)
        if sources != _source_paths(primary) or any(_signature(path) != stamp for path, stamp in stamps.items()):
            raise ValueError("A source file changed during the copy. Close its editor and retry.")
        names = [source.name for source in sources]
        write_json(directory / _MARKER, dict(dataset_id=dataset_id, source=primary.name,
                                             original_path=original_path, files=names))
        return names
    except BaseException:
        _clear_stage(directory)
        raise


def _clear_stage(directory: Path) -> None:
    """Remove a verified staging folder created for a single unfinished operation."""
    if not directory.name.startswith(".stage-") or directory.resolve() != directory:
        raise ValueError("The import staging directory has been redirected.")
    if directory.is_dir():
        rmtree(directory)


def _prepare(path: Path | str, project: Project, storage: str, inspector, *, report, cancelled):
    source = Path(path).resolve()
    if storage not in {"copy", "reference"}:
        raise ValueError(f"Unknown source storage mode: {storage}")
    if not source.is_file():
        raise FileNotFoundError(f"The survey source does not exist: {source}")
    _check_cancelled(cancelled)
    dataset_id = uuid4().hex
    staged = None
    names = []
    try:
        active_path = source
        if storage == "copy":
            candidate = _dataset_directory(managed_source_directory(project), dataset_id, stage=True)
            names = _stage_files(source, candidate, dataset_id, str(source), report=report, cancelled=cancelled)
            staged = candidate
            active_path = staged / source.name
        _notify(report, 0.9, f"Reading source information from {source.name}")
        inspected, extra = inspector(active_path)
        _check_cancelled(cancelled)
        dataset = replace(inspected, id=dataset_id, storage=storage, original_path=str(source), copied_files=names)
        _notify(report, 1.0, f"Prepared {source.name}")
        return dataset, extra
    except BaseException:
        if staged is not None:
            _clear_stage(staged)
        raise


def prepare_import(path: Path | str, project: Project, *, storage: str = "reference",
                   report=None, cancelled=None) -> Dataset:
    """Read a reference or create an uncommitted copy. Manage the result with commit or discard."""
    if Path(path).suffix.casefold() not in FORMATS:
        raise ValueError(f"Unsupported survey format: {Path(path).suffix or '(no extension)'}")

    def inspect(path):
        try:
            return inspect_dataset(path, cancelled=cancelled), None
        except InterruptedError as exc:
            raise ImportCancelled("Source import was canceled.") from exc

    dataset, _ = _prepare(path, project, storage, inspect, report=report, cancelled=cancelled)
    return dataset


def stage_generated_las(path: Path | str, project: Project, *, cancelled=None) -> Dataset:
    """Adopt an unpublished LAS from this project's generated-file scratch folder."""
    source = Path(path).absolute()
    root = managed_source_directory(project)
    relative = source.relative_to(root)
    if (len(relative.parts) < 2 or not relative.parts[0].startswith(GENERATED_LAS_TEMP_PREFIX)
            or source.resolve() != source or source.suffix.casefold() != ".las"):
        raise ValueError("Only a LAS created in this project's generated-file scratch folder can be adopted.")
    _check_cancelled(cancelled)
    dataset_id = uuid4().hex
    stage = _dataset_directory(root, dataset_id, stage=True)
    stage.mkdir()
    try:
        active = stage / source.name
        source.rename(active)
        inspected = inspect_dataset(active, cancelled=cancelled)
        _check_cancelled(cancelled)
        names = [source.name]
        write_json(stage / _MARKER, dict(dataset_id=dataset_id, source=source.name, original_path="", files=names))
        return replace(inspected, id=dataset_id, storage="copy", original_path="", copied_files=names)
    except BaseException:
        _clear_stage(stage)
        raise


def prepare_guide(path: Path | str, project: Project, *, storage: str = "reference",
                  report=None, cancelled=None) -> tuple[Dataset, np.ndarray]:
    """Prepare and validate a two-dimensional guided-roadway CSV as a source asset."""
    if Path(path).suffix.casefold() != ".csv":
        raise ValueError("A roadway guide must be a CSV file.")

    def inspect(path):
        xy = read_guide(path)
        bounds = [np.r_[xy.min(axis=0), 0].tolist(), np.r_[xy.max(axis=0), 0].tolist()]
        file_size, modified = _signature(path)
        return Dataset(path, kind="Roadway guide", coordinate_mode="project",
                       metadata=dict(bounds=bounds, point_count=len(xy), size_bytes=file_size,
                                     modified_ns=modified)), xy

    return _prepare(path, project, storage, inspect, report=report, cancelled=cancelled)


def validate_import(dataset: Dataset, project: Project) -> None:
    """Check the user's coordinate interpretation against the available source extent."""
    dataset.coordinate_scales
    for unit in (dataset.horizontal_unit, dataset.vertical_unit):
        if unit not in (*UNITS, "auto", ""):
            raise ValueError(f"Unknown import coordinate unit: {unit}")
    if dataset.coordinate_mode == "source" and not (dataset.crs.strip() or dataset.embedded_crs.strip()):
        raise ValueError("Choose the source coordinate system or explicitly select Local engineering.")
    frame = CoordinateFrame(project, project.primary or dataset)
    bounds = np.asarray(dataset.metadata.get("bounds", ()), dtype=float)
    extent = bounds if bounds.shape == (2, 3) else np.empty((0, 3))
    try:
        frame.to_project(extent, dataset, horizontal_only=dataset.kind in {"Roadway guide", "Drafting imagery"})
    except ProjError as error:
        raise ValueError("The source extent is outside the selected coordinate transformation. Check the source CRS and XY scale.") from error


def _owned_directory(dataset: Dataset, project: Project, *, stage: bool) -> Path | None:
    if dataset.storage != "copy":
        return None
    root = managed_source_directory(project)
    expected = _dataset_directory(root, dataset.id, stage=stage)
    if dataset.path.parent != expected or not expected.is_dir() or expected.resolve() != expected:
        return None
    try:
        payload = json.loads((expected / _MARKER).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if (isinstance(payload, dict) and payload.get("dataset_id") == dataset.id and payload.get("source") == dataset.path.name
            and payload.get("original_path") == dataset.original_path and payload.get("files") == dataset.copied_files):
        return expected
    return None


def _publish(dataset: Dataset, project: Project) -> Dataset:
    stage = _owned_directory(dataset, project, stage=True)
    if stage is None:
        raise ValueError("The managed source copy is no longer staged for this project.")
    target = _dataset_directory(stage.parent, dataset.id, stage=False)
    # Windows can briefly hold a newly written source open during directory publication.
    for retry_delay in (.025, .05, .10, .20, .40, 0.):
        if target.exists():
            raise FileExistsError(f"An import with the same dataset ID already exists: {target}")
        try:
            stage.rename(target)
        except OSError as error:
            if not retry_delay or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            sleep(retry_delay)
        else:
            break
    return replace(dataset, path=target / dataset.path.name)


def commit_import(dataset: Dataset, project: Project) -> Dataset:
    """Validate settings and publish a staged copy. The caller owns the project record."""
    validate_import(dataset, project)
    if dataset.storage == "reference":
        return dataset
    return _publish(dataset, project)


def discard_import(dataset: Dataset, project: Project) -> bool:
    """Discard a prepared copy. References and published copies are left in place."""
    stage = _owned_directory(dataset, project, stage=True)
    if stage is None:
        return False
    _clear_stage(stage)
    return True


def remove_managed_import(dataset: Dataset, project: Project) -> bool:
    """Remove a confirmed app-owned copy after its caller discards the project edit."""
    directory = _owned_directory(dataset, project, stage=False)
    if directory is None:
        return False
    allowed = {_MARKER, *dataset.copied_files}
    paths = list(directory.iterdir())
    if any(path.name not in allowed or not (path.is_file() or path.is_symlink()) for path in paths):
        raise ValueError("A managed source folder contains additional files, so it was left in place.")
    for path in paths:
        if path.name != _MARKER:
            path.unlink(missing_ok=True)
    (directory / _MARKER).unlink()
    directory.rmdir()
    return True


def relocate_managed_import(dataset: Dataset, from_project: Project, to_project: Project, *,
                            report=None, cancelled=None) -> Dataset:
    """Publish an identical copy under another project without removing the source copy."""
    origin = _owned_directory(dataset, from_project, stage=False)
    if origin is None:
        raise ValueError("The source copy is not owned by the original project.")
    destination = managed_source_directory(to_project)
    if origin.parent == destination:
        return dataset
    stage = _dataset_directory(destination, dataset.id, stage=True)
    names = _stage_files(dataset.path, stage, dataset.id, dataset.original_path, report=report, cancelled=cancelled)
    try:
        moved = replace(dataset, path=stage / dataset.path.name, copied_files=names)
        _check_cancelled(cancelled)
        after = _publish(moved, to_project)
    except BaseException:
        _clear_stage(stage)
        raise
    return after
