"""Stage a managed, class-7 double-grid model without changing the project."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from project_import import (GENERATED_LAS_TEMP_PREFIX, ImportCancelled, discard_import, managed_source_directory,
                            stage_generated_las)
from site_profile_export import classified_las_names, export_site_profiles, selected_profile_sources
from terrain_engine import ExtractionCancelled


def _unique_name(base, used):
    name, index = base, 2
    while name.casefold() in used:
        name = f"{base} ({index})"
        index += 1
    used.add(name.casefold())
    return name


def _check(cancelled):
    if cancelled():
        raise ExtractionCancelled("Double-grid model build cancelled.")


def prepare_double_grid_model(project, source_ids, store, settings, distance_m, progress, cancelled, cache_dir=None, *,
                              final_low_cell_m=None, resources=None):
    """Return unpublished managed datasets and model statistics for the caller to commit."""
    sources = selected_profile_sources(project, source_ids)
    if any(source.metadata.get("double_grid_model") for source in sources):
        raise ValueError("Choose the original LAS cloud or group to build a new double-grid model.")
    source_ids = [source.id for source in sources]
    source_groups = {source.group for source in sources}
    label = sources[0].group if len(source_groups) == 1 and sources[0].group else (
        sources[0].name if len(sources) == 1 else "Selected clouds")
    used = {name.casefold() for item in project.datasets for name in (item.name, item.group) if name}
    group = _unique_name(f"Double-grid model · {label}", used)
    model_id = uuid4().hex
    source_names = classified_las_names(sources)
    _check(cancelled)
    root = managed_source_directory(store)
    root.mkdir(parents=True, exist_ok=True)
    staged, models = [], []
    try:
        with TemporaryDirectory(prefix=GENERATED_LAS_TEMP_PREFIX, dir=root) as scratch:
            folder = Path(scratch)
            single = len(sources) == 1
            target = folder / (source_names[0] if single else "classified")
            report = export_site_profiles(project, source_ids, target, settings,
                                          lambda fraction, stage: progress(.95 * fraction, stage), cancelled,
                                          cache_dir, classify_distance_m=distance_m, resources=resources)
            if not report["qualified_count"]:
                raise ValueError("No source points qualified for the double-grid model. Review the vertical distance or cloud coverage.")

            for index, (source, name) in enumerate(zip(sources, source_names, strict=True), 1):
                _check(cancelled)
                try:
                    owned = stage_generated_las(target if single else target / name, store, cancelled=cancelled)
                except ImportCancelled as error:
                    raise ExtractionCancelled("Double-grid model build cancelled.") from error
                staged.append(owned)
                metadata = {**deepcopy(source.metadata), **owned.metadata}
                metadata["double_grid_model"] = dict(id=model_id, source_id=source.id,
                    source_path=str(source.original_path or source.path), settings=asdict(settings),
                    classify_distance_m=float(distance_m), qualified_count=report["qualified_by_source"][source.id])
                if final_low_cell_m is not None:
                    metadata["double_grid_model"]["final_low_cell_m"] = float(final_low_cell_m)
                models.append(replace(source, path=owned.path, kind=owned.kind, id=owned.id,
                                      name=_unique_name(f"{source.name} · Double grid", used), group=group,
                                      visible=False, role="secondary", classification=[report["classification"]],
                                      metadata=metadata, geoid=deepcopy(source.geoid), registrations=deepcopy(source.registrations),
                                      storage=owned.storage, original_path=owned.original_path, copied_files=owned.copied_files))
                progress(.95 + .05 * index / len(sources), f"Prepared double-grid model · {index} of {len(sources)} sources")
            _check(cancelled)
    except BaseException:
        for owned in staged:
            discard_import(owned, store)
        raise
    return models, dict(report, model_id=model_id, group=group, source_ids=source_ids)
