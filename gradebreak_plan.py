"""Run suggested terrain passes against one set of staged observations."""

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from terrain_engine import ExtractionCancelled, ExtractionResult, extract
from tool_settings import EXTRACTION_FIELDS, STRATEGIES


def _pass_settings(settings, stage, estimated, overlap):
    edited = {key for key, value in estimated.items()
              if key in EXTRACTION_FIELDS and getattr(settings, key) != value}
    changes = {key: value for key, value in stage.values.items() if key in EXTRACTION_FIELDS and key not in edited}
    fine, cell, coarse = (changes.get(key, getattr(settings, key)) for key in
                          ("fine_resolution", "intermediate_resolution", "coarse_resolution"))
    if "fine_resolution" in edited:
        cell = max(cell, fine)
    if "coarse_resolution" in edited:
        cell = min(cell, coarse)
    changes.update(strategy=stage.strategy, fine_resolution=min(fine, cell), intermediate_resolution=cell,
                   coarse_resolution=max(coarse, cell),
                   fit_radius=min(overlap, changes.get("fit_radius", settings.fit_radius)))
    return replace(settings, **changes)


def _region_windows(analysis, frame, aoi):
    from processing import metric_bounds

    windows = {}
    if analysis is None or not analysis.regions:
        return windows
    if analysis.bounds is not None:
        inspected = metric_bounds(frame, analysis.bounds)
        if aoi is None or not np.allclose(aoi, inspected, rtol=0, atol=1e-6):
            return windows
    for region in analysis.regions:
        left, bottom, right, top = metric_bounds(frame, region.bounds)
        if aoi is not None:
            left, bottom, right, top = max(left, aoi[0]), max(bottom, aoi[1]), min(right, aoi[2]), min(top, aoi[3])
        if left < right and bottom < top:
            windows.setdefault(region.kind, []).append((left, bottom, right, top))
    return windows


def _line_samples(vertices, spacing):
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    count = min(4096, int(np.ceil(distances[-1] / spacing)) + 1)
    positions = np.linspace(0., distances[-1], max(2, count))
    return np.column_stack([np.interp(positions, distances, axis) for axis in vertices.T])


def _coverage(tree, samples, tolerance):
    distances, _ = tree.query(samples, distance_upper_bound=tolerance)
    return np.mean(np.isfinite(distances))


def _merge_pass(prior, candidates, settings, cancelled):
    cell = settings.intermediate_resolution
    additions = [(item, cell) for item in candidates]
    if not prior or not candidates:
        return prior + additions, len(additions), 0
    tolerance = min(.12, max(.025, .60 * cell))
    spacing = tolerance / 2.
    new_samples = [_line_samples(item.vertices, spacing) for item in candidates]
    incoming = cKDTree(np.concatenate(new_samples)) if any(cell < old_cell for _, old_cell in prior) else None
    kept = []
    samples = []
    for item, old_cell in prior:
        if cancelled():
            raise ExtractionCancelled("Processing cancelled.")
        line = _line_samples(item.vertices, spacing)
        if incoming is None or cell >= old_cell or _coverage(incoming, line, tolerance) < .90:
            kept.append((item, old_cell))
            samples.append(line)
    established = cKDTree(np.concatenate(samples)) if samples else None
    unique = [item for item, line in zip(additions, new_samples, strict=True)
              if established is None or _coverage(established, line, tolerance) < .90]
    return kept + unique, len(unique), len(prior) - len(kept)


def extract_gradebreak_plan(store, frame, settings, overlap, aoi, progress, cancelled, estimate):
    """Run broad-to-fine workflows and retain the selected workflow across the full area."""
    start = perf_counter()
    regions = _region_windows(estimate.analysis, frame, aoi)
    passes = []
    stages = []
    for stage in estimate.passes:
        if stage.strategy not in STRATEGIES:
            continue
        if stage.region_kind and not regions.get(stage.region_kind):
            stages.append(dict(label=stage.label, strategy=stage.strategy, region=stage.region_kind,
                               skipped="No matching reconnaissance for the current area"))
            continue
        config = _pass_settings(settings, stage, estimate.values, overlap)
        if not any(config == previous and stage.region_kind == region for _, previous, region in passes):
            passes.append((stage.label, config, stage.region_kind))
    if not any(config == settings and region is None for _, config, region in passes):
        passes.append(("Selected workflow", settings, None))

    candidates = []
    totals = dict(tiles=0, points_processed=0, candidate_edges=0, accepted_vertices=0, rejected_vertices=0,
                  rejected_features=0)
    for index, (label, config, kind) in enumerate(passes):
        if cancelled():
            raise ExtractionCancelled("Processing cancelled.")
        windows = regions[kind] if kind else ()
        keys = store.keys_in_windows(windows) if kind else store.keys
        tiles = store.tiles(overlap, cancelled, aoi, keys=keys)
        result = extract(tiles, config, lambda fraction, stage: progress((index + fraction) / len(passes),
                                                                       f"{label} · {stage}"),
                         cancelled, total_tiles=len(keys))
        candidates, retained, superseded = _merge_pass(candidates, result.features, config, cancelled)
        for key in totals:
            totals[key] += result.statistics.get(key, 0)
        stages.append(dict(label=label, strategy=config.strategy, region=kind, regions=len(windows), processing_tiles=len(keys),
                           effective_settings=asdict(config), retained_breaklines=retained, superseded_breaklines=superseded,
                           overlapping_candidates=len(result.features) - retained, **result.statistics))
    features = [item for item, _ in candidates]
    totals.update(accepted_breaklines=len(features), elapsed_seconds=perf_counter() - start, estimated_passes=stages)
    if analysis := estimate.analysis:
        totals["terrain_reconnaissance"] = dict(samples=analysis.samples, occupied_cells=analysis.occupied_cells,
                                                 class_counts=analysis.class_counts, ground_spacing_m=analysis.ground_spacing_m,
                                                 ground_roughness_m=analysis.ground_roughness_m)
    return ExtractionResult(features, totals)
