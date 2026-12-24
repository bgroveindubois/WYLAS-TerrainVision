"""Source inputs used to build each generated dataset."""

from collections import defaultdict, deque


_MIN = "WYLAS_Class2_Min"
_AVERAGE = "WYLAS_Class2_Min_3XAve"
_CLEAN = "WYLAS_Class2_Min_3XAve-SOR"
_MEASURED = "WYLAS_Class2_Min_3XAve_9XMin"
_GAPS = "9x-GapPolys"
_BREAKLINE_FILL = "BreaklineFillPnts"
_STAGE_INPUTS = {
    _AVERAGE: (_MIN,), _CLEAN: (_AVERAGE,), _MEASURED: (_CLEAN,), _GAPS: (_MEASURED,),
    _BREAKLINE_FILL: (_GAPS, _MEASURED),
    "27X": (_AVERAGE,), "81X": ("27X",), "243X": ("81X",),
    "27X_ContVert": ("27X",), "81X_ContVert": ("81X",), "243X_ContVert": ("243X",),
    "RawFill": ("27X_ContVert", "81X_ContVert", "243X_ContVert"),
    "FillPnts": ("RawFill", _MEASURED),
    "FillPnts_Extracted": ("FillPnts", _GAPS, _BREAKLINE_FILL),
    "Combined": (_MEASURED, _BREAKLINE_FILL, "FillPnts_Extracted"),
    "C_BreakFiltered": ("Combined",), "PreCont": ("C_BreakFiltered",),
    "Ready4Breaks": ("C_BreakFiltered", "PreCont"),
}


def raster_stage_dependencies(recipe):
    """Resolve CSF raster dependencies by ID for new runs and legacy recipes."""
    stages = recipe.get("stage_ids", {})
    dependencies = {stages[stage]: tuple(stages[item] for item in inputs if item in stages)
                    for stage, inputs in _STAGE_INPUTS.items() if stage in stages}
    if (_BREAKLINE_FILL in stages and _MEASURED in stages
            and "breakline_profile_reach_m" in recipe.get("settings", {})):
        dependencies[stages[_BREAKLINE_FILL]] = (stages[_MEASURED],)
    if _MIN in stages:
        dependencies[stages[_MIN]] = tuple(recipe.get("ground_layer_ids") or recipe.get("source_ids", ()))
    if "GroundPnts" in stages:
        base = stages.get("Ready4Breaks") or stages.get("C_BreakFiltered")
        dependencies[stages["GroundPnts"]] = (base,) if base else ()
    if "Contours" in stages:
        dependencies[stages["Contours"]] = tuple(item for item in
                                                  (recipe.get("base_layer_id"), stages.get(_MEASURED)) if item)
    return dependencies


def source_dependencies(project):
    """Return available direct parents for each source ID in the project."""
    parents = {}
    for dataset in project.datasets:
        stage = dataset.metadata.get("terrain_stage", {})
        source_id = stage.get("source_id") or dataset.metadata.get("double_grid_model", {}).get("source_id")
        parents[dataset.id] = stage.get("parent_source_ids", (source_id,) if source_id else ())
    for model in project.tins:
        parents.update(raster_stage_dependencies(model.raster_recipe))
    active = {dataset.id for dataset in project.datasets}
    return {child: tuple(dict.fromkeys(parent for parent in inputs if parent in active and parent != child))
            for child, inputs in parents.items() if child in active}


def source_descendants(project, selected_ids):
    """Return selected existing sources and every layer downstream, once each."""
    parents = source_dependencies(project)
    children = defaultdict(list)
    for child, inputs in parents.items():
        for parent in inputs:
            children[parent].append(child)
    removed = set(selected_ids).intersection(parents)
    pending = deque(removed)
    while pending:
        for child in children[pending.popleft()]:
            if child not in removed:
                removed.add(child)
                pending.append(child)
    return removed
