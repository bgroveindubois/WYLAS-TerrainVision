"""Terrain-based gradebreak settings and bounded classified-cloud reconnaissance."""

from dataclasses import dataclass, field
from math import isfinite, sqrt

import numpy as np
from scipy.spatial import cKDTree

from geo_io import CoordinateFrame, preview_las_display_with_channels
from presets import make_settings
from terrain_engine import ExtractionCancelled
from tool_settings import FIELDS, fields_for


@dataclass(frozen=True)
class SiteAnswers:
    road_surface: str = "none"
    side_ditches: bool = False
    road_width_m: float = 5.4864
    trees: bool = False
    tree_cover_over_30: bool = False
    fuzz_m: float = .0762
    buildings: bool = False
    curbs: bool = False
    cut_fill_ratios: tuple[int, ...] = ()
    vegetation: bool = False

    def __post_init__(self):
        if self.road_surface not in {"none", "paved", "unpaved"}:
            raise ValueError("Choose paved, unpaved, or no roads.")
        if not isfinite(self.road_width_m) or self.road_width_m <= 0:
            raise ValueError("Typical road width must be a positive distance.")
        if not isfinite(self.fuzz_m) or self.fuzz_m < 0:
            raise ValueError("Vertical scatter must be a nonnegative distance.")
        if any(ratio not in {1, 2, 3} for ratio in self.cut_fill_ratios):
            raise ValueError("Cut and fill ratios use 1:1, 2:1, or 3:1 horizontal to vertical.")


@dataclass(frozen=True)
class TerrainRegion:
    kind: str
    bounds: tuple[float, float, float, float]
    observed_points: int
    matching_points: int


@dataclass(frozen=True)
class TerrainAnalysis:
    source_name: str = ""
    bounds: tuple[float, float, float, float] | None = None
    samples: int = 0
    total_observations: int | None = None
    occupied_cells: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    regions: tuple[TerrainRegion, ...] = ()
    ground_spacing_m: float | None = None
    ground_roughness_m: float | None = None
    summary: tuple[str, ...] = ()


@dataclass(frozen=True)
class EstimatePass:
    label: str
    strategy: str | None
    values: dict
    region_kind: str | None = None


@dataclass(frozen=True)
class SettingsEstimate:
    values: dict
    notes: tuple[str, ...]
    passes: tuple[EstimatePass, ...]
    analysis: TerrainAnalysis | None = None


def _bounded(key, value):
    field = FIELDS[key]
    return min(field.maximum, max(field.minimum, value))


def _terrain_profile(base, *, grade, grid, fit, length, gap):
    size = base["tile_size_m"]
    spacing = _bounded("intermediate_resolution", grid)
    fine = min(base["fine_resolution"], spacing)
    coarse = _bounded("coarse_resolution", max(base["coarse_resolution"], spacing * 2))
    radius = _bounded("fit_radius", min(max(fit, spacing * 2.5), size * .5))
    overlap = _bounded("tile_overlap_m", min(size * .5, max(base["tile_overlap_m"], radius)))
    residual_floor = FIELDS.get("plane_residual_floor_m")
    if residual_floor and base[residual_floor.key] > residual_floor.default:
        # Broader plane tolerance needs enough grade contrast to reject noise on planar ground.
        grade = max(grade, base[residual_floor.key] / radius)
    return dict(base, minimum_slope_change=_bounded("minimum_slope_change", grade),
                fine_resolution=fine, intermediate_resolution=spacing, coarse_resolution=coarse, fit_radius=radius,
                min_length=_bounded("min_length", max(length, spacing * 4)),
                gap_distance=_bounded("gap_distance", gap), tile_overlap_m=overlap)


def _guided_profile(base, width, spacing, roughness, ditches):
    lateral_bin = _bounded("road_lateral_bin_m", min(width / 10, max(base["road_lateral_bin_m"], spacing)))
    return dict(base, road_min_width_m=_bounded("road_min_width_m", width * .65),
                road_max_width_m=_bounded("road_max_width_m", width * 1.45),
                road_search_m=_bounded("road_search_m", max(width * (1.25 if ditches else .85), width / 2 + lateral_bin)),
                road_lateral_bin_m=lateral_bin,
                road_strip_width_m=_bounded("road_strip_width_m", max(base["road_strip_width_m"], lateral_bin * 3)),
                road_elevation_radius_m=_bounded("road_elevation_radius_m", max(base["road_elevation_radius_m"],
                                                                             lateral_bin * 2, roughness * 4)))


def estimate_gradebreak_settings(answers, strategy, values, *, analysis=None):
    """Suggest metric settings without changing the project or the selected workflow."""
    fields = fields_for(strategy, scope=None)
    base = {key: values.get(key, field.default) for key, field in FIELDS.items()}
    measured_roughness = (analysis.ground_roughness_m or 0.) if analysis else 0.
    roughness = max(answers.fuzz_m, measured_roughness * 2)
    measured_spacing = (analysis.ground_spacing_m or 0.) if analysis else 0.
    uncertain_ground = answers.vegetation or answers.trees
    dense_trees = answers.trees and answers.tree_cover_over_30
    if analysis and analysis.class_counts.get("vegetation", 0):
        uncertain_ground = True
    noise_scale = max(1., sqrt(roughness / SiteAnswers.fuzz_m))
    gap_scale = .65 if dense_trees else .85 if uncertain_ground else 1.
    spacing = max(base["intermediate_resolution"] * noise_scale, measured_spacing * 1.5)
    fit = max(base["fit_radius"], roughness * 5)
    gap = base["gap_distance"] * gap_scale
    stable_grade = roughness / max(3 * fit, .15)
    notes = []
    passes = []
    has_road_labels = bool(analysis and any(region.kind == "road" for region in analysis.regions))

    if analysis and analysis.class_counts.get("road", 0):
        notes.append("Select Ground and road surface (classes 2 and 11) in source settings when those road returns should support the fits.")

    def add(label, tool, settings, region=None):
        regional = region if analysis and any(item.kind == region for item in analysis.regions) else None
        passes.append(EstimatePass(label, tool, {item.key: settings[item.key] for item in fields_for(tool, scope=None)}, regional))

    has_road = answers.road_surface != "none"
    if strategy == "guided":
        guided = _guided_profile(base, answers.road_width_m, measured_spacing, roughness, answers.side_ditches)
        add("Guided traveled-way edges and center", "guided", guided)
        if answers.side_ditches:
            notes.append("The roadway search includes the ditch area. Guided sections return traveled-way edges and center.")
        notes.append("Road width sets the expected width range and search distance about the imported or drawn guide.")
        return SettingsEstimate({field.key: guided[field.key] for field in fields}, tuple(notes), tuple(passes), analysis)

    if "plane_residual_floor_m" in base:
        previous_floor = base["plane_residual_floor_m"]
        reported_floor = .6 * answers.fuzz_m if answers.fuzz_m > SiteAnswers.fuzz_m else 0.
        base["plane_residual_floor_m"] = max(previous_floor, min(.10, max(reported_floor, 1.35 * measured_roughness)))
        if base["plane_residual_floor_m"] > previous_floor:
            notes.append("Higher vertical scatter raises the plane residual tolerance and requires stronger grade contrast. Review shallow edges separately.")
    natural = _terrain_profile(base, grade=max(base["minimum_slope_change"], stable_grade), grid=spacing,
                               fit=fit, length=base["min_length"], gap=gap)
    broad_grade = base["minimum_slope_change"]
    if answers.cut_fill_ratios:
        broad_grade = max(broad_grade, .35 / max(answers.cut_fill_ratios))
        ratios = ", ".join(f"{ratio}:1" for ratio in sorted(set(answers.cut_fill_ratios)))
        notes.append(f"The coarse pass prioritizes grade transitions near the selected {ratios} H:V cuts and fills.")
    broad = _terrain_profile(base, grade=max(broad_grade, stable_grade), grid=spacing * 1.5,
                             fit=fit * 1.25, length=base["min_length"] * 1.6, gap=gap)
    add("Broad ground transitions, cuts and fills" if answers.cut_fill_ratios else "Broad ground transitions",
        strategy, broad)

    selected = broad if answers.cut_fill_ratios else natural
    if has_road:
        width = answers.road_width_m
        environment = "Paved roadway" if answers.road_surface == "paved" else "Unpaved roadway"
        road_grade = min(base["minimum_slope_change"],
                         make_settings("Custom", environment, "Standard", strategy).minimum_slope_change)
        road_grid = max(min(spacing, width / 18), measured_spacing * 1.5)
        road_fit = max(min(fit, width * .16), roughness * 5)
        road_length = max(base["min_length"], width * .30)
        road = _terrain_profile(base, grade=max(road_grade, roughness / max(3 * road_fit, .15)), grid=road_grid,
                                fit=road_fit, length=road_length, gap=min(gap, width * .15))
        add(f"{answers.road_surface.title()} road grade transitions", strategy, road, "road")
        if not has_road_labels:
            selected = road
        notes.append("Typical road width limits the road grid, local fitting neighborhood and supported line length.")
        if answers.side_ditches:
            drainage = _terrain_profile(base, grade=max(.075, stable_grade), grid=road_grid,
                                        fit=max(road_fit, road_grid * 3), length=road_length,
                                        gap=min(gap, road_grid * 1.5))
            add("Roadside ditches and drainage lines", "drainage", drainage)
            notes.append("The drainage pass checks the whole area so it can follow ditches outside classified pavement.")
    if answers.curbs:
        # The shallow warehouse apron recovered continuous toes and tops at .18 m with a .61 m fit.
        pavement_grid = max(.18, measured_spacing * 1.5)
        if base["intermediate_resolution"] > FIELDS["intermediate_resolution"].default:
            pavement_grid = max(pavement_grid, spacing)
        pavement_fit = max(.61, roughness * 5)
        pavement = _terrain_profile(base, grade=max(.035, roughness / max(4 * pavement_fit, .15)), grid=pavement_grid,
                                    fit=pavement_fit, length=1.25, gap=min(gap, .30))
        add("Pavement and gutter grade changes", strategy, pavement, "road")
        notes.append("The pavement pass uses the warehouse and loading-dock tests for supported slope changes. Review vertical curb faces in TOPO LAS.")
        if not (has_road or answers.cut_fill_ratios or has_road_labels):
            selected = pavement
    if natural != broad and (selected is natural or answers.cut_fill_ratios):
        add("Smaller ground transitions", strategy, natural)
    if answers.curbs:
        passes.append(EstimatePass("Review vertical curb faces in TOPO LAS", None, {}))
    if answers.buildings or (analysis and analysis.class_counts.get("building", 0)):
        passes.append(EstimatePass("Review building edges and walls in TOPO LAS", None, {}, "building"))
    if uncertain_ground:
        passes.append(EstimatePass("Review sparse ground under vegetation", None, {}, "vegetation"))
        notes.append("The estimate shortens gap joining where trees or vegetation can interrupt ground returns.")
        if dense_trees:
            notes.append("Check ground coverage in the areas reported to have more than 30% tree cover before accepting the results.")
    if not notes:
        notes.append("The plan starts with broad changes in grade and then checks for shorter ground transitions.")
    return SettingsEstimate({field.key: selected[field.key] for field in fields}, tuple(notes), tuple(passes), analysis)


def _ground_measures(points):
    """Measure native ground spacing and local planar scatter only on complete samples."""
    _, rows = np.unique(points[:, :2], return_index=True, axis=0)
    distinct = points[rows]
    if len(distinct) < 24:
        return None, None
    tree = cKDTree(distinct[:, :2])
    centers = distinct[np.linspace(0, len(distinct) - 1, min(len(distinct), 96), dtype=int)]
    distances, neighbors = tree.query(centers[:, :2], k=24)
    spacing = float(np.median(distances[:, 1]))
    residuals = []
    for center, indices, distance in zip(centers, neighbors, distances[:, -1], strict=True):
        local = distinct[indices] - center
        design = np.column_stack((local[:, :2] / max(distance, 1e-9), np.ones(len(local))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, local[:, 2], rcond=.03)
        if rank == 3:
            residual = local[:, 2] - design @ coefficients
            residuals.append(1.4826 * np.median(np.abs(residual - np.median(residual))))
    return spacing, float(np.median(residuals)) if residuals else None


def _classified_regions(frame, xyz, masks, bounds):
    bottom, top = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    cell_size = max(6., float((top - bottom).max()) / 64)
    cells = np.floor((xyz[:, :2] - bottom) / cell_size).astype(int)
    occupied, cell_index, population = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    starts = bottom + occupied * cell_size
    ends = starts + cell_size
    lows = frame.from_metric(np.column_stack((starts, np.zeros(len(starts)))))[:, :2]
    highs = frame.from_metric(np.column_stack((ends, np.zeros(len(ends)))))[:, :2]
    if bounds is not None:
        lows, highs = np.maximum(lows, bounds[:2]), np.minimum(highs, bounds[2:])
    regions = []
    for kind in ("road", "building", "vegetation"):
        classes = np.bincount(cell_index[masks[kind]], minlength=len(occupied))
        supported = np.flatnonzero((classes >= 3) & (highs > lows).all(axis=1))
        regions.extend(TerrainRegion(kind, tuple(map(float, (*lows[i], *highs[i]))), int(population[i]), int(classes[i]))
                       for i in supported)
    return len(occupied), tuple(regions)


def analyze_terrain(project, progress, cancelled, bounds=None, *, limit=180_000, gradebreak_input=False):
    """Read a bounded LAS/LAZ class sample independently of the viewport or extraction settings."""
    from processing import gradebreak_sources, terrain_sources

    sources = gradebreak_sources(project) if gradebreak_input else terrain_sources(project)
    if not sources:
        raise ValueError("Choose a primary terrain dataset before estimating settings.")
    primary = sources[0]
    double_grid = bool(primary.metadata.get("double_grid_model"))
    if bounds is not None:
        bounds = tuple(map(float, bounds))
        if len(bounds) != 4 or not all(map(isfinite, bounds)) or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("The terrain analysis area requires a finite nonempty map extent.")
    if len(sources) > limit:
        raise ValueError("The terrain analysis point limit must cover at least one observation per cloud tile.")
    if primary.kind not in {"LAS", "LAZ"}:
        return TerrainAnalysis(source_name=primary.name, bounds=bounds,
                               summary=("Class evidence is available for LAS and LAZ. This estimate uses the site answers.",))

    counts = [int(source.metadata.get("point_count") or 0) for source in sources]
    total = sum(counts) if all(counts) else None
    budgets = counts if total is not None and total <= limit else [limit // len(sources)] * len(sources)
    if double_grid:
        model_counts = [source.metadata["double_grid_model"].get("qualified_count") for source in sources]
        total = sum(model_counts) if all(count is not None for count in model_counts) else None
    frame = CoordinateFrame(project, project.primary or primary)
    complete = True
    point_pieces, class_pieces = [], []
    for index, (source, budget, count) in enumerate(zip(sources, budgets, counts, strict=True)):
        if cancelled():
            raise ExtractionCancelled("Terrain analysis cancelled.")
        progress(index / len(sources), f"Sampling classifications from {source.name}")
        points, channels = preview_las_display_with_channels(source, frame, cancelled, limit=budget)
        complete &= count > 0 and len(points) == count
        classification = channels.get("classification", np.zeros(len(points), dtype=np.uint8))
        if double_grid:
            keep = classification == 7
            points, classification = points[keep], classification[keep]
        elif int(source.metadata.get("point_format") or 0) < 6:
            # The legacy LAS point formats reserve class 11. Modern formats define Road Surface.
            classification[classification == 11] = 0
        if bounds is not None:
            keep = ((points[:, :2] >= bounds[:2]) & (points[:, :2] <= bounds[2:])).all(axis=1)
            points, classification = points[keep], classification[keep]
        point_pieces.append(points)
        class_pieces.append(classification)
    if cancelled():
        raise ExtractionCancelled("Terrain analysis cancelled.")
    xyz = frame.project_to_metric(np.concatenate(point_pieces))
    if not len(xyz):
        return TerrainAnalysis(source_name=primary.name, bounds=bounds, total_observations=total,
                               summary=("The bounded class sample found no returns in this area. This estimate uses the site answers.",))
    classification = np.concatenate(class_pieces)
    masks = {"ground": classification == (7 if double_grid else 2), "vegetation": np.isin(classification, (3, 4, 5)),
             "high_vegetation": classification == 5, "building": classification == 6, "road": classification == 11}
    class_counts = {name: int(mask.sum()) for name, mask in masks.items()}
    occupied, regions = _classified_regions(frame, xyz, masks, bounds)
    spacing, roughness = _ground_measures(xyz[masks["ground"]]) if complete else (None, None)
    label = "Double-grid class 7 evidence" if double_grid else "LAS class evidence"
    summary = [f"{label} from {len(xyz):,} returns in {occupied:,} occupied coarse cells."]
    observations = [f"{class_counts[kind]:,} {label}" for kind, label in (("ground", "ground"), ("road", "road surface"),
                    ("building", "building"), ("vegetation", "vegetation")) if class_counts[kind]]
    if observations:
        summary.append("Classified returns · " + ", ".join(observations) + ".")
    else:
        summary.append("The sample lacked ground, road, building and vegetation class labels. This estimate uses the site answers.")
    if regions:
        summary.append("Flagged cells reflect source class labels. Road surface labels leave paving type open, and vegetation returns leave canopy percentage open.")
    if not complete:
        summary.append("The bounded sample is for reconnaissance. It leaves native spacing and roughness unestimated.")
    progress(1., "Completed terrain reconnaissance")
    return TerrainAnalysis(primary.name, bounds, len(xyz), total, occupied, class_counts, regions, spacing, roughness, tuple(summary))
