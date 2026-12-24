"""Terrain-constrained, translation-only alignment in local physical feet."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, isfinite

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import minimize
from scipy.spatial import Delaunay, QhullError


@dataclass(frozen=True)
class TranslationFit:
    """A proposed XYZ offset and its independently evaluated local diagnostics."""

    translation_feet: tuple[float, float, float]
    report: dict

    @property
    def accepted(self) -> bool:
        """Whether this translation passed the registration escape checks."""
        return self.report["accepted"]


@dataclass
class _Trial:
    xy: np.ndarray
    dz: float
    score: float
    overlap: float
    residual: np.ndarray


def _representatives(points: np.ndarray, cell: float) -> np.ndarray:
    """Use one terrain representative per occupied cell to equalize point density."""
    if len(points) == 0:
        return points
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)) + 1, len(order)]
    sizes = np.diff(edges)
    sorted_points = points[order]
    typical = np.add.reduceat(sorted_points, edges[:-1], axis=0) / sizes[:, None]
    for index in np.flatnonzero(sizes > 2):
        typical[index, 2] = np.median(sorted_points[edges[index]:edges[index + 1], 2])
    return typical


def _metrics(residual: np.ndarray) -> dict | None:
    if not residual.size:
        return None
    absolute = np.abs(residual)
    return {
        "bias_ft": float(np.median(residual)),
        "median_absolute_ft": float(np.median(absolute)),
        "rmse_ft": float(np.sqrt(np.mean(residual ** 2))),
        "p95_absolute_ft": float(np.quantile(absolute, 0.95)),
    }


def fit_translation(
    drone_feet: np.ndarray, fema_feet: np.ndarray, *,
    max_horizontal_feet: float = 50.0, max_vertical_feet: float = 10.0,
    max_rmse_feet: float = 1.0, min_overlap: float = 0.45, retry_limit: int = 4,
    initial_translation_feet: tuple[float, float] | None = None,
    neighbor_translation_feet: tuple[float, float, float] | None = None,
    max_neighbor_difference_feet: float = 5.0,
) -> TranslationFit:
    """Align local ground samples in feet using XYZ translation and withheld spatial blocks.

    Both inputs share the project frame and datum and have an origin near the station.
    The FEMA field is fit to drone terrain without moving or rotating the reference.
    """
    if any(not isfinite(value) or value <= 0 for value in
           (max_horizontal_feet, max_vertical_feet, max_rmse_feet, max_neighbor_difference_feet)):
        raise ValueError("Registration displacement and residual limits must be positive and finite.")
    if not 0 < min_overlap <= 1 or not 1 <= retry_limit <= 12:
        raise ValueError("Use an overlap fraction from 0 to 1 and one to twelve registration attempts.")
    if neighbor_translation_feet is not None:
        neighbor = np.asarray(neighbor_translation_feet, dtype=float)
        if neighbor.shape != (3,) or not np.isfinite(neighbor).all():
            raise ValueError("An accepted neighboring translation must contain three finite feet values.")
    drone = np.asarray(drone_feet, dtype=np.float64)
    fema = np.asarray(fema_feet, dtype=np.float64)
    if any(points.ndim != 2 or points.shape[1] != 3 for points in (drone, fema)):
        raise ValueError("Registration requires XYZ arrays for each source.")
    drone, fema = (points[np.isfinite(points).all(axis=1)] for points in (drone, fema))
    report = {
        "accepted": False, "status": "rejected", "rejection_reason": None,
        "method": "Coarse terrain correlation with robust translation refinement and spatial holdout",
        "drone_ground_points": len(drone), "fema_ground_points": len(fema),
        "minimum_overlap_fraction": min_overlap, "horizontal_limit_ft": max_horizontal_feet,
        "vertical_limit_ft": max_vertical_feet, "attempt_count": 0, "registration_confidence": 0.0,
        "survey_accuracy": "Unverified against independent survey checkpoints",
    }

    def reject(reason: str) -> TranslationFit:
        report["rejection_reason"] = reason
        return TranslationFit((0.0, 0.0, 0.0), report)

    reference = _representatives(drone, 2.0)
    samples = _representatives(fema, 3.0)
    report["reference_cells"], report["supplemental_cells"] = len(reference), len(samples)
    if len(reference) < 40 or len(samples) < 40:
        return reject("Insufficient ground density for a spatially independent registration.")
    blocks = np.floor(samples[:, :2] / 18.0).astype(np.int64)
    holdout = ((blocks[:, 0] + 2 * blocks[:, 1]) % 4) == 0
    fitting, withheld = samples[~holdout], samples[holdout]
    if len(fitting) < 30 or len(withheld) < 12 or len(np.unique(blocks[holdout], axis=0)) < 3:
        return reject("Insufficient spatially distributed registration and validation blocks.")
    if len(fitting) > 2400:
        fitting = fitting[np.linspace(0, len(fitting) - 1, 2400, dtype=int)]
    try:
        tessellation = Delaunay(reference[:, :2])
    except QhullError:
        return reject("Drone terrain does not span a two-dimensional registration area.")
    vertices = reference[tessellation.simplices, :2]
    edges = np.roll(vertices, 1, axis=1) - vertices
    valid_triangles = (np.hypot(edges[:, :, 0], edges[:, :, 1]) <= 10.0).all(axis=1)
    if np.count_nonzero(valid_triangles) < 20:
        return reject("Insufficient short-edge support in the drone ground terrain.")
    interpolation = LinearNDInterpolator(tessellation, reference[:, 2])

    def terrain(xy: np.ndarray) -> np.ndarray:
        simplex = tessellation.find_simplex(xy)
        values = interpolation(xy)
        values[(simplex < 0) | ~valid_triangles[simplex]] = np.nan
        return values

    def evaluate(points: np.ndarray, shift: np.ndarray, fitted_dz: float | None = None) -> _Trial:
        elevations = terrain(points[:, :2] + shift)
        residual = elevations - points[:, 2]
        residual = residual[np.isfinite(residual)]
        overlap = len(residual) / len(points)
        dz = float(np.median(residual)) if len(residual) and fitted_dz is None else fitted_dz or 0.0
        residual -= dz
        if overlap < min_overlap:
            return _Trial(shift, dz, 1e3 + 100 * (min_overlap - overlap), overlap, residual)
        clipped = np.minimum(np.abs(residual), 3 * max_rmse_feet)
        loss = float(np.sqrt(np.mean(clipped ** 2)) + 0.25 * (1 - overlap))
        return _Trial(shift, dz, loss, overlap, residual)

    zero = evaluate(fitting, np.zeros(2), fitted_dz=0.0)
    report["initial_residuals"] = _metrics(zero.residual)
    spacing = max(4.0, max_horizontal_feet / 10.0)
    # Evaluate beyond the allowable circle to detect an optimum that would be clipped.
    outer = max_horizontal_feet + 2 * spacing
    axis = np.arange(-ceil(outer / spacing), ceil(outer / spacing) + 1) * spacing
    coarse = [
        evaluate(fitting, np.array([x, y]))
        for x in axis for y in axis if hypot(x, y) <= outer + spacing / 2
    ]
    candidates = []
    if initial_translation_feet is not None:
        seed = np.asarray(initial_translation_feet, dtype=float)
        if seed.shape != (2,) or not np.isfinite(seed).all() or np.linalg.norm(seed) > max_horizontal_feet:
            raise ValueError("A registration starting translation must lie inside the horizontal limit.")
        candidates.append(evaluate(fitting, seed))
    for trial in sorted(coarse, key=lambda item: item.score):
        if trial.overlap >= min_overlap and all(
            np.linalg.norm(trial.xy - other.xy) >= 1.45 * spacing for other in candidates
        ):
            candidates.append(trial)
        if len(candidates) >= retry_limit:
            break
    if not candidates or max(trial.overlap for trial in candidates) < min_overlap:
        return reject("Insufficient common ground coverage within the search neighborhood.")
    solutions = []
    for candidate in candidates:
        extent = 1.15 * spacing
        result = minimize(
            lambda shift: evaluate(fitting, shift).score, candidate.xy, method="Powell",
            bounds=list(zip(candidate.xy - extent, candidate.xy + extent, strict=True)),
            options={"xtol": 0.02, "ftol": 0.0002, "maxiter": 35},
        )
        report["attempt_count"] += 1
        if result.success:
            solutions.append(evaluate(fitting, result.x))
    if not solutions:
        return reject("Terrain translation did not converge.")
    best = min(solutions, key=lambda item: item.score)
    if best.overlap < min_overlap:
        return reject("Converged translations have inadequate common ground coverage.")
    dx, dy = map(float, best.xy)
    translation = (dx, dy, best.dz)
    distance = hypot(dx, dy)
    validation = evaluate(withheld, best.xy, fitted_dz=best.dz)
    validation_stats = _metrics(validation.residual)
    report.update({
        "proposed_translation_feet": list(translation), "horizontal_resultant_ft": distance,
        "fitting_overlap_fraction": best.overlap, "validation_overlap_fraction": validation.overlap,
        "overlap_fraction": min(best.overlap, validation.overlap),
        "common_coverage_percent": 100 * min(best.overlap, validation.overlap),
        "overlap_ground_pairs": len(best.residual) + len(validation.residual),
        "calibration_cells": len(best.residual), "withheld_cells": len(validation.residual),
        "final_residuals": _metrics(best.residual), "withheld_agreement": validation_stats,
    })
    # A constant slope can trade its horizontal translation for Z. Terrain must
    # exhibit gradients that independently constrain motion in both XY directions.
    xy = fitting[:, :2] + best.xy
    delta_x = np.array([2.0, 0.0])
    delta_y = delta_x[::-1]
    gradients = np.column_stack(((terrain(xy + delta_x) - terrain(xy - delta_x)) / 4,
                                 (terrain(xy + delta_y) - terrain(xy - delta_y)) / 4))
    gradients = gradients[np.isfinite(gradients).all(axis=1)]
    minimum_gradient = 0.0
    if len(gradients) >= 20:
        singular = np.linalg.svd(gradients - np.mean(gradients, axis=0), compute_uv=False)
        minimum_gradient = float(singular[-1] / np.sqrt(len(gradients)))
    report["weakest_gradient_variation"] = minimum_gradient
    if minimum_gradient < 0.018:
        return reject("Ground is too flat, uniform, or directionally ambiguous to constrain horizontal translation.")
    if distance > max_horizontal_feet:
        return reject("Total horizontal translation exceeds the resultant displacement limit.")
    if abs(best.dz) > max_vertical_feet:
        return reject("Total vertical translation exceeds the displacement limit.")
    if (validation.overlap < min_overlap or len(validation.residual) < 12
            or validation_stats["rmse_ft"] > max_rmse_feet
            or validation_stats["p95_absolute_ft"] > 2 * max_rmse_feet):
        return reject("Independent ground overlap or withheld residuals fail registration validation.")
    if report["final_residuals"]["rmse_ft"] > max_rmse_feet:
        return reject("Fitting residuals exceed the configured registration tolerance.")
    for other in solutions:
        if (np.linalg.norm(other.xy - best.xy) >= max(3.0, spacing)
                and other.score - best.score <= max(0.025, 0.12 * best.score)):
            report["alternate_translation_feet"] = [*other.xy.tolist(), other.dz]
            return reject("Different horizontal translations have nearly equivalent terrain support.")
    if neighbor_translation_feet is not None:
        difference = float(np.linalg.norm(neighbor - translation))
        report["neighbor_difference_ft"] = difference
        if difference > max_neighbor_difference_feet:
            return reject("The translation disagrees with the adjacent independently accepted station.")
    report["accepted"], report["status"] = True, "accepted"
    report["translation_feet"] = list(translation)
    report["registration_confidence"] = float(
        min(best.overlap, validation.overlap) / (1 + validation_stats["rmse_ft"] / max_rmse_feet),
    )
    return TranslationFit(translation, report)
