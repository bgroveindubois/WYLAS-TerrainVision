"""Control-point registration in a shared projected metric XYZ frame."""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, degrees, sin

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.spatial import Delaunay, QhullError, cKDTree


DEFAULT_THRESHOLD_M = 0.2 * 0.3048
DEFAULT_BLOCK_SIZE_M = 5 * 0.3048
DEFAULT_OVERLAP = 0.25


@dataclass(frozen=True)
class RegistrationFit:
    recipe: dict
    residuals: tuple[dict, ...]
    summary: dict


def _roles(count, roles, included):
    if roles is not None and included is not None:
        raise ValueError("Supply either pair roles or an inclusion mask.")
    if roles is None:
        roles = ["fit"] * count if included is None else ["fit" if flag else "check" for flag in included]
    roles = np.asarray(roles, dtype=str)
    if roles.shape != (count,) or not np.isin(roles, ("fit", "check", "disabled")).all():
        raise ValueError("Every pair needs a role of fit, check, or disabled.")
    return roles


def _recipe(mode, origin, target, matrix, dz, *, rotation=None, scale=None):
    return {"version": 1, "mode": mode, "origin_xy_m": origin.tolist(), "target_xy_m": target.tolist(),
            "matrix_xy": matrix.tolist(), "dz_m": float(dz), "rotation_deg": rotation, "scale": scale}


def _xy_parameters(recipe):
    if recipe.get("version") != 1:
        raise ValueError("The saved registration recipe version is not supported.")
    return (np.asarray(recipe["origin_xy_m"], dtype=float), np.asarray(recipe["target_xy_m"], dtype=float),
            np.asarray(recipe["matrix_xy"], dtype=float))


@lru_cache(maxsize=12)
def _interpolators(points, offsets):
    values = np.asarray(offsets)
    mesh = Delaunay(points)
    horizontal = LinearNDInterpolator(mesh, values[:, :2], fill_value=0.)
    vertical = CloughTocher2DInterpolator(mesh, values[:, 2], fill_value=0.) if np.any(values[:, 2]) else None
    return mesh, horizontal, vertical


def _local_interpolators(local):
    return _interpolators(tuple(map(tuple, local["vertices_xy_m"])), tuple(map(tuple, local["offsets_xyz_m"])))


def _local_delta(local, xy, *, with_z=False):
    _, horizontal, vertical = _local_interpolators(local)
    result = np.zeros((len(xy), 3 if with_z else 2), dtype=float)
    lower, upper = np.asarray(local["guard_bounds_m"]).reshape(2, 2)
    inside = ((xy >= lower) & (xy <= upper)).all(axis=1)
    query = xy[inside]
    if len(query):
        result[inside, :2] = horizontal(query)
        if with_z and vertical is not None:
            values = vertical(query)
            low, high = local["z_offset_limits_m"]
            # Limit overshoot with a smooth shoulder, retaining measured corrections exactly.
            span = (high - low) * .25
            if span > 0:
                above, below = values > high, values < low
                values[above] = high + span * np.tanh((values[above] - high) / span)
                values[below] = low + span * np.tanh((values[below] - low) / span)
            fade = np.clip(np.minimum(query - lower, upper - query) / local["collar_m"], 0., 1.)
            result[inside, 2] = values * np.prod(fade * fade * (3. - 2. * fade), axis=1)
    return result


def apply_registration(recipe, xyz, *, xy_only=False):
    """Transform arrays of metric XY or XYZ. An XY-only transform preserves a supplied Z."""
    rows = np.asarray(xyz, dtype=float)
    if not rows.ndim or rows.shape[-1] not in {2, 3}:
        raise ValueError("Registration coordinates must contain XY or XYZ.")
    width = rows.shape[-1]
    result = rows.copy().reshape(-1, width)
    origin, target, matrix = _xy_parameters(recipe)
    local_xy = result[:, :2] - origin
    result[:, :2] = local_xy @ matrix.T + target
    with_z = width == 3 and not xy_only
    if with_z:
        result[:, 2] += recipe["dz_m"]
    if local := recipe.get("local"):
        delta = _local_delta(local, local_xy, with_z=with_z)
        result[:, :delta.shape[1]] += delta
    return result.reshape(rows.shape)


def inverse_registration_xy(recipe, xy):
    """Recover source XY from registered target XY, including inside the local warp."""
    rows = np.asarray(xy, dtype=float)
    if not rows.ndim or rows.shape[-1] != 2:
        raise ValueError("Inverse registration requires XY coordinates.")
    origin, target, matrix = _xy_parameters(recipe)
    inverse = np.linalg.inv(matrix)
    initial = (rows.reshape(-1, 2) - target) @ inverse.T
    if local := recipe.get("local"):
        estimate = initial.copy()
        active = np.flatnonzero(np.isfinite(initial).all(axis=1))
        # The fitted triangle gradients bound this fixed-point map below a contraction of 0.85.
        for _ in range(160):
            if not len(active):
                break
            updates = initial[active] - _local_delta(local, estimate[active]) @ inverse.T
            changed = np.max(np.abs(updates - estimate[active]), axis=1) > 1e-8
            estimate[active] = updates
            active = active[changed]
        if len(active):
            raise ValueError("Local registration inverse did not converge.")
        initial = estimate
    return (initial + origin).reshape(rows.shape)


def _corners(bounds):
    left, bottom, right, top = np.asarray(bounds, dtype=float)
    if not np.isfinite((left, bottom, right, top)).all() or left > right or bottom > top:
        raise ValueError("Bounds must contain finite min X, min Y, max X, and max Y.")
    return np.array([[left, bottom], [right, bottom], [right, top], [left, top]])


def _bounds(points):
    return tuple(np.r_[points.min(axis=0), points.max(axis=0)].tolist())


def forward_registration_bounds(recipe, bounds):
    """Enclose the registered XY extent of a source box without undersampling a local warp."""
    origin, target, matrix = _xy_parameters(recipe)
    projected = (_corners(bounds) - origin) @ matrix.T + target
    low, high = projected.min(axis=0), projected.max(axis=0)
    if local := recipe.get("local"):
        offsets = np.asarray(local["offsets_xyz_m"])[:, :2]
        low, high = low + offsets.min(axis=0), high + offsets.max(axis=0)
    return tuple(np.r_[low, high].tolist())


def inverse_registration_bounds(recipe, bounds):
    """Enclose every source XY point that can fall inside a registered target box."""
    origin, target, matrix = _xy_parameters(recipe)
    corners = _corners(bounds)
    if local := recipe.get("local"):
        offsets = np.asarray(local["offsets_xyz_m"])[:, :2]
        low = corners.min(axis=0) - offsets.max(axis=0)
        high = corners.max(axis=0) - offsets.min(axis=0)
        corners = _corners(np.r_[low, high])
    return _bounds((corners - target) @ np.linalg.inv(matrix).T + origin)


def _fit_local(fit, known, origin, target, dz, block_size, overlap):
    if len(fit) < 3:
        raise ValueError("Local registration needs at least three noncollinear fit controls.")
    xy = fit[:, :2] - origin
    spread = np.linalg.svd(xy, compute_uv=False)
    if spread[1] <= max(1e-5, spread[0] * 1e-4):
        raise ValueError("Local registration needs controls spread across the site in both XY directions.")
    distances, _ = cKDTree(xy).query(xy, k=2)
    if distances[:, 1].min() <= 1e-6:
        raise ValueError("Local registration requires distinct source XY for each fit control.")
    matrix = np.linalg.lstsq(xy, known[:, :2] - target, rcond=None)[0].T
    stretch = np.linalg.svd(matrix, compute_uv=False)
    if np.linalg.det(matrix) <= 0 or stretch[1] < .5 or stretch[0] > 2.:
        raise ValueError("The fitted affine would reverse or severely distort XY. Check the control pairs.")

    collar = block_size * (1. + overlap)
    guard_bounds = np.r_[xy.min(axis=0) - collar, xy.max(axis=0) + collar]
    vertices = np.vstack((xy, _corners(guard_bounds)))
    offsets = known - np.column_stack((xy @ matrix.T + target, fit[:, 2] + dz))
    offsets[np.abs(offsets) < 1e-9] = 0.
    offsets = np.vstack((offsets, np.zeros((4, 3))))
    local = {"vertices_xy_m": vertices.tolist(), "offsets_xyz_m": offsets.tolist(),
             "guard_bounds_m": guard_bounds.tolist(), "collar_m": collar,
             "z_offset_limits_m": [float(offsets[:, 2].min()), float(offsets[:, 2].max())]}
    try:
        control_mesh = Delaunay(xy)
        mesh, _, _ = _local_interpolators(local)
    except QhullError as error:
        raise ValueError("The fit controls do not form a stable XY triangulation.") from error
    if len(np.unique(mesh.simplices)) != len(vertices) or not np.isfinite(mesh.transform).all():
        raise ValueError("The control mesh contains coincident or unstable triangles.")
    # Adjacent triangles share vertex displacements. The guard ring has zero correction.
    # Keeping the residual gradient below one after normalizing by the affine guarantees
    # the combined map is injective across the shared edges and through the guard ring.
    corners = offsets[mesh.simplices, :2]
    gradient = (corners[:, :2] - corners[:, 2:]).transpose(0, 2, 1) @ mesh.transform[:, :2]
    normalized = np.linalg.inv(matrix) @ gradient
    contraction = float(np.linalg.svd(normalized, compute_uv=False)[:, 0].max())
    if contraction >= .85:
        raise ValueError("Local corrections would risk a foldover or excessive compression. Verify the pairs or increase the transition width.")
    edges = xy[control_mesh.simplices]
    longest_edge = float(np.linalg.norm(edges - np.roll(edges, 1, axis=1), axis=2).max())
    stretches = np.linalg.svd(matrix + gradient, compute_uv=False)
    local.update(block_size_m=block_size, overlap=overlap, max_control_edge_m=longest_edge,
                 max_normalized_gradient=contraction, min_xy_stretch=float(stretches.min()),
                 max_xy_stretch=float(stretches.max()))
    recipe = _recipe("local", origin, target, matrix, dz)
    recipe["local"] = local
    return recipe


def _quality(source, target, recipe):
    distances = np.linalg.norm(apply_registration(recipe, source) - target, axis=1)
    return float(distances.max()), float(np.sqrt(np.mean(np.square(distances))))


def _validate_checkpoints(source, target, roles):
    if not np.any(roles == "check"):
        return
    active = np.flatnonzero(roles != "disabled")
    for coordinates, name in ((target, "survey control"), (source, "cloud observation")):
        duplicates = cKDTree(coordinates[active]).query_pairs(1e-8)
        for first, second in sorted(duplicates):
            left, right = active[[first, second]]
            if roles[left] == "check" or roles[right] == "check":
                raise ValueError(f"Pairs {left + 1} and {right + 1} reuse the same {name}. "
                                 "A checkpoint requires an independent matched point.")


def fit_registration(source_xyz, target_xyz, *, roles=None, included=None, threshold_m=DEFAULT_THRESHOLD_M,
                     allow_rotation=True, allow_scale=False, local=False, block_size_m=DEFAULT_BLOCK_SIZE_M,
                     overlap=DEFAULT_OVERLAP, min_baseline_m=None):
    """Fit metric GCP pairs; only rows with role ``fit`` influence the result.

    Positive residuals denote adjusted source minus known target. Global scale, when unlocked,
    affects XY only. Global and local transformations both leave the scale of Z unchanged.
    """
    source, target = np.asarray(source_xyz, dtype=float), np.asarray(target_xyz, dtype=float)
    if source.ndim != 2 or source.shape[1] != 3 or target.shape != source.shape:
        raise ValueError("Provide equally sized arrays of source and target XYZ pairs.")
    roles = _roles(len(source), roles, included)
    complete = np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1)
    if not complete[roles != "disabled"].all():
        raise ValueError("Each fit or check pair needs finite source and target XYZ coordinates.")
    _validate_checkpoints(source, target, roles)
    fit, known = source[roles == "fit"], target[roles == "fit"]
    if not len(fit):
        raise ValueError("At least one fit control is required.")
    threshold_m, block_size_m, overlap = map(float, (threshold_m, block_size_m, overlap))
    if not np.isfinite(threshold_m) or threshold_m <= 0.:
        raise ValueError("The residual threshold must be positive and finite.")
    if local and (not np.isfinite([block_size_m, overlap]).all() or block_size_m <= 0 or not 0 <= overlap < 1):
        raise ValueError("Use a positive local block size and an overlap fraction from zero up to one.")
    min_baseline = max(1., 10. * threshold_m) if min_baseline_m is None else float(min_baseline_m)
    if not np.isfinite(min_baseline) or min_baseline <= 0.:
        raise ValueError("The minimum rotation baseline must be positive and finite.")

    origin, destination = fit[:, :2].mean(axis=0), known[:, :2].mean(axis=0)
    dz = (known[:, 2] - fit[:, 2]).mean()
    baseline = float(min(np.ptp(fit[:, :2], axis=0).max(), np.ptp(known[:, :2], axis=0).max()))
    recipe = _recipe("translation", origin, destination, np.eye(2), dz, rotation=0., scale=1.)
    try_max, try_rmse = _quality(fit, known, recipe)
    translation_max = try_max
    warnings = []
    if local:
        recipe = _fit_local(fit, known, origin, destination, dz, block_size_m, overlap)
        warnings.append("Local residual corrections fade to the first-order affine outside the control area.")
    elif try_max > threshold_m and (allow_rotation or allow_scale):
        if baseline < min_baseline:
            warnings.append("The controls span too little XY distance to estimate yaw or scale.")
        else:
            centered, wanted = fit[:, :2] - origin, known[:, :2] - destination
            dot = np.sum(centered * wanted)
            cross = np.sum(centered[:, 0] * wanted[:, 1] - centered[:, 1] * wanted[:, 0])
            angle = atan2(cross, dot) if allow_rotation else 0.
            rotation = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
            if allow_rotation:
                yaw = _recipe("yaw", origin, destination, rotation, dz, rotation=degrees(angle), scale=1.)
                yaw_max, yaw_rmse = _quality(fit, known, yaw)
                if yaw_max < try_max - 1e-9 and yaw_rmse <= try_rmse + 1e-9:
                    recipe, try_max, try_rmse = yaw, yaw_max, yaw_rmse
            if allow_scale and try_max > threshold_m:
                scale = float(np.sum((centered @ rotation.T) * wanted) / np.sum(centered * centered))
                if .5 <= scale <= 2.:
                    similarity = _recipe("similarity", origin, destination, scale * rotation, dz,
                                         rotation=degrees(angle), scale=scale)
                    scale_max, scale_rmse = _quality(fit, known, similarity)
                    if scale_max < try_max - 1e-9 and scale_rmse <= try_rmse + 1e-9:
                        recipe = similarity
                else:
                    warnings.append("The fitted XY scale would substantially distort the projected source.")

    predicted = np.full_like(source, np.nan)
    predicted[complete] = apply_registration(recipe, source[complete])
    residual = predicted - target
    horizontal = np.linalg.norm(residual[:, :2], axis=1)
    distance_3d = np.linalg.norm(residual, axis=1)
    rows = tuple({"index": i, "role": str(role), "residual_xyz_m": residual[i].tolist() if complete[i] else None,
                  "horizontal_m": float(horizontal[i]) if complete[i] else None,
                  "distance_3d_m": float(distance_3d[i]) if complete[i] else None,
                  "predicted_xyz_m": predicted[i].tolist() if complete[i] else None,
                  "within_threshold": bool(distance_3d[i] <= threshold_m) if complete[i] else None}
                 for i, role in enumerate(roles))
    solved, checks = distance_3d[roles == "fit"], distance_3d[roles == "check"]
    max_3d = float(solved.max())
    check_max = float(checks.max()) if len(checks) else None
    if max_3d > threshold_m:
        warnings.append("Fit residuals exceed the configured threshold.")
    if check_max is None and local:
        warnings.append("Include independent checks to assess the local fit between control points.")
    if check_max is not None and check_max > threshold_m:
        warnings.append("Independent check residuals exceed the configured threshold.")
    summary = {"mode": recipe["mode"], "max_3d_m": max_3d, "rmse_3d_m": float(np.sqrt(np.mean(solved ** 2))),
               "check_max_3d_m": check_max, "check_rmse_3d_m": float(np.sqrt(np.mean(checks ** 2))) if len(checks) else None,
               "threshold_m": threshold_m, "fit_count": len(fit), "check_count": len(checks),
               "disabled_count": int(np.count_nonzero(roles == "disabled")), "met_threshold": max_3d <= threshold_m,
               "checks_met_threshold": check_max <= threshold_m if check_max is not None else None,
               "rotation_deg": recipe["rotation_deg"], "scale": recipe["scale"], "warnings": warnings,
               "baseline_m": baseline, "translation_max_3d_m": translation_max, "dz_m": float(dz)}
    if local:
        summary["local"] = {key: recipe["local"][key] for key in ("block_size_m", "overlap", "collar_m", "max_control_edge_m",
                                                                  "max_normalized_gradient", "min_xy_stretch", "max_xy_stretch")}
    return RegistrationFit(recipe, rows, summary)
