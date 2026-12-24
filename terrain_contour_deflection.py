"""Find XY contour deflections from neighboring vertices on the same trace."""

from operator import index

import numpy as np


_EPS = 1e-7
_WINDOW_BUDGET = 32_768
_MIN_DIRECTION_DOT = np.cos(np.deg2rad(60.))


def validate_contour_deflection(max_deflection_m, neighbors):
    try:
        tolerance = float(max_deflection_m)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Maximum contour deflection must be a positive finite distance.") from error
    try:
        count = index(neighbors)
    except TypeError as error:
        raise ValueError("Use a whole number of contour samples on each side.") from error
    if not np.isfinite(tolerance) or tolerance <= 0.:
        raise ValueError("Maximum contour deflection must be a positive finite distance.")
    if count < 2:
        raise ValueError("Use at least two contour samples on each side.")
    return tolerance, count


def _length(rows):
    return np.hypot(rows[..., 0], rows[..., 1])


def _turn(left, right):
    cross = left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]
    dot = np.sum(left * right, axis=-1)
    return np.arctan2(cross, dot)


def _window_outliers(candidates, support, neighbors, tolerance):
    incoming = support[:, neighbors - 1] - support[:, 0]
    outgoing = support[:, -1] - support[:, neighbors]
    lengths = _length(incoming) * _length(outgoing)
    # A sustained bend has distinct approaches. An isolated jog can leave the
    # lines on either side pointing in the same direction.
    comparable = (lengths > _EPS**2) & (
        np.sum(incoming * outgoing, axis=1) >= _MIN_DIRECTION_DOT * lengths)
    rejected = np.zeros(len(candidates), dtype=bool)
    if not comparable.any():
        return rejected

    support = support[comparable]
    center = np.mean(support, axis=1)
    local = support - center[:, None, :]
    candidate = candidates[comparable] - center
    u, v = np.moveaxis(local, -1, 0)
    u2, v2 = u * u, v * v
    uu, vv, uv = u2.mean(axis=1), v2.mean(axis=1), (u * v).mean(axis=1)

    # The limiting case of a circle with a very large radius is an
    # orthogonal least-squares line through the support centroid.
    heading = .5 * np.arctan2(2. * uv, uu - vv)
    tangent = np.column_stack((np.cos(heading), np.sin(heading)))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal_distance = np.abs(np.einsum("nki,ni->nk", local, normal))
    along = np.sum(candidate * tangent, axis=1)
    bounds = np.einsum("nki,ni->nk", local[:, neighbors - 1:neighbors + 1], tangent)
    between = (along >= bounds.min(axis=1) - _EPS) & (along <= bounds.max(axis=1) + _EPS)
    deflection = np.abs(np.sum(candidate * normal, axis=1))
    fit_error = normal_distance.max(axis=1)

    determinant = uu * vv - uv * uv
    curved = np.flatnonzero(determinant > (uu + vv)**2 * 1e-10)
    if len(curved):
        radius_squared = (u2 + v2)[curved]
        rhs_u = .5 * np.mean(u[curved] * radius_squared, axis=1)
        rhs_v = .5 * np.mean(v[curved] * radius_squared, axis=1)
        fit_center = np.column_stack((vv[curved] * rhs_u - uv[curved] * rhs_v,
                                      uu[curved] * rhs_v - uv[curved] * rhs_u)) / determinant[curved, None]
        radial = local[curved] - fit_center[:, None, :]
        radius = _length(radial)
        fit_radius = radius.mean(axis=1)
        arc_error = np.max(np.abs(radius - fit_radius[:, None]), axis=1)
        steps = _turn(radial[:, :-1], radial[:, 1:])
        ordered = (steps > 0.).all(axis=1) | (steps < 0.).all(axis=1)
        use_arc = ordered & (np.abs(steps).sum(axis=1) <= np.pi) & (arc_error <= fit_error[curved])
        rows = curved[use_arc]
        proposed = candidate[rows] - fit_center[use_arc]
        before, after = np.moveaxis(radial[use_arc, neighbors - 1:neighbors + 1], 1, 0)
        sweep = _turn(before, after)
        position = _turn(before, proposed)
        between[rows] = (position >= np.minimum(0., sweep) - 1e-9) & (
            position <= np.maximum(0., sweep) + 1e-9)
        fit_error[rows] = arc_error[use_arc]
        deflection[rows] = np.abs(_length(proposed) - fit_radius[use_arc])

    # Require support to agree well within the configured threshold before
    # using it to judge the candidate. A spike can contaminate another fit.
    reliable = fit_error <= .5 * tolerance
    rejected[comparable] = between & reliable & (deflection > tolerance + _EPS)
    return rejected


def contour_deflection_outliers(points, offsets, max_deflection_m, neighbors, *,
                               closed_paths=None, protected=None, check_cancel=None):
    """Flag vertices outside the arc fitted through the nearest samples on each side.

    Offsets delimit the individual contours. Each closed path contains unique
    vertices in traversal order. Open ends and protected breakline or control
    crossings bound the analysis windows. Results index the original samples.
    """
    tolerance, count = validate_contour_deflection(max_deflection_m, neighbors)
    xy = np.asarray(points, dtype=float)[:, :2]
    offsets = np.asarray(offsets)
    if closed_paths is None:
        closed_paths = np.zeros(len(offsets) - 1, dtype=bool)
    protected = np.zeros(len(xy), dtype=bool) if protected is None else np.asarray(protected, dtype=bool)
    rejected = np.zeros(len(xy), dtype=bool)
    if not len(xy) or count > (np.diff(offsets).max() - 1) // 2:
        return rejected

    window = np.arange(-count, count + 1)
    support_columns = np.r_[0:count, count + 1:2 * count + 1]
    batch = max(1, _WINDOW_BUDGET // len(window))
    for first, last, closed in zip(offsets[:-1], offsets[1:], closed_paths, strict=True):
        if check_cancel is not None:
            check_cancel()
        size = last - first
        if size < len(window):
            continue
        start, end = (0, size) if closed else (count, size - count)
        for start_row in range(start, end, batch):
            if check_cancel is not None:
                check_cancel()
            rows = np.arange(start_row, min(start_row + batch, end))
            context = (rows[:, None] + window) % size + first
            # Protected endpoints can support a fit. An internal hard
            # crossing or the protected candidate bounds the search instead.
            eligible = ~protected[context[:, 1:-1]].any(axis=1)
            if eligible.any():
                rows = first + rows[eligible]
                support = xy[context[eligible][:, support_columns]]
                rejected[rows] = _window_outliers(xy[rows], support, count, tolerance)
    return rejected
