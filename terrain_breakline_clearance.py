"""Reserve measured ground around accepted site TIN breaklines."""

from math import isfinite

import numpy as np
from shapely import STRtree, linestrings, points

DEFAULT_BREAKLINE_CLEARANCE_M = 5 * .3048
DEFAULT_BREAKLINE_SPACING_M = 5 * .3048
_QUERY_BATCH = 65_536


def terrain_breakline_entries(project, frame=None):
    """Pair each eligible hard line with the project feature it follows."""
    from topo_profile_promotion import accepted_site_tin_features
    from topo_standards import standards_for

    features = accepted_site_tin_features(project, standards_for(project))
    return tuple((item.id, frame.project_to_metric(item.xyz) if frame else np.array(item.xyz, dtype=float))
                 for item in features)


def outside_breakline_clearance(xyz, paths, clearance_m, *, check_cancel=None):
    """Select rows beyond the horizontal clearance. Zero disables filtering."""
    if not isfinite(clearance_m) or clearance_m < 0:
        raise ValueError("Breakline clearance must be finite and nonnegative.")
    xy = np.asarray(xyz, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 3:
        raise ValueError("Breakline clearance requires XYZ coordinates.")
    if check_cancel is not None:
        check_cancel()
    keep = np.ones(len(xy), dtype=bool)
    if not len(xy) or not clearance_m:
        return keep

    pairs = []
    for path in paths:
        vertices = np.asarray(path, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("Terrain breaklines require finite XYZ coordinates.")
        if len(vertices) > 1:
            vertices = vertices[:, :2]
            pairs.append(np.stack((vertices[:-1], vertices[1:]), axis=1))
    if not pairs:
        return keep

    segments = np.concatenate(pairs)
    vertical = (segments[:, 0] == segments[:, 1]).all(axis=1)
    tree = STRtree(np.concatenate((linestrings(segments[~vertical]), points(segments[vertical, 0]))))
    # Include points on the boundary despite roundoff from converting project units.
    radius = clearance_m + 1e-8
    lower = segments.min(axis=(0, 1)) - radius
    upper = segments.max(axis=(0, 1)) + radius
    for first in range(0, len(xy), _QUERY_BATCH):
        if check_cancel is not None:
            check_cancel()
        block = xy[first:first + _QUERY_BATCH, :2]
        rows = np.flatnonzero(((block >= lower) & (block <= upper)).all(axis=1))
        if len(rows):
            near, _ = tree.query_nearest(points(block[rows]), max_distance=radius, all_matches=False)
            keep[first + rows[near]] = False
    return keep
