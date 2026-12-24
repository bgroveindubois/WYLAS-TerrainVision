"""Find CAD object-snap targets through a caller-supplied survey projection."""

from dataclasses import dataclass

import numpy as np
from shapely import STRtree, linestrings


SNAP_MODES = ("node", "intersection", "endpoint", "midpoint", "perpendicular", "near")


@dataclass(frozen=True)
class SnapResult:
    xyz: np.ndarray
    mode: str
    screen: np.ndarray
    distance_px: float
    feature: object = None
    edge: int | None = None
    node: object = None


@dataclass(frozen=True)
class _Segments:
    start: np.ndarray
    end: np.ndarray
    features: tuple
    owners: np.ndarray
    edges: np.ndarray


def _xyz(item):
    return np.asarray(item.get("xyz") if isinstance(item, dict) else getattr(item, "xyz", item), dtype=float)


def _segments(lines):
    starts, ends, features, owners, edges = [], [], [], [], []
    for feature in lines:
        vertices = _xyz(feature)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 2:
            continue
        finite = np.isfinite(vertices).all(axis=1)
        valid = finite[:-1] & finite[1:] & np.any(vertices[:-1] != vertices[1:], axis=1)
        indices = np.flatnonzero(valid)
        if len(indices):
            starts.append(vertices[indices])
            ends.append(vertices[indices + 1])
            owners.append(np.full(len(indices), len(features), dtype=np.intp))
            edges.append(indices)
            features.append(feature)
    if not starts:
        empty = np.empty((0, 3))
        return _Segments(empty, empty, (), np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp))
    return _Segments(np.concatenate(starts), np.concatenate(ends), tuple(features), np.concatenate(owners),
                     np.concatenate(edges))


def _clipped(segments, clip):
    if clip is None or not len(segments.start):
        return segments
    start, end, original = clip(segments.start, segments.end)
    start, end, original = np.asarray(start, dtype=float), np.asarray(end, dtype=float), np.asarray(original, dtype=np.intp)
    if original.ndim != 1 or start.shape != (len(original), 3) or end.shape != start.shape:
        raise ValueError("CAD clipping must return XYZ segment endpoints and their original indexes.")
    if np.any((original < 0) | (original >= len(segments.start))):
        raise ValueError("CAD clipping returned an invalid segment index.")
    return _Segments(start, end, segments.features, segments.owners[original], segments.edges[original])


def _screen_point(screen_xy, tolerance_px):
    screen = np.asarray(screen_xy, dtype=float)
    tolerance = float(tolerance_px)
    if screen.shape != (2,) or not np.isfinite(screen).all() or not np.isfinite(tolerance) or tolerance < 0.:
        raise ValueError("Object snaps require a finite screen point and a nonnegative pixel tolerance.")
    return screen, tolerance


def _project(project_xyz, xyz):
    pixels = np.asarray(project_xyz(xyz), dtype=float)
    if pixels.shape != (len(xyz), 2):
        raise ValueError("The CAD projection must return one screen XY pair per XYZ point.")
    return pixels


def _closest(screen, tolerance, xyz, pixels, mode, *, segments=None, indices=None, nodes=None, visible=None):
    if not len(xyz):
        return None
    distance = np.linalg.norm(pixels - screen, axis=1)
    eligible = np.isfinite(distance) & (distance <= tolerance)
    if visible is not None:
        shown = np.asarray(visible(xyz), dtype=bool)
        if shown.shape != (len(xyz),):
            raise ValueError("CAD visibility must return one flag per XYZ point.")
        eligible &= shown
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        return None
    # Quantize subpixel numerical noise so a geometrically identical match keeps input order.
    index = candidates[np.argmin(np.round(distance[candidates], 8))]
    feature = edge = node = None
    if segments is not None:
        segment = indices[index]
        feature = segments.features[segments.owners[segment]]
        edge = int(segments.edges[segment])
    if nodes is not None:
        node = nodes[index]
    return SnapResult(xyz[index].copy(), mode, pixels[index].copy(), float(distance[index]), feature, edge, node)


def _near(screen, tolerance, project_xyz, segments, starts_px, ends_px):
    delta = ends_px - starts_px
    lengths = np.einsum("ij,ij->i", delta, delta)
    along = np.einsum("ij,ij->i", screen - starts_px, delta)
    fraction = np.clip(np.divide(along, lengths, out=np.full(len(delta), .5), where=lengths > 1e-20), 0., 1.)
    distance = np.linalg.norm(starts_px + fraction[:, None] * delta - screen, axis=1)
    selected = np.flatnonzero(np.isfinite(distance) & (distance <= tolerance))
    if not len(selected):
        return None

    start, end = segments.start[selected], segments.end[selected]
    midpoint = _project(project_xyz, (start + end) / 2.)
    mid_fraction = np.divide(np.einsum("ij,ij->i", midpoint - starts_px[selected], delta[selected]), lengths[selected],
                             out=np.full(len(selected), .5), where=lengths[selected] > 1e-20)
    mid_fraction = np.where((mid_fraction > 1e-9) & (mid_fraction < 1. - 1e-9), mid_fraction, .5)
    u = fraction[selected]
    # Recover the world fraction from its perspective screen fraction. The projected
    # midpoint reveals the ratio of homogeneous denominators; in orthographic views it is .5.
    t = u * (1. - mid_fraction) / ((1. - u) * mid_fraction + u * (1. - mid_fraction))
    points = start + t[:, None] * (end - start)
    return _closest(screen, tolerance, points, _project(project_xyz, points), "near", segments=segments, indices=selected)


def closest_segment(screen_xy, project_xyz, lines, *, tolerance_px=10., clip=None):
    """Return the hit feature, zero-based edge, and closest projected point on that edge."""
    screen, tolerance = _screen_point(screen_xy, tolerance_px)
    segments = _clipped(_segments(lines), clip)
    if not len(segments.start):
        return None
    return _near(screen, tolerance, project_xyz, segments, _project(project_xyz, segments.start),
                 _project(project_xyz, segments.end))


def _perpendicular(segments, anchor, horizontal_factor):
    anchor = np.asarray(anchor, dtype=float)
    factors = np.asarray(horizontal_factor, dtype=float)
    if anchor.shape not in {(2,), (3,)} or not np.isfinite(anchor[:2]).all():
        raise ValueError("A perpendicular snap requires a finite CAD anchor XY.")
    if factors.shape not in {(), (2,)} or not np.isfinite(factors).all() or np.any(factors <= 0.):
        raise ValueError("Perpendicular snap coordinate factors must be finite and positive.")
    delta = segments.end - segments.start
    physical = delta[:, :2] * factors
    length = np.einsum("ij,ij->i", physical, physical)
    dot = np.einsum("ij,ij->i", (anchor[:2] - segments.start[:, :2]) * factors, physical)
    t = np.divide(dot, length, out=np.full(len(delta), np.nan), where=length > 0.)
    selected = np.flatnonzero((t >= 0.) & (t <= 1.))
    return segments.start[selected] + t[selected, None] * delta[selected], selected


def _cross(u, v):
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _logical_points(segments, spans, modes, metric_factors):
    """Build discrete targets on authored spans while keeping rendered edge indexes."""
    factors = np.asarray(metric_factors, dtype=float)
    if factors.shape != (3,) or not np.isfinite(factors).all() or np.any(factors <= 0.):
        raise ValueError("CAD midpoint unit factors must be three finite positive values.")
    points = {"endpoint": ([], []), "midpoint": ([], [])}
    owners = np.searchsorted(segments.owners, np.arange(len(segments.features) + 1))
    for feature, begin, end in zip(segments.features, owners[:-1], owners[1:], strict=True):
        path = _xyz(feature)
        declared = spans(feature)
        declared = () if declared is None else tuple(declared)
        edges = segments.edges[begin:end]
        if not declared:
            declared = [(edge, edge + 1) for edge in edges]
        endpoint_rows = {}
        for start, stop in declared:
            if not 0 <= start < stop < len(path):
                raise ValueError("CAD snap spans must reference ordered rendered vertices.")
            if not np.isfinite(path[start:stop + 1]).all():
                continue
            first, after = np.searchsorted(edges, (start, stop)) + begin
            if first == after:
                continue
            if "endpoint" in modes:
                endpoint_rows[start] = first
                endpoint_rows.setdefault(stop, after - 1)
            if "midpoint" in modes:
                delta = segments.end[first:after] - segments.start[first:after]
                lengths = np.linalg.norm(delta * factors, axis=1)
                chainage = np.cumsum(lengths)
                halfway = chainage[-1] / 2.
                chord = int(np.searchsorted(chainage, halfway))
                traveled = chainage[chord - 1] if chord else 0.
                fraction = (halfway - traveled) / lengths[chord]
                points["midpoint"][0].append(segments.start[first + chord] + fraction * delta[chord])
                points["midpoint"][1].append(first + chord)
        for vertex, row in endpoint_rows.items():
            points["endpoint"][0].append(path[vertex])
            points["endpoint"][1].append(row)
    return points


def _intersection(segments, project_xyz, screen, tolerance, starts_px, ends_px, axes):
    delta = segments.end - segments.start
    active = np.any(delta[:, :2] != 0., axis=1)
    active &= np.isfinite(starts_px).all(axis=1) & np.isfinite(ends_px).all(axis=1)
    low, high = np.minimum(starts_px, ends_px), np.maximum(starts_px, ends_px)
    if axes:
        active &= ((low[:, axes] <= screen[list(axes)] + tolerance) &
                   (high[:, axes] >= screen[list(axes)] - tolerance)).all(axis=1)
    selected = np.flatnonzero(active)
    if len(selected) < 2:
        return None

    # A plan spatial index rejects disjoint and noncrossing pairs before XYZ calculations.
    planar = linestrings(np.stack((segments.start[selected, :2], segments.end[selected, :2]), axis=1))
    index = STRtree(planar)
    last_edge = np.array([len(_xyz(feature)) - 2 for feature in segments.features])
    best = None
    for offset in range(0, len(planar), 128):
        first, second = index.query(planar[offset:offset + 128], predicate="intersects")
        first = selected[first + offset]
        second = selected[second]
        same_feature = segments.owners[first] == segments.owners[second]
        adjacent = np.abs(segments.edges[first] - segments.edges[second]) == 1
        closure = (segments.edges[first] == 0) & (segments.edges[second] == last_edge[segments.owners[second]]) & (
            segments.start[first] == segments.end[second]).all(axis=1)
        keep = (first < second) & ~(same_feature & (adjacent | closure))
        keep &= ((np.minimum(low[first], low[second]) <= screen + tolerance) &
                 (np.maximum(high[first], high[second]) >= screen - tolerance)).all(axis=1)
        first, second = first[keep], second[keep]
        order = np.lexsort((second, first))
        first, second = first[order], second[order]
        u, v = delta[first, :2], delta[second, :2]
        denominator = _cross(u, v)
        unique = np.abs(denominator) > 1e-12 * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        first, second, u, v = first[unique], second[unique], u[unique], v[unique]
        if not len(first):
            continue
        # Both fractions use the same horizontal crossing. Average their independently interpolated elevations.
        separation = segments.start[second, :2] - segments.start[first, :2]
        t = np.clip(_cross(separation, v) / denominator[unique], 0., 1.)
        s = np.clip(_cross(separation, u) / denominator[unique], 0., 1.)
        on_first = segments.start[first] + t[:, None] * delta[first]
        on_second = segments.start[second] + s[:, None] * delta[second]
        points = (on_first + on_second) / 2.
        match = _closest(screen, tolerance, points, _project(project_xyz, points), "intersection",
                         segments=segments, indices=first)
        if match is not None and (best is None or round(match.distance_px, 8) < round(best.distance_px, 8)):
            best = match
    return best


def snap_point(screen_xy, project_xyz, lines, nodes=(), *, modes=SNAP_MODES, tolerance_px=10.,
               anchor=None, horizontal_factor=1., intersection_axes=(), clip=None, visible=None,
               spans=None, metric_factors=(1., 1., 1.)):
    """Return the closest enabled object snap, with Near as the free-point fallback.

    Supply only recorded survey points as ``nodes``. ``intersection_axes`` can identify
    screen axes independent of Z so irrelevant segments can be rejected earlier.
    ``clip`` restricts line snapping while retaining original segment indexes. ``visible``
    filters original discrete object locations without snapping to artificial clip endpoints.
    ``spans(feature)`` can group rendered chords using inclusive start and end vertex indexes.
    Midpoint follows half the sampled span length measured in the supplied XYZ units.
    """
    screen, tolerance = _screen_point(screen_xy, tolerance_px)
    modes = frozenset(modes)
    if not modes:
        return None
    if modes.difference(SNAP_MODES):
        raise ValueError("Unknown CAD object snap mode.")
    axes = tuple(intersection_axes)
    if any(axis not in (0, 1) for axis in axes):
        raise ValueError("Intersection culling can use only screen X and Y axes.")

    candidates = []
    if "node" in modes:
        recorded = [(node, point) for node in nodes if (point := _xyz(node)).shape == (3,) and np.isfinite(point).all()]
        if recorded:
            sources, points = zip(*recorded, strict=True)
            xyz = np.asarray(points)
            candidates.append(_closest(screen, tolerance, xyz, _project(project_xyz, xyz), "node", nodes=sources,
                                       visible=visible))

    segments = _segments(lines) if modes.difference({"node"}) else _segments(())
    if len(segments.start) and spans is not None and modes.intersection({"endpoint", "midpoint"}):
        for mode, (locations, indices) in _logical_points(segments, spans, modes, metric_factors).items():
            if locations:
                xyz = np.asarray(locations)
                candidates.append(_closest(screen, tolerance, xyz, _project(project_xyz, xyz), mode, segments=segments,
                                           indices=np.asarray(indices), visible=visible))
    elif len(segments.start):
        indices = np.arange(len(segments.start))
        if "endpoint" in modes:
            xyz = np.vstack((segments.start, segments.end))
            candidates.append(_closest(screen, tolerance, xyz, _project(project_xyz, xyz), "endpoint", segments=segments,
                                       indices=np.tile(indices, 2), visible=visible))
        if "midpoint" in modes:
            xyz = (segments.start + segments.end) / 2.
            candidates.append(_closest(screen, tolerance, xyz, _project(project_xyz, xyz), "midpoint", segments=segments,
                                       indices=indices, visible=visible))
    segments = _clipped(segments, clip) if modes.intersection({"near", "perpendicular", "intersection"}) else segments
    if len(segments.start):
        if "perpendicular" in modes and anchor is not None:
            xyz, selected = _perpendicular(segments, anchor, horizontal_factor)
            if len(xyz):
                candidates.append(_closest(screen, tolerance, xyz, _project(project_xyz, xyz), "perpendicular",
                                           segments=segments, indices=selected))
        if "intersection" in modes:
            candidates.append(_intersection(segments, project_xyz, screen, tolerance, _project(project_xyz, segments.start),
                                            _project(project_xyz, segments.end), axes))
    best = min((hit for hit in candidates if hit is not None), default=None,
               key=lambda hit: (round(hit.distance_px, 8), SNAP_MODES.index(hit.mode)))
    if best is None and "near" in modes and len(segments.start):
        best = _near(screen, tolerance, project_xyz, segments, _project(project_xyz, segments.start),
                     _project(project_xyz, segments.end))
    return best
