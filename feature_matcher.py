"""Match measured TOPO neighborhoods to accepted, sensor-scoped survey examples."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


DESCRIPTOR_VERSION = 1
NEIGHBORHOOD_RADII_M = (.18, .40, .80)
MIN_EXAMPLES = 3
_MIN_NEIGHBORS = 24
_MAX_NEIGHBORS = 1_024
_MAX_CANDIDATES = 120
_DISTANCE_LIMIT = .70
_CLASS_CODES = (2, 3, 4, 5, 6, 11)
# Normalizers set comparable tolerances for shape, relative height, and curvature.
_FEATURE_TOLERANCE = np.array([.30, .20, .30, .16, .13, .16, .22, .20, .26, .26])


class FeatureMatchCancelled(RuntimeError):
    """The user cancelled a TOPO neighborhood scan."""


@dataclass(frozen=True)
class FeatureSuggestion:
    xyz_m: tuple[float, float, float]
    code: str
    layer: str
    score: float
    example_count: int
    matched_examples: int

    @property
    def xyz(self):
        return self.xyz_m

    @property
    def examples(self):
        return self.example_count


def _local_inputs(points_m, center_m, channels):
    points = np.asarray(points_m, dtype=float)
    center = np.asarray(center_m, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Learning requires measured XYZ points and a finite survey position in meters.")
    flags = None
    if channels is not None and "classification" in channels:
        classes = np.asarray(channels["classification"])
        if classes.shape == (len(points),):
            flags = classes
    finite = np.isfinite(points).all(axis=1)
    unique, first = np.unique(points[finite] - center, axis=0, return_index=True)
    return unique, flags[finite][first] if flags is not None else None, center


def _scale_names(coverage_radius_m):
    if coverage_radius_m is None:
        return NEIGHBORHOOD_RADII_M
    radius = float(coverage_radius_m)
    return tuple(value for value in NEIGHBORHOOD_RADII_M if value <= radius + 1e-9)


def _curvature(xy, z):
    x, y = xy.T
    matrix = np.column_stack((np.ones(len(x)), x, y, x * x, x * y, y * y))
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, z, rcond=.03)
    if rank < matrix.shape[1]:
        return np.zeros(2)
    xx, xy, yy = coefficients[-3:]
    return np.clip(np.linalg.eigvalsh([[xx, .5 * xy], [.5 * xy, yy]]), -1.5, 1.5)


def _geometry(points):
    centroid = points.mean(axis=0)
    centered = points - centroid
    values, axes = np.linalg.eigh(centered.T @ centered / len(centered))
    strongest = values[-1]
    if strongest < .005:
        return None
    linearity = 1. - values[1] / strongest
    thickness = max(0., values[0] / strongest)
    flatness = abs(axes[2, 0]) * (values[1] - values[0]) / strongest
    z = points[:, 2]
    low, middle, high = np.quantile(z, [.10, .50, .90])
    xy_offset = np.linalg.norm(centroid[:2])
    horizontal_spread = np.sqrt(np.mean(np.sum(centered[:, :2] ** 2, axis=1)))
    curved_low, curved_high = _curvature(points[:, :2], z)
    return [float(value) for value in (linearity, thickness, flatness, low, middle, high,
                                       xy_offset, horizontal_spread, curved_low, curved_high)]


def _descriptor(points, distances, classes, radii):
    scales = {}
    for radius in radii:
        measured = np.flatnonzero(distances <= radius)
        count = len(measured)
        if count < _MIN_NEIGHBORS:
            continue
        # Input rows are sorted by XYZ. Spread samples across that order at high density.
        if count > _MAX_NEIGHBORS:
            measured = measured[np.linspace(0, count - 1, _MAX_NEIGHBORS, dtype=int)]
        geometry = _geometry(points[measured] / radius)
        if geometry is None:
            continue
        value = {"points": count, "geometry": geometry}
        if classes is not None:
            codes = classes[measured]
            if np.count_nonzero(np.isin(codes, _CLASS_CODES)) >= .7 * len(codes):
                value["classes"] = [float(np.mean(codes == code)) for code in _CLASS_CODES]
        scales[str(radius)] = value
    return {"version": DESCRIPTOR_VERSION, "scales": scales} if scales else None


def describe_neighborhood(points_m, center_m, channels=None, *, coverage_radius_m=None):
    """Describe local measured geometry at supported physical scales, independent of screen views."""
    radii = _scale_names(coverage_radius_m)
    if not radii:
        return None
    points, classes, _ = _local_inputs(points_m, center_m, channels)
    distances = np.linalg.norm(points, axis=1)
    return _descriptor(points, distances, classes, radii)


def _parse_descriptor(descriptor):
    if not isinstance(descriptor, Mapping) or descriptor.get("version") != DESCRIPTOR_VERSION:
        return {}
    scales = descriptor.get("scales")
    if not isinstance(scales, Mapping):
        return {}
    parsed = {}
    for radius in NEIGHBORHOOD_RADII_M:
        entry = scales.get(str(radius))
        if not isinstance(entry, Mapping):
            continue
        try:
            points = int(entry.get("points", 0))
            geometry = np.asarray(entry.get("geometry"), dtype=float)
            classes = np.asarray(entry.get("classes"), dtype=float)
        except (OverflowError, TypeError, ValueError):
            continue
        if points < _MIN_NEIGHBORS or geometry.shape != _FEATURE_TOLERANCE.shape or not np.isfinite(geometry).all():
            continue
        if classes.shape != (len(_CLASS_CODES),) or not np.isfinite(classes).all() or (classes < 0).any() or classes.sum() > 1.001:
            classes = None
        parsed[radius] = (geometry, classes)
    return parsed


def valid_descriptor(descriptor):
    """Return whether a serialized observation supplies usable measured geometry."""
    return bool(_parse_descriptor(descriptor))


def _profiles(examples, cancelled):
    grouped = defaultdict(list)
    for example in examples:
        if cancelled():
            raise FeatureMatchCancelled("Feature matching was cancelled.")
        if not isinstance(example, Mapping):
            continue
        code, layer = example.get("code"), example.get("layer", "")
        if not isinstance(code, str) or not code.strip() or not isinstance(layer, str):
            continue
        if descriptor := _parse_descriptor(example.get("descriptor")):
            grouped[code.strip(), layer.strip()].append(descriptor)

    profiles = {}
    for label, descriptors in grouped.items():
        if len(descriptors) < MIN_EXAMPLES:
            continue
        by_scale = {}
        for radius in NEIGHBORHOOD_RADII_M:
            rows = [index for index, descriptor in enumerate(descriptors) if radius in descriptor]
            if not rows:
                continue
            data = [descriptors[index][radius] for index in rows]
            geometry = np.stack([value for value, _ in data])
            classes = np.stack([value if value is not None else np.full(len(_CLASS_CODES), np.nan)
                                for _, value in data])
            by_scale[radius] = (np.asarray(rows), geometry, classes)
        profiles[label] = (len(descriptors), by_scale)
    return profiles


def _matching_profiles(query, profiles):
    scored = []
    for label, (count, scales) in profiles.items():
        distances = np.zeros(count)
        compared = np.zeros(count, dtype=np.intp)
        for radius, (geometry, classes) in query.items():
            if radius not in scales:
                continue
            rows, reference, flags = scales[radius]
            delta = (reference - geometry) / _FEATURE_TOLERANCE
            metric = np.mean(delta * delta, axis=1)
            if classes is not None:
                metric += .04 * np.nan_to_num(np.mean((flags - classes) ** 2, axis=1), nan=0.)
            distances[rows] += metric
            compared[rows] += 1
        common = compared > 0
        mismatch = np.sqrt(distances[common] / compared[common])
        mismatch += .08 * (compared[common] == 1)
        matching = mismatch[mismatch <= _DISTANCE_LIMIT]
        if len(matching) >= 2:
            best = float(np.mean(np.partition(matching, 1)[:2]))
            scored.append((best, label, count, len(matching)))
    return sorted(scored)


def _candidate_rows(points, rows, search_radius_m, cancelled):
    local = points[rows]
    dist_square = np.einsum("ij,ij->i", local, local)
    # One return per small 3D voxel avoids oversampling dense surfaces or scan rows.
    cell = max(.035, search_radius_m / 12.)
    voxels = np.floor(local / cell).astype(np.int64)
    order = np.lexsort((local[:, 2], local[:, 1], local[:, 0], dist_square, voxels[:, 2], voxels[:, 1], voxels[:, 0]))
    ordered = voxels[order]
    keep = np.r_[True, np.any(np.diff(ordered, axis=0), axis=1)]
    rows = rows[order[keep]]
    if len(rows) <= _MAX_CANDIDATES:
        return rows
    # Keep near-click proposals and distribute the remaining evaluations across the volume.
    centers = points[rows]
    nearest = np.argsort(np.einsum("ij,ij->i", centers, centers), kind="stable")[:16]
    selected = list(nearest)
    spacing = cKDTree(centers[nearest]).query(centers)[0] ** 2
    spacing[nearest] = -np.inf
    while len(selected) < _MAX_CANDIDATES:
        if cancelled():
            raise FeatureMatchCancelled("Feature matching was cancelled.")
        row = int(np.argmax(spacing))
        selected.append(row)
        offsets = centers - centers[row]
        spacing = np.minimum(spacing, np.einsum("ij,ij->i", offsets, offsets))
        spacing[row] = -np.inf
    return rows[selected]


def suggest_features(points_m, candidate_center_m, examples, *, channels=None, coverage_radius_m=None, search_radius_m=1.,
                     max_suggestions=6, cancelled=lambda: False):
    """Rank nearby measured positions from accepted examples. Return review proposals only."""
    search = float(search_radius_m)
    limit = int(max_suggestions)
    if not np.isfinite(search) or search <= 0 or limit < 1:
        raise ValueError("Set a positive feature search radius and result limit.")
    if cancelled():
        raise FeatureMatchCancelled("Feature matching was cancelled.")
    profiles = _profiles(examples, cancelled)
    if not profiles:
        return []
    if not (radii := _scale_names(coverage_radius_m)):
        return []
    reach = float(coverage_radius_m) if coverage_radius_m is not None else np.inf
    offsets, classes, origin = _local_inputs(points_m, candidate_center_m, channels)
    distances = np.linalg.norm(offsets, axis=1)
    local = distances <= min(search + radii[-1], reach)
    points, distances = offsets[local], distances[local]
    if classes is not None:
        classes = classes[local]
    rows = np.flatnonzero(distances <= min(search, reach - radii[0]))
    if len(points) < _MIN_NEIGHBORS or not len(rows):
        return []
    tree = cKDTree(points)
    candidates = []
    for row in _candidate_rows(points, rows, search, cancelled):
        if cancelled():
            raise FeatureMatchCancelled("Feature matching was cancelled.")
        relevant = _scale_names(reach - distances[row])
        if not relevant:
            continue
        near = np.asarray(tree.query_ball_point(points[row], relevant[-1], return_sorted=True), dtype=np.intp)
        samples = points[near] - points[row]
        descriptor = _descriptor(samples, np.linalg.norm(samples, axis=1), classes[near] if classes is not None else None,
                                 relevant)
        query = _parse_descriptor(descriptor)
        if not (matches := _matching_profiles(query, profiles)):
            continue
        best, (code, layer), count, matching = matches[0]
        if len(matches) > 1 and matches[1][0] - best < .08:
            continue
        score = float(np.exp(-best * best))
        candidate = FeatureSuggestion(tuple(map(float, origin + points[row])), code, layer, score, count, matching)
        candidates.append((candidate, distances[row]))
    candidates.sort(key=lambda pair: (-pair[0].score, pair[1], pair[0].code, pair[0].layer, pair[0].xyz_m))
    result = []
    separation = min(.35, max(.12, search * .25))
    for suggestion, _ in candidates:
        center = np.asarray(suggestion.xyz_m)
        if all(np.linalg.norm(center - other.xyz_m) >= separation for other in result):
            result.append(suggestion)
            if len(result) == limit:
                break
    return result
