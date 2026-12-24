"""Optional orthophoto patch summaries for accepted TOPO training examples."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace

import numpy as np


_VERSION = 1
_RADIUS_M = .40
_SAMPLES = 13
_MODULATION = .045
_TOLERANCE = np.array([.19, .19, .20, .10, .10, .14, .11, .12, .12])


def _visible_patch(plot, xyz, left, right):
    target = plot._target()
    if target.isEmpty():
        return False
    positions = plot._widget_positions(xyz, target)
    minimum = np.maximum([target.x() + target.width() * left, target.top()], [0., 0.])
    maximum = np.minimum([target.x() + target.width() * right, target.bottom()], [plot.width(), plot.height()])
    return bool(np.isfinite(positions).all() and np.all((positions >= minimum) & (positions < maximum)))


def _read_tile(image, corners, positions, factor, rgb, observed):
    corners = np.asarray(corners, dtype=float)
    if corners.ndim != 2 or corners.shape[0] < 3 or corners.shape[1] != 2 or not np.isfinite(corners[:3]).all():
        return
    axes = ((corners[[1, 2]] - corners[0]) / [[image.width()], [image.height()]]).T
    spacing = np.linalg.svd(axes * factor, compute_uv=False)
    if spacing[-1] <= 1e-12 or spacing[0] > 2 * _RADIUS_M / 7:
        return
    pixels = np.linalg.solve(axes, (positions - corners[0]).T).T - .5
    eligible = (~observed & (pixels[:, 0] >= 0) & (pixels[:, 0] < image.width() - 1) &
                (pixels[:, 1] >= 0) & (pixels[:, 1] < image.height() - 1))
    for index in np.flatnonzero(eligible):
        x, y = pixels[index]
        col, row = int(x), int(y)
        east, south = x - col, y - row
        weights = [(1 - east) * (1 - south), east * (1 - south), (1 - east) * south, east * south]
        colors = np.asarray([image.pixelColor(col + dx, row + dy).getRgb()
                             for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))])
        color = np.asarray(weights) @ colors / 255.
        if color[3] >= .95:
            rgb[index] = color[:3]
            observed[index] = True


def ortho_evidence(workspace, xyz):
    """Summarize a fully visible georeferenced patch without storing any pixels."""
    if "top" not in workspace._visible_faces:
        return None
    plot = workspace.plots["top"]
    frame = plot.frame
    overlay = workspace.plan_imagery.overlays()
    if frame is None or frame._source is not workspace.sample or overlay is None or not plot.isVisible():
        return None
    tiles, _opacity, (left, right) = overlay
    factor = float(frame._source.factors[0])
    if not np.isfinite(factor) or factor <= 0:
        return None
    center = np.asarray(xyz, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        return None
    offsets = np.linspace(-_RADIUS_M, _RADIUS_M, _SAMPLES) / factor
    x, y = np.meshgrid(offsets, offsets)
    positions = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + center
    if not _visible_patch(plot, positions[[0, _SAMPLES - 1, -_SAMPLES, -1]], left, right):
        return None
    rgb = np.empty((len(positions), 3))
    observed = np.zeros(len(positions), dtype=bool)
    for image, corners in reversed(tiles):
        _read_tile(image, corners, positions[:, :2], factor, rgb, observed)
        if observed.all():
            break
    if not observed.all():
        return None
    patch = rgb.reshape(_SAMPLES, _SAMPLES, 3)
    gray = patch @ [.2126, .7152, .0722]
    low, middle, high = np.quantile(gray, [.15, .5, .85])
    red, green, blue = rgb.T
    gradient = np.hypot(*np.gradient(gray))
    soft_edges, strong_edges = np.quantile(gradient, [.60, .90])
    saturation = np.median(np.ptp(rgb, axis=1))
    near = np.hypot(x, y) <= .5 * _RADIUS_M / factor
    contrast = np.median(gray[near]) - np.median(gray[~near])
    return [float(value) for value in (_VERSION, low, middle, high, np.median(red - green), np.median(blue - green),
                                       saturation, soft_edges, strong_edges, contrast)]


def _parse(value):
    try:
        evidence = np.asarray(value, dtype=float)
    except (OverflowError, TypeError, ValueError):
        return None
    if (evidence.shape != (len(_TOLERANCE) + 1,) or evidence[0] != _VERSION or
            not np.isfinite(evidence).all() or (np.abs(evidence) > 1).any()):
        return None
    return evidence[1:]


def rescore_appearance(rows, examples, evidence_for_xyz):
    """Refine ranks for geometry-qualified proposals with comparable saved image evidence."""
    rows = tuple(rows)
    labels = {(row.code, row.layer) for row in rows}
    references = defaultdict(list)
    for example in examples:
        if not isinstance(example, Mapping):
            continue
        label = (example.get("code"), example.get("layer", ""))
        if all(isinstance(item, str) for item in label) and label in labels and (evidence := _parse(example.get("appearance"))) is not None:
            references[label].append(evidence)

    revised = []
    for row in rows:
        history = references[row.code, row.layer]
        if len(history) >= 3 and (evidence := _parse(evidence_for_xyz(row.xyz_m))) is not None:
            differences = (np.asarray(history) - evidence) / _TOLERANCE
            distances = np.sqrt(np.mean(differences ** 2, axis=1))
            near = np.partition(distances, 2)[:3]
            adjustment = _MODULATION * (1 - min(2., float(near.mean())))
            row = replace(row, score=float(np.clip(row.score + adjustment, 0., 1.)))
        revised.append(row)
    return sorted(revised, key=lambda row: -row.score)
