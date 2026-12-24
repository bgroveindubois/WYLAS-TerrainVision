"""Apply explicit surveyed segment pairs to a local part of a terrain TIN."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import shapely

from site_profile_classification import TinElevationSampler
from terrain_local_retin import _inside, _select_faces, replace_triangles, retriangulate_brush_patch
from terrain_wall_constraints import _MINIMUM_MODELED_WIDTH_M
from topo_tin import _XY_EPSILON


_EDGE_TOLERANCE = 8. * _XY_EPSILON
_Z_TOLERANCE = 1e-4


@dataclass(frozen=True)
class MapTinEdgeResult:
    mesh: object
    constraints: tuple[np.ndarray, ...]
    footprint: shapely.Geometry
    old_face_rows: np.ndarray
    new_face_rows: np.ndarray


def _segments(reference_xyz, other_xyz):
    segments = np.asarray((reference_xyz, other_xyz), dtype=float)
    if segments.shape != (2, 2, 3) or not np.isfinite(segments).all():
        raise ValueError("Select two surveyed segments with finite XYZ endpoints.")
    if np.any(np.linalg.norm(segments[:, 1, :2] - segments[:, 0, :2], axis=1) <= _EDGE_TOLERANCE):
        raise ValueError("Both selected segments need a nonzero plan length.")
    return segments


def _overlap(segments):
    reference, other = segments
    delta = reference[1] - reference[0]
    length = np.linalg.norm(delta[:2])
    direction = delta[:2] / length
    station = (other[:, :2] - reference[0, :2]) @ direction
    low, high = max(0., station.min()), min(length, station.max())
    if high - low <= _EDGE_TOLERANCE:
        raise ValueError("Select segments that overlap along the reference segment.")
    other_length = np.linalg.norm(other[1, :2] - other[0, :2])
    if abs(station[1] - station[0]) < .5 * other_length:
        raise ValueError("Select two segments running in approximately the same direction.")
    limits = np.array((low, high))
    first = reference[0] + (limits / length)[:, None] * delta
    last = other[0] + ((limits - station[0]) / (station[1] - station[0]))[:, None] * (other[1] - other[0])
    return first, last, np.array((-direction[1], direction[0]))


def make_map_tin_edge_rule(reference_xyz, other_xyz, mode):
    """Store the selected segments' original metric XYZ in a replayable rule."""
    if mode not in {"vertical", "horizontal"}:
        raise ValueError("Choose Vertical or Horizontal for the selected segments.")
    segments = _segments(reference_xyz, other_xyz)
    reference, other, normal = _overlap(segments)
    sides = (other[:, :2] - reference[:, :2]) @ normal
    if sides.min() < -_EDGE_TOLERANCE and sides.max() > _EDGE_TOLERANCE:
        raise ValueError("Choose two edges that keep their order along the shared span.")
    if mode == "vertical" and np.any(reference[:, 2] - other[:, 2] <= _Z_TOLERANCE):
        raise ValueError("Select the higher crest first and the lower toe second.")
    if mode == "horizontal" and np.max(np.abs(sides)) <= _EDGE_TOLERANCE:
        raise ValueError("A horizontal face needs two distinct plan edges.")
    return {"mode": mode, "reference_xyz": segments[0].tolist(), "other_xyz": segments[1].tolist()}


def _check(check_cancel):
    if check_cancel is not None:
        check_cancel()


def _coincident_toe_side(mesh, reference, toe, normal, spacing, check):
    # Sample each flank of a stacked pair when the survey XY gives no side.
    width = min(.15, max(.01, .5 * spacing))
    axis = shapely.LineString(reference[:, :2])
    mask = _select_faces(mesh, axis.buffer(2. * width), check)
    if not mask.any():
        raise ValueError("The selected crest and toe are outside supported terrain.")
    sampler = TinElevationSampler(replace_triangles(mesh, mesh.triangles[mask]))
    t = np.array((.25, .5, .75))
    mid = reference[0, :2] + t[:, None] * (reference[1, :2] - reference[0, :2])
    base_z = toe[0, 2] + t * (toe[1, 2] - toe[0, 2])
    flanks = np.stack([sampler.elevations(mid + side * width * normal) for side in (-1., 1.)])
    paired = np.isfinite(flanks).all(axis=0)
    if paired.any():
        errors = np.mean(np.abs(flanks[:, paired] - base_z[paired]), axis=1)
        if abs(errors[0] - errors[1]) > _Z_TOLERANCE:
            return -1. if errors[0] < errors[1] else 1.
    raise ValueError("The stacked crest and toe need nearby ground elevations that identify the toe side.")


def _face_polygon(first, second):
    return shapely.Polygon(np.vstack((first[:, :2], second[::-1, :2])))


def _rail_geometry(mesh, rule, spacing, check):
    reference, other, normal = _overlap(_segments(rule["reference_xyz"], rule["other_xyz"]))
    target = other.copy()
    apron = None
    if rule["mode"] == "horizontal":
        target[:, 2] = reference[:, 2]
    else:
        sides = (other[:, :2] - reference[:, :2]) @ normal
        at = int(np.argmax(abs(sides)))
        side = (np.sign(sides[at]) if abs(sides[at]) > _EDGE_TOLERANCE
                else _coincident_toe_side(mesh, reference, other, normal, spacing, check))
        target[:, :2] = reference[:, :2] + side * _MINIMUM_MODELED_WIDTH_M * normal
        if np.min(np.abs(sides)) > _MINIMUM_MODELED_WIDTH_M + _EDGE_TOLERANCE:
            apron = other
    face = _face_polygon(reference, target)
    if face.is_empty or not face.is_valid or face.area <= _XY_EPSILON**2:
        raise ValueError("The selected segments do not define a supported face.")
    area = face if apron is None else shapely.union(face, _face_polygon(target, apron))
    return (reference, other), (reference, target), apron, face, area


def _cut_interval(edge, rail, tolerance, margin):
    delta = edge[1] - edge[0]
    segment_length = np.linalg.norm(delta[:2])
    vector = rail[1] - rail[0]
    length = np.linalg.norm(vector[:2])
    unit = vector[:2] / length
    station = (edge[:, :2] - rail[0, :2]) @ unit
    span = station[1] - station[0]
    if segment_length <= _EDGE_TOLERANCE or abs(span) < .98 * segment_length:
        return None
    cuts = np.sort((-margin - station[0], length + margin - station[0])) / abs(span)
    if span < 0.:
        cuts = -cuts[::-1]
    low, high = np.clip(cuts, 0., 1.)
    if high - low <= _XY_EPSILON / segment_length:
        return None
    points = edge[0] + np.array((low, high))[:, None] * delta
    position = (points[:, :2] - rail[0, :2]) @ unit
    on_rail = rail[0] + (position / length)[:, None] * vector
    if (np.max(np.linalg.norm(points[:, :2] - on_rail[:, :2], axis=1)) > tolerance
            or np.max(np.abs(points[:, 2] - on_rail[:, 2])) > _Z_TOLERANCE):
        return None
    return low, high


def _remaining_fragments(path, rails, tolerance, margin):
    fragments, current = [], [path[0]]
    for start, end in zip(path[:-1], path[1:], strict=True):
        edge = np.stack((start, end))
        cuts = [cut for rail in rails if (cut := _cut_interval(edge, rail, tolerance, margin)) is not None]
        if not cuts:
            current.append(end)
            continue
        # The candidate matches the same surveyed rail, or coincident duplicates.
        low, high = min(a for a, _ in cuts), max(b for _, b in cuts)
        if low > 0.:
            current.append(start + low * (end - start))
        if len(current) > 1:
            fragments.append(np.asarray(current))
        current = [start + high * (end - start), end] if high < 1. else [end]
    if len(current) > 1:
        fragments.append(np.asarray(current))
    return fragments


def _height_on_edge(edge, xy):
    direction = edge[1, :2] - edge[0, :2]
    length_squared = direction @ direction
    if not length_squared:
        return np.broadcast_to(edge[:, 2], (len(xy), 2))
    fraction = np.clip((xy - edge[0, :2]) @ direction / length_squared, 0., 1.)
    return (edge[0, 2] + fraction * (edge[1, 2] - edge[0, 2]))[:, None]


def _conflicting_contact(piece, boundaries):
    for a, b in zip(piece[:-1], piece[1:], strict=True):
        edge = np.stack((a, b))
        line = (shapely.LineString(edge[:, :2]) if np.any(a[:2] != b[:2]) else shapely.Point(a[:2]))
        for boundary, geometry in boundaries:
            xy = shapely.get_coordinates(shapely.intersection(line, geometry))
            if len(xy) and np.any(abs(_height_on_edge(edge, xy) - _height_on_edge(boundary, xy)) > _Z_TOLERANCE):
                return True
    return False


def _protected_breaklines(paths, original, rails, face, spacing, check):
    # Automatic wall orientation can place a modeled toe a few millimeters
    # from the measured rail. Match both plan location and survey elevation.
    tolerance = max(_EDGE_TOLERANCE, min(.05, .05 * spacing))
    region = shapely.union_all([shapely.LineString(path[:, :2]) for path in (*original, *rails)]).buffer(2. * tolerance)
    ends = tuple(np.stack((rails[0][end], rails[1][end])) for end in (0, -1))
    boundaries = [(edge, shapely.LineString(edge[:, :2])) for edge in (*rails, *ends)
                  if np.any(edge[0, :2] != edge[1, :2])]
    preserved = []
    for path in paths:
        check()
        line = shapely.LineString(path[:, :2])
        if not region.intersects(line) and not face.intersects(line):
            preserved.append(path)
            continue
        pieces = _remaining_fragments(path, (*original, *rails), tolerance, _MINIMUM_MODELED_WIDTH_M)
        for piece in pieces:
            segment = shapely.LineString(piece[:, :2])
            if shapely.relate_pattern(segment, face, "T********"):
                raise ValueError("An unrelated hard breakline crosses the selected face. Shorten the edge pair.")
            if face.intersects(segment) and _conflicting_contact(piece, boundaries):
                raise ValueError("The face edge meets another surveyed breakline at a different elevation.")
        preserved.extend(pieces)
    return tuple(preserved)


def _fixed_protection(fixed, raw, face, check):
    used = fixed[_inside(fixed, face, check)]
    for rail in raw:
        vector = rail[1] - rail[0]
        fraction = np.clip((used[:, :2] - rail[0, :2]) @ vector[:2] / (vector[:2] @ vector[:2]), 0., 1.)
        selected = rail[0] + fraction[:, None] * vector
        distance = np.linalg.norm(used[:, :2] - selected[:, :2], axis=1)
        same = (distance <= _EDGE_TOLERANCE) & (np.abs(used[:, 2] - selected[:, 2]) <= _Z_TOLERANCE)
        used = used[~same]
    if len(used):
        raise ValueError("An independent surveyed control falls inside the selected face. Shorten the edge pair.")


def _surface_support(rails, apron, spacing, resources, check):
    outer = rails if apron is None else (*rails, apron)
    along = 1 + ceil(max(np.linalg.norm(path[1, :2] - path[0, :2]) for path in outer) / spacing)
    widths = [max(np.linalg.norm(b[:, :2] - a[:, :2], axis=1)) for a, b in zip(outer[:-1], outer[1:], strict=True)]
    across = [max(1, ceil(width / spacing)) for width in widths]
    count = along * (1 + sum(across))
    if count > (250_000 if resources is None else min(250_000, resources.memory_bytes // 1536)):
        raise ValueError("This face needs too many support vertices. Choose a shorter pair.")
    stations = np.linspace(0., 1., along)[:, None]
    paths = tuple(path[0] + stations * (path[1] - path[0]) for path in outer)
    support, ties = list(paths), []
    for a, b, steps in zip(paths[:-1], paths[1:], across, strict=True):
        check()
        weights = np.arange(1, steps)[:, None, None] / steps
        support.append((a + weights * (b - a)).reshape(-1, 3))
        ties.extend((np.stack((a[0], b[0])), np.stack((a[-1], b[-1]))))
    return np.vstack(support), (*paths, *ties)


def apply_map_tin_edge_rules(mesh, rules, model, *, hard_breaklines=(), fixed_xyz=(), check_cancel=None,
                            progress=None, resources=None):
    """Replace only the affected faces and keep the surveyed source arrays intact."""
    constraints = tuple(np.asarray(path, dtype=float) for path in hard_breaklines)
    fixed = np.asarray(fixed_xyz, dtype=float).reshape(-1, 3)
    original_rows = np.arange(len(mesh.triangles), dtype=np.intp)
    removed, footprints = [], []
    rules = tuple(rules)
    spacing = min(model.breakline_spacing_m or model.cell_size_m, model.cell_size_m)

    def check():
        _check(check_cancel)

    for index, rule in enumerate(rules):
        check()
        if progress is not None:
            progress(index / len(rules), "Enforcing surveyed TIN segment pairs")
        rule = make_map_tin_edge_rule(rule["reference_xyz"], rule["other_xyz"], rule["mode"])
        raw, rails, apron, face, area = _rail_geometry(mesh, rule, spacing, check)
        constraints = _protected_breaklines(constraints, raw, rails, face, spacing, check)
        _fixed_protection(fixed, raw, face, check)
        surface, exact = _surface_support(rails, apron, spacing, resources, check)
        retained = mesh.vertices[~_inside(mesh.vertices, area, check)]
        local_points = np.vstack((retained, surface))
        active = (*exact, *constraints)
        patch = retriangulate_brush_patch(mesh, local_points, active, area, model, prepared_constraints=True,
                                         check_cancel=check, resources=resources)
        if patch is None:
            raise ValueError("The local TIN boundary could not be preserved. Choose a shorter supported pair.")
        sampler = TinElevationSampler(replace_triangles(patch.mesh, patch.mesh.triangles[patch.new_face_rows]))
        if not np.allclose(sampler.elevations(surface[:, :2]), surface[:, 2], rtol=0., atol=_Z_TOLERANCE):
            raise ValueError("The selected face conflicts with nearby terrain constraints or unsupported ground.")
        removed.append(original_rows[patch.old_face_rows])
        original_rows = np.r_[np.delete(original_rows, patch.old_face_rows), np.full(len(patch.new_face_rows), -1)]
        footprints.append(patch.footprint)
        mesh, constraints = patch.mesh, active
    old = np.concatenate(removed) if removed else np.empty(0, dtype=np.intp)
    return MapTinEdgeResult(mesh, constraints, shapely.union_all(footprints), np.unique(old[old >= 0]),
                            np.flatnonzero(original_rows < 0))
