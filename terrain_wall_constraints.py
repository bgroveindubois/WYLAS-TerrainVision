"""Order narrowly spaced wall edges for a single-valued terrain TIN."""

import numpy as np
import shapely
from scipy.spatial import cKDTree

from terrain_breakline_loft import _STACKED_Z_TOLERANCE_M, _require_memory, _station_lines
from terrain_gradebreak_fill import (_MATE_PARALLEL_LIMIT, _MAX_TRANSVERSE_RAIL_GRADE, _MIN_WALL_RISE_M,
                                     _NARROW_WALL_WIDTH_M, _WALL_FACE_GRADE)
from topo_tin import _XY_EPSILON


_BATCH = 128
_MINIMUM_WALL_RISE_M = .15
_MINIMUM_MODELED_WIDTH_M = .002


def _path_tangents(path):
    if len(path) < 2:
        return np.zeros((len(path), 2))
    delta = np.diff(path[:, :2], axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / np.maximum(lengths, _XY_EPSILON)[:, None]
    previous = np.vstack((directions[0], directions))
    following = np.vstack((directions, directions[-1]))
    tangent = previous + following
    length = np.linalg.norm(tangent, axis=1)
    # Offset short straight sections while preserving surveyed bends and joins.
    valid = np.einsum("ij,ij->i", previous, following) >= np.sqrt(1. - _MATE_PARALLEL_LIMIT**2)
    tangent[valid] /= length[valid, None]
    tangent[~valid] = 0.
    return tangent


def _steep_steps(path):
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta[:, :2], axis=1)
    return np.abs(delta[:, 2]) >= np.maximum(_MIN_WALL_RISE_M, _WALL_FACE_GRADE * lengths - _XY_EPSILON)


def _wall_runs(paths):
    tangents, run_ids = [], []
    run = 0
    for path in paths:
        stops = np.r_[0, np.flatnonzero(_steep_steps(path)) + 1, len(path)]
        for first, after in zip(stops[:-1], stops[1:], strict=True):
            section = path[first:after]
            tangents.append(_path_tangents(section))
            run_ids.append(np.full(len(section), run, dtype=np.intp))
            run += 1
    return np.concatenate(tangents), np.concatenate(run_ids)


def _survey_mates(vertices, tangents, owners, lines, edge_tree, starts, deltas, lengths, tolerance, *,
                  vertical=False, row_ids=None, edge_rows=None, runs=None, only_within_path=False):
    rows, segments = edge_tree.query(shapely.points(vertices[:, :2]), predicate="dwithin", distance=tolerance)
    same_figure = owners[rows] == lines.owners[segments]
    eligible = np.zeros_like(same_figure) if only_within_path else ~same_figure
    if runs is not None:
        source = row_ids[rows]
        target = edge_rows[segments]
        separate_runs = runs[source] != runs[target]
        nonadjacent = (source < target - 1) | (source > target + 2)
        eligible |= same_figure & (separate_runs | nonadjacent)
    rows, segments = rows[eligible], segments[eligible]
    edge_xy = deltas[segments, :2]
    dot = np.einsum("ij,ij->i", tangents[rows], edge_xy) / lengths[segments]
    fraction = np.einsum("ij,ij->i", vertices[rows, :2] - starts[segments, :2], edge_xy) / lengths[segments]**2
    projection = starts[segments] + np.clip(fraction, 0., 1.)[:, None] * deltas[segments]
    distance = np.linalg.norm(projection[:, :2] - vertices[rows, :2], axis=1)
    rise = np.abs(projection[:, 2] - vertices[rows, 2])
    wall_grade = _WALL_FACE_GRADE if vertical else _MAX_TRANSVERSE_RAIL_GRADE
    minimum_rise = _MIN_WALL_RISE_M if vertical else _MINIMUM_WALL_RISE_M
    if vertical and runs is not None:
        source = row_ids[rows]
        target = edge_rows[segments]
        joined = (owners[rows] == lines.owners[segments]) & (
            (runs[np.maximum(source - 1, 0)] == runs[target])
            | (runs[np.minimum(source + 1, len(runs) - 1)] == runs[target])) & (runs[source] != runs[target])
        slack = np.where(joined, tolerance, _XY_EPSILON)
    else:
        slack = _XY_EPSILON if vertical else tolerance
    longitudinal_grade = np.abs(deltas[segments, 2]) / lengths[segments]
    ordinary = longitudinal_grade < wall_grade if vertical else longitudinal_grade <= wall_grade
    paired = ((np.abs(dot) >= np.sqrt(1. - _MATE_PARALLEL_LIMIT**2))
              & ordinary
              & (fraction * lengths[segments] >= -slack)
              & ((fraction - 1.) * lengths[segments] <= slack)
              & (rise >= np.maximum(minimum_rise, wall_grade * distance - _XY_EPSILON)))
    if vertical:
        paired &= projection[:, 2] > vertices[rows, 2]
    rows, segments, distance, projection = rows[paired], segments[paired], distance[paired], projection[paired]
    if vertical and runs is not None and len(rows):
        # Use the perpendicular match on each run before comparing the
        # elevations of independent crests. A higher station along one sloping
        # run must not pull an interior toe longitudinally out of its section.
        groups = runs[edge_rows[segments]]
        closest = np.lexsort((distance, groups, rows))
        ordered_rows, ordered_groups = rows[closest], groups[closest]
        first = np.r_[True, (ordered_rows[1:] != ordered_rows[:-1]) | (ordered_groups[1:] != ordered_groups[:-1])]
        keep = closest[first]
        rows, segments, distance, projection = rows[keep], segments[keep], distance[keep], projection[keep]
    ordered = np.lexsort((distance, -projection[:, 2], rows)) if vertical else np.lexsort((distance, rows))
    rows, segments, projection = rows[ordered], segments[ordered], projection[ordered]
    _, first, counts = np.unique(rows, return_index=True, return_counts=True)
    for start, count in zip(first, counts, strict=True):
        stop = start + count
        neighbors = segments[start:stop]
        if vertical:
            yield rows[start], neighbors, projection[start:stop]
        elif np.all(lines.owners[neighbors] == lines.owners[neighbors[0]]):
            yield rows[start], segments[start], projection[start]


def _ground_sides(points, index, center, tangent, normal, source_z, mate_z, spacing, clearance, *,
                  reach=None, barriers=None, owners=None, pair=(), competing=(), overlap_band=0.):
    radius = 12. * spacing if reach is None else np.hypot(1.5 * spacing, reach)
    ids = index.query_ball_point(center, radius)
    nearby = points[ids]
    offset = nearby[:, :2] - center
    along, across = offset @ tangent, offset @ normal
    flank = (np.abs(along) <= 1.5 * spacing) & (np.abs(across) > clearance)
    if reach is not None:
        flank &= np.linalg.norm(offset, axis=1) <= reach
    if barriers is not None and flank.any():
        candidates = np.flatnonzero(flank)
        legs = shapely.linestrings(np.stack((np.broadcast_to(center, (len(candidates), 2)),
                                           nearby[candidates, :2]), axis=1))
        rows, hit = barriers.query(legs, predicate="intersects")
        blocked = ~np.isin(owners[hit], pair)
        if overlap_band and len(competing):
            # Nearby overlapping rails compete for this wall. Cross them only
            # inside the immediate wall band to sample the actual terrain flank.
            overlap = np.flatnonzero(blocked & np.isin(owners[hit], competing))
            if len(overlap):
                sample = candidates[rows[overlap]]
                beyond_band = offset[sample]
                fraction = overlap_band / abs(across[sample])
                active = fraction < 1.
                blocked[overlap[~active]] = False
                start = center + beyond_band[active] * fraction[active, None]
                beyond = shapely.linestrings(np.stack((start, nearby[sample[active], :2]), axis=1))
                active_overlap = overlap[active]
                blocked[active_overlap] = shapely.intersects(beyond, barriers.geometries[hit[active_overlap]])
        flank[candidates[rows[blocked]]] = False
    across, elevations = across[flank], nearby[flank, 2]
    source_error, mate_error = np.abs(elevations - source_z), np.abs(elevations - mate_z)
    tolerance = min(.35, max(.035, .25 * abs(source_z - mate_z)))
    vote = np.zeros(len(across), dtype=np.int8)
    vote[(source_error <= tolerance) & (source_error + .025 < mate_error)] = 1
    vote[(mate_error <= tolerance) & (mate_error + .025 < source_error)] = -1
    sides = []
    for positive in (False, True):
        side = np.flatnonzero((across > 0.) == positive)
        nearest = side[np.argsort(np.abs(across[side]), kind="stable")[:8]]
        evidence = vote[nearest]
        majority = int(evidence.sum())
        sides.append(int(np.sign(majority)) if len(nearest) >= 2 and abs(majority) * 2 > len(nearest) else 0)
    return np.array(sides)


def _wall_flanks(source, mate, axis, normal, ground, measured, spacing, clearance, reach, barriers, owners, pair):
    center = (source[:2] + mate[:2]) / 2.
    sides = _ground_sides(*ground, center, axis, normal, source[2], mate[2], spacing, clearance,
                          reach=reach, barriers=barriers, owners=owners, pair=pair)
    if measured is None:
        return sides
    observed = _ground_sides(*measured, center, axis, normal, source[2], mate[2], spacing, max(clearance, spacing),
                             reach=reach, barriers=barriers, owners=owners, pair=pair)
    if np.any((sides != 0) & (observed == -sides)):
        return None
    sides[sides == 0] = observed[sides == 0]
    return sides


def _narrow_competitors(source, mate, axis, pair, lines, tree, starts, deltas, lengths):
    """Find parallel alternatives that share one surveyed rail in this narrow section."""
    center = (source[:2] + mate[:2]) / 2.
    nearby = tree.query(shapely.Point(center), predicate="dwithin", distance=_NARROW_WALL_WIDTH_M)
    rows = nearby[~np.isin(lines.owners[nearby], pair)]
    if not len(rows):
        return ()
    direction = deltas[rows, :2] / lengths[rows, None]
    aligned = abs(direction @ axis) >= np.sqrt(1. - _MATE_PARALLEL_LIMIT**2)
    ordinary = abs(deltas[rows, 2]) < _WALL_FACE_GRADE * lengths[rows]
    fraction = np.einsum("ij,ij->i", center - starts[rows, :2], direction) / lengths[rows]
    targets = starts[rows] + np.clip(fraction, 0., 1.)[:, None] * deltas[rows]
    lower_run = np.linalg.norm(targets[:, :2] - source[:2], axis=1)
    upper_run = np.linalg.norm(targets[:, :2] - mate[:2], axis=1)
    rising = ((lower_run < _NARROW_WALL_WIDTH_M)
              & (targets[:, 2] - source[2] >= np.maximum(_MIN_WALL_RISE_M, _WALL_FACE_GRADE * lower_run)))
    falling = ((upper_run < _NARROW_WALL_WIDTH_M)
               & (mate[2] - targets[:, 2] >= np.maximum(_MIN_WALL_RISE_M, _WALL_FACE_GRADE * upper_run)))
    rivals = aligned & ordinary & (fraction >= -_XY_EPSILON) & (fraction <= 1. + _XY_EPSILON) & (rising | falling)
    return lines.owners[rows[rivals]]


def _suppress_narrow_walls(vertices, runs, connections, anchors, normals, side, widths, ratios, evidence, spacing, check):
    """Keep one supported face at shared rail stations in the same downhill direction."""
    removed = np.zeros(len(vertices), dtype=bool)
    rows = np.flatnonzero((evidence > 0) & (widths < _NARROW_WALL_WIDTH_M))
    if len(rows) < 2:
        return removed
    toe_run = runs[rows]
    crest_run = connections[rows]
    xy = np.vstack((vertices[rows, :2], anchors[rows]))
    rail = np.r_[toe_run, crest_run]
    order = np.argsort(rail, kind="stable")
    stops = np.r_[0, np.flatnonzero(np.diff(rail[order])) + 1, len(order)]
    downward = normals * side[:, None]
    lower = np.full((int(runs.max()) + 1, 3), np.inf)
    upper = np.full_like(lower, -np.inf)
    np.minimum.at(lower, runs, vertices)
    np.maximum.at(upper, runs, vertices)
    geometry = np.lexsort((*upper.T[::-1], *lower.T[::-1]))
    rail_order = np.argsort(geometry)
    for first, after in zip(stops[:-1], stops[1:], strict=True):
        check()
        group = order[first:after]
        walls = rows[group % len(rows)]
        if len(np.unique(toe_run[group % len(rows)])) < 2:
            continue
        local = xy[group]
        tree = cKDTree(local)
        for start in range(0, len(group), _BATCH):
            check()
            around = tree.query_ball_point(local[start:start + _BATCH], .51 * spacing)
            for row, nearby in zip(walls[start:start + _BATCH], around, strict=True):
                other = walls[nearby]
                competing = (runs[other] != runs[row]) & ((downward[other] @ downward[row]) >= .95)
                equal_ratio = abs(ratios[other] - ratios[row]) <= 1e-12
                equal_width = abs(widths[other] - widths[row]) <= _XY_EPSILON
                narrower = widths[other] < widths[row] - _XY_EPSILON
                stable = rail_order[runs[other]] < rail_order[runs[row]]
                steeper = (ratios[other] < ratios[row] - 1e-12) | (equal_ratio & (narrower | (equal_width & stable)))
                better = (evidence[other] > evidence[row]) | ((evidence[other] == evidence[row]) & steeper)
                removed[row] |= bool(np.any(competing & better))
    return removed


def _vertical_wall_toes(vertices, tangents, owners, offsets, lines, edge_tree, support, support_index,
                        measured, measured_index, spacing, reach, minimum_width, check, *, runs=None,
                        only_within_path=False):
    """Hold each crest fixed and continue a supported toe along the same surveyed pair."""
    starts = lines.spans[:, 0]
    deltas = lines.spans[:, 1] - starts
    lengths = np.linalg.norm(deltas[:, :2], axis=1)
    edge_rows = offsets[lines.owners] + lines.stations
    mates = np.full(len(vertices), -1, dtype=np.intp)
    crest_rows = np.full(len(vertices), -1, dtype=np.intp)
    connections = np.full(len(vertices), -1, dtype=np.intp)
    side = np.zeros(len(vertices), dtype=np.int8)
    anchors = np.zeros((len(vertices), 2))
    normals = np.zeros((len(vertices), 2))
    widths = np.full(len(vertices), np.inf)
    ratios = np.full(len(vertices), np.inf)
    support_rank = np.zeros(len(vertices), dtype=np.int8)
    observed = None if measured_index is None else (measured, measured_index)
    for start in range(0, len(vertices), _BATCH):
        check()
        block = slice(start, start + _BATCH)
        candidates = _survey_mates(vertices[block], tangents[block], owners[block], lines, edge_tree,
                                   starts, deltas, lengths, min(reach, spacing), vertical=True,
                                   row_ids=np.arange(start, min(start + _BATCH, len(vertices))),
                                   edge_rows=edge_rows, runs=runs, only_within_path=only_within_path)
        for row, segments, projections in candidates:
            row += start
            source = vertices[row]
            competing = lines.owners[segments] if len(segments) > 1 else ()
            best_support = -1
            for segment, mate in zip(segments, projections, strict=True):
                owner, crest = lines.owners[segment], edge_rows[segment]
                axis = deltas[segment, :2] / lengths[segment]
                if axis @ tangents[row] < 0.:
                    axis = -axis
                normal = np.array([-axis[1], axis[0]])
                width = abs((source[:2] - mate[:2]) @ normal)
                ratio = width / (mate[2] - source[2])
                narrow = width < _NARROW_WALL_WIDTH_M
                if best_support == 2 and (not narrow or ratio >= ratios[row] - 1e-12):
                    continue
                clearance = max(.15 * spacing, width / 2. + _XY_EPSILON)
                pair = (owners[row], owner)
                close = (_narrow_competitors(source, mate, axis, pair, lines, edge_tree, starts, deltas, lengths)
                         if narrow else ())
                if len(close) or len(competing):
                    ground = (support, support_index) if observed is None else observed
                    center = (source[:2] + mate[:2]) / 2.
                    alternatives = (*close, *competing) if len(close) else competing
                    band = _NARROW_WALL_WIDTH_M if len(close) else min(.05, .05 * spacing)
                    flanks = _ground_sides(*ground, center, axis, normal, source[2], mate[2], spacing, clearance,
                                          reach=reach, barriers=edge_tree, owners=lines.owners, pair=pair,
                                          competing=alternatives, overlap_band=band)
                else:
                    flanks = _wall_flanks(source, mate, axis, normal, (support, support_index), observed,
                                          spacing, clearance, reach, edge_tree, lines.owners, pair)
                if flanks is None or (flanks[0] != 0 and flanks[0] == flanks[1]):
                    continue
                vote = evidence = 0
                if flanks[0] != 0 and flanks[1] == -flanks[0]:
                    vote = flanks[1]
                    evidence = 2
                elif runs is not None and owners[row] == owner and abs(runs[row] - runs[crest]) == 1:
                    # An explicit surveyed drop connects these runs and can
                    # use one decisive flank when the other is sparse.
                    vote = flanks[1] or -flanks[0]
                    evidence = int(vote != 0)
                # Compare cross-wall grade within the narrow band only. At
                # equal evidence and grade, retain the original crest priority.
                steeper = (evidence > 0 and evidence == best_support and narrow
                           and widths[row] < _NARROW_WALL_WIDTH_M and ratio < ratios[row] - 1e-12)
                if evidence > best_support or steeper:
                    best_support = evidence
                    mates[row], anchors[row], normals[row] = owner, mate[:2], normal
                    crest_rows[row] = crest
                    connections[row] = owner if runs is None else runs[crest]
                    side[row] = vote
                    widths[row], ratios[row], support_rank[row] = width, ratio, evidence
                if best_support == 2 and widths[row] >= _NARROW_WALL_WIDTH_M:
                    break

    suppressed = (_suppress_narrow_walls(vertices, runs, connections, anchors, normals, side, widths, ratios,
                                         support_rank, spacing, check) if runs is not None
                  else np.zeros(len(vertices), dtype=bool))
    mates[suppressed] = crest_rows[suppressed] = connections[suppressed] = -1
    side[suppressed] = 0
    corrected = vertices.copy()
    crests = np.zeros(len(vertices), dtype=bool)
    continuous_crests = np.zeros(len(vertices), dtype=bool)
    for first, after in zip(offsets[:-1], offsets[1:], strict=True):
        check()
        split = connections[first + 1:after] != connections[first:after - 1]
        if runs is not None:
            split |= runs[first + 1:after] != runs[first:after - 1]
        changes = first + np.flatnonzero(split) + 1
        starts, stops = np.r_[first, changes], np.r_[changes, after]
        for a, b in zip(starts, stops, strict=True):
            if b - a < 2 or mates[a] < 0:
                continue
            votes = side[a:b]
            supported = votes[votes != 0]
            if len(supported) and np.all(supported == supported[0]):
                corrected[a:b, :2] = anchors[a:b] + (supported[0] * minimum_width) * normals[a:b]
                crests[crest_rows[a:b]] = True
                crests[crest_rows[a:b] + 1] = True
                if mates[a] == owners[a]:
                    continuous_crests[crest_rows[a:b]] = True
    corrected[crests] = vertices[crests]
    return corrected, mates, crests, crest_rows, continuous_crests, suppressed


def _narrow_step_section(path, start, stop):
    """Choose one surveyed grade within a narrow monotone step sequence."""
    section = path[start:stop + 1]
    if len(section) < 3 or np.linalg.norm(np.ptp(section[:, :2], axis=0)) >= _NARROW_WALL_WIDTH_M:
        return start, stop
    delta = np.diff(section, axis=0)
    directions = delta[:, :2] / abs(delta[:, 2:3])
    # Densification may split a surveyed segment into equal directions.
    bends = np.r_[0, np.flatnonzero(np.linalg.norm(np.diff(directions, axis=0), axis=1) > 1e-8) + 1, len(delta)]
    runs = section[bends[1:]] - section[bends[:-1]]
    width = np.linalg.norm(runs[:, :2], axis=1)
    ratios = width / abs(runs[:, 2])
    crest_z = np.maximum(section[bends[1:], 2], section[bends[:-1], 2])
    selected = np.lexsort((-crest_z, width, ratios))[0]
    return start + bends[selected], start + bends[selected + 1]


def _locally_vertical_steps(vertices, corrected, offsets, crests, crest_rows, continuous_crests,
                            suppressed, minimum_width, check):
    """Anchor a steep continuous crossing to its high end and connected lower leg."""
    for first, after in zip(offsets[:-1], offsets[1:], strict=True):
        check()
        path = vertices[first:after]
        steep = np.r_[False, _steep_steps(path), False]
        for first_step, last_step in np.flatnonzero(steep[1:] != steep[:-1]).reshape(-1, 2):
            section = path[first_step:last_step + 1]
            rise = np.diff(section[:, 2])
            if np.all(rise < 0.):
                descending = True
            elif np.all(rise > 0.):
                descending = False
            else:
                continue
            start, stop = _narrow_step_section(path, first_step, last_step)
            single_step = start != first_step or stop != last_step
            if descending:
                crest, toe, lower_leg, upper_leg = start, stop, last_step + 1, start - 1
            else:
                crest, toe, lower_leg, upper_leg = stop, start, first_step - 1, stop + 1
            if crests[first + toe] or suppressed[first + toe]:
                continue
            has_lower_leg = 0 <= lower_leg < len(path)
            direction = path[toe, :2] - path[crest, :2]
            if has_lower_leg and (not single_step or np.linalg.norm(direction) <= _XY_EPSILON):
                lower_end = last_step if descending else first_step
                direction = path[lower_leg, :2] - path[lower_end, :2]
            length = np.linalg.norm(direction)
            if length <= _XY_EPSILON:
                continue
            direction /= length
            offset = minimum_width * direction
            if 0 <= upper_leg < len(path):
                upper_direction = path[upper_leg, :2] - path[crest, :2]
                if (not single_step and has_lower_leg and upper_direction @ direction
                        > np.linalg.norm(upper_direction) * np.sqrt(1. - _MATE_PARALLEL_LIMIT**2)):
                    # Both legs head into the same frontage. A longitudinal
                    # return needs a wall pair to identify its exterior side.
                    step = 1 if lower_leg > toe else -1
                    boundary = len(path) if step > 0 else -1
                    for neighbor in range(lower_leg, boundary, step):
                        edge = min(neighbor, neighbor - step)
                        if steep[edge + 1]:
                            break
                        paired = crest_rows[first + neighbor]
                        if not first <= paired < after - 1 or np.array_equal(corrected[first + neighbor], path[neighbor]):
                            continue
                        along = vertices[paired + 1, :2] - vertices[paired, :2]
                        norm = np.linalg.norm(along)
                        if norm <= _XY_EPSILON:
                            continue
                        normal = np.array([-along[1], along[0]]) / norm
                        side = (corrected[first + neighbor, :2] - vertices[paired, :2]) @ normal
                        if abs(side) > _XY_EPSILON:
                            offset = np.sign(side) * minimum_width * normal
                            break
                    else:
                        continue
                    if steep[edge + 1]:
                        continue
                upper_edge = min(crest, upper_leg)
                if not steep[upper_edge + 1]:
                    continuous_crests[first + upper_edge] = True
            section = path[start:stop + 1]
            rows = first + np.arange(start, stop + 1)
            movable = (rows != first + crest) & ~crests[rows]
            fraction = (path[crest, 2] - section[:, 2]) / abs(path[crest, 2] - path[toe, 2])
            corrected[rows[movable], :2] = path[crest, :2] + fraction[movable, None] * offset
            crest_rows[rows[movable]] = first + crest


def _has_survey_join(pair_xy, fixed_edges, across_edges):
    xy, source = shapely.get_coordinates(pair_xy, return_index=True)
    edges = fixed_edges[source]
    others = across_edges[source]

    def elevation(parts):
        delta = parts[:, 1] - parts[:, 0]
        distance = np.einsum("ij,ij->i", xy - parts[:, 0, :2], delta[:, :2])
        width = np.einsum("ij,ij->i", delta[:, :2], delta[:, :2])
        fraction = np.clip(distance / width, 0., 1.)
        return parts[:, 0, 2] + fraction * delta[:, 2]

    difference = elevation(edges) - elevation(others)
    above = np.full(len(pair_xy), np.inf)
    below = np.full(len(pair_xy), -np.inf)
    np.minimum.at(above, source, difference)
    np.maximum.at(below, source, difference)
    return (above <= _STACKED_Z_TOLERANCE_M) & (below >= -_STACKED_Z_TOLERANCE_M)


def _unrelated_contacts(block, source_edges, source_shapes, rows, hits, edge_info, points, changed, original):
    edge_tree, _, edge_rows = edge_info
    others = edge_rows[hits]
    other_edges = points[others[:, None] + [0, 1]]
    geometry = shapely.intersection(source_shapes[rows], edge_tree.geometries[hits])
    if original:
        return _has_survey_join(geometry, source_edges[rows], other_edges)
    xy, references = shapely.get_coordinates(geometry, return_index=True)
    endpoints = source_edges[rows[references], :, :2]
    fixed = ~changed[block[rows[references]]]
    on_end = np.linalg.norm(xy[:, None] - endpoints, axis=2) <= _XY_EPSILON
    new = np.zeros(len(rows), dtype=bool)
    np.logical_or.at(new, references, ~(on_end & fixed).any(axis=1))
    return new


def _protect_shared_edges(vertices, corrected, mates, spans, trees, owners, check, *, runs=None, crest_rows=None):
    changed = (vertices != corrected).any(axis=1)
    affected = spans[changed[spans].any(axis=1)]
    refused = np.zeros(len(vertices), dtype=bool)
    for start in range(0, len(affected), _BATCH):
        check()
        block = affected[start:start + _BATCH]
        own = owners[block[:, 0]]
        partner = mates[block]
        for points, edge_info in zip((vertices, corrected), trees, strict=True):
            edge_tree, edge_owners, edge_rows = edge_info
            xy = points[block, :2]
            nonzero = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1) > _XY_EPSILON
            active = np.flatnonzero(nonzero)
            source_shapes = np.empty(len(block), dtype=object)
            source_shapes[active] = shapely.linestrings(xy[active])
            rows, hits = edge_tree.query(source_shapes[active], predicate="intersects")
            rows, others = active[rows], edge_owners[hits]
            unrelated = (others != own[rows]) & (others != partner[rows, 0]) & (others != partner[rows, 1])
            if runs is not None and len(rows):
                segments = block[rows]
                foreign = edge_rows[hits]
                adjacent = np.abs(foreign - segments[:, 0]) <= 1
                near_crest = (np.abs(foreign[:, None] - crest_rows[segments]) <= 1).any(axis=1)
                rail = crest_rows[segments]
                crest_run = np.where(rail >= 0, runs[np.maximum(rail, 0)], -1)
                hit_run = runs[foreign[:, None] + [0, 1]]
                matched_run = (crest_run[:, :, None] == hit_run[:, None, :]).any(axis=(1, 2))
                own_run = (hit_run[:, :, None] == runs[segments][:, None, :]).any(axis=(1, 2))
                connector = runs[segments[:, 0]] != runs[segments[:, 1]]
                unrelated |= (others == own[rows]) & ~(adjacent | near_crest | (matched_run & ~own_run) | (connector & own_run))
                rows, hits = rows[unrelated], hits[unrelated]
                unrelated = _unrelated_contacts(block, points[block], source_shapes, rows, hits, edge_info,
                                                points, changed, points is vertices)
            refused[block[rows[unrelated]]] = True
    corrected[refused] = vertices[refused]


def orient_wall_constraints(paths, support_xyz, spacing_m, *, measured_xyz=None, profile_reach_m=None,
                            resources=None, check_cancel=None, return_crests=False, _only_within_path=False):
    """Return effective TIN edges for walls whose survey XY order conflicts with both ground flanks.

    The survey XYZ remains in the original paths. Where both sides identify a
    narrow wall, move its effective edge a fraction of a terrain cell in XY.
    Its survey elevations still control the wall from station to station.
    A profile reach enables supported near-vertical wall toes with fixed crests.
    Optionally return the protected spans of crests recorded within a single path.
    """
    paths = tuple(paths)
    unchanged = (paths, 0, None) if return_crests else (paths, 0)
    if not paths or (len(paths) < 2 and profile_reach_m is None):
        return unchanged
    spacing = float(spacing_m)
    if not np.isfinite(spacing) or spacing <= _XY_EPSILON:
        raise ValueError("Wall constraints need positive terrain spacing.")
    reach = None if profile_reach_m is None else float(profile_reach_m)
    if reach is not None and (not np.isfinite(reach) or reach <= _XY_EPSILON):
        raise ValueError("Wall profile reach must be positive and finite.")
    tolerance = min(.05, .05 * spacing)
    if tolerance <= 2. * _XY_EPSILON:
        return unchanged
    minimum_width = min(tolerance, _MINIMUM_MODELED_WIDTH_M)

    def check():
        if check_cancel is not None:
            check_cancel()

    support = np.asarray(support_xyz, dtype=float).reshape(-1, 3)
    measured = None if measured_xyz is None else np.asarray(measured_xyz, dtype=float).reshape(-1, 3)
    if len(support) < 4 and (measured is None or len(measured) < 4):
        return unchanged
    lines = _station_lines(paths, spacing, None, resources, check)
    if not len(lines.spans):
        return unchanged
    vertices = np.concatenate(lines.paths)
    sizes = np.array([len(path) for path in lines.paths])
    offsets = np.r_[0, np.cumsum(sizes)]
    owners = np.repeat(np.arange(len(sizes)), sizes)
    if reach is None:
        tangents = np.concatenate([_path_tangents(path) for path in lines.paths])
        runs = None
    else:
        tangents, runs = _wall_runs(lines.paths)
    _require_memory(resources, 320 * len(vertices) + 96 * (len(support) + (0 if measured is None else len(measured))))
    starts = lines.spans[:, 0]
    deltas = lines.spans[:, 1] - starts
    lengths = np.linalg.norm(deltas[:, :2], axis=1)
    edge_tree = shapely.STRtree(lines.shapes)
    support_index = cKDTree(support[:, :2])
    measured_index = None if measured is None else cKDTree(measured[:, :2])
    if reach is not None:
        corrected, mates, crests, crest_rows, continuous_crests, suppressed = _vertical_wall_toes(
            vertices, tangents, owners, offsets, lines, edge_tree, support, support_index, measured, measured_index,
            spacing, reach, minimum_width, check, runs=runs, only_within_path=_only_within_path)
        _locally_vertical_steps(vertices, corrected, offsets, crests, crest_rows, continuous_crests, suppressed,
                                minimum_width, check)
        return _finish_walls(paths, vertices, corrected, mates, owners, offsets, lines, edge_tree, check,
                             runs=runs, crest_rows=crest_rows, return_crests=return_crests,
                             continuous_crests=continuous_crests)
    corrected = vertices.copy()
    mates = np.full(len(vertices), -1, dtype=np.intp)
    for start in range(0, len(vertices), _BATCH):
        check()
        block = slice(start, start + _BATCH)
        for row, segment, mate in _survey_mates(vertices[block], tangents[block], owners[block], lines,
                                                edge_tree, starts, deltas, lengths, tolerance):
            row += start
            source = vertices[row]
            axis = tangents[row]
            normal = np.array([-axis[1], axis[0]])
            center = (source[:2] + mate[:2]) / 2.
            offset = (source[:2] - mate[:2]) @ normal
            nearby = _ground_sides(support, support_index, center, axis, normal, source[2], mate[2],
                                   spacing, max(tolerance, .15 * spacing))
            if measured_index is not None:
                observed = _ground_sides(measured, measured_index, center, axis, normal, source[2], mate[2],
                                         spacing, spacing)
                if np.any((nearby != 0) & (observed == -nearby)):
                    continue
                nearby[nearby == 0] = observed[nearby == 0]
            if nearby[0] == 0 or nearby[1] != -nearby[0]:
                continue
            mates[row] = lines.owners[segment]
            position = max(abs(offset), minimum_width) * nearby[1]
            if offset * nearby[1] <= 2. * _XY_EPSILON:
                corrected[row, :2] += normal * ((position - offset) / 2.)

    return _finish_walls(paths, vertices, corrected, mates, owners, offsets, lines, edge_tree, check,
                         return_crests=return_crests)


def orient_continuous_wall_constraints(paths, support_xyz, spacing_m, *, profile_reach_m,
                                       measured_xyz=None, resources=None, check_cancel=None):
    """Prepare adjusted complete paths for walls recorded within a surveyed breakline."""
    return orient_wall_constraints(paths, support_xyz, spacing_m, measured_xyz=measured_xyz,
                                   profile_reach_m=profile_reach_m, resources=resources,
                                   check_cancel=check_cancel, _only_within_path=True)


def _finish_walls(paths, vertices, corrected, mates, owners, offsets, lines, edge_tree, check, *, runs=None,
                  crest_rows=None, return_crests=False, continuous_crests=None):
    protect_crests = return_crests and continuous_crests is not None and continuous_crests.any()
    if np.array_equal(corrected, vertices):
        if not protect_crests:
            return (paths, 0, None) if return_crests else (paths, 0)
        return _wall_paths(paths, corrected, offsets, np.zeros(len(vertices), dtype=bool), 0, continuous_crests)
    all_first = np.concatenate([np.arange(a, b - 1) for a, b in zip(offsets[:-1], offsets[1:], strict=True)])
    spans = np.column_stack((all_first, all_first + 1))
    altered = corrected[spans, :2]
    active = np.linalg.norm(altered[:, 1] - altered[:, 0], axis=1) > _XY_EPSILON
    moved_tree = shapely.STRtree(shapely.linestrings(altered[active]))
    trees = ((edge_tree, lines.owners, offsets[lines.owners] + lines.stations),
             (moved_tree, owners[all_first[active]], all_first[active]))
    _protect_shared_edges(vertices, corrected, mates, spans, trees, owners, check, runs=runs, crest_rows=crest_rows)
    changed = (vertices != corrected).any(axis=1)
    count = int(changed[spans].any(axis=1).sum())
    if protect_crests:
        return _wall_paths(paths, corrected, offsets, changed, count, continuous_crests)
    result = tuple(corrected[a:b] if changed[a:b].any() else path
                   for path, a, b in zip(paths, offsets[:-1], offsets[1:], strict=True))
    return (result, count, None) if return_crests else (result, count)


def _wall_paths(paths, corrected, offsets, changed, count, continuous_crests):
    result, masks = [], []
    for path, a, b in zip(paths, offsets[:-1], offsets[1:], strict=True):
        mask = continuous_crests[a:b - 1]
        if changed[a:b].any() or mask.any():
            result.append(corrected[a:b])
            masks.append(mask)
        else:
            result.append(path)
            masks.append(np.zeros(len(path) - 1, dtype=bool))
    return tuple(result), count, tuple(masks)
