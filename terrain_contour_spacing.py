"""Thin contour vertices without moving elevations, hard crossings or sharp bends."""

from math import isfinite

import numpy as np
import shapely


DEFAULT_MIN_CONTOUR_SPACING_M = .3048
_MAX_DEVIATION_M = .25 * .3048
_POSITION_TOLERANCE_M = 1.e-7
_CHECK_BATCH = 8_192
_PEER_BATCH = 128
_PEER_PAIR_BUDGET = 65_536
_PEER_CHUNK_EDGES = 48


def validate_min_contour_spacing(value):
    """Return a nonnegative distance in metres, including zero to keep the source trace."""
    try:
        spacing = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Minimum contour vertex spacing must be a finite nonnegative distance.") from error
    if not isfinite(spacing) or spacing < 0.:
        raise ValueError("Minimum contour vertex spacing must be a finite nonnegative distance.")
    return spacing


def _segments(xy, first, last):
    return shapely.linestrings(np.stack((xy[first], xy[last]), axis=1))


def _constraints(breaklines, fixed_xyz):
    segments = []
    for path in breaklines:
        if len(path) < 2:
            continue
        xy = np.asarray(path, dtype=float)[:, :2]
        active = np.flatnonzero((xy[1:] != xy[:-1]).any(axis=1))
        if len(active):
            segments.extend(_segments(xy, active, active + 1))
    if len(fixed_xyz):
        segments.extend(shapely.points(np.asarray(fixed_xyz, dtype=float)[:, :2]))
    return shapely.STRtree(segments) if segments else None


def _anchors(xy, tree, check):
    locked = np.zeros(len(xy), dtype=bool)
    locked[[0, -1]] = True
    if tree is not None:
        for start in range(0, len(xy) - 1, _CHECK_BATCH):
            check()
            rows = np.arange(start, min(start + _CHECK_BATCH, len(xy) - 1))
            edges = _segments(xy, rows, rows + 1)
            matches, _ = tree.query(edges, predicate="dwithin", distance=_POSITION_TOLERANCE_M)
            locked[rows[matches]] = True
            locked[rows[matches] + 1] = True
    return np.flatnonzero(locked)


def _select(xy, anchors, spacing, check):
    min_squared = spacing * spacing
    x, y = xy.T.tolist()

    def distance_squared(first, last):
        return (x[last] - x[first])**2 + (y[last] - y[first])**2

    kept = [0]
    for start, end in zip(anchors[:-1], anchors[1:], strict=True):
        first_optional = len(kept)
        last = start
        for row in range(start + 1, end):
            if row % _CHECK_BATCH == 0:
                check()
            if distance_squared(last, row) >= min_squared:
                kept.append(row)
                last = row
        if len(kept) > first_optional and distance_squared(last, end) < min_squared:
            # Prefer joining the final available span to the anchored endpoint
            # when doing so removes a short tail and still meets the spacing.
            for index in range(len(kept) - 2, first_optional - 2, -1):
                if distance_squared(kept[index], end) >= min_squared:
                    del kept[index + 1:]
                    break
        kept.append(end)
    return kept


def _deviation(xy, first, last):
    direction = xy[last] - xy[first]
    length_squared = direction @ direction
    offsets = xy[first + 1:last] - xy[first]
    if length_squared:
        stations = np.clip((offsets @ direction) / length_squared, 0., 1.)
        offsets -= stations[:, None] * direction
    distance_squared = np.einsum("ij,ij->i", offsets, offsets)
    largest = int(distance_squared.argmax())
    return distance_squared[largest], first + 1 + largest


def _protect_shape(xy, kept, tolerance, check):
    result = [kept[0]]
    limit_squared = tolerance * tolerance
    tested = 0
    for first, last in zip(kept[:-1], kept[1:], strict=True):
        stack = [(first, last)]
        while stack:
            start, end = stack.pop()
            if end > start + 1:
                tested += 1
                if tested % _CHECK_BATCH == 0:
                    check()
                error, worst = _deviation(xy, start, end)
                if error > limit_squared:
                    stack.extend(((worst, end), (start, worst)))
                    continue
            result.append(end)
    return np.asarray(result, dtype=np.intp)


def _drop_short_vertices(xy, kept, anchors, spacing, tolerance, closed, check):
    # Keeping a bend for shape can leave a short chord to a previously chosen
    # straight-run vertex. Remove that redundant neighbor when its replacement
    # also fulfills the minimum and retains the shape.
    steps = np.diff(xy[kept], axis=0)
    min_squared = spacing * spacing
    short = np.flatnonzero(np.einsum("ij,ij->i", steps, steps) < min_squared)
    previous, following = np.arange(len(kept)) - 1, np.arange(len(kept)) + 1
    retained = np.ones(len(kept), dtype=bool)
    fixed = np.isin(kept, anchors)
    remaining = len(kept)
    for index, left in enumerate(short):
        if index % _CHECK_BATCH == 0:
            check()
        right = left + 1
        if not (retained[left] and retained[right]) or remaining <= (4 if closed else 2):
            continue
        for vertex in (left, right):
            if fixed[vertex]:
                continue
            before, after = previous[vertex], following[vertex]
            a, b = kept[before], kept[after]
            chord = xy[b] - xy[a]
            if chord @ chord >= min_squared and _deviation(xy, a, b)[0] <= tolerance * tolerance:
                retained[vertex] = False
                following[before], previous[after] = after, before
                remaining -= 1
                break
    return kept[retained]


def _protect_crossings(xy, kept, constraints, closed, check):
    first, last = kept[:-1], kept[1:]
    proposed = np.flatnonzero(last > first + 1)
    if not len(proposed):
        return kept
    original_rows = np.arange(len(xy) - 1)
    original = shapely.STRtree(_segments(xy, original_rows, original_rows + 1))
    refused = np.zeros(len(first), dtype=bool)
    for start in range(0, len(proposed), _CHECK_BATCH):
        check()
        rows = proposed[start:start + _CHECK_BATCH]
        chords = _segments(xy, first[rows], last[rows])
        if constraints is not None:
            chord, edge = constraints.query(chords, predicate="intersects")
            # Endpoint touches are allowed. A replacement chord may not pass
            # through the interior or endpoint of a constraint.
            clear = shapely.relate_pattern(chords[chord], constraints.geometries[edge], "FF*******")
            refused[rows[chord[~clear]]] = True
        chord, edge = original.query(chords, predicate="intersects")
        a, b = first[rows[chord]], last[rows[chord]]
        separate = (edge < a - 1) | (edge > b)
        if closed:
            separate &= ~(((a == 0) & (edge == len(xy) - 2)) | ((b == len(xy) - 1) & (edge == 0)))
        refused[rows[chord[separate]]] = True
    if refused.any():
        restored = [np.arange(a + 1, b) for a, b in zip(first[refused], last[refused], strict=True)]
        kept = np.sort(np.concatenate((kept, *restored)))
    return kept


def _largest_turn(xy, closed):
    directions = np.diff(xy, axis=0)
    before = directions if closed else directions[:-1]
    after = np.roll(directions, -1, axis=0) if closed else directions[1:]
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    dot = (before * after).sum(axis=1)
    return np.arctan2(np.abs(cross), dot).max(initial=0.)


def _space_path(path, spacing, constraints, max_turn_rad, check):
    xy = path[:, :2]
    closed = np.array_equal(xy[0], xy[-1])
    shape = shapely.LineString(xy)
    if not shape.is_simple or (closed and not shape.is_ring):
        return path, None
    anchors = _anchors(xy, constraints, check)
    tolerance = min(_MAX_DEVIATION_M, spacing / 4.)
    kept = _select(xy, anchors, spacing, check)
    kept = _protect_shape(xy, kept, tolerance, check)
    kept = _drop_short_vertices(xy, kept, anchors, spacing, tolerance, closed, check)
    kept = _protect_crossings(xy, kept, constraints, closed, check)
    if len(kept) == len(path) or (closed and len(kept) < 4):
        return path, None
    reduced = path[kept]
    result = shapely.LineString(reduced[:, :2])
    if not result.is_simple or (closed and (not result.is_ring or shapely.is_ccw(result) != shapely.is_ccw(shape))):
        return path, None
    if (max_turn_rad is not None and _largest_turn(xy, closed) <= max_turn_rad + 1.e-12
            and _largest_turn(reduced[:, :2], closed) > max_turn_rad + 1.e-12):
        return path, None
    return reduced, kept


def _trace_geometry(path):
    xy = path[:, :2]
    return shapely.Point(xy[0]) if len(xy) == 1 else shapely.LineString(xy)


def _peer_batches(rows, peers):
    size = max(1, min(_PEER_BATCH, _PEER_PAIR_BUDGET // peers))
    for first in range(0, len(rows), size):
        yield rows[first:first + size]


def _changed_intersections(original, other, revised, revised_other, check):
    changed = np.empty(len(original), dtype=bool)
    for start in range(0, len(original), _CHECK_BATCH):
        check()
        block = slice(start, start + _CHECK_BATCH)
        previous = shapely.intersection(original[block], other[block])
        current = shapely.intersection(revised[block], revised_other[block])
        changed[block] = ~shapely.equals(previous, current)
    return changed


def _peer_pieces(paths, check):
    """Index short pieces, with one shared endpoint between neighbors."""
    pieces, owners = [], []
    for index, (owner, path) in enumerate(paths):
        if index % _CHECK_BATCH == 0:
            check()
        if len(path) == 1:
            pieces.append(_trace_geometry(path))
            owners.append(owner)
        else:
            for start in range(0, len(path) - 1, _PEER_CHUNK_EDGES):
                stop = start + _PEER_CHUNK_EDGES + 1
                pieces.append(_trace_geometry(path[start:stop]))
                owners.append(owner)
    return np.asarray(pieces, dtype=object), np.asarray(owners, dtype=np.intp)


def _changed_peer_paths(paths, revisions, changed, retained):
    for edit, row in enumerate(changed):
        if retained is None:
            yield edit, paths[row], revisions[row]
            continue
        kept = retained[edit]
        spans = np.flatnonzero(np.diff(kept) > 1)
        gaps = np.diff(spans) > 1
        starts, stops = spans[np.r_[True, gaps]], spans[np.r_[gaps, True]] + 1
        for first, after in zip(starts, stops, strict=True):
            yield edit, paths[row][kept[first]:kept[after] + 1], revisions[row][first:after + 1]


def _peer_contacts(pieces, owners, index, peer_owners, check):
    for rows in _peer_batches(np.arange(len(pieces)), len(peer_owners)):
        check()
        left, right = index.query(pieces[rows], predicate="intersects")
        if len(left):
            yield owners[rows[left]], peer_owners[right]


def _protect_peers(paths, revisions, changed, check, retained=None):
    """Reject edits that create crossings or move preexisting shared nodes."""
    if not len(changed) or len(paths) < 2:
        return revisions
    original = np.empty(len(paths), dtype=object)
    for row, path in enumerate(paths):
        if row % _CHECK_BATCH == 0:
            check()
        original[row] = _trace_geometry(path)
    edited = np.empty(len(changed), dtype=object)
    for i, row in enumerate(changed):
        if i % _CHECK_BATCH == 0:
            check()
        edited[i] = _trace_geometry(revisions[row])
    refused = np.zeros(len(changed), dtype=bool)
    original_parts, original_owners = _peer_pieces(enumerate(paths), check)
    original_tree = shapely.STRtree(original_parts)
    altered = tuple(_changed_peer_paths(paths, revisions, changed, retained))
    new, new_owners = _peer_pieces(((edit, path) for edit, _, path in altered), check)
    old, old_owners = _peer_pieces(((edit, path) for edit, path, _ in altered), check)
    # A changed intersection with an unedited peer has to touch either the
    # removed source span or its replacement chord. Compare full paths only
    # for these candidates so exact overlapping contacts are still checked.
    visited = set()
    for parts, owners in ((old, old_owners), (new, new_owners)):
        for editing, neighbors in _peer_contacts(parts, owners, original_tree, original_owners, check):
            candidates = (changed[editing] != neighbors) & ~refused[editing]
            pairs = set(zip(editing[candidates], neighbors[candidates], strict=True)) - visited
            if not pairs:
                continue
            if len(visited) + len(pairs) > _PEER_PAIR_BUDGET:
                visited.clear()
            visited.update(pairs)
            editing, neighbors = np.asarray(list(pairs), dtype=np.intp).T
            peer = original[neighbors]
            different = _changed_intersections(original[changed[editing]], peer, edited[editing], peer, check)
            refused[editing[different]] = True

    active = ~refused[new_owners]
    if np.count_nonzero(~refused) > 1:
        # If both edits preserve intersections against the originals, a new
        # intersection between their revisions must touch both replacements.
        parts, owners = new[active], new_owners[active]
        revised_tree = shapely.STRtree(parts)
        visited.clear()
        for first, second in _peer_contacts(parts, owners, revised_tree, owners, check):
            once = first < second
            pairs = set(zip(first[once], second[once], strict=True)) - visited
            if not pairs:
                continue
            if len(visited) + len(pairs) > _PEER_PAIR_BUDGET:
                visited.clear()
            visited.update(pairs)
            first, second = np.asarray(list(pairs), dtype=np.intp).T
            different = _changed_intersections(original[changed[first]], original[changed[second]],
                                               edited[first], edited[second], check)
            refused[first[different]] = True
            refused[second[different]] = True
    for row in changed[refused]:
        revisions[row] = paths[row]
    return revisions


def spaced_contour_paths(paths, min_spacing_m, *, breaklines=(), fixed_xyz=(), max_turn_rad=None, check_cancel=None,
                         progress=None):
    """Yield existing metric XYZ vertices, with short chords retained where protected.

    Surveyed crossings and control points retain their source segments.
    Replacement chords stay within a small horizontal tolerance of the
    corresponding trace. A changed relation to another trace preserves the
    original path. Pass the full contour collection for this peer check.
    """
    spacing = validate_min_contour_spacing(min_spacing_m)

    def check():
        if check_cancel is not None:
            check_cancel()

    if not spacing:
        for path in paths:
            check()
            yield path
        return

    if progress is not None:
        progress("Spacing contour vertices")
    constraints = None
    build_index = bool(len(breaklines) or len(fixed_xyz))
    originals, revisions, changed, retained = [], [], [], []
    for path in paths:
        check()
        originals.append(path)
        if len(path) > 2:
            xy = path[:, :2]
            step = np.diff(xy, axis=0)
            if (np.einsum("ij,ij->i", step, step) < spacing * spacing).any():
                if build_index:
                    constraints = _constraints(breaklines, fixed_xyz)
                    build_index = False
                path, kept = _space_path(path, spacing, constraints, max_turn_rad, check)
                if kept is not None:
                    changed.append(len(revisions))
                    retained.append(kept)
        revisions.append(path)

    if progress is not None and changed and len(originals) > 1:
        progress("Checking crossings between contours")
    for path in _protect_peers(originals, revisions, np.asarray(changed, dtype=np.intp), check, retained):
        check()
        yield path
