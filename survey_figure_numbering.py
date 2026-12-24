"""Keep the numeric order of coded survey shots consistent with their figures."""

from collections import Counter, defaultdict
from dataclasses import replace
from heapq import heappop, heappush

from survey_numbering import MAX_POINT_NUMBER, _positive_integer


def _figure_precedence(shots, features, standards):
    from topo_standards import CONTROL_KEYS

    predecessors, successors = defaultdict(set), defaultdict(list)

    def before(first, last):
        if first != last and first not in predecessors[last]:
            predecessors[last].add(first)
            successors[first].append(last)

    # Maintain the order between runs of the same code, including the shot
    # whose Start or Circle command ends a preceding run.
    previous, geometry, memberships = {}, {}, {}
    for shot in shots:
        for assignment in shot.feature_assignments:
            if assignment.point_only:
                continue
            code = assignment.code
            memberships.setdefault(shot.id, set()).add(code)
            if code not in geometry:
                geometry[code] = standards.code_for(code).geometry
            if geometry[code] == "point":
                continue
            flags = standards.semantic_controls(assignment.controls)
            if "CPN" in flags and "CIR" not in flags and not flags.intersection(CONTROL_KEYS):
                continue
            if code in previous:
                before(previous[code], shot.id)
            previous[code] = shot.id

    for feature in features:
        if not feature.draft_code or feature.id.startswith("topo-connect-"):
            continue
        code = feature.draft_code.upper()
        # Point edits can have removed or changed an assignment while the
        # previous figure geometry is still being rebuilt.
        members = [key for key in feature.draft_shot_ids if code in memberships.get(key, ())]
        if len(members) > 1 and members[0] == members[-1]:
            members.pop()  # The close command supplies the final segment.
        for first, last in zip(members, members[1:]):
            before(first, last)
    return predecessors, successors


def plan_figure_numbers(shots, features, standards, *, edited_ids=None, fixed_ids=(), repair_start=None, reserved=()):
    """Plan ascending figure numbers and return the shots in their recording order."""
    planned, _ = _plan_figure_numbers(shots, features, standards, edited_ids=edited_ids, fixed_ids=fixed_ids,
                                      repair_start=repair_start, reserved=reserved)
    return planned


def audit_figure_numbers(shots, features, standards, *, reserved=()):
    """Return the default repair and its first replacement in figure order."""
    return _plan_figure_numbers(shots, features, standards, edited_ids=None, fixed_ids=(), repair_start=None,
                                reserved=reserved)


def _plan_figure_numbers(shots, features, standards, *, edited_ids, fixed_ids, repair_start, reserved):
    recorded = list(shots)
    point_order = {shot.id: index for index, shot in enumerate(recorded)}
    numbers = {shot.id: shot.point_number for shot in recorded}
    if len(point_order) != len(recorded):
        raise ValueError("Recorded shots must have distinct IDs before repairing point numbers.")
    if any(not _positive_integer(number) or number > MAX_POINT_NUMBER for number in numbers.values()):
        raise ValueError(f"Recorded shots must have whole point numbers from 1 to {MAX_POINT_NUMBER:,}.")
    occupied = Counter(numbers.values())
    if edited_ids is not None and len(occupied) != len(recorded):
        raise ValueError("Repair duplicate point numbers before editing the order of individual points.")
    reserved = set(reserved)
    first_owners = {}
    duplicates = {shot.id for shot in recorded if first_owners.setdefault(shot.point_number, shot.id) != shot.id}

    if repair_start is not None:
        if not _positive_integer(repair_start) or repair_start > MAX_POINT_NUMBER:
            raise ValueError(f"Enter a whole starting number from 1 to {MAX_POINT_NUMBER:,}.")
        if repair_start in occupied:
            raise ValueError(f"Starting point number {repair_start:,} is already in use.")
        if repair_start in reserved:
            raise ValueError(f"Starting point number {repair_start:,} is reserved by a field code reference to another point.")
        repair_start = int(repair_start)

    fixed = set(fixed_ids)
    selected = set(point_order) if edited_ids is None else set(edited_ids) | fixed
    if (selected | fixed) - point_order.keys():
        raise ValueError("A selected survey point no longer exists in the project.")
    if not selected:
        return recorded, None

    predecessors, successors = _figure_precedence(recorded, features, standards)
    if edited_ids is not None:
        pending = list(selected)
        while pending:
            for key in successors[pending.pop()]:
                if key not in selected:
                    selected.add(key)
                    pending.append(key)

    waits = {key: len(predecessors[key] & selected) for key in selected}
    ready = []
    for key in selected:
        if not waits[key]:
            heappush(ready, (point_order[key], key))

    processed = 0
    first_replacement = None
    cursor = repair_start
    while ready:
        _, key = heappop(ready)
        processed += 1
        prior = max((numbers[before] for before in predecessors[key]), default=0)
        number = numbers[key]
        if key in duplicates or number <= prior:
            if key in fixed:
                raise ValueError(f"Point {number:,} must be greater than preceding point {prior:,} to keep its survey figure in order.")
            if repair_start is not None and first_replacement is None:
                if repair_start <= prior:
                    raise ValueError(f"Starting point number {repair_start:,} must be greater than preceding point {prior:,}.")
                next_number = repair_start
            else:
                next_number = max(prior + 1, cursor or 1)
                while next_number in occupied or next_number in reserved:
                    next_number += 1
            if next_number > MAX_POINT_NUMBER:
                if repair_start is not None:
                    raise ValueError(f"The repair starting at {repair_start:,} runs out of available point numbers.")
                raise ValueError(f"There are no available point numbers after {prior:,} for this survey figure.")
            occupied[number] -= 1
            if not occupied[number]:
                del occupied[number]
            occupied[next_number] += 1
            numbers[key] = next_number
            if first_replacement is None:
                first_replacement = next_number
            if repair_start is not None:
                cursor = next_number + 1
        for after in successors[key]:
            waits[after] -= 1
            if waits[after] == 0:
                heappush(ready, (point_order[after], after))

    if processed != len(selected):
        raise ValueError("These survey figures require conflicting point orders. Review their shared vertices before renumbering.")
    planned = [shot if shot.point_number == numbers[shot.id] else replace(shot, point_number=numbers[shot.id])
               for shot in recorded]
    return planned, first_replacement
