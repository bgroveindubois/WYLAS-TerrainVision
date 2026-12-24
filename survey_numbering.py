"""Allocate unique survey point numbers in the project's active recording sequence."""

from numbers import Integral


NEXT_POINT_NUMBER_SETTING = "survey_next_point_number"
MAX_POINT_NUMBER = 2_147_483_647


def _positive_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _occupied_numbers(project):
    return {int(shot.point_number) for shot in project.draft_shots if _positive_integer(shot.point_number)}


def _cursor(project):
    saved = project.settings.get(NEXT_POINT_NUMBER_SETTING)
    if _positive_integer(saved):
        return int(saved)
    last = next((shot.point_number for shot in reversed(project.draft_shots) if _positive_integer(shot.point_number)), 0)
    return int(last) + 1


def _validate_override(number, occupied):
    if not _positive_integer(number) or number > MAX_POINT_NUMBER:
        raise ValueError(f"Enter a whole point number from 1 to {MAX_POINT_NUMBER:,}.")
    number = int(number)
    if number in occupied:
        raise ValueError(f"Point {number:,} already exists. Choose an unused point number.")
    return number


def _first_unused(number, occupied):
    while number in occupied:
        number += 1
    return number


def set_next_point_number(project, number):
    """Start a sequence at an exact, unused number without creating a point."""
    project.settings[NEXT_POINT_NUMBER_SETTING] = _validate_override(number, _occupied_numbers(project))


def allocate_point_numbers(project, count=1, *, first=None, reserved=()):
    """Return candidate numbers without advancing the cursor until the shots are committed."""
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError("The number of survey points must be a nonnegative whole number.")
    occupied = _occupied_numbers(project).union(reserved)
    number = _cursor(project) if first is None else _validate_override(first, occupied)
    numbers = []
    for _ in range(count):
        number = _first_unused(number, occupied)
        if number > MAX_POINT_NUMBER:
            raise ValueError("The current sequence has no more point numbers. Choose a new unused starting point.")
        numbers.append(number)
        number += 1
    return tuple(numbers)


def next_point_number(project):
    """Return the next currently available survey point number."""
    return allocate_point_numbers(project)[0]


def commit_point_numbers(project, numbers):
    """Advance the cursor once a batch allocated in recording order is stored."""
    if numbers:
        project.settings[NEXT_POINT_NUMBER_SETTING] = _first_unused(numbers[-1] + 1, _occupied_numbers(project))


def preserve_point_sequence(project):
    """Preserve the next available number before recorded points are changed or removed."""
    if project.draft_shots:
        project.settings[NEXT_POINT_NUMBER_SETTING] = _first_unused(_cursor(project), _occupied_numbers(project))
