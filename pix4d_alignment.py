"""Grid/local placement and calibrated photo ties for an existing survey frame."""

from math import atan2, degrees, isfinite

import numpy as np
from scipy.optimize import root


def _coordinate(value, dimensions, label):
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} requires {dimensions} finite coordinates.") from error
    if point.shape != (dimensions,) or not np.isfinite(point).all():
        raise ValueError(f"{label} requires {dimensions} finite coordinates.")
    return point


def normalize_photo_adjustment(adjustment=None):
    """Normalize the grid-to-local horizontal factor, grid origin, and XYZ offsets."""
    if adjustment is None:
        adjustment = {}
    if not isinstance(adjustment, dict):
        raise ValueError("Photo placement requires a horizontal factor, scaling origin, and XYZ shift.")
    try:
        factor = float(adjustment.get("factor", 1.0))
    except (TypeError, ValueError) as error:
        raise ValueError("The grid-to-local factor must be finite and greater than zero.") from error
    if not isfinite(factor) or factor <= 0.:
        raise ValueError("The grid-to-local factor must be finite and greater than zero.")
    origin = _coordinate(adjustment.get("origin", [0., 0.]), 2, "Grid scaling origin")
    shift = _coordinate(adjustment.get("shift", [0., 0., 0.]), 3, "Project XYZ shift")
    return dict(factor=factor, origin=origin.tolist(), shift=shift.tolist())


def apply_photo_adjustment(adjustment, xyz, *, inverse=False):
    """Apply horizontal scaling about the given grid origin and a separate XYZ shift."""
    placement = normalize_photo_adjustment(adjustment)
    points = np.array(xyz, dtype=float, copy=True)
    if not points.ndim or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Photo placement needs finite XYZ coordinates.")
    factor, origin, shift = placement["factor"], placement["origin"], placement["shift"]
    if inverse:
        points -= shift
        points[..., :2] += (points[..., :2] - origin) * ((1. - factor) / factor)
    else:
        points[..., :2] += (points[..., :2] - origin) * (factor - 1.)
        points += shift
    if not np.isfinite(points).all():
        raise ValueError("The placement produces nonfinite XYZ coordinates.")
    return points


def fit_one_point(source_xyz, target_xyz, factor=1.):
    """Use the tie as the scaling origin and fit translation at the given factor."""
    source = _coordinate(source_xyz, 3, "Photo tie")
    target = _coordinate(target_xyz, 3, "Survey tie")
    return normalize_photo_adjustment(dict(factor=factor, origin=source[:2], shift=target - source))


def photo_check_residual(adjustment, source_xyz, target_xyz):
    """Return survey minus placed photo in project units without refitting the placement."""
    source = _coordinate(source_xyz, 3, "Photo check point")
    target = _coordinate(target_xyz, 3, "Survey check point")
    delta = target - apply_photo_adjustment(adjustment, source)
    return dict(delta=delta.tolist(), horizontal=float(np.hypot(*delta[:2])), vertical=float(delta[2]))


def _distort(point, radial, tangential):
    x, y = point
    r2 = x * x + y * y
    k1, k2, k3 = radial
    p1, p2 = tangential
    scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.array([x * scale + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                     y * scale + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y])


def camera_ray(camera, pixel):
    """Return centered native XYZ origin and forward ray from the raw upper-left pixel."""
    raw = _coordinate(pixel, 2, "Raw photo pixel")
    if not ((0. <= raw[0] < camera["width"]) and (0. <= raw[1] < camera["height"])):
        raise ValueError("Pick a pixel inside the full-size calibrated photo.")
    matrix = np.asarray(camera["intrinsics"], dtype=float)
    try:
        distorted = np.linalg.solve(matrix, [*raw, 1.])
    except np.linalg.LinAlgError as error:
        raise ValueError("The calibrated lens matrix cannot resolve this pixel.") from error
    image_xy = distorted[:2] / distorted[2]
    constraints = lambda point: _distort(point, camera["radial"], camera["tangential"]) - image_xy
    undistorted = root(constraints, image_xy, tol=1e-11).x
    if not np.isfinite(undistorted).all() or np.linalg.norm(constraints(undistorted)) > 1e-10:
        raise ValueError("The calibrated lens distortion could not be inverted at this pixel.")
    direction = np.asarray(camera["rotation"], dtype=float).T @ [*undistorted, 1.]
    return np.asarray(camera["center"], dtype=float), direction / np.linalg.norm(direction)


def photo_point_at_elevation(camera, pixel, elevation):
    """Intersect a photo ray with a separately known centered elevation in native Z units."""
    origin, direction = camera_ray(camera, pixel)
    z = float(elevation)
    if not isfinite(z) or abs(direction[2]) < 1e-6:
        raise ValueError("Use a finite source elevation and a photo ray that crosses the elevation plane.")
    distance = (z - origin[2]) / direction[2]
    if distance <= 0.:
        raise ValueError("The source elevation is behind the camera at this pixel.")
    return origin + distance * direction


def triangulate_photo_point(first_camera, first_pixel, second_camera, second_pixel, *,
                            horizontal_factor=1., vertical_factor=1.):
    """Intersect two calibrated sightings of the same feature using their closest ray points."""
    from pix4d_photo import project_raw_pixel

    units = np.array([horizontal_factor, horizontal_factor, vertical_factor], dtype=float)
    if not np.isfinite(units).all() or (units <= 0.).any():
        raise ValueError("Camera XY and elevation units must have positive finite factors.")
    first_name = first_camera.get("name", "")
    second_name = second_camera.get("name", "")
    if first_camera is second_camera or (first_name and first_name.casefold() == second_name.casefold()):
        raise ValueError("Choose two different calibrated photos of the same feature.")
    first, first_direction = camera_ray(first_camera, first_pixel)
    second, second_direction = camera_ray(second_camera, second_pixel)
    first, second = first * units, second * units
    first_direction, second_direction = first_direction * units, second_direction * units
    first_direction /= np.linalg.norm(first_direction)
    second_direction /= np.linalg.norm(second_direction)
    angle = degrees(atan2(np.linalg.norm(np.cross(first_direction, second_direction)),
                          abs(first_direction @ second_direction)))
    if angle < 1.:
        raise ValueError("The photo rays intersect at less than 1 degree. Choose views farther apart.")
    axes = np.column_stack((first_direction, -second_direction))
    distances = np.linalg.lstsq(axes, second - first, rcond=None)[0]
    if (distances <= 0.).any():
        raise ValueError("The rays meet behind a camera. Check that both photos mark the same feature.")
    first_hit = first + first_direction * distances[0]
    second_hit = second + second_direction * distances[1]
    result = (first_hit + second_hit) / (2 * units)
    gap = float(np.linalg.norm(second_hit - first_hit))
    errors = []
    for camera, chosen in ((first_camera, first_pixel), (second_camera, second_pixel)):
        projected = project_raw_pixel(camera, result)
        if projected is None:
            raise ValueError("The resulting point projects outside a marked photo. Review both clicks.")
        errors.append(float(np.linalg.norm(np.subtract(projected[:2], chosen))))
    reprojection = max(errors)
    if reprojection > 10.:
        raise ValueError(f"The marks disagree by {reprojection:.1f} pixels. Re-pick the same feature in both photos.")
    return dict(xyz=result.tolist(), angle_deg=angle, ray_gap_m=gap, reprojection_px=reprojection)
