"""Read trained Gaussian PLY scenes and render their local orthographic TOPO overlays."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pix4d_photo import project_point_to_camera


_TYPES = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1", "short": "i2", "ushort": "u2",
          "int16": "i2", "uint16": "u2", "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
_XYZ = ("x", "y", "z")
_SCALE = ("scale_0", "scale_1", "scale_2")
_ROTATION = ("rot_0", "rot_1", "rot_2", "rot_3")
_COLOR = ("f_dc_0", "f_dc_1", "f_dc_2")
_REQUIRED = {*_XYZ, *_SCALE, *_ROTATION, *_COLOR, "opacity"}
_LIMIT = 30_000


def splat_header(path):
    """Return the vertex table descriptor and distinguish trained splats from ordinary PLY."""
    path = Path(path)
    with path.open("rb") as source:
        if source.readline(128).strip() != b"ply":
            raise ValueError("Choose an exported Gaussian splat PLY file.")
        fmt, count, element = "", 0, ""
        columns = []
        for _ in range(4096):
            try:
                row = source.readline(512).decode("ascii").strip().split()
            except UnicodeError as error:
                raise ValueError("The Gaussian PLY header is incomplete.") from error
            if not row:
                raise ValueError("The Gaussian PLY header is incomplete.")
            if row[0] == "end_header":
                break
            if row[0] == "format" and len(row) == 3:
                fmt = row[1]
            if row[0] == "element" and len(row) == 3:
                element = row[1]
                if element == "vertex":
                    count = int(row[2])
                elif not count and int(row[2]):
                    raise ValueError("The Gaussian PLY must list vertices before other elements.")
            if row[0] == "property" and element == "vertex" and len(row) == 3:
                if row[1] not in _TYPES:
                    raise ValueError("The Gaussian PLY includes an unsupported vertex property.")
                columns.append((row[2], "<" + _TYPES[row[1]]))
        else:
            raise ValueError("The Gaussian PLY header is too large.")
        if fmt not in {"binary_little_endian", "ascii"} or not 0 < count <= 12_000_000:
            raise ValueError("Choose an ASCII or little-endian splat PLY containing up to 12 million vertices.")
        if not _REQUIRED <= {name for name, _ in columns}:
            raise ValueError("This PLY is missing trained Gaussian color, opacity, scale, or rotation properties.")
        dtype = np.dtype(columns)
        offset = source.tell()
    if fmt == "binary_little_endian" and path.stat().st_size < offset + count * dtype.itemsize:
        raise ValueError("The Gaussian PLY vertex data is truncated.")
    return fmt, count, dtype, offset


def _values(records, keys):
    return np.column_stack([records[key] for key in keys])


@lru_cache(maxsize=2)
def _scene(path, _size, _mtime):
    fmt, count, dtype, offset = splat_header(path)
    if fmt == "binary_little_endian":
        records = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))
    else:
        if count > 1_000_000:
            raise ValueError("Export large Gaussian scenes as little-endian binary PLY.")
        with Path(path).open("rb") as source:
            source.seek(offset)
            records = np.loadtxt(source, dtype=dtype, max_rows=count, ndmin=1)
        if len(records) != count:
            raise ValueError("The Gaussian PLY vertex data is truncated.")
    centers = _values(records, _XYZ)
    if not np.isfinite(centers).all():
        raise ValueError("The Gaussian PLY has nonfinite centers.")
    return records, cKDTree(centers)


def render_splats(path, frame, coordinates, manifest, alignment, cancelled):
    """Project calibrated centers and anisotropic covariance for a single linked orthographic view."""
    path = Path(path)
    stat = path.stat()
    records, tree = _scene(str(path), stat.st_size, stat.st_mtime_ns)
    height, width = frame.pixels.shape[:2]
    if cancelled():
        return None
    samples = frame.from_local(np.vstack((np.zeros(3), np.eye(3))))
    native = np.asarray([project_point_to_camera(point, coordinates, manifest, alignment) for point in samples])
    center = native[0] - manifest["offset"]
    jacobian = (native[1:] - native[0]).T
    to_local = np.linalg.inv(jacobian)
    half = float(frame.stats["cube_width_m"]) / 2.
    rows = np.asarray(tree.query_ball_point(center, np.linalg.norm(jacobian, ord=2) * half * np.sqrt(3)), dtype=np.intp)
    if not len(rows):
        return None
    selected = records[rows]
    local = (_values(selected, _XYZ) - center) @ to_local.T
    opacity = 1 / (1 + np.exp(-np.clip(selected["opacity"], -40, 40)))
    within = (np.abs(local) <= half).all(axis=1) & (opacity > .01)
    rows = np.flatnonzero(within)
    if not len(rows):
        return None
    if len(rows) > _LIMIT:
        rows = rows[np.argpartition(opacity[rows], -_LIMIT)[-_LIMIT:]]
    normal = next(axis for axis in range(3) if axis not in frame.axes)
    from topo_render import VIEWS

    order = np.argsort(local[rows, normal] * VIEWS[frame._view][-1], kind="stable")
    take = rows[order]
    cells, selected, opacity = local[take], selected[take], opacity[take]
    axes = list(frame.axes)
    factors = frame.pixel_factors / frame._source.factors[axes]
    centers = cells[:, axes] * factors + frame.origin_pixels
    projection = to_local[axes] * factors[:, None]
    quat = _values(selected, _ROTATION)
    log_scale = _values(selected, _SCALE)
    color = _values(selected, _COLOR)
    valid = (np.isfinite(quat).all(axis=1) & np.isfinite(log_scale).all(axis=1)
             & np.isfinite(color).all(axis=1) & (np.linalg.norm(quat, axis=1) > 1e-8))
    if not valid.any():
        return None
    rotations = Rotation.from_quat(quat[valid], scalar_first=True).as_matrix()
    scale = np.exp(np.clip(log_scale[valid], -24, 12))
    projected = (projection @ rotations) * scale[:, None, :]
    cov = projected @ projected.transpose(0, 2, 1) + .18 * np.eye(2)
    return _composite(centers[valid], cov, np.clip(.5 + .28209479177387814 * color[valid], 0, 1),
                      opacity[valid], height, width, cancelled)


def _composite(centers, covariances, colors, opacities, height, width, cancelled):
    coverage = np.zeros((height, width), dtype=np.float32)
    channels = np.zeros((height, width, 3), dtype=np.float32)
    for index, ((x, y), cov, rgb, opacity) in enumerate(zip(centers, covariances, colors, opacities, strict=True)):
        if index % 128 == 0 and cancelled():
            return None
        rx, ry = np.minimum(96, np.ceil(3 * np.sqrt(np.diag(cov)))).astype(int)
        left, right = max(0, int(x) - rx), min(width, int(x) + rx + 1)
        top, bottom = max(0, int(y) - ry), min(height, int(y) + ry + 1)
        if right <= left or bottom <= top:
            continue
        yy, xx = np.ogrid[top:bottom, left:right]
        dx, dy = xx + .5 - x, yy + .5 - y
        a, b, c = cov[0, 0], cov[0, 1], cov[1, 1]
        distance = (c * dx**2 - 2 * b * dx * dy + a * dy**2) / (a * c - b * b)
        alpha = np.where(distance <= 9, opacity * np.exp(-.5 * distance), 0).astype(np.float32)
        patch = np.s_[top:bottom, left:right]
        channels[patch] *= 1 - alpha[..., None]
        channels[patch] += alpha[..., None] * rgb
        coverage[patch] *= 1 - alpha
        coverage[patch] += alpha
    if not coverage.any():
        return None
    rgb = channels / np.maximum(coverage[..., None], 1e-8)
    return np.rint(np.clip(np.dstack((rgb, coverage)), 0, 1) * 255).astype(np.uint8)


def render_splat_frames(base_render, path, keys, coordinates, manifest, alignment, *, cancelled):
    frames = base_render(cancelled=cancelled)
    for key in keys & frames.keys():
        if cancelled():
            break
        frame = frames[key]
        try:
            frame.splat_pixels = render_splats(path, frame, coordinates, manifest, alignment, cancelled)
        except (OSError, TypeError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            frame.splat_error = str(error)
    return frames
