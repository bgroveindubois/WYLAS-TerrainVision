"""Recover a photo-flight translation from the same raster before and after a move."""

from dataclasses import dataclass
from pathlib import Path
import warnings

from affine import Affine
import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning, RasterioIOError

from project_data import UNITS


RASTER_SUFFIXES = (".tif", ".tiff", ".ecw")
WORLD_SUFFIXES = (".tfw", ".tifw", ".tiffw", ".eww", ".ecww", ".wld")


@dataclass(frozen=True)
class OrthoPlacement:
    path: Path
    transform: Affine
    crs: CRS | None
    shape: tuple[int, int] | None
    georeference: str

    def describe(self):
        return {"path": str(self.path), "georeference": self.georeference,
                "crs": self.crs.to_string() if self.crs else None,
                "shape": list(self.shape) if self.shape else None,
                "transform": list(self.transform[:6])}


def world_file_transform(path):
    """Convert ESRI's pixel-center coefficients to a GDAL corner affine."""
    path = Path(path)
    try:
        values = [float(line) for line in path.read_text(encoding="utf-8-sig").split()]
        a, d, b, e, center_e, center_n = values
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"{path.name} must contain six numeric world-file coefficients.") from error
    result = Affine(a, b, center_e, d, e, center_n) * Affine.translation(-0.5, -0.5)
    return _valid_transform(result, path)


def _valid_transform(value, path):
    if not np.isfinite(value[:6]).all() or not np.isfinite(value.determinant) or value.determinant == 0:
        raise ValueError(f"{path.name} has a nonfinite or singular pixel transform.")
    return value


def _case_matches(path, expected):
    names = {name.casefold() for name in expected}
    return sorted(candidate for candidate in path.parent.iterdir() if candidate.name.casefold() in names and candidate.is_file())


def _matching_rasters(path):
    names = [path.stem + suffix for suffix in RASTER_SUFFIXES]
    if Path(path.stem).suffix.casefold() in RASTER_SUFFIXES:
        names.append(path.stem)
    suffix = path.suffix.casefold()
    preferred = {".tfw": (".tif", ".tiff"), ".tifw": (".tif",), ".tiffw": (".tiff",),
                 ".eww": (".ecw",), ".ecww": (".ecw",)}.get(suffix, RASTER_SUFFIXES)
    return [item for item in _case_matches(path, names) if item.suffix.casefold() in preferred]


def _matching_world_files(path):
    choices = {".tif": (".tfw", ".tifw"), ".tiff": (".tfw", ".tiffw"), ".ecw": (".eww", ".ecww")}
    names = [path.stem + suffix for suffix in (*choices.get(path.suffix.casefold(), ()), ".wld")]
    return _case_matches(path, [*names, path.name + ".wld"])


def _read_prj(path):
    paths = _case_matches(path, [path.stem + ".prj", path.name + ".prj"])
    if paths:
        try:
            return CRS.from_user_input(paths[0].read_text(encoding="utf-8-sig"))
        except (UnicodeError, ProjError) as error:
            raise ValueError(f"Could not read coordinate system from {paths[0].name}.") from error
    return None


def _read_raster_header(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, GEOREF_SOURCES="INTERNAL") as raster:
            return raster.transform, CRS.from_user_input(raster.crs) if raster.crs else None, (raster.height, raster.width)


def read_ortho_placement(selection):
    """Read only georeferencing and dimensions, with explicit sidecar selection taking priority."""
    path = Path(selection).resolve()
    if not path.is_file():
        raise ValueError(f"Choose an existing raster or world file. {path}")
    suffix = path.suffix.casefold()
    raster, world = None, None
    if suffix in RASTER_SUFFIXES:
        raster = path
    elif suffix in WORLD_SUFFIXES:
        world = path
        candidates = _matching_rasters(path)
        if len(candidates) == 1:
            raster = candidates[0]
    else:
        raise ValueError("Choose TIFF, ECW, or an ESRI world file such as TFW, EWW, or WLD.")
    transform, crs, shape = None, None, None
    if raster is not None:
        try:
            embedded, crs, shape = _read_raster_header(raster)
            if embedded != Affine.identity():
                transform = _valid_transform(embedded, raster)
        except RasterioIOError as error:
            if raster.suffix.casefold() != ".ecw" or (world is None and not _matching_world_files(raster)):
                raise ValueError(f"Could not read {raster.name}. For ECW, select its EWW or WLD if your GDAL build lacks ECW.") from error
    if crs is None:
        crs = _read_prj(raster or path)
    if world is not None:
        return OrthoPlacement(path, world_file_transform(world), crs, shape, f"World file · {world.name}")
    if transform is not None:
        return OrthoPlacement(path, transform, crs, shape, "Embedded raster header")
    sidecars = _matching_world_files(path)
    if len(sidecars) == 1:
        return OrthoPlacement(path, world_file_transform(sidecars[0]), crs, shape, f"World file · {sidecars[0].name}")
    if sidecars:
        raise ValueError(f"Several world files match {path.name}. Select the intended sidecar directly.")
    raise ValueError(f"{path.name} has no embedded transform. Select its matching world file.")


def project_ortho_xy(xy, crs, frame):
    """Convert raster coordinates to the project's public XY units."""
    points = np.asarray(xy, dtype=float).reshape(-1, 2)
    if frame is None or crs is None:
        return points
    from geo_io import _horizontal

    project_crs = _horizontal(frame.project_crs)
    if project_crs is None:
        raise ValueError("Set the WYLAS project coordinate system before converting a projected ortho shift.")
    try:
        transformer = Transformer.from_crs(crs, project_crs, always_xy=True, allow_ballpark=False)
        factor = project_crs.axis_info[0].unit_conversion_factor / frame.horizontal_factor
        return np.asarray(transformer.transform(*points.T, errcheck=True)).T * factor
    except ProjError as error:
        raise ValueError("Could not express the ortho placement on the WYLAS project grid.") from error


def read_ortho_pixels(path, *, window=None, max_side=1800):
    """Load a temporary RGBA overview or a bounded native-resolution refinement crop."""
    from draft_imagery import _display_indices, _imagery_coverage, _preview_rgba, _rgb

    try:
        with rasterio.open(path) as raster:
            height, width = (raster.height, raster.width) if window is None else (int(window.height), int(window.width))
            scale = min(1., max_side / max(height, width))
            shape = (max(1, round(height * scale)), max(1, round(width * scale)))
            coverage = _imagery_coverage(raster, window=window, shape=shape)
            rgb = _rgb(raster, _display_indices(raster), shape, coverage, sampling=Resampling.nearest, window=window)
            return _preview_rgba(rgb, coverage, None).rgba, (raster.width, raster.height)
    except RasterioIOError as error:
        raise ValueError(f"Could not display {Path(path).name}. Choose a TIFF or a readable ECW.") from error


def estimate_ortho_shift(before, after, *, frame=None, assume_project_crs=False, before_unit="auto", after_unit="auto"):
    """Recover E/N translation from an unchanged raster pixel grid in project units."""
    from geo_io import _axis_unit, _unit_name

    source, target = (value if isinstance(value, OrthoPlacement) else read_ortho_placement(value) for value in (before, after))
    if source.path == target.path:
        raise ValueError("Choose separate before and after files.")
    if source.shape and target.shape and source.shape != target.shape:
        raise ValueError("The raster dimensions differ. Use the same ortho before and after its move.")
    if source.crs and target.crs and not source.crs.equals(target.crs, ignore_axis_order=True):
        raise ValueError("The rasters use different coordinate systems. Compare two placements of the same raster grid.")
    if (source.crs is None or target.crs is None) and not assume_project_crs:
        raise ValueError("A world file can lack a coordinate system. Confirm both inputs share the same grid and units.")
    common = source.crs or target.crs
    if common is not None and not common.is_projected:
        raise ValueError("Choose a pair in one projected coordinate system with linear units.")
    overrides = (before_unit, after_unit)
    if any(unit != "auto" and unit not in UNITS for unit in overrides):
        raise ValueError("Choose Automatic, meters, international feet, or US survey feet for the raster units.")
    project_unit = (getattr(frame, "horizontal_unit", None) or _unit_name(frame.horizontal_factor) or "project"
                    if frame is not None else None)
    if common is not None:
        grid_unit = _axis_unit(common) or common.axis_info[0].unit_name
        grid_factor = common.axis_info[0].unit_conversion_factor
    elif frame is not None:
        grid_unit, grid_factor = project_unit, frame.horizontal_factor
    else:
        grid_unit = next((unit for unit in overrides if unit != "auto"), "unspecified")
        grid_factor = UNITS.get(grid_unit, 1.)
    affines, descriptions = [], []
    for placement, override in zip((source, target), overrides, strict=True):
        factor = UNITS.get(override, grid_factor) / grid_factor
        affines.append(_valid_transform(Affine.scale(factor) * placement.transform, placement.path))
        descriptions.append({**placement.describe(), "horizontal_unit": grid_unit if override == "auto" else override,
                             "unit_override": override})
    axes = [0, 1, 3, 4]
    left, right = (np.asarray(transform)[axes] for transform in affines)
    if not np.allclose(left, right, rtol=1e-8, atol=np.max(np.abs(left)) * 1e-10):
        raise ValueError("The pixel scales or rotations differ. Check both unit choices or pick a matching landmark.")
    height, width = source.shape or target.shape or (1, 1)
    probes = [(width / 2, height / 2), (0.5, 0.5), (width - 0.5, 0.5),
              (0.5, height - 0.5), (width - 0.5, height - 0.5)]
    source_xy, target_xy = (project_ortho_xy([transform * sample for sample in probes], common, frame)
                            for transform in affines)
    displacement = target_xy - source_xy
    if not np.isfinite(displacement).all():
        raise ValueError("The ortho placement produced nonfinite project coordinates.")
    maximum_variation = float(np.max(np.linalg.norm(displacement - displacement[0], axis=1)))
    meter_factor = frame.horizontal_factor if frame is not None else grid_factor
    if maximum_variation * meter_factor > .005:
        raise ValueError("The displacement varies across the raster on the WYLAS grid. Use a local landmark tie instead.")
    return {"method": "Before/after raster georeference", "before": descriptions[0], "after": descriptions[1],
            "output_horizontal_unit": project_unit or grid_unit, "assume_project_crs": bool(assume_project_crs),
            "shift": displacement[0].tolist(), "origin": source_xy[0].tolist(),
            "horizontal": float(np.linalg.norm(displacement[0])), "max_variation": maximum_variation}
