"""Shared tool descriptions, parameter definitions, and project-unit conversions."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class FieldDefinition:
    key: str
    label: str
    help: str
    default: float | int | bool
    minimum: float | int | None = None
    maximum: float | int | None = None
    axis: str | None = None
    kind: str = "number"
    digits: int = 6
    step: float | int | None = None

    def factor(self, horizontal_factor=1.0, vertical_factor=1.0):
        factor = {"horizontal": horizontal_factor, "vertical": vertical_factor, None: 1.0}[self.axis]
        if not isfinite(factor) or factor <= 0:
            raise ValueError("Project unit conversion requires a positive meters-per-unit factor.")
        return factor

    def to_project(self, value, horizontal_factor=1.0, vertical_factor=1.0):
        """Convert metric distances to the declared project axis for display."""
        return value if self.axis is None else value / self.factor(horizontal_factor, vertical_factor)

    def from_project(self, value, horizontal_factor=1.0, vertical_factor=1.0):
        """Convert edited project distances back to canonical metric storage."""
        return value if self.axis is None else value * self.factor(horizontal_factor, vertical_factor)


def _fields(*definitions):
    return {field.key: field for field in definitions}


EXTRACTION_FIELDS = _fields(
    FieldDefinition("minimum_slope_change", "Minimum slope change (grade ratio)",
                    "The paired ground surfaces must differ by this much in grade angle. A value of 0.10 is about 5.7°.",
                    0.10, 0.005, 4),
    FieldDefinition("min_length", "Minimum breakline length",
                    "Keep lines with at least this much supported horizontal length. Bridged gaps do not count.",
                    1.52, 0.05, 2000, "horizontal"),
    FieldDefinition("gap_distance", "Maximum topology gap",
                    "Join compatible, aligned line ends within this horizontal distance. Enter zero to disable gap joining.",
                    0.46, 0, 100, "horizontal"),
    FieldDefinition("minimum_confidence", "Minimum confidence",
                    "Filter on a 0–1 evidence score based on detector response, support, grade contrast and fit residual.",
                    0.25, 0, 1),
    FieldDefinition("fit_radius", "Surface fitting radius",
                    "Minimum search radius for measured points on both sides. The engine expands it if the grid is coarse.",
                    0.76, 0.05, 30, "horizontal"),
    FieldDefinition("plane_residual_floor_m", "Minimum plane fit tolerance",
                    "Minimum permitted vertical residual limit for fitted ground surfaces. Use a higher value for rough observations.",
                    0.023, 0.005, 0.20, "vertical", digits=4),
    FieldDefinition("fine_resolution", "Fine model spacing",
                    "Smallest cell spacing for the minimum-elevation model. It also guides line simplification and sample thinning.",
                    0.0762, 0.01, 10, "horizontal"),
    FieldDefinition("intermediate_resolution", "Intermediate model spacing",
                    "Cell spacing used first for terrain detection and terrain derivatives.",
                    0.2286, 0.02, 20, "horizontal"),
    FieldDefinition("coarse_resolution", "Coarse model spacing",
                    "Cell spacing for the coarse ground model and mesh. Detection can use it where coverage is sparse.",
                    0.6858, 0.03, 50, "horizontal"),
    FieldDefinition("interpolate_coarse", "Interpolate coarse model gaps",
                    "Fill gaps bounded by sufficiently short triangles in the coarse output model.", False, kind="boolean"),
    FieldDefinition("max_model_interpolation", "Maximum coarse interpolation edge",
                    "Longest permitted triangle edge when filling gaps in the coarse terrain output.",
                    30.48, 0.01, 200, "horizontal"),
    FieldDefinition("smooth_iterations", "Mesh smoothing iterations",
                    "Number of smoothing passes applied to the observed coarse mesh for model display.",
                    20, 0, 100, kind="integer", digits=0, step=1),
    FieldDefinition("smooth_factor", "Mesh smoothing factor",
                    "Fraction of the elevation difference to neighboring vertices applied on each pass.", 0.2, 0, 1),
    FieldDefinition("output_vertex_spacing", "Output vertex spacing",
                    "Densify lines at this horizontal interval. Enter zero to keep the fitted line vertices after simplification.",
                    0.0, 0, 20, "horizontal"),
    FieldDefinition("max_cells", "Raster cell limit per tile",
                    "Limit the number of allocated cells in a raster. Smaller tiles or coarser spacing can reduce memory use.",
                    1_200_000, 10_000, 20_000_000, kind="integer", digits=0, step=100_000),
)

PROJECT_FIELDS = _fields(
    FieldDefinition("tile_size_m", "Processing tile size",
                    "Width of a square tile used to stage and process source observations.",
                    45.0, 3, 10_000, "horizontal"),
    FieldDefinition("tile_overlap_m", "Tile overlap",
                    "Ground observations inside this distance of the tile boundary support continuity and local fits.",
                    3.0, 0, 1000, "horizontal"),
    FieldDefinition("tile_point_limit", "Point limit per region",
                    "Maximum eligible returns in a processing tile plus its overlap. Reduce tile size to process a dense cloud with less memory.",
                    4_000_000, 100_000, 20_000_000, kind="integer", digits=0, step=500_000),
    FieldDefinition("station_interval_m", "Roadway station interval",
                    "Distance along the guide between cross sections used for roadway features.",
                    3.048, 0.05, 100, "horizontal"),
    FieldDefinition("road_search_m", "Roadway search radius",
                    "Maximum distance from the guide on either side for cross-section candidates.",
                    15.24, 1, 1000, "horizontal"),
    FieldDefinition("road_strip_width_m", "Cross-section strip width",
                    "Full width of the observed-point strip in the direction along the guide.",
                    0.6096, 0.05, 50, "horizontal"),
    FieldDefinition("road_lateral_bin_m", "Cross-section bin spacing",
                    "Horizontal spacing used to summarize observations across a roadway cross section.",
                    0.1524, 0.01, 10, "horizontal"),
    FieldDefinition("road_min_width_m", "Minimum roadway width",
                    "Reject candidate roadway sections narrower than this width.",
                    2.4384, 0.1, 100, "horizontal"),
    FieldDefinition("road_max_width_m", "Maximum roadway width",
                    "Reject candidate roadway sections wider than this width.",
                    18.288, 0.1, 100, "horizontal"),
    FieldDefinition("road_elevation_radius_m", "Roadway elevation fitting radius",
                    "Search measured observations near each section feature to fit its elevation.",
                    0.4572, 0.03, 30, "horizontal"),
    FieldDefinition("registration_horizontal_m", "Registration horizontal limit",
                    "Reject registration if its horizontal translation exceeds this distance.",
                    15.24, 0.05, 1000, "horizontal"),
    FieldDefinition("registration_vertical_m", "Registration vertical limit",
                    "Reject registration if its vertical translation exceeds this elevation difference.",
                    3.048, 0.05, 1000, "vertical"),
    FieldDefinition("registration_neighborhood_m", "Local registration window width",
                    "Width of the local area around a selected registration location.",
                    30.48, 1, 1000, "horizontal"),
    FieldDefinition("registration_rmse_m", "Registration vertical residual limit",
                    "Maximum allowed vertical RMSE on withheld ground correspondences.",
                    0.3048, 0.001, 10, "vertical"),
    FieldDefinition("registration_min_overlap", "Registration minimum overlap",
                    "Minimum fraction of eligible observed ground samples with valid matches.", 0.45, 0.01, 1),
)
FIELDS = {**EXTRACTION_FIELDS, **PROJECT_FIELDS}


@dataclass(frozen=True)
class ToolDefinition:
    key: str
    label: str
    description: str
    references: tuple[tuple[str, str], ...]
    fields: tuple[str, ...]


_pca = ("Bazazian et al., covariance surface variation", "https://doi.org/10.1109/DICTA.2015.7371262")
_surface_model = ("OPALS LineModeler methodology", "https://opals.geo.tuwien.ac.at/html/stable/gmpLineModeler.html")
_derivatives = ("xDEM terrain derivatives", "https://xdem.readthedocs.io/en/stable/terrain.html")
_geometry = ("minimum_slope_change", "min_length", "gap_distance", "minimum_confidence", "fit_radius",
             "plane_residual_floor_m")
_grid = ("fine_resolution", "intermediate_resolution", "coarse_resolution")
_tile = ("tile_size_m", "tile_overlap_m", "tile_point_limit")
_shared = (*_geometry, *_grid, "output_vertex_spacing", "max_cells", *_tile)
TOOLS = {
    "automatic": ToolDefinition("automatic", "Combined raster and direct 3D",
                                "Combine raster curvature and measured-point covariance proposals. Fit and connect supported lines once.",
                                (_pca, _surface_model), _shared),
    "raster": ToolDefinition("raster", "Slope and curvature raster",
                             "Locate changes in grade from the terrain grid, then fit two local surfaces to measured XYZ.",
                             (_surface_model, _derivatives), _shared),
    "direct": ToolDefinition("direct", "Direct 3D geometry",
                             "Compute covariance and local normal changes from measured XYZ, then fit and connect supported lines.",
                             (_pca,), _shared),
    "intersection": ToolDefinition("intersection", "Surface intersection",
                                   "Fit intersecting measured planes with a stricter limit on displacement from the detected line.",
                                   (_surface_model,), _shared),
    "drainage": ToolDefinition("drainage", "Ridge and drainage",
                               "Keep geometric high and low terrain lines. Use the results as candidates for ridge or ditch review.",
                               (("Projection-based ridge and valley literature", "https://doi.org/10.1016/j.nexres.2025.100673"),
                                _surface_model), _shared),
    "guided": ToolDefinition("guided", "Guided roadway cross sections",
                             "Fit the traveled-way edges and center at successive sections along an imported or drawn guide.",
                             (("ILSD cross-section tracking research", "https://hal.science/hal-03189641"),),
                             ("station_interval_m", "road_search_m", "road_strip_width_m", "road_lateral_bin_m",
                              "road_min_width_m", "road_max_width_m", "road_elevation_radius_m", "tile_size_m", "tile_point_limit")),
    "terrain": ToolDefinition("terrain", "Ground models and derivatives",
                              "Build minimum-elevation grids, derive terrain attributes and resample the smoothed coarse mesh.",
                              (_derivatives,), (*_grid, "interpolate_coarse", "max_model_interpolation", "smooth_iterations",
                                                "smooth_factor", "max_cells", "tile_size_m", "tile_point_limit")),
    "registration": ToolDefinition("registration", "Ground registration",
                                    "Align secondary ground observations by translation and validate with withheld matches.", (),
                                    ("registration_horizontal_m", "registration_vertical_m", "registration_neighborhood_m",
                                     "registration_rmse_m", "registration_min_overlap")),
}
STRATEGIES = {key: TOOLS[key].label for key in ("automatic", "raster", "direct", "intersection", "drainage")}


def fields_for(tool_key, scope="extraction"):
    scopes = {"extraction": EXTRACTION_FIELDS, "project": PROJECT_FIELDS, None: FIELDS}
    eligible = scopes[scope]
    return tuple(eligible[key] for key in TOOLS[tool_key].fields if key in eligible)


def project_setting(settings, key):
    return settings.get(key, PROJECT_FIELDS[key].default)


def validate_tiles(tile_size, overlap=0.0, fit_radius=None):
    """Validate the effective processing distances in meters before staging observations."""
    if not isfinite(tile_size) or not isfinite(overlap) or tile_size <= 0 or not 0 <= overlap <= tile_size / 2:
        raise ValueError("Set a positive tile size and an overlap between zero and half the tile size.")
    if fit_radius is not None and overlap < fit_radius:
        raise ValueError("Tile overlap must be at least the surface fitting radius.")
