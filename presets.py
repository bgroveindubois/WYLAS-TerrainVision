"""Editable starting parameters for survey data and feature environments."""

from terrain_engine import ExtractionSettings
from tool_settings import EXTRACTION_FIELDS

SENSORS = ("Drone photogrammetry", "Drone LiDAR", "Airborne LiDAR", "FEMA/USGS LiDAR", "Mobile LiDAR",
           "Terrestrial laser scanner", "SLAM scanner", "Combined sensor datasets", "Custom")
WAREHOUSE_DOCKS = "Warehouse lots and loading docks"
ENVIRONMENTS = ("Paved roadway", "Unpaved roadway", "Mountain roadway", "Highway corridor", "Urban streets and curbs",
                WAREHOUSE_DOCKS, "Residential subdivision", "Construction site", "Open-pit mine", "Stockpile", "Agricultural terrain",
                "Natural terrain", "Drainage corridor", "Heavily vegetated terrain", "Custom")
DETAILS = ("Fast preliminary", "Standard", "High detail", "Survey refinement", "Custom")


def make_settings(sensor, environment, detail, strategy, overrides=None):
    changes = {}
    if sensor in {"Airborne LiDAR", "FEMA/USGS LiDAR"}:
        changes.update(intermediate_resolution=.45, coarse_resolution=1.2, fit_radius=1.8, gap_distance=.8, min_length=3.0)
    elif sensor in {"Mobile LiDAR", "Terrestrial laser scanner", "SLAM scanner"}:
        changes.update(intermediate_resolution=.15, fit_radius=.5)
    elif sensor == "Combined sensor datasets":
        changes.update(intermediate_resolution=.27, fit_radius=1.0)
    if environment in {"Paved roadway", "Highway corridor"}:
        changes.update(minimum_slope_change=.047, min_length=max(changes.get("min_length", 0), 2.0))
    elif environment in {"Unpaved roadway", "Mountain roadway", "Drainage corridor"}:
        changes.update(minimum_slope_change=.075)
    elif environment == "Urban streets and curbs":
        changes.update(minimum_slope_change=.12, min_length=max(changes.get("min_length", 0), 1.25))
    elif environment == WAREHOUSE_DOCKS:
        if sensor in {"Airborne LiDAR", "FEMA/USGS LiDAR"}:
            changes.update(minimum_slope_change=.05)
        else:
            if sensor in {"Drone LiDAR", "Mobile LiDAR", "Terrestrial laser scanner", "SLAM scanner"}:
                spacing, coarse, radius = .15, .48, .55
            elif sensor == "Combined sensor datasets":
                spacing, coarse, radius = .20, .60, .70
            else:
                spacing, coarse, radius = .18, .54, .61
            changes.update(minimum_slope_change=.035, min_length=1.25, gap_distance=.30,
                           intermediate_resolution=spacing, coarse_resolution=coarse, fit_radius=radius)
    elif environment in {"Open-pit mine", "Stockpile", "Heavily vegetated terrain"}:
        changes.update(minimum_slope_change=.16, min_length=max(changes.get("min_length", 0), 3.0))
    elif environment in {"Construction site", "Residential subdivision", "Agricultural terrain"}:
        changes.update(minimum_slope_change=.085)
    intermediate = changes.get("intermediate_resolution", EXTRACTION_FIELDS["intermediate_resolution"].default)
    if detail == "Fast preliminary":
        changes.update(intermediate_resolution=intermediate * 1.5)
    elif detail in {"High detail", "Survey refinement"}:
        changes.update(intermediate_resolution=intermediate * .75)
        if detail == "Survey refinement":
            changes.update(minimum_confidence=.4)
    changes.update(overrides or {})
    changes["strategy"] = strategy
    return ExtractionSettings(**changes)
