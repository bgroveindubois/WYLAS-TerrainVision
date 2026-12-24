"""Point cloud colors shared by the main viewer and TOPO LAS."""

import numpy as np


POINT_STYLES = {
    "rgb": "RGB",
    "classification": "Classification",
    "intensity": "Intensity (grayscale)",
    "intensity_color": "Intensity (enhanced color)",
    "elevation": "Elevation (standard)",
    "elevation_bands": "Elevation bands",
}
DEFAULT_BAND_M = .25 * .3048

# Default RGB scheme adapted from Potree 1.8.2, © 2011–2020 Markus Schütz, BSD-2-Clause.
# LAS classes 10, 11, 17 and 18 extend that scheme. See resources/licenses/Potree.
_CLASS_COLORS = {
    0: (128, 128, 128), 1: (128, 128, 128), 2: (161, 82, 46), 3: (0, 255, 0),
    4: (0, 204, 0), 5: (0, 153, 0), 6: (255, 168, 0), 7: (255, 0, 255),
    8: (255, 0, 0), 9: (0, 0, 255), 10: (167, 121, 210), 11: (138, 145, 162),
    12: (255, 255, 0), 17: (225, 171, 116), 18: (186, 95, 184),
}
_CLASS_PALETTE = np.full((256, 3), (77, 153, 153), dtype=np.uint8)
for _code, _color in _CLASS_COLORS.items():
    _CLASS_PALETTE[_code] = _color

_ELEVATION_SWATCHES = ((77, 141, 177), (101, 207, 167), (250, 216, 151))
_INTENSITY_SWATCHES = ((231, 93, 47), (250, 194, 80), (131, 210, 125), (64, 182, 211), (107, 148, 253))
_BAND_COLORS = np.array(((62, 146, 218), (250, 206, 94), (97, 169, 116), (234, 129, 187),
                         (44, 167, 168), (251, 164, 109), (145, 121, 229), (195, 225, 121),
                         (61, 175, 223), (236, 111, 101), (119, 187, 150), (245, 221, 147)), dtype=np.uint8)
_STYLE_CHANNEL = {"rgb": "rgb", "classification": "classification", "intensity": "intensity",
                  "intensity_color": "intensity"}


def classification_palette():
    return _CLASS_PALETTE.copy()


def classification_visibility(hidden):
    """Look up whether each byte-valued LAS class is visible."""
    visible = np.ones(256, dtype=bool)
    visible[list(hidden)] = False
    return visible


def style_for_channels(style, channels):
    """Select an elevation style when a requested channel is absent."""
    if style not in POINT_STYLES:
        return "elevation"
    channel = _STYLE_CHANNEL.get(style)
    if channel:
        values = channels.get(channel) if channels is not None else None
        if values is None or not len(values):
            return "elevation"
    return style


def _normalize(values, limits=None):
    finite = np.isfinite(values)
    if limits is None:
        measured = values if finite.all() else values[finite]
        low, high = np.percentile(measured, (2, 98)) if len(measured) else (0., 0.)
    else:
        low, high = limits
    if not np.isfinite((low, high)).all() or high <= low:
        return np.full(len(values), .6)
    levels = np.clip((values - low) / (high - low), 0., 1.)
    levels[~finite] = .6
    return levels


def _gradient(levels, swatches):
    stops = np.linspace(0., 1., len(swatches))
    colors = np.empty((len(levels), 3), dtype=np.uint8)
    for index, channel in enumerate(np.asarray(swatches).T):
        colors[:, index] = np.interp(levels, stops, channel)
    return colors


def point_colors(xyz, channels, style, *, band_size=DEFAULT_BAND_M, elevation_limits=None):
    """Return an RGB byte triplet per point, with band size expressed in its Z units."""
    if not len(xyz):
        return np.empty((0, 3), dtype=np.uint8)
    style = style_for_channels(style, channels)
    if style == "rgb":
        rgb = np.asarray(channels["rgb"])
        return np.rint(rgb / 257).astype(np.uint8) if rgb.max() > 255 else rgb.astype(np.uint8, copy=False)
    if style == "classification":
        codes = np.asarray(channels["classification"])
        if codes.dtype != np.uint8:
            codes = np.where((codes >= 0) & (codes <= 255), codes, 255).astype(np.uint8)
        return _CLASS_PALETTE[codes]
    if style in {"intensity", "intensity_color"}:
        levels = _normalize(np.asarray(channels["intensity"]))
        if style == "intensity_color":
            return _gradient(levels, _INTENSITY_SWATCHES)
        return np.repeat(np.uint8(74 + 181 * levels[:, None]), 3, axis=1)
    elevations = np.asarray(xyz)[:, 2]
    if style == "elevation_bands":
        if not np.isfinite(band_size) or band_size <= 0.:
            raise ValueError("Elevation band size must be a positive finite distance.")
        positions = np.where(np.isfinite(elevations), elevations, 0.) / band_size
        # Anchor bands to elevation zero. A step to the next float handles division at a bin edge.
        bins = np.floor(np.nextafter(positions, np.inf))
        return _BAND_COLORS[np.remainder(bins, len(_BAND_COLORS)).astype(np.intp)]
    return _gradient(_normalize(elevations, elevation_limits), _ELEVATION_SWATCHES)
