"""Bearing and distance labels for property and lot linework."""

from math import atan2, degrees
import re

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPen


def property_layer(name):
    words = set(re.findall(r"[A-Z0-9]+", str(name).upper()))
    return bool(words & {"LOTS", "LOT", "PROP", "PROPERTY", "PARCEL", "PARCELS", "BNDY"})


def bearing_label(first, last, unit):
    east, north = np.asarray(last)[:2] - np.asarray(first)[:2]
    azimuth = degrees(atan2(east, north)) % 360
    if azimuth <= 90:
        lead, angle, follow = "N", azimuth, "E"
    elif azimuth <= 180:
        lead, angle, follow = "S", 180 - azimuth, "E"
    elif azimuth <= 270:
        lead, angle, follow = "S", azimuth - 180, "W"
    else:
        lead, angle, follow = "N", 360 - azimuth, "W"
    whole_seconds = round(angle * 3600)
    angle_degrees, remainder = divmod(whole_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    distance = np.hypot(east, north)
    return f"{lead} {angle_degrees:02d}°{minutes:02d}′{seconds:02d}″ {follow}   {distance:,.2f} {unit}"


def draw_bearing_labels(painter, viewport, features):
    if not viewport.bearing_feature_ids or not viewport.show_bearing_labels:
        return
    scale = viewport.horizontal_factor * viewport.logicalDpiX() / (.0254 * viewport.scale)
    if scale > 1000:
        return
    font = QFont("Segoe UI", -1, QFont.Weight.DemiBold)
    font.setPixelSize(round(np.clip(10 + 3 * np.log10(1000 / max(scale, 1)), 10, 15)))
    painter.save()
    painter.setFont(font)
    fm = painter.fontMetrics()
    for feature in features:
        if feature.id not in viewport.bearing_feature_ids:
            continue
        coordinates = np.asarray(feature.xyz)
        for first, last in feature.cad_bearings:
            if not 0 <= first < last < len(coordinates):
                continue
            a, b = viewport.project(coordinates[[first, last]])
            if not np.isfinite([a, b]).all():
                continue
            center = (a + b) / 2
            if not viewport.rect().contains(QPointF(*center).toPoint()):
                continue
            change = b - a
            text = bearing_label(coordinates[first], coordinates[last], getattr(viewport, "unit", ""))
            width = fm.horizontalAdvance(text) + 8
            if np.linalg.norm(change) < width:
                continue
            angle = (degrees(atan2(change[1], change[0])) + 90) % 180 - 90
            painter.save()
            painter.translate(*center)
            painter.rotate(angle)
            rect = QRectF(-width / 2., -fm.height() - 6, width, fm.height() + 3)
            painter.fillRect(rect, QColor(22, 39, 49, 222))
            painter.setPen(QPen(QColor("#edf5ed")))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            painter.restore()
    painter.restore()
