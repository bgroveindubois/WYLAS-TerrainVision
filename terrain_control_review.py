"""Vertical GCP comparisons against the faces of the selected project TIN."""

from dataclasses import dataclass, replace
from math import pi, sqrt

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QFrame, QLabel, QScrollArea, QToolButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from project_data import UNITS
from site_profile_classification import TinElevationSampler


_BIN_WIDTH_FT = .05
_MAX_CONTIGUOUS_BINS = 40


@dataclass(frozen=True)
class ControlResiduals:
    labels: tuple
    errors: np.ndarray
    missing: tuple
    ellipsoid: tuple
    gaps: tuple = ()
    outside: tuple = ()
    invalid: tuple = ()

    def errors_in_feet(self, vertical_unit):
        errors = self.errors[np.isfinite(self.errors)]
        return errors * (UNITS[vertical_unit] / UNITS["foot"])

    def histogram(self, vertical_unit="foot"):
        """Count lower-inclusive 0.05 ft bins, collapsing only long empty ranges."""
        # Elevation subtraction and unit conversion can place an exact edge a
        # fraction of a billionth of a bin below its intended boundary.
        keys = np.floor(np.round(self.errors_in_feet(vertical_unit) / _BIN_WIDTH_FT, 9)).astype(np.int64)
        occupied, frequency = np.unique(keys, return_counts=True)
        first = int(occupied.min(initial=-1))
        last = int(occupied.max(initial=0)) + 1
        if last - first <= _MAX_CONTIGUOUS_BINS:
            edges = np.arange(first, last + 1)
        else:
            edges = np.unique(np.r_[first, -1, 0, 1, last, occupied, occupied + 1])
        counts = np.zeros(len(edges) - 1, dtype=np.intp)
        counts[np.searchsorted(edges, occupied)] = frequency
        return counts, edges * _BIN_WIDTH_FT


def compare_control_to_tin(mesh, controls):
    """Compare project-elevation controls at their exact XY and explain misses."""
    labels, xy_z, ellipsoid, invalid = [], [], [], []
    for point in controls:
        label = str(point.get("label") or point.get("id") or "Unnamed point")
        if str(point.get("height_reference", "")).strip().casefold() == "ellipsoid":
            ellipsoid.append(label)
            continue
        try:
            xyz = np.asarray(point.get("xyz", ()), dtype=float)
        except (TypeError, ValueError):
            invalid.append(label)
            continue
        if xyz.shape == (3,) and np.isfinite(xyz).all():
            labels.append(label)
            xy_z.append(xyz)
        else:
            invalid.append(label)
    if not xy_z:
        return ControlResiduals((), np.empty(0), (), tuple(ellipsoid), invalid=tuple(invalid))
    query = np.asarray(xy_z)
    faces = mesh.triangles
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    chunks = []
    for start in range(0, len(faces), 65_536):
        batch = faces[start:start + 65_536]
        xy = mesh.vertices[batch, :2]
        low, high = xy.min(axis=1), xy.max(axis=1)
        lower = np.minimum(lower, low.min(axis=0))
        upper = np.maximum(upper, high.max(axis=0))
        selected = np.zeros(len(batch), dtype=bool)
        for point in query[:, :2]:
            selected |= ((low <= point) & (point <= high)).all(axis=1)
        if selected.any():
            chunks.append(batch[selected])
    subset = np.concatenate(chunks) if chunks else np.empty((0, 3), dtype=np.intp)
    elevation = TinElevationSampler(replace(mesh, triangles=subset)).elevations(query[:, :2])
    covered = np.isfinite(elevation)
    names = tuple(label for label, hit in zip(labels, covered, strict=True) if hit)
    missing = tuple(label for label, hit in zip(labels, covered, strict=True) if not hit)
    in_extents = ((lower <= query[:, :2]) & (query[:, :2] <= upper)).all(axis=1)
    gaps = tuple(label for label, inside in zip(labels, ~covered & in_extents, strict=True) if inside)
    outside = tuple(label for label, beyond in zip(labels, ~covered & ~in_extents, strict=True) if beyond)
    return ControlResiduals(names, elevation[covered] - query[covered, 2], missing, tuple(ellipsoid),
                            gaps, outside, tuple(invalid))


class _Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.residuals = None
        self.setMinimumHeight(136)
        self.setObjectName("tinGcpResidualHistogram")
        self.setAccessibleName("Signed TIN elevation residuals in 0.05 ft bins")

    def set_data(self, residuals, vertical_unit):
        self.residuals = residuals
        self.errors = residuals.errors_in_feet(vertical_unit)
        self.counts, self.edges = residuals.histogram(vertical_unit)
        self.gaps = np.diff(self.edges) > 1.5 * _BIN_WIDTH_FT
        self.bin_labels = ["…" if gap else f"{start:.2f}" for start, gap in zip(self.edges[:-1], self.gaps, strict=True)]
        self.count_labels = [f"{count:,}" for count in self.counts]
        advance = self.fontMetrics().horizontalAdvance
        self.setMinimumWidth(24 + len(self.counts) * (10 + max(map(advance, self.bin_labels + self.count_labels))))
        self.setAccessibleDescription("Bin starts are shown in feet below the bars. Ellipses mark empty ranges.")
        self.update()

    def paintEvent(self, _event):
        if self.residuals is None or not len(self.errors):
            return
        counts, edges, errors = self.counts, self.edges, self.errors
        plot = QRectF(12., 18., max(10., self.width() - 24.), max(30., self.height() - 58.))
        width = plot.width() / len(counts)
        mean, deviation = float(errors.mean()), float(errors.std(ddof=1)) if len(errors) > 1 else 0.
        curve = None
        if deviation > 1e-10:
            fractions = np.linspace(0., 1., 8)
            positions = edges[:-1, None] + np.diff(edges)[:, None] * fractions
            curve = np.exp(-.5 * ((positions - mean) / deviation)**2) * len(errors) * _BIN_WIDTH_FT
            curve /= deviation * sqrt(2. * pi)
            curve[self.gaps] = 0.
        maximum = max(float(counts.max()), 0. if curve is None else float(curve.max()), 1.)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#78889d")))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        zero = plot.left() + width * int(np.searchsorted(edges, 0.))
        painter.drawLine(QPointF(zero, plot.top()), QPointF(zero, plot.bottom()))
        for index, count in enumerate(counts):
            if self.gaps[index]:
                continue
            height = max(0., plot.height() * count / maximum)
            left = plot.left() + width * index
            painter.fillRect(QRectF(left + 2., plot.bottom() - height, max(1., width - 4.), height), QColor("#417c9f"))
        if curve is not None:
            line = QPainterPath()
            for index, row in enumerate(curve):
                if self.gaps[index]:
                    continue
                for fraction, y in zip(fractions, row, strict=True):
                    point = QPointF(plot.left() + (index + fraction) * width,
                                    plot.bottom() - y * plot.height() / maximum)
                    (line.moveTo if fraction == 0. else line.lineTo)(point)
            painter.setPen(QPen(QColor("#f5bd63"), 1.6))
            painter.drawPath(line)
        painter.setPen(QColor("#dce5ec"))
        for index, label in enumerate(self.bin_labels):
            left = plot.left() + width * index
            if not self.gaps[index]:
                y = plot.bottom() - plot.height() * counts[index] / maximum
                painter.drawText(QRectF(left, y - 16., width, 16.), Qt.AlignmentFlag.AlignCenter, self.count_labels[index])
            painter.drawText(QRectF(left, plot.bottom() + 3., width, 16.), Qt.AlignmentFlag.AlignCenter, label)
        painter.drawText(QRectF(12., plot.bottom() + 22., self.width() - 24., 16.), Qt.AlignmentFlag.AlignLeft,
                         "Bin start (ft) · 0.05 ft intervals")
        painter.end()


class TerrainControlReview(QWidget):
    def __init__(self):
        super().__init__(objectName="tinGcpResidualReview")
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 4, 0, 0)
        body.addWidget(QLabel("TIN vertical residuals"))
        self.chart = _Histogram()
        self.chart_scroll = QScrollArea()
        self.chart_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.chart_scroll.setWidgetResizable(True)
        self.chart_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chart_scroll.setMinimumHeight(self.chart.minimumHeight() + self.chart_scroll.horizontalScrollBar().sizeHint().height())
        self.chart_scroll.setWidget(self.chart)
        body.addWidget(self.chart_scroll)
        self.summary = QLabel(wordWrap=True)
        body.addWidget(self.summary)
        self.detail_toggle = QToolButton(objectName="tinGcpDetailToggle", text="Point details", checkable=True)
        body.addWidget(self.detail_toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        self.details = QTreeWidget(objectName="tinGcpPointDetails")
        self.details.setHeaderLabels(("Point", "Comparison", "TIN minus point"))
        self.details.setRootIsDecorated(False)
        self.details.setUniformRowHeights(True)
        self.details.setMinimumHeight(100)
        self.details.setMaximumHeight(190)
        body.addWidget(self.details)
        self.details.hide()
        self.detail_toggle.toggled.connect(self.details.setVisible)
        self.key = None
        self.hide()

    def update_surface(self, model, data, controls, unit, *, preview=False):
        if model is None or data is None:
            self.hide()
            return
        controls = tuple(controls)
        key = (model.path, preview, unit,
               tuple((point.get("id"), point.get("label"), repr(point.get("xyz")), point.get("height_reference"))
                     for point in controls))
        self.show()
        if self.key == key:
            return
        self.key = key
        residuals = compare_control_to_tin(data.mesh, controls)
        self.chart.set_data(residuals, model.vertical_unit)
        self.chart_scroll.setVisible(bool(len(residuals.errors)))
        errors = residuals.errors
        rows = [(label, "Compared at XY", f"{error:+.3f} {unit}")
                for label, error in zip(residuals.labels, errors, strict=True)]
        excluded = ((residuals.gaps, "Within extents, no TIN face at XY", "no TIN face inside extents"),
                    (residuals.outside, "Beyond TIN extents", "outside TIN extents"),
                    (residuals.ellipsoid, "Ellipsoid height needs project elevation", "ellipsoid heights"),
                    (residuals.invalid, "Missing or invalid XYZ", "invalid XYZ"))
        rows.extend((label, reason, "") for labels, reason, _ in excluded for label in labels)
        self.details.clear()
        self.details.addTopLevelItems([QTreeWidgetItem(row) for row in rows])
        self.details.resizeColumnToContents(0)
        self.details.resizeColumnToContents(1)
        self.detail_toggle.setVisible(bool(rows))
        self.details.setVisible(bool(rows) and self.detail_toggle.isChecked())
        self.setToolTip("\n".join(" · ".join(cell for cell in row if cell) for row in rows[:30]))
        caption = "Preview · " if preview else ""
        if len(errors):
            rmse = sqrt(float(np.mean(errors**2)))
            caption += (f"TIN minus control · {len(errors):,} of {len(controls):,} compared\n"
                        f"Mean {errors.mean():+.3f} {unit} · RMSE {rmse:.3f} {unit}")
        else:
            caption += (f"0 of {len(controls):,} controls compared." if controls
                        else "No GCPs, checkpoints, or points marked as survey control.")
        counts = [f"{len(labels):,} {reason}" for labels, _, reason in excluded if labels]
        if counts:
            caption += "\n" + " · ".join(counts)
        self.summary.setText(caption)
