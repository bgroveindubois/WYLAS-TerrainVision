"""Paint the candidate symbol or full-face guides without regenerating a plot."""

from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPen


def paint_candidate(painter, bounds, x, y, *, extended=False, width=1.):
    point = QPointF(x, y)
    if not bounds.contains(point):
        return
    if extended:
        painter.setPen(QPen(QColor("#ed4842"), width))
        painter.drawLine(QPointF(bounds.left(), y), QPointF(bounds.right(), y))
        painter.drawLine(QPointF(x, bounds.top()), QPointF(x, bounds.bottom()))
        return
    for color, thickness in ((QColor("#101820"), 4.5), (QColor("#fa765a"), 2.0)):
        painter.setPen(QPen(color, thickness))
        painter.drawLine(QPointF(x - 11, y), QPointF(x + 11, y))
        painter.drawLine(QPointF(x, y - 11), QPointF(x, y + 11))
        painter.drawEllipse(point, 5.0, 5.0)
