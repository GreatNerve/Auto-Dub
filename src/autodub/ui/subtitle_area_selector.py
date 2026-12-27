"""Lets the user drag a box around the subtitles, as in Snipping Tool."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QGuiApplication, QMouseEvent, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import QDialog, QWidget

from autodub.subtitles.window_capture import Area

LARGEST_SCREEN_SHARE = 0.85
SMALLEST_BOX_PIXELS = 10
SHADE = QColor(0, 0, 0, 130)
OUTLINE = QColor(80, 200, 255)


class SubtitleAreaSelector(QDialog):
    """Shows a picture of the video window and returns the box drawn on it."""

    def __init__(self, picture: QPixmap, area: Area, parent: QWidget | None = None) -> None:
        """Show ``picture`` with the current ``area`` marked."""
        super().__init__(parent)
        self.setWindowTitle("Drag a box around the subtitles. Press Esc to cancel.")
        self.setCursor(Qt.CursorShape.CrossCursor)
        available = QGuiApplication.primaryScreen().availableSize() * LARGEST_SCREEN_SHARE
        self._picture = picture.scaled(
            available,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setFixedSize(self._picture.size())
        left, top, right, bottom = area
        self._box = QRect(
            QPoint(round(left * self.width()), round(top * self.height())),
            QPoint(round(right * self.width()), round(bottom * self.height())),
        )
        self._drag_start = QPoint()

    @property
    def area(self) -> Area:
        """The chosen box as fractions of the window."""
        return (
            self._box.left() / self.width(),
            self._box.top() / self.height(),
            self._box.right() / self.width(),
            self._box.bottom() / self.height(),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Start a new box."""
        self._drag_start = event.position().toPoint()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Stretch the box to the mouse."""
        corner = event.position().toPoint()
        self._box = QRect(self._drag_start, corner).normalized().intersected(self.rect())
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:  # noqa: N802
        """Accept the box unless it was only a click."""
        if min(self._box.width(), self._box.height()) >= SMALLEST_BOX_PIXELS:
            self.accept()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        """Draw the picture, darkened outside the box."""
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._picture)
        painter.fillRect(self.rect(), SHADE)
        painter.drawPixmap(self._box, self._picture, self._box)
        painter.setPen(QPen(OUTLINE, 2))
        painter.drawRect(self._box)
