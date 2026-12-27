"""Converts captured pictures for display."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage, QPixmap

from autodub.subtitles.window_capture import Picture


def to_pixmap(picture: Picture) -> QPixmap:
    """Convert a captured picture to one that Qt can show."""
    height, width = picture.shape[:2]
    packed = np.ascontiguousarray(picture)
    image = QImage(packed.data, width, height, 3 * width, QImage.Format.Format_BGR888)
    return QPixmap.fromImage(image.copy())
