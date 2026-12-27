"""Separates subtitle letters from the moving picture behind them.

Subtitles are bright letters with a dark outline or on a dark box. Bright shapes whose edge
is dark almost all the way round are kept, and everything else is removed.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from autodub.subtitles.window_capture import Picture

BRIGHT_LETTER_LEVEL = 190
YELLOW_LETTER_LEVEL = 190
YELLOW_LETTER_MOST_BLUE = 120
DARK_OUTLINE_LEVEL = 70
OUTLINE_REACH_PIXELS = 5
LEAST_DARK_EDGE = 0.8
SMALLEST_LETTER_PIXELS = 6
TALLEST_LETTER_FRACTION = 0.6
ANY_LETTER_PIXELS = 60


def find_letters(picture: Picture) -> NDArray[np.bool_]:
    """Return which pixels belong to subtitle letters."""
    brightest, darkest = picture.max(axis=2), picture.min(axis=2)
    blue, green, red = picture[:, :, 0], picture[:, :, 1], picture[:, :, 2]
    white = darkest > BRIGHT_LETTER_LEVEL
    yellow = (
        (red > YELLOW_LETTER_LEVEL)
        & (green > YELLOW_LETTER_LEVEL)
        & (blue < YELLOW_LETTER_MOST_BLUE)
    )
    bright = (white | yellow).astype(np.uint8)
    reach = np.ones((OUTLINE_REACH_PIXELS, OUTLINE_REACH_PIXELS), np.uint8)
    near_dark = cv2.dilate((brightest < DARK_OUTLINE_LEVEL).astype(np.uint8), reach) > 0

    shape_count, shape_of_pixel, measurements, _ = cv2.connectedComponentsWithStats(
        bright, connectivity=8
    )
    inside = cv2.erode(bright, np.ones((3, 3), np.uint8), borderValue=0)
    edge = (bright > 0) & (inside == 0)
    edge_pixels = np.bincount(shape_of_pixel[edge], minlength=shape_count)
    dark_edge_pixels = np.bincount(shape_of_pixel[edge & near_dark], minlength=shape_count)

    is_letter = (
        (dark_edge_pixels > LEAST_DARK_EDGE * edge_pixels)
        & (measurements[:, cv2.CC_STAT_HEIGHT] < TALLEST_LETTER_FRACTION * len(picture))
        & (measurements[:, cv2.CC_STAT_AREA] >= SMALLEST_LETTER_PIXELS)
    )
    is_letter[0] = False  # Shape 0 is everything that is not bright.
    letters: NDArray[np.bool_] = is_letter[shape_of_pixel]
    return letters


def has_letters(letters: NDArray[np.bool_]) -> bool:
    """Whether there is enough to be a subtitle at all."""
    return int(np.count_nonzero(letters)) >= ANY_LETTER_PIXELS


def draw_letters(letters: NDArray[np.bool_]) -> Picture:
    """Draw the letters in soft black on white, which text readers handle best."""
    drawing = np.where(letters, 0, 255).astype(np.uint8)
    softened = cv2.GaussianBlur(drawing, (3, 3), 0)
    return np.repeat(softened[:, :, None], 3, axis=2)


def changed_fraction(before: NDArray[np.bool_], after: NDArray[np.bool_]) -> float:
    """Return how different two sets of letters are, from 0 (same) to 1 (nothing shared)."""
    if before.shape != after.shape:
        return 1.0
    either = np.count_nonzero(before | after)
    return float(np.count_nonzero(before ^ after) / either) if either else 0.0
