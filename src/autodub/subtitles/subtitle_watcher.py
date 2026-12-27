"""Watches the subtitle area and reports each new thing to say."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from autodub.settings import SubtitleSettings
from autodub.subtitle_line import SubtitleLine
from autodub.subtitles.line_tracker import LineTracker
from autodub.subtitles.text_isolation import (
    changed_fraction,
    draw_letters,
    find_letters,
    has_letters,
)
from autodub.subtitles.text_reader import TextReader
from autodub.subtitles.window_capture import Picture, crop_to_area

# Changes are searched for in a smaller copy, which is much faster. Reading uses full size.
TALLEST_SEARCHED_AREA = 150
PLAIN_LETTER_LEVEL = 200


@dataclass(frozen=True)
class FinishedSubtitle:
    """A subtitle that has disappeared, and when it was visible."""

    text: str
    appeared_at: float
    disappeared_at: float
    speaker_count: int

    @property
    def visible_seconds(self) -> float:
        """How long the subtitle was visible."""
        return self.disappeared_at - self.appeared_at


@dataclass
class SubtitleChange:
    """What is different since the last look."""

    new_lines: list[SubtitleLine] = field(default_factory=list)
    finished: FinishedSubtitle | None = None


class SubtitleWatcher:
    """Finds new subtitles in a series of pictures, reading only when the letters change."""

    def __init__(self, reader: TextReader, settings: SubtitleSettings) -> None:
        """Watch the area given in the settings."""
        self._reader = reader
        self._settings = settings
        self._tracker = LineTracker()
        self._letters_read: NDArray[np.bool_] | None = None
        self._letters_before: NDArray[np.bool_] | None = None
        self._changing_since: float | None = None
        self._visible: list[SubtitleLine] = []

    def look(self, window_picture: Picture, now: float | None = None) -> SubtitleChange:
        """Look at the newest picture and return what changed, usually nothing."""
        now = time.time() if now is None else now
        area = crop_to_area(window_picture, self._settings.area)
        letters = self._find_letters(_shrink(area))
        if not has_letters(letters):
            self._tracker.screen_is_empty()
            self._letters_read = self._letters_before = self._changing_since = None
            return SubtitleChange(finished=self._finish_visible(now))
        if self._is_already_read(letters):
            self._letters_before, self._changing_since = letters, None
            return SubtitleChange()
        if not self._is_steady(letters, now):
            return SubtitleChange()

        appeared_at = self._changing_since or now
        self._letters_read, self._changing_since = letters, None
        texts = self._tracker.update(self._reader.read_lines(self._prepare_for_reading(area)))
        if not texts:
            return SubtitleChange()
        finished = self._finish_visible(appeared_at)
        self._visible = [
            SubtitleLine(text, appeared_at, position) for position, text in enumerate(texts)
        ]
        return SubtitleChange(list(self._visible), finished)

    def _find_letters(self, picture: Picture) -> NDArray[np.bool_]:
        if self._settings.letters_have_dark_outline:
            return find_letters(picture)
        # Without an outline, bright pixels are the best sign of where the letters are.
        bright: NDArray[np.bool_] = picture.min(axis=2) > np.uint8(PLAIN_LETTER_LEVEL)
        return bright

    def _prepare_for_reading(self, area: Picture) -> Picture:
        if self._settings.letters_have_dark_outline:
            return draw_letters(find_letters(area))
        return area

    def _is_already_read(self, letters: NDArray[np.bool_]) -> bool:
        return (
            self._letters_read is not None
            and changed_fraction(self._letters_read, letters)
            < self._settings.changed_letter_fraction
        )

    def _is_steady(self, letters: NDArray[np.bool_], now: float) -> bool:
        """Whether new letters have stopped changing, so half-faded text is not read."""
        before, self._letters_before = self._letters_before, letters
        if self._changing_since is None:
            self._changing_since = now
            return False
        if before is not None:
            change = changed_fraction(before, letters)
            if change < self._settings.changed_letter_fraction:
                return True
        waited_ms = (now - self._changing_since) * 1000
        return waited_ms >= self._settings.longest_wait_for_steady_text_ms

    def _finish_visible(self, now: float) -> FinishedSubtitle | None:
        visible, self._visible = self._visible, []
        if not visible:
            return None
        text = " ".join(line.text for line in visible)
        return FinishedSubtitle(text, visible[0].appeared_at, now, len(visible))


def _shrink(area: Picture) -> Picture:
    """Halve the picture until it is small enough to search quickly."""
    while len(area) > TALLEST_SEARCHED_AREA:
        height, width = len(area) // 2, area.shape[1] // 2
        area = np.asarray(cv2.resize(area, (width, height), interpolation=cv2.INTER_AREA), np.uint8)
    return area
