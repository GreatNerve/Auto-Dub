"""Chooses the speaking speed that keeps up with the video."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from autodub.settings import SpeechSettings

# How long the speech engine takes at speed 1.0, measured with its lines in a real episode.
NATURAL_EXTRA_SECONDS = 0.19
NATURAL_SECONDS_PER_CHARACTER = 1 / 20
# Speech should end slightly before its subtitle does.
USED_SHARE_OF_VISIBLE_TIME = 0.92
REMEMBERED_LINES = 12
# Before anything is learned: subtitles stay for a moment plus some time for each character.
TYPICAL_EXTRA_SECONDS = 1.0
TYPICAL_SECONDS_PER_CHARACTER = 1 / 24
TYPICAL_LINE_LENGTHS = (10, 40, 80)
# Close to the pace that most lines need, so that short and long ones sound like one steady voice.
SLOWEST_TALKING_PACE = 1.05
FASTEST_TALKING_PACE = 1.6
FASTEST_SPEED = 3.0


class SpeechPace:
    """Predicts how long a line will be visible, and speaks fast enough to fit into that.

    Times are kept in seconds of the video itself. What was learned therefore stays right when
    the playback speed changes.
    """

    def __init__(self, settings: SpeechSettings) -> None:
        """Start with typical subtitles at normal playback."""
        self._settings = settings
        self._lock = threading.Lock()
        self._playback_speed: float | None = None
        self._seen: deque[tuple[int, float]] = deque(maxlen=REMEMBERED_LINES)

    @property
    def playback_speed(self) -> float | None:
        """The playback speed last reported by the player, if it reports any."""
        return self._playback_speed

    def video_plays_at(self, playback_speed: float) -> None:
        """Follow a new playback speed from the next line on."""
        with self._lock:
            self._playback_speed = playback_speed

    def learn(self, text: str, visible_seconds: float) -> None:
        """Remember how long a subtitle was visible."""
        with self._lock:
            self._seen.append((len(text), visible_seconds * (self._playback_speed or 1.0)))

    def speed(self, text: str) -> float:
        """Return the speaking speed for a line, where 1.0 is normal."""
        if not self._settings.automatic_speed:
            return self._settings.manual_speed
        with self._lock:
            available_seconds = self._predict_visible_seconds(len(text))
            playback_speed = self._playback_speed
        pace = _natural_seconds(len(text)) / (available_seconds * USED_SHARE_OF_VISIBLE_TIME)
        if playback_speed is None:
            # What was learned from the subtitles then already includes the playback speed.
            return min(max(pace, SLOWEST_TALKING_PACE), FASTEST_SPEED)
        pace = min(max(pace, SLOWEST_TALKING_PACE), FASTEST_TALKING_PACE)
        return min(playback_speed * pace, FASTEST_SPEED)

    def forget(self) -> None:
        """Start afresh, for example with another video."""
        with self._lock:
            self._playback_speed = None
            self._seen.clear()

    def _predict_visible_seconds(self, length: int) -> float:
        """Fit a straight line through typical subtitles and those seen in this video."""
        typical = [
            (typical_length, TYPICAL_EXTRA_SECONDS + typical_length * TYPICAL_SECONDS_PER_CHARACTER)
            for typical_length in TYPICAL_LINE_LENGTHS
        ]
        lengths, seconds = np.array([*typical, *self._seen], np.float64).T
        slope, start = np.polyfit(lengths, seconds, 1)
        shortest = _natural_seconds(length) / FASTEST_SPEED
        return max(float(start + max(slope, 0.0) * length), shortest)


def _natural_seconds(length: int) -> float:
    """Return how long the speech engine takes for this many characters at speed 1.0."""
    return NATURAL_EXTRA_SECONDS + length * NATURAL_SECONDS_PER_CHARACTER
