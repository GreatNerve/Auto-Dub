"""Learns how fast the original is spoken, so that English lines take about as long."""

from __future__ import annotations

import statistics
import threading
from collections import deque

from autodub.settings import SpeechSettings

# How many characters per second the speech engine says at speed 1.0.
NATURAL_CHARACTERS_PER_SECOND = 15.5
# Subtitles usually stay a little longer than the voice.
SPOKEN_SHARE_OF_VISIBLE_TIME = 0.9
REMEMBERED_LINES = 8
LINES_NEEDED = 3
SHORTEST_USEFUL_LINE = 12
SLOWEST_MATCHED_SPEED = 1.0
FASTEST_MATCHED_SPEED = 2.5


class SpeechPace:
    """Chooses the speaking speed from how long recent subtitles were visible."""

    def __init__(self, settings: SpeechSettings) -> None:
        """Use the speed in the settings until enough lines were seen."""
        self._settings = settings
        self._lock = threading.Lock()
        self._speeds_needed: deque[float] = deque(maxlen=REMEMBERED_LINES)

    def learn(self, text: str, visible_seconds: float) -> None:
        """Remember how long a subtitle was visible. Very short lines say little about pace."""
        if len(text) < SHORTEST_USEFUL_LINE or visible_seconds <= 0:
            return
        spoken_seconds = visible_seconds * SPOKEN_SHARE_OF_VISIBLE_TIME
        with self._lock:
            self._speeds_needed.append(len(text) / spoken_seconds / NATURAL_CHARACTERS_PER_SECOND)

    def speed(self) -> float:
        """Return the speaking speed for the next line, where 1.0 is normal."""
        with self._lock:
            if not self._settings.match_original_pace or len(self._speeds_needed) < LINES_NEEDED:
                return self._settings.playback_speed
            needed = statistics.median(self._speeds_needed)
        return min(max(needed, SLOWEST_MATCHED_SPEED), FASTEST_MATCHED_SPEED)

    def forget(self) -> None:
        """Start afresh, for example with another video."""
        with self._lock:
            self._speeds_needed.clear()
