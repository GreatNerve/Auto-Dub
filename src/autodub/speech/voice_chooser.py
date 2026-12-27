"""Chooses a male or female English voice from the pitch of the original voice."""

from __future__ import annotations

import statistics
import threading
from collections import deque

from autodub.settings import SpeechSettings, VoiceChoiceSettings

REMEMBERED_PITCHES = 50


class VoiceChooser:
    """Listens to pitch measurements and picks the voice for the next line."""

    def __init__(self, choice: VoiceChoiceSettings, speech: SpeechSettings) -> None:
        """Start with the female voice until somebody has spoken."""
        self._choice = choice
        self._speech = speech
        self._lock = threading.Lock()
        self._pitches: deque[tuple[float, float]] = deque(maxlen=REMEMBERED_PITCHES)
        self._last_was_female = True

    def hear(self, heard_at: float, pitch_hz: float) -> None:
        """Remember how high the original voice was."""
        with self._lock:
            self._pitches.append((heard_at, pitch_hz))

    def typical_pitch(self, start: float, end: float) -> float | None:
        """Return the typical pitch between two moments, or None if nobody spoke."""
        pitches = self._pitches_between(start, end)
        return statistics.median(pitches) if pitches else None

    def is_female(self, pitch_hz: float) -> bool:
        """Whether a pitch belongs to a woman."""
        return pitch_hz >= self._choice.female_voice_from_hz

    def sounds_female(self, start: float) -> bool:
        """Whether a woman has been speaking since a moment. If unclear, as the last time."""
        pitches = self._pitches_between(start, None)
        if pitches:
            self._last_was_female = self.is_female(statistics.median(pitches))
        return self._last_was_female

    def choose(self, line_appeared_at: float) -> str:
        """Return the voice that fits the original of this line, or the last one if unclear."""
        is_female = self.sounds_female(line_appeared_at)
        return self._speech.female_voice if is_female else self._speech.male_voice

    def _pitches_between(self, start: float, end: float | None) -> list[float]:
        earliest = start - self._choice.listen_before_line_seconds
        with self._lock:
            return [
                pitch
                for heard_at, pitch in self._pitches
                if heard_at >= earliest and (end is None or heard_at <= end)
            ]
