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

    def choose(self, line_appeared_at: float) -> str:
        """Return the voice that fits the original of this line, or the last one if unclear."""
        earliest = line_appeared_at - self._choice.listen_before_line_seconds
        with self._lock:
            recent = [pitch for heard_at, pitch in self._pitches if heard_at >= earliest]
        if recent:
            self._last_was_female = statistics.median(recent) >= self._choice.female_pitch_above_hz
        return self._speech.female_voice if self._last_was_female else self._speech.male_voice
