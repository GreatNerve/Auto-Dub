"""Makes the English voice as loud as the original voice it replaces."""

from __future__ import annotations

import statistics
from collections import deque

import numpy as np

from autodub.audio.sound import Samples

# Quieter than this, nobody is speaking.
QUIETEST_VOICE = 0.004
QUIETEST_SPEECH, LOUDEST_SPEECH = 0.012, 0.15
SPEECH_LOUDNESS_AT_START = 0.04
REMEMBERED_STEPS = 60


def loudness(sound: Samples) -> float:
    """Return the average loudness, where 1.0 is the most possible."""
    return float(np.sqrt(np.mean(sound**2))) if len(sound) else 0.0


class VoiceLoudness:
    """Follows how loud the original voices are."""

    def __init__(self) -> None:
        """Start with a typical loudness."""
        self._voice_levels: deque[float] = deque(maxlen=REMEMBERED_STEPS)

    def hear(self, original_voice: Samples) -> None:
        """Remember the loudness of the original voice, if somebody is speaking."""
        level = loudness(original_voice)
        if level > QUIETEST_VOICE:
            self._voice_levels.append(level)

    def match(self, speech: Samples) -> Samples:
        """Return the speech at the loudness of the original voices."""
        spoken_level = loudness(speech)
        if spoken_level == 0:
            return speech
        wanted = (
            statistics.median(self._voice_levels)
            if self._voice_levels
            else SPEECH_LOUDNESS_AT_START
        )
        wanted = min(max(wanted, QUIETEST_SPEECH), LOUDEST_SPEECH)
        return speech * np.float32(wanted / spoken_level)

    def forget(self) -> None:
        """Start afresh, for example with another video."""
        self._voice_levels.clear()
