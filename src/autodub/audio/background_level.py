"""Turns the music down a little while somebody speaks English, but only if it is in the way."""

from __future__ import annotations

from scipy.signal import butter, sosfilt

from autodub.audio.loudness import loudness
from autodub.audio.sound import SAMPLE_RATE, Samples

# Music this many times quieter than the voice does not cover it (10 dB).
CLEARLY_QUIETER = 3.2
LOWEST_LEVEL = 0.5
# Deep and very high tones do not cover a voice.
VOICE_TONES_HZ = (200, 6000)
# Slow enough that nobody hears the music move.
SECONDS_TO_LOWEST = 0.2
SECONDS_TO_FULL = 1.0
# Between two lines the music stays as it is, instead of going up and down all the time.
KEPT_LOW_SECONDS = 0.4
# How much of a loud moment is still remembered at the next step.
REMEMBERED_SHARE = 0.8

_VOICE_TONES = butter(2, VOICE_TONES_HZ, "band", fs=SAMPLE_RATE, output="sos")


class BackgroundLevel:
    """Decides how loud the background is played, between ``LOWEST_LEVEL`` and 1."""

    def __init__(self) -> None:
        """Start at full level."""
        self._background_loudness = 0.0
        self._speech_loudness = 0.0
        self._quiet_seconds = KEPT_LOW_SECONDS
        self._level = 1.0

    def hear_background(self, background: Samples) -> None:
        """Measure a step of the background before it is played."""
        in_the_way = loudness(sosfilt(_VOICE_TONES, background.mean(axis=1)))
        self._background_loudness = max(in_the_way, self._background_loudness * REMEMBERED_SHARE)

    def make_room_for(self, speech_loudness: float) -> None:
        """Remember how loud the next line is."""
        self._speech_loudness = speech_loudness

    def next_levels(self, sample_count: int, is_speaking: bool) -> tuple[float, float]:
        """Return the level at the start and at the end of the next sound."""
        seconds = sample_count / SAMPLE_RATE
        self._quiet_seconds = 0.0 if is_speaking else self._quiet_seconds + seconds
        wanted = self._level_under_speech() if self._quiet_seconds < KEPT_LOW_SECONDS else 1.0
        most_down = (1 - LOWEST_LEVEL) * seconds / SECONDS_TO_LOWEST
        most_up = (1 - LOWEST_LEVEL) * seconds / SECONDS_TO_FULL
        before = self._level
        self._level = min(max(wanted, before - most_down), before + most_up)
        return before, self._level

    def reset(self) -> None:
        """Return to full level at once."""
        self._level, self._quiet_seconds = 1.0, KEPT_LOW_SECONDS

    def _level_under_speech(self) -> float:
        loudest = self._speech_loudness / CLEARLY_QUIETER
        if self._background_loudness <= loudest:
            return 1.0
        return max(loudest / self._background_loudness, LOWEST_LEVEL)
