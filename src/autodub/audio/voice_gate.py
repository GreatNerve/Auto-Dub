"""Hears whether somebody speaks, so that sound without voices is left exactly as it was.

The voice remover always takes a little music and noise for a voice. Where the voice it found
is next to nothing, nothing is taken out.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from autodub.audio.sound import Samples, milliseconds_to_samples
from autodub.settings import VoiceRemovalSettings

FRAME_MS = 10
# Time to start or stop taking the voice out, so that neither clicks.
FADE_IN_MS, FADE_OUT_MS = 10, 100


class VoiceGate:
    """Says for every moment how much of the separated voice is to be taken out, 0 to 1."""

    def __init__(self, settings: VoiceRemovalSettings) -> None:
        """Start with nobody speaking."""
        self._settings = settings
        self._frame = milliseconds_to_samples(FRAME_MS)
        self.forget()

    def forget(self) -> None:
        """Start afresh, with nobody speaking."""
        self._silent_frames = self._hold_frames
        self._level = 0.0

    def levels(self, original: Samples, voice: Samples, sample_count: int) -> Samples:
        """Return one level for each of the next ``sample_count`` samples.

        Args:
            original: The sound from the first of these samples on, reaching further ahead.
            voice: The voice found in exactly that sound.
            sample_count: How many levels are wanted.
        """
        voiced = self._voiced_frames(original, voice)
        ahead = round(self._settings.voice_look_ahead_ms / FRAME_MS)
        frame_count = -(-sample_count // self._frame)
        levels = np.empty(frame_count * self._frame, np.float32)
        for index in range(frame_count):
            coming = voiced[index : index + ahead + 1].any()
            self._silent_frames = 0 if voiced[index] else self._silent_frames + 1
            is_open = coming or self._silent_frames <= self._hold_frames
            start = index * self._frame
            levels[start : start + self._frame] = self._fade_towards(float(is_open))
        return levels[:sample_count]

    @property
    def _hold_frames(self) -> int:
        return round(self._settings.voice_hold_ms / FRAME_MS)

    def _voiced_frames(self, original: Samples, voice: Samples) -> NDArray[np.bool_]:
        """Whether there is a voice in each whole frame."""
        count = len(voice) // self._frame

        def loudness(sound: Samples) -> Samples:
            frames = sound[: count * self._frame].reshape(count, self._frame, -1)
            level: Samples = np.sqrt(np.square(frames).mean(axis=(1, 2)))
            return level

        quietest = np.maximum(
            self._settings.quietest_voice, self._settings.quietest_voice_share * loudness(original)
        )
        voiced: NDArray[np.bool_] = loudness(voice) > quietest
        return voiced

    def _fade_towards(self, wanted: float) -> Samples:
        """Return the levels of one frame, moving from the last level towards the wanted one."""
        fade = FADE_IN_MS if wanted > self._level else FADE_OUT_MS
        change = np.arange(1, self._frame + 1, dtype=np.float32) / milliseconds_to_samples(fade)
        if wanted > self._level:
            levels = np.minimum(self._level + change, wanted)
        else:
            levels = np.maximum(self._level - change, wanted)
        self._level = float(levels[-1])
        return levels
