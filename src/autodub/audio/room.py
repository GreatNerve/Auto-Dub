"""Puts the English voice into a room, as a voice without any echo seems pasted on."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from autodub.audio.sound import CHANNELS, SAMPLE_RATE, Samples

# In a real episode, voices fade into a room about 22 dB quieter than the voice.
ECHO_LEVEL = 0.1
ECHO_SECONDS = 0.18
FIRST_ECHO_SECONDS = 0.006
# How long the echo takes to become 60 dB quieter.
FADING_SECONDS = 0.4
ECHO_TONES_HZ = (200, 5000)


class Room:
    """Adds a short, quiet echo that differs a little between left and right."""

    def __init__(self) -> None:
        """Make the echo of a small furnished room."""
        moments = np.arange(int(ECHO_SECONDS * SAMPLE_RATE)) / SAMPLE_RATE
        noise = np.random.default_rng(0).normal(size=(len(moments), CHANNELS))
        tones = butter(1, ECHO_TONES_HZ, "band", fs=SAMPLE_RATE, output="sos")
        echo = sosfilt(tones, noise, axis=0) * 10 ** (-3 * moments[:, None] / FADING_SECONDS)
        echo[moments < FIRST_ECHO_SECONDS] = 0
        echo *= ECHO_LEVEL / np.sqrt((echo**2).sum(axis=0))
        self._echo: Samples = echo.astype(np.float32)
        self.clear()

    def clear(self) -> None:
        """Let the echo end at once."""
        self._recent = np.zeros(len(self._echo) - 1, np.float32)

    def place(self, voice: Samples) -> Samples:
        """Return the next mono sound of a voice as stereo sound in the room."""
        in_the_middle = np.repeat(voice[:, None], CHANNELS, axis=1)
        heard = np.concatenate([self._recent, voice])
        self._recent = heard[len(voice) :]
        if not heard.any():
            return in_the_middle
        echo: Samples = fftconvolve(heard[:, None], self._echo, "valid", axes=0)
        return in_the_middle + echo.astype(np.float32)
