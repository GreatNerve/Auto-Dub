"""Converts between sound and frequencies exactly as the voice remover's model expects.

The model was trained with this layout: overlapping windows of 2048 samples, each 441 after the
previous one, with the middle of the first one at the start of the sound.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from autodub.audio.sound import Samples

WINDOW = 2048
HOP = 441
FREQUENCIES = WINDOW // 2 + 1
SHAPE = np.hanning(WINDOW + 1)[:WINDOW].astype(np.float32)


def sound_to_frequencies(sound: Samples) -> NDArray[np.complex64]:
    """Return the frequencies of sound: one layer per channel, one row per window."""
    padded = np.pad(sound, ((0, 0), (WINDOW // 2, WINDOW // 2)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=1)[:, ::HOP]
    frequencies: NDArray[np.complex64] = fft.rfft(windows * SHAPE, axis=2, workers=2)
    return frequencies


def frequencies_to_sound(frequencies: NDArray[np.complex64], start: int, end: int) -> Samples:
    """Return only the samples from ``start`` to ``end``, with one row per channel."""
    first = max(0, (start - WINDOW // 2) // HOP + 1)
    last = min(frequencies.shape[1] - 1, (end - 1 + WINDOW // 2) // HOP)
    needed = frequencies[:, first : last + 1]
    windows = fft.irfft(needed, WINDOW, axis=2, workers=2).astype(np.float32) * SHAPE
    origin = first * HOP - WINDOW // 2
    sound = np.zeros((len(windows), (last - first) * HOP + WINDOW), np.float32)
    # The windows overlap unevenly, so what their shapes add up to is taken out again.
    shapes: Samples = np.zeros(sound.shape[1], np.float32)
    for index in range(windows.shape[1]):
        place = slice(index * HOP, index * HOP + WINDOW)
        sound[:, place] += windows[:, index]
        shapes[place] += SHAPE**2
    wanted = slice(start - origin, end - origin)
    result: Samples = (sound[:, wanted] / shapes[wanted]).astype(np.float32)
    return result
