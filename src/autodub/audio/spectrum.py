"""Converts between sound and frequencies exactly as HT-Demucs expects.

The model was trained with this layout: overlapping windows of 4096 samples, each 1024 after
the previous one, the first starting 1536 samples before the sound.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from autodub.audio.sound import Samples

WINDOW = 4096
HOP = 1024
FREQUENCIES = WINDOW // 2
START_BEFORE_SOUND = 1536
SCALE = np.float32(np.sqrt(WINDOW))
SHAPE = np.hanning(WINDOW + 1)[:WINDOW].astype(np.float32)
# Four windows overlap everywhere, and their squared shapes always add up to this.
OVERLAPPING_SHAPES = np.float32(1.5)


def sound_to_frequencies(sound: Samples) -> NDArray[np.float32]:
    """Return the frequencies of sound with one row per channel.

    The result has two layers for each channel, for the real and imaginary parts, then one row
    per frequency and one column per window.
    """
    window_count = -(-sound.shape[1] // HOP)
    end = (window_count - 1) * HOP - START_BEFORE_SOUND + WINDOW
    padded = np.pad(sound, ((0, 0), (START_BEFORE_SOUND, end - sound.shape[1])), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=1)[:, ::HOP]
    spectrum = fft.rfft(windows * SHAPE, axis=2, workers=2)[:, :, :FREQUENCIES] / SCALE
    layers = np.stack([spectrum.real, spectrum.imag], axis=1).reshape(-1, *spectrum.shape[1:])
    return np.ascontiguousarray(layers.transpose(0, 2, 1), np.float32)


def frequencies_to_sound(frequencies: NDArray[np.float32], start: int, end: int) -> Samples:
    """Return only the samples from ``start`` to ``end``, with one row per channel."""
    first = max(0, (start + START_BEFORE_SOUND - WINDOW) // HOP + 1)
    last = min(frequencies.shape[2] - 1, (end - 1 + START_BEFORE_SOUND) // HOP)
    needed = frequencies[:, :, first : last + 1].transpose(0, 2, 1)
    spectrum = np.zeros((len(needed) // 2, needed.shape[1], FREQUENCIES + 1), np.complex64)
    spectrum[:, :, :FREQUENCIES] = needed[0::2] + 1j * needed[1::2]
    windows = fft.irfft(spectrum, WINDOW, axis=2, workers=2) * SHAPE * SCALE
    origin = first * HOP - START_BEFORE_SOUND
    sound = np.zeros((len(windows), (last - first) * HOP + WINDOW), np.float32)
    for index in range(windows.shape[1]):
        sound[:, index * HOP : index * HOP + WINDOW] += windows[:, index]
    result: Samples = sound[:, start - origin : end - origin].astype(np.float32)
    result /= OVERLAPPING_SHAPES
    return result
