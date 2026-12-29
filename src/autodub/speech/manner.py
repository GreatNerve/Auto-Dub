"""Measures how a stretch of voice is spoken: how loud, how high and how bright."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

from autodub.audio.sound import SAMPLE_RATE, Samples

# Enough for pitch, and three times less work.
MEASURED_SAMPLE_RATE = 16_000
FRAME_SAMPLES, HOP_SAMPLES, SPECTRUM_SAMPLES = 640, 160, 2048
# Quieter frames are pauses.
QUIETEST_FRAME = 0.004
# Fewer loud frames than this say nothing.
FEWEST_FRAMES = 10
LOWEST_PITCH_HZ, HIGHEST_PITCH_HZ = 70, 600
# A frame has a pitch if it repeats itself at least this well, where 1 is exactly.
CLEAR_REPEAT = 0.6
# The first repeat nearly as good as the best one is the pitch, not a multiple of its period.
NEARLY_BEST = 0.9
# Brightness is the energy of the upper part of the voice against that of the lower part.
LOWER_HZ, UPPER_HZ = (60, 1000), (1000, 5000)


@dataclass(frozen=True)
class Manner:
    """How a stretch of voice is spoken."""

    level_db: float
    # None if too little of the voice has a pitch, as in a whisper.
    pitch_hz: float | None
    brightness_db: float


def measure_manner(voice: Samples) -> Manner | None:
    """Return how mono sound is spoken, or None if there is too little to tell."""
    if len(voice) < SAMPLE_RATE * FRAME_SAMPLES // MEASURED_SAMPLE_RATE:
        return None
    sound = resample_poly(voice, MEASURED_SAMPLE_RATE, SAMPLE_RATE).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(sound, FRAME_SAMPLES)[::HOP_SAMPLES]
    squares = (frames**2).mean(axis=1)
    loud = squares > QUIETEST_FRAME**2
    if loud.sum() < FEWEST_FRAMES:
        return None
    frames = frames[loud] - frames[loud].mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames, SPECTRUM_SAMPLES)) ** 2
    pitches = _pitches(frames, power)
    has_pitch = len(pitches) >= FEWEST_FRAMES
    return Manner(
        level_db=float(10 * np.log10(squares[loud].mean())),
        pitch_hz=float(np.median(pitches)) if has_pitch else None,
        brightness_db=float(10 * np.log10(_energy(power, UPPER_HZ) / _energy(power, LOWER_HZ))),
    )


def _energy(power: NDArray[np.floating], band_hz: tuple[int, int]) -> float:
    lowest, highest = (round(hz * SPECTRUM_SAMPLES / MEASURED_SAMPLE_RATE) for hz in band_hz)
    return float(power[:, lowest:highest].sum()) + 1e-12


def _pitches(frames: NDArray[np.floating], power: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return the pitch of each frame that has one, from how well it repeats itself."""
    lags = np.arange(
        MEASURED_SAMPLE_RATE // HIGHEST_PITCH_HZ, MEASURED_SAMPLE_RATE // LOWEST_PITCH_HZ + 1
    )
    products = np.fft.irfft(power, SPECTRUM_SAMPLES)[:, lags]
    energy = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
    before, after = energy[:, FRAME_SAMPLES - lags], energy[:, -1:] - energy[:, lags]
    repeats = products / (np.sqrt(before * after) + 1e-12)
    best = repeats.max(axis=1)
    pitched = best > CLEAR_REPEAT
    repeats, best = repeats[pitched], best[pitched]
    # The first peak nearly as high as the best: its first good lag, then the top of that peak.
    good = repeats >= NEARLY_BEST * best[:, None]
    first = good.argmax(axis=1)
    ends = np.where(~good & (np.arange(len(lags)) > first[:, None]), 1, 0)
    end = np.where(ends.any(axis=1), ends.argmax(axis=1), len(lags))
    inside = (np.arange(len(lags)) >= first[:, None]) & (np.arange(len(lags)) < end[:, None])
    top = np.where(inside, repeats, -np.inf).argmax(axis=1)
    pitches: NDArray[np.float64] = MEASURED_SAMPLE_RATE / lags[top]
    return pitches
