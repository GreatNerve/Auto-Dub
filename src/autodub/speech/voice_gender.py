"""Hears whether a woman or a man is speaking.

Pitch alone cannot tell: in anime, a sleepy girl speaks as low as a boy. A sound recognition
model has learned the difference from thousands of hours of real videos, also with music.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime
from kaldi_native_fbank import FbankOptions

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.speech.frequency_bands import measure_bands

FREQUENCY_BANDS = 64
WINDOW_MS = 32
HIGHEST_FREQUENCY = 8000
QUIETEST_POWER = 1e-10
LARGEST_DECIBEL_RANGE = 120
RECOGNITION_THREADS = 2
# The places of these sounds in the answer of the model.
MAN, WOMAN, CHILD = 1, 2, 3
LEAST_PROBABILITY = 1e-6
TYPICAL_LOUDNESS = 0.05
# Music makes voices sound more like a man, so the middle between both lies below zero.
MIDDLE_BETWEEN_WOMEN_AND_MEN = -2.0


class GenderListener(Protocol):
    """Anything that can hear whether a woman or a man speaks."""

    def femininity(self, voice: Samples) -> float:
        """Return how much mono sound at normal speed is like a woman (above 0) or a man."""


class CedGenderListener:
    """Listens with the CED sound recognition model."""

    def __init__(self, model_path: Path) -> None:
        """Load the model."""
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = RECOGNITION_THREADS
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )

    def warm_up(self) -> None:
        """Run once so that the first real line is not slow."""
        self.femininity(np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE).astype(np.float32))

    def femininity(self, voice: Samples) -> float:
        """Return how much mono sound at normal speed is like a woman (above 0) or a man."""
        options = FbankOptions()
        options.frame_opts.frame_length_ms = WINDOW_MS
        options.frame_opts.window_type = "hann"
        options.frame_opts.preemph_coeff = 0
        options.frame_opts.remove_dc_offset = False
        options.mel_opts.num_bins = FREQUENCY_BANDS
        options.mel_opts.low_freq = 0
        options.mel_opts.high_freq = HIGHEST_FREQUENCY
        options.use_log_fbank = False
        loudness = float(np.sqrt(np.mean(voice**2))) + QUIETEST_POWER
        power = measure_bands(voice * np.float32(TYPICAL_LOUDNESS / loudness), options)
        decibels = 10 * np.log10(np.maximum(power, QUIETEST_POWER))
        decibels = np.maximum(decibels, decibels.max() - LARGEST_DECIBEL_RANGE)
        heard = self._session.run(None, {"feats": decibels.T[None].astype(np.float32)})[0][0]
        # Children in anime are given a woman's voice, as Japanese actresses play them too.
        like_a_woman = np.log(heard[WOMAN] + heard[CHILD] + LEAST_PROBABILITY)
        like_a_man = np.log(heard[MAN] + LEAST_PROBABILITY)
        return float(like_a_woman - like_a_man) - MIDDLE_BETWEEN_WOMEN_AND_MEN
