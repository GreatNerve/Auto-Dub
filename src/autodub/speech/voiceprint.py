"""Turns the sound of a voice into numbers that tell speakers apart."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np
import onnxruntime
from kaldi_native_fbank import FbankOptions, OnlineFbank
from numpy.typing import NDArray
from scipy.signal import resample_poly

from autodub.audio.sound import SAMPLE_RATE, Samples

MODEL_SAMPLE_RATE = 16_000
FREQUENCY_BANDS = 80
RECOGNITION_THREADS = 2

# A direction in space. Two recordings of one person point in nearly the same direction.
Voiceprint: TypeAlias = NDArray[np.float32]


class VoiceprintMaker(Protocol):
    """Anything that can describe a voice."""

    def describe(self, voice: Samples) -> Voiceprint:
        """Return the voiceprint of mono sound at normal playback speed."""


def similarity(first: Voiceprint, second: Voiceprint) -> float:
    """Return how alike two voices are. 1 means the same, around 0 means unrelated."""
    return float(first @ second)


def normalised(voiceprint: Voiceprint) -> Voiceprint:
    """Scale a voiceprint to length one."""
    scaled: Voiceprint = (voiceprint / (np.linalg.norm(voiceprint) + 1e-9)).astype(np.float32)
    return scaled


class CampPlusVoiceprintMaker:
    """Describes voices with the CAM++ speaker recognition model."""

    def __init__(self, model_path: Path) -> None:
        """Load the model."""
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = RECOGNITION_THREADS
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )

    def warm_up(self) -> None:
        """Run once so that the first real line is not slow."""
        self.describe(np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE).astype(np.float32))

    def describe(self, voice: Samples) -> Voiceprint:
        """Return the voiceprint of mono sound at normal playback speed."""
        bands = _frequency_bands(resample_poly(voice, MODEL_SAMPLE_RATE, SAMPLE_RATE))
        # Removing the average hides the loudness and tone of the recording itself.
        bands -= bands.mean(axis=0)
        output = self._session.run(None, {"x": bands[None]})[0]
        return normalised(np.asarray(output)[0])


def _frequency_bands(sound: NDArray[np.floating]) -> NDArray[np.float32]:
    options = FbankOptions()
    options.frame_opts.samp_freq = MODEL_SAMPLE_RATE
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    options.mel_opts.num_bins = FREQUENCY_BANDS
    analysis = OnlineFbank(options)
    analysis.accept_waveform(MODEL_SAMPLE_RATE, sound.astype(np.float32).tolist())
    analysis.input_finished()
    return np.stack([analysis.get_frame(index) for index in range(analysis.num_frames_ready)])
