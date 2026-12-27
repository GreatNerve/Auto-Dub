"""Turns the sound of a voice into numbers that tell speakers apart."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np
import onnxruntime
from kaldi_native_fbank import FbankOptions
from numpy.typing import NDArray

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.speech.frequency_bands import measure_bands

FREQUENCY_BANDS = 80
RECOGNITION_THREADS = 2

# A direction in space. Two recordings of one person point in nearly the same direction.
Voiceprint: TypeAlias = NDArray[np.float32]


class VoiceprintMaker(Protocol):
    """Anything that can describe a voice."""

    def describe(self, voice: Samples) -> Voiceprint:
        """Return the voiceprint of mono sound at normal playback speed."""


def normalised(voiceprints: NDArray[np.floating]) -> NDArray[np.float32]:
    """Scale one voiceprint, or each row of several, to length one."""
    lengths = np.linalg.norm(voiceprints, axis=-1, keepdims=True)
    scaled: NDArray[np.float32] = (voiceprints / (lengths + 1e-9)).astype(np.float32)
    return scaled


class SpeakerModelVoiceprintMaker:
    """Describes voices with several speaker recognition models, which correct each other."""

    def __init__(self, *model_paths: Path) -> None:
        """Load the models."""
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = RECOGNITION_THREADS
        self._sessions = [
            onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            for path in model_paths
        ]

    def warm_up(self) -> None:
        """Run once so that the first real line is not slow."""
        self.describe(np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE).astype(np.float32))

    def describe(self, voice: Samples) -> Voiceprint:
        """Return the voiceprint of mono sound at normal playback speed."""
        options = FbankOptions()
        options.mel_opts.num_bins = FREQUENCY_BANDS
        bands = measure_bands(voice, options)
        # Removing the average hides the loudness and tone of the recording itself.
        bands -= bands.mean(axis=0)
        opinions = [session.run(None, {"x": bands[None]})[0][0] for session in self._sessions]
        return normalised(np.concatenate([normalised(opinion) for opinion in opinions]))
