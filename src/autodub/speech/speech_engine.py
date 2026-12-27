"""Turns text into spoken sound."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime
from kokoro_onnx import Kokoro
from scipy.signal import resample_poly

from autodub.audio.sound import SAMPLE_RATE, Samples

SPEAKING_THREADS = 5
FASTEST_NATURAL_SPEED = 2.0
SPEECH_LOUDNESS = 0.11
LOUDEST_SAMPLE = 0.95


class SpeechEngine(Protocol):
    """Anything that can speak a line of text."""

    def voices(self) -> list[str]:
        """Return the names of the available voices."""

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        """Return the text as mono sound, where speed 1.0 is normal."""


class KokoroSpeechEngine:
    """Speaks English with the Kokoro model."""

    def __init__(self, model_path: Path, voices_path: Path) -> None:
        """Load the model."""
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = SPEAKING_THREADS
        # Spinning threads would take processor time away from the audio process.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self._model = Kokoro.from_session(session, str(voices_path))

    def warm_up(self) -> None:
        """Speak once so that the first real line is not slow."""
        self.speak("Getting ready to speak.", self.voices()[0], 1.0)

    def voices(self) -> list[str]:
        """Return the American and British English voices."""
        return [name for name in self._model.get_voices() if name[0] in "ab"]

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        """Return the text as mono sound, where speed 1.0 is normal."""
        language = "en-gb" if voice.startswith("b") else "en-us"
        speech, rate = self._model.create(
            text, voice=voice, speed=min(speed, FASTEST_NATURAL_SPEED), lang=language
        )
        resampled = resample_poly(speech, SAMPLE_RATE, rate).astype(np.float32)
        return _even_loudness(resampled)


def _even_loudness(speech: Samples) -> Samples:
    """Bring every line to the same loudness."""
    loudness = float(np.sqrt(np.mean(speech**2))) if len(speech) else 0.0
    if loudness == 0:
        return speech
    louder: Samples = np.clip(
        speech * (SPEECH_LOUDNESS / loudness), -LOUDEST_SAMPLE, LOUDEST_SAMPLE
    )
    return louder
