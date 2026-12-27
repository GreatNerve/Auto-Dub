"""Turns text into spoken sound."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from kokoro_onnx import Kokoro
from numpy.typing import NDArray
from scipy.signal import resample_poly

from autodub.audio.sound import SAMPLE_RATE, Samples, milliseconds_to_samples
from autodub.processor_model import open_processor_model
from autodub.speech.pronunciation import BRITISH, to_sounds
from autodub.speech.voices import MIXED_VOICES, VOICES, accent_of

SPEAKING_THREADS = 5
FASTEST_NATURAL_SPEED = 2.0
SPEECH_LOUDNESS = 0.11
LOUDEST_SAMPLE = 0.95
# Quieter than this share of the usual loudness, speech has not begun yet or is over.
SILENT_SHARE = 0.06
KEPT_SILENCE_MS = 10


class SpeechEngine(Protocol):
    """Anything that can speak a line of text."""

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        """Return the text as mono sound, where speed 1.0 is normal."""


class KokoroSpeechEngine:
    """Speaks English with the Kokoro model."""

    def __init__(self, model_path: Path, voices_path: Path) -> None:
        """Load the model."""
        session = open_processor_model(str(model_path), SPEAKING_THREADS)
        self._model = Kokoro.from_session(session, str(voices_path))

    def warm_up(self) -> None:
        """Speak once so that the first real line is not slow."""
        self.speak("Getting ready to speak.", VOICES[0], 1.0)

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        """Return the text as mono sound, where speed 1.0 is normal."""
        accent = accent_of(voice)
        language = "en-gb" if accent == BRITISH else "en-us"
        sounds = to_sounds(
            text, accent, lambda part: self._model.tokenizer.phonemize(part, language)
        )
        speech, rate = self._model.create(
            sounds, self._style(voice), min(speed, FASTEST_NATURAL_SPEED), is_phonemes=True
        )
        resampled = resample_poly(speech, SAMPLE_RATE, rate).astype(np.float32)
        return _without_silent_ends(_even_loudness(resampled))

    def _style(self, voice: str) -> NDArray[np.float32]:
        """Return what makes a voice sound the way it does, mixed from the model's voices."""
        parts = MIXED_VOICES.get(voice, {voice: 1.0})
        style: NDArray[np.float32] = np.sum(
            [self._model.get_voice_style(name) * share for name, share in parts.items()],
            axis=0,
            dtype=np.float32,
        )
        return style


def _without_silent_ends(speech: Samples) -> Samples:
    """Cut the silence before and after a line, as it would delay this line and the next."""
    loud = np.flatnonzero(np.abs(speech) > SPEECH_LOUDNESS * SILENT_SHARE)
    if not len(loud):
        return speech
    kept = milliseconds_to_samples(KEPT_SILENCE_MS)
    return speech[max(0, loud[0] - kept) : loud[-1] + kept]


def _even_loudness(speech: Samples) -> Samples:
    """Bring every line to the same loudness."""
    loudness = float(np.sqrt(np.mean(speech**2))) if len(speech) else 0.0
    if loudness == 0:
        return speech
    louder: Samples = np.clip(
        speech * (SPEECH_LOUDNESS / loudness), -LOUDEST_SAMPLE, LOUDEST_SAMPLE
    )
    return louder
