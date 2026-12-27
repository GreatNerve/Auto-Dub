"""Turns text into spoken sound."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from kokoro_onnx import Kokoro
from scipy.signal import butter, resample_poly, sosfilt

from autodub.audio.sound import SAMPLE_RATE, Samples, milliseconds_to_samples
from autodub.audio.tempo import change_tempo
from autodub.processor_model import open_processor_model
from autodub.speech.pronunciation import BRITISH, to_sounds
from autodub.speech.voices import VOICES, accent_of

SPEAKING_THREADS = 6
# The model cannot speak faster than this, so the finished speech is sped up instead.
FASTEST_NATURAL_SPEED = 2.0
SPEECH_LOUDNESS = 0.11
LOUDEST_SAMPLE = 0.95
# Quieter than this share of the usual loudness, speech has not begun yet or is over.
SILENT_SHARE = 0.06
KEPT_SILENCE_MS = 10
# The voices sound duller than film voices: 3 to 10 dB less above 1,000 Hz than the actors in a
# real episode. Without this they seem to be behind a curtain while the music is not.
MUFFLED_ABOVE_HZ = 1500
ADDED_CLARITY = 0.7
RUMBLE_BELOW_HZ = 80
_CLEAR_PART = butter(1, MUFFLED_ABOVE_HZ, "high", fs=SAMPLE_RATE, output="sos")
_WITHOUT_RUMBLE = butter(2, RUMBLE_BELOW_HZ, "high", fs=SAMPLE_RATE, output="sos")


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
        language = "en-gb" if accent_of(voice) == BRITISH else "en-us"
        sounds = to_sounds(text, lambda part: self._model.tokenizer.phonemize(part, language))
        model_speed = min(speed, FASTEST_NATURAL_SPEED)
        speech, rate = self._model.create(sounds, voice, model_speed, is_phonemes=True)
        resampled = resample_poly(speech, SAMPLE_RATE, rate).astype(np.float32)
        return change_tempo(finish_speech(resampled), speed / model_speed)


def finish_speech(speech: Samples) -> Samples:
    """Give a freshly spoken line a clear tone and usual loudness, without silence around it."""
    return _without_silent_ends(_even_loudness(_clear_tone(speech)))


def _clear_tone(speech: Samples) -> Samples:
    """Bring out the high tones, which make words clear."""
    clear = speech + ADDED_CLARITY * sosfilt(_CLEAR_PART, speech)
    without_rumble: Samples = sosfilt(_WITHOUT_RUMBLE, clear).astype(np.float32)
    return without_rumble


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
