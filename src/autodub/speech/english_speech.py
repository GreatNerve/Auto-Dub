"""Speaks English in every accent."""

from __future__ import annotations

from autodub.audio.sound import Samples
from autodub.model_store import ModelStore
from autodub.speech.piper_speech_engine import PiperSpeechEngine
from autodub.speech.speech_engine import KokoroSpeechEngine
from autodub.speech.voices import AMERICAN_VOICES, INDIAN_SPEAKERS

FIRST_WORDS = "Getting ready to speak."


class EnglishSpeechEngine:
    """Lets the model that knows a voice speak each line."""

    def __init__(self, store: ModelStore) -> None:
        """Load the models."""
        self._indian = PiperSpeechEngine(
            store.path("indian_speech_model"), store.path("indian_speech_description")
        )
        self._others = KokoroSpeechEngine(store.path("speech_model"), store.path("speech_voices"))

    def warm_up(self) -> None:
        """Speak once with each model so that the first real line is not slow."""
        for voice in (next(iter(INDIAN_SPEAKERS)), AMERICAN_VOICES[0]):
            self.speak(FIRST_WORDS, voice, 1.0)

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        """Return the text as mono sound, where speed 1.0 is normal."""
        engine = self._indian if voice in INDIAN_SPEAKERS else self._others
        return engine.speak(text, voice, speed)
