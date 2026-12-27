"""Uses the real model, so these tests need the model files."""

import pytest

from autodub.audio.sound import SAMPLE_RATE
from autodub.model_store import ModelStore
from autodub.speech.piper_speech_engine import PiperSpeechEngine

LINE = "I didn't think you'd be this excited to come, Michinoku."


@pytest.fixture(scope="module")
def engine() -> PiperSpeechEngine:
    store = ModelStore()
    return PiperSpeechEngine(
        store.path("indian_speech_model"), store.path("indian_speech_description")
    )


@pytest.mark.parametrize("voice", ["hf_asha", "hm_dev"])
def test_speaks_as_fast_as_asked(engine: PiperSpeechEngine, voice: str) -> None:
    normal, double = (len(engine.speak(LINE, voice, speed)) for speed in (1.0, 2.0))
    assert 2 < normal / SAMPLE_RATE < 5
    assert 0.4 < double / normal < 0.7


def test_survives_a_line_without_words(engine: PiperSpeechEngine) -> None:
    engine.speak("...", "hf_asha", 2.0)
