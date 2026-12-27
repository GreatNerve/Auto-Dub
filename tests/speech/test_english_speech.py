"""Uses the real models, so these tests need the model files."""

import pytest

from autodub.audio.sound import SAMPLE_RATE
from autodub.model_store import ModelStore
from autodub.speech.english_speech import EnglishSpeechEngine

LINE = "I didn't think you'd be this excited to come, Michinoku."


@pytest.fixture(scope="module")
def engine() -> EnglishSpeechEngine:
    return EnglishSpeechEngine(ModelStore())


@pytest.mark.parametrize("voice", ["hf_asha", "hm_dev", "af_heart"])
def test_speaks_as_fast_as_asked(engine: EnglishSpeechEngine, voice: str) -> None:
    normal, double, fastest = (len(engine.speak(LINE, voice, speed)) for speed in (1.0, 2.0, 2.6))
    assert 2 < normal / SAMPLE_RATE < 5
    assert 0.4 < double / normal < 0.7
    # The Indian voices never say a line twice in exactly the same way.
    assert 0.65 < fastest / double < 0.92


def test_survives_a_line_without_words(engine: EnglishSpeechEngine) -> None:
    engine.speak("...", "hf_asha", 2.0)
