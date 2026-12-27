"""Uses the real models, so these tests need the model files and are slower."""

import pytest

from autodub.model_store import ModelStore
from autodub.speech.english_speech import EnglishSpeechEngine
from autodub.speech.voice_gender import CedGenderListener
from autodub.speech.voices import INDIAN_SPEAKERS


@pytest.fixture(scope="module")
def engine() -> EnglishSpeechEngine:
    return EnglishSpeechEngine(ModelStore())


@pytest.fixture(scope="module")
def listener() -> CedGenderListener:
    return CedGenderListener(ModelStore().path("sound_recogniser"))


@pytest.mark.parametrize(
    "voice", [*INDIAN_SPEAKERS, "bf_emma", "jf_alpha", "am_michael", "bm_george"]
)
def test_hears_women_and_men(
    engine: EnglishSpeechEngine, listener: CedGenderListener, voice: str
) -> None:
    speech = engine.speak("I never said that. You must have misheard me.", voice, 1.0)
    assert (listener.femininity(speech) > 0) == (voice[1] == "f")
