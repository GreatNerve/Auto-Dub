"""Uses the real models, so these tests need the model files and are slower."""

import pytest

from autodub.model_store import ModelStore
from autodub.speech.speech_engine import KokoroSpeechEngine
from autodub.speech.voice_gender import CedGenderListener


@pytest.fixture(scope="module")
def engine() -> KokoroSpeechEngine:
    store = ModelStore()
    return KokoroSpeechEngine(store.path("speech_model"), store.path("speech_voices"))


@pytest.fixture(scope="module")
def listener() -> CedGenderListener:
    return CedGenderListener(ModelStore().path("sound_recogniser"))


@pytest.mark.parametrize("voice", ["af_heart", "bf_emma", "jf_alpha", "am_michael", "bm_george"])
def test_hears_women_and_men(
    engine: KokoroSpeechEngine, listener: CedGenderListener, voice: str
) -> None:
    speech = engine.speak("I never said that. You must have misheard me.", voice, 1.0)
    assert (listener.femininity(speech) > 0) == (voice[1] == "f")
