import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.model_store import ModelStore
from autodub.speech.delivery import Delivery
from autodub.speech.manner import measure_manner
from autodub.speech.speech_engine import (
    KokoroSpeechEngine,
    _clear_tone,
    _without_silent_ends,
)

LINE = "I didn't think you'd be this excited to come, Michinoku."


@pytest.fixture(scope="module")
def engine() -> KokoroSpeechEngine:
    store = ModelStore()
    return KokoroSpeechEngine(store.path("speech_model"), store.path("speech_voices"))


@pytest.mark.parametrize("voice", ["af_heart", "bm_george"])
def test_speaks_as_fast_as_asked(engine: KokoroSpeechEngine, voice: str) -> None:
    normal, double, fastest = (len(engine.speak(LINE, voice, speed)) for speed in (1.0, 2.0, 2.6))
    assert 2 < normal / SAMPLE_RATE < 5
    assert 0.4 < double / normal < 0.7
    assert 0.65 < fastest / double < 0.85


def test_the_model_never_speaks_so_fast_that_words_get_lost(
    engine: KokoroSpeechEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def create(sounds: str, voice: str, speed: float, is_phonemes: bool) -> tuple[Samples, int]:
        asked.append(speed)
        return np.zeros(SAMPLE_RATE, np.float32), SAMPLE_RATE

    monkeypatch.setattr(engine._model, "create", create)
    for speed in (1.05, 2.1):
        engine.speak(LINE, "af_heart", speed)
    assert asked == [1.05, 1.4]


def test_a_delivery_raises_the_voice_for_that_line_only(engine: KokoroSpeechEngine) -> None:
    plain = measure_manner(engine.speak(LINE, "af_heart", 1.0))
    raised = measure_manner(engine.speak(LINE, "af_heart", 1.0, Delivery(pitch_scale=1.1)))
    after = measure_manner(engine.speak(LINE, "af_heart", 1.0))
    assert raised.pitch_hz / plain.pitch_hz == pytest.approx(1.1, abs=0.04)
    assert after.pitch_hz == pytest.approx(plain.pitch_hz, rel=0.02)


def test_survives_a_line_without_words(engine: KokoroSpeechEngine) -> None:
    engine.speak("...", "af_heart", 2.0)


def test_cuts_silence_around_a_line_but_not_inside() -> None:
    silence = np.zeros(SAMPLE_RATE // 5, np.float32)
    word = np.full(SAMPLE_RATE // 10, 0.1, np.float32)
    line = _without_silent_ends(np.concatenate([silence, word, silence, word, silence]))
    assert 0.4 <= len(line) / SAMPLE_RATE < 0.47
    assert len(_without_silent_ends(silence)) == len(silence)


def test_a_line_begins_and_ends_softly() -> None:
    silence = np.zeros(SAMPLE_RATE // 5, np.float32)
    hiss = np.full(SAMPLE_RATE // 5, 0.004, np.float32)
    word = np.full(SAMPLE_RATE // 10, 0.1, np.float32)
    line = _without_silent_ends(np.concatenate([silence, hiss, word, hiss, silence]))
    # The quiet end of the last sound is kept, but fades away.
    assert line[0] == line[-1] == 0
    assert np.abs(np.diff(line[-2000:])).max() < 0.001
    assert (line == word[0]).sum() == len(word)


def level_after_clear_tone(hertz: float) -> float:
    tone = np.sin(2 * np.pi * hertz * np.arange(SAMPLE_RATE) / SAMPLE_RATE).astype(np.float32)
    return float(np.abs(_clear_tone(tone)[SAMPLE_RATE // 2 :]).max())


def test_high_tones_become_clearer_without_becoming_sharp() -> None:
    assert level_after_clear_tone(300) == pytest.approx(1, abs=0.1)
    assert 1.4 < level_after_clear_tone(4000) < 1.9
    assert level_after_clear_tone(30) < 0.3
