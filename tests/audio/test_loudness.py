import numpy as np
import pytest

from autodub.audio.loudness import LOUDEST_SPEECH, VoiceLoudness, loudness


def noise(level: float) -> np.ndarray:
    return np.random.default_rng(0).normal(0, level, 9600).astype(np.float32)


@pytest.mark.parametrize("original_level", [0.02, 0.03, 0.1])
def test_speech_becomes_as_loud_as_the_original_voice(original_level: float) -> None:
    voices = VoiceLoudness()
    for _ in range(5):
        voices.hear(noise(original_level))
    assert loudness(voices.match(noise(0.11))) == pytest.approx(original_level, rel=0.05)


def test_pauses_between_words_do_not_make_speech_quieter() -> None:
    voices = VoiceLoudness()
    voices.hear(noise(0.05))
    for _ in range(20):
        voices.hear(noise(0.0005))
    assert loudness(voices.match(noise(0.11))) == pytest.approx(0.05, rel=0.05)


def test_shouting_does_not_make_speech_painfully_loud() -> None:
    voices = VoiceLoudness()
    voices.hear(noise(0.5))
    assert loudness(voices.match(noise(0.11))) == pytest.approx(LOUDEST_SPEECH, rel=0.05)
