import numpy as np
import pytest

from autodub.audio.loudness import (
    HIGHEST_PEAK,
    LOUDEST_SPEECH,
    PAUSES_DB,
    VoiceLoudness,
    loudness,
)
from autodub.audio.sound import SAMPLE_RATE


def noise(level: float) -> np.ndarray:
    return np.random.default_rng(0).normal(0, level, 9600).astype(np.float32)


@pytest.mark.parametrize("original_level", [0.02, 0.03, 0.1])
def test_speech_becomes_as_loud_as_the_original_voice(original_level: float) -> None:
    voices = VoiceLoudness()
    for _ in range(5):
        voices.hear(noise(original_level), 0.0)
    assert loudness(voices.match(noise(0.11))) == pytest.approx(original_level, rel=0.05)


def test_pauses_between_words_do_not_make_speech_quieter() -> None:
    voices = VoiceLoudness()
    voices.hear(noise(0.05), 0.0)
    for _ in range(20):
        voices.hear(noise(0.0005), 0.0)
    assert loudness(voices.match(noise(0.11))) == pytest.approx(0.05, rel=0.05)


def test_shouting_does_not_make_speech_painfully_loud() -> None:
    voices = VoiceLoudness()
    voices.hear(noise(0.5), 0.0)
    assert loudness(voices.match(noise(0.11))) == pytest.approx(LOUDEST_SPEECH, rel=0.05)


def after_usual_lines(usual: float = 0.04, count: int = 5) -> VoiceLoudness:
    """Return a follower that has heard lines of one loudness, one each second."""
    voices = VoiceLoudness()
    for second in range(count):
        voices.hear(noise(usual), second + 0.2)
        voices.match(noise(0.11), line_began_at=float(second))
    return voices


USUAL = 0.04 * 10 ** (-PAUSES_DB / 20)


def line_level(voices: VoiceLoudness, original: float, began_at: float = 10.0) -> float:
    voices.hear(noise(original), began_at + 0.2)
    return loudness(voices.match(noise(0.11), line_began_at=began_at))


@pytest.mark.parametrize(
    ("original", "lowest", "highest"), [(0.047, 0.036, 0.040), (0.034, 0.028, 0.031)]
)
def test_a_line_follows_how_loud_it_was_spoken(
    original: float, lowest: float, highest: float
) -> None:
    assert lowest < line_level(after_usual_lines(), original) < highest


def test_a_usual_line_stays_at_the_loudness_of_the_scene() -> None:
    assert line_level(after_usual_lines(), 0.04) == pytest.approx(USUAL, rel=0.03)


@pytest.mark.parametrize(("original", "decibels"), [(0.3, 2), (0.005, -2)])
def test_a_line_never_leaves_the_scene_far(original: float, decibels: float) -> None:
    level = line_level(after_usual_lines(), original)
    assert level == pytest.approx(USUAL * 10 ** (decibels / 20), rel=0.05)


def test_the_first_lines_are_spoken_at_the_loudness_of_the_scene() -> None:
    voices = after_usual_lines(count=1)
    # The scene is now halfway between both lines, and nothing is added for this one.
    assert line_level(voices, 0.06) == pytest.approx(0.05, rel=0.05)


def test_sound_from_before_a_line_does_not_count_for_it() -> None:
    voices = after_usual_lines()
    voices.hear(noise(0.3), 8.0)
    assert loudness(voices.match(noise(0.11), line_began_at=10.0)) == pytest.approx(USUAL, rel=0.05)


def test_the_loudness_of_a_line_does_not_depend_on_the_length_of_the_steps() -> None:
    whole, pieces = after_usual_lines(), after_usual_lines()
    sound = noise(0.06)
    whole.hear(sound, 10.2)
    pieces.hear(sound[:4800], 10.1)
    pieces.hear(sound[4800:], 10.2)
    speech = noise(0.11)
    assert loudness(pieces.match(speech, 10.0)) == pytest.approx(
        loudness(whole.match(speech, 10.0)), rel=0.01
    )


def test_a_loud_line_is_never_clipped() -> None:
    voices = after_usual_lines(usual=0.12)
    peaky = noise(0.02)
    peaky[100] = 0.5
    voices.hear(noise(0.3), 10.2)
    assert np.abs(voices.match(peaky, line_began_at=10.0)).max() <= HIGHEST_PEAK + 1e-6


def test_forgetting_starts_afresh() -> None:
    voices = after_usual_lines(usual=0.1)
    voices.forget()
    assert loudness(voices.match(noise(0.11), line_began_at=float(SAMPLE_RATE))) == pytest.approx(
        0.04, rel=0.05
    )
