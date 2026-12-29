import numpy as np
import pytest

from autodub.audio.sound import milliseconds_to_samples
from autodub.audio.voice_gate import VoiceGate
from autodub.settings import VoiceRemovalSettings

STEP = milliseconds_to_samples(100)
AHEAD = milliseconds_to_samples(103)
SETTINGS = VoiceRemovalSettings()


def stereo(length: int, level: float) -> np.ndarray:
    return np.full((length, 2), level, np.float32)


def levels_over(voice: np.ndarray, original_level: float = 0.1) -> np.ndarray:
    """Return the gate's levels for a whole voice estimate, taken in live steps."""
    gate = VoiceGate(SETTINGS)
    padded = np.concatenate([voice, stereo(STEP + AHEAD, 0)])
    original = stereo(len(padded), original_level)
    return np.concatenate(
        [
            gate.levels(original[at : at + STEP + AHEAD], padded[at : at + STEP + AHEAD], STEP)
            for at in range(0, len(voice), STEP)
        ]
    )


def speech(*spans_ms: tuple[int, int], length_ms: int = 2000, level: float = 0.05) -> np.ndarray:
    voice = stereo(milliseconds_to_samples(length_ms), 0)
    for start, end in spans_ms:
        voice[milliseconds_to_samples(start) : milliseconds_to_samples(end)] = level
    return voice


def at(levels: np.ndarray, start_ms: int, end_ms: int) -> np.ndarray:
    return levels[milliseconds_to_samples(start_ms) : milliseconds_to_samples(end_ms)]


def test_without_a_voice_nothing_is_taken_out() -> None:
    assert not levels_over(speech()).any()


def test_a_voice_is_taken_out_completely() -> None:
    assert at(levels_over(speech((500, 1000))), 500, 1000) == pytest.approx(1)


@pytest.mark.parametrize("start_ms", [500, 505, 590, 600, 601])
def test_the_start_of_a_word_is_not_let_through(start_ms: int) -> None:
    levels = levels_over(speech((start_ms, 1000)))
    assert at(levels, start_ms - 30, start_ms + 100) == pytest.approx(1)


def test_long_before_and_after_a_word_the_sound_is_untouched() -> None:
    levels = levels_over(speech((800, 1000)))
    assert not at(levels, 0, 600).any()
    assert not at(levels, 1000 + SETTINGS.voice_hold_ms + 200, 2000).any()


def test_a_short_pause_between_words_stays_closed_to_the_voice() -> None:
    levels = levels_over(speech((500, 700), (700 + SETTINGS.voice_hold_ms - 20, 1200)))
    assert at(levels, 500, 1200) == pytest.approx(1)


def test_it_fades_instead_of_switching() -> None:
    levels = levels_over(speech((500, 700)))
    assert np.abs(np.diff(levels)).max() <= 1 / milliseconds_to_samples(9)


def test_a_trace_of_music_in_the_voice_estimate_does_not_count() -> None:
    leak = speech((500, 1500), level=0.003)
    assert not levels_over(leak, original_level=0.3).any()


def test_a_quiet_voice_in_a_quiet_scene_counts() -> None:
    quiet = speech((500, 1500), level=0.004)
    assert at(levels_over(quiet, original_level=0.006), 500, 1500) == pytest.approx(1)
