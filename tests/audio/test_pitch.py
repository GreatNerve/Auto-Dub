import numpy as np
import pytest

from autodub.audio.pitch import estimate_pitch
from autodub.audio.sound import SAMPLE_RATE


def voice_like_sound(pitch_hz: float, seconds: float = 0.2) -> np.ndarray:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    harmonics = sum(np.sin(2 * np.pi * pitch_hz * n * time) / n for n in range(1, 9))
    return (0.1 * harmonics).astype(np.float32)


@pytest.mark.parametrize("pitch_hz", [95, 120, 180, 230, 320])
def test_finds_the_pitch_of_a_voice(pitch_hz: float) -> None:
    assert estimate_pitch(voice_like_sound(pitch_hz)) == pytest.approx(pitch_hz, rel=0.04)


def test_silence_has_no_pitch() -> None:
    assert estimate_pitch(np.zeros(9600, np.float32)) is None


def test_noise_has_no_pitch() -> None:
    noise = np.random.default_rng(0).normal(0, 0.1, 9600).astype(np.float32)
    assert estimate_pitch(noise) is None
