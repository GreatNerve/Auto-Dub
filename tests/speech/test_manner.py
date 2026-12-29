import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE
from autodub.speech.manner import measure_manner


def voiced(hertz: float, level: float = 0.05, seconds: float = 0.5) -> np.ndarray:
    moments = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    harmonics = sum(np.sin(2 * np.pi * hertz * n * moments) / n for n in range(1, 6))
    return (level * harmonics).astype(np.float32)


@pytest.mark.parametrize("hertz", [90, 150, 260, 420])
def test_finds_the_pitch_of_a_voice(hertz: float) -> None:
    spoken = measure_manner(voiced(hertz))
    assert spoken.pitch_hz == pytest.approx(hertz, rel=0.03)


def test_noise_has_no_pitch_and_is_bright() -> None:
    noise = np.random.default_rng(0).normal(0, 0.05, SAMPLE_RATE // 2).astype(np.float32)
    spoken = measure_manner(noise)
    assert spoken.pitch_hz is None
    assert spoken.brightness_db > measure_manner(voiced(150)).brightness_db + 10


def test_measures_loudness_without_pauses() -> None:
    pause = np.zeros(SAMPLE_RATE // 2, np.float32)
    with_pause = measure_manner(np.concatenate([voiced(150), pause]))
    assert with_pause.level_db == pytest.approx(measure_manner(voiced(150)).level_db, abs=0.5)
    louder = measure_manner(voiced(150, level=0.1))
    assert louder.level_db - with_pause.level_db == pytest.approx(6, abs=0.5)


def test_silence_cannot_be_measured() -> None:
    assert measure_manner(np.zeros(SAMPLE_RATE, np.float32)) is None
    assert measure_manner(np.zeros(100, np.float32)) is None
