import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples, milliseconds_to_samples
from autodub.audio.tempo import change_tempo


def voice_like(seconds: float) -> Samples:
    """A buzz of steady loudness with many overtones."""
    moments = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tones = [np.sin(2 * np.pi * 180 * n * moments) / n for n in range(1, 12)]
    return (0.15 * np.sum(tones, axis=0)).astype(np.float32)


@pytest.mark.parametrize("factor", [0.5, 1.2, 1.6])
def test_continues_exactly_from_the_sound_before(factor: float) -> None:
    speech = voice_like(0.5)
    beginning = milliseconds_to_samples(10)
    assert change_tempo(speech, factor)[:beginning] == pytest.approx(speech[:beginning])


@pytest.mark.parametrize("factor", [0.5, 1.2, 1.6])
@pytest.mark.parametrize("seconds", [0.3, 0.317, 0.5])
def test_keeps_the_very_end(factor: float, seconds: float) -> None:
    speech = voice_like(seconds)
    ending = milliseconds_to_samples(10)
    assert change_tempo(speech, factor)[-ending:] == pytest.approx(speech[-ending:])


@pytest.mark.parametrize("factor", [0.5, 1.2, 1.6])
def test_leaves_no_holes(factor: float) -> None:
    changed = change_tempo(voice_like(0.5), factor)
    block = milliseconds_to_samples(10)
    blocks = changed[: len(changed) // block * block].reshape(-1, block)
    levels = np.sqrt((blocks**2).mean(axis=1))
    assert levels.min() > 0.7 * levels.max()
