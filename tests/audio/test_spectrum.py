import numpy as np
import pytest

from autodub.audio.spectrum import FREQUENCIES, frequencies_to_sound, sound_to_frequencies


def two_tones(length: int) -> np.ndarray:
    moments = np.arange(length) / 44_100
    tones = [0.3 * np.sin(2 * np.pi * hertz * moments) for hertz in (220, 3000)]
    return np.array(tones, np.float32)


def test_sound_survives_the_way_there_and_back() -> None:
    sound = two_tones(44_100)
    frequencies = sound_to_frequencies(sound)
    assert frequencies.shape == (4, FREQUENCIES, 44)
    rebuilt = frequencies_to_sound(frequencies, 10_000, 30_000)
    assert rebuilt == pytest.approx(sound[:, 10_000:30_000], abs=1e-4)


def test_any_part_is_the_same_as_that_part_of_the_whole() -> None:
    frequencies = sound_to_frequencies(two_tones(44_100))
    whole = frequencies_to_sound(frequencies, 0, 44_100)
    part = frequencies_to_sound(frequencies, 12_345, 23_456)
    assert part == pytest.approx(whole[:, 12_345:23_456], abs=1e-6)
