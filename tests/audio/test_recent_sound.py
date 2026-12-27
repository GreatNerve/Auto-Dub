import numpy as np
import pytest

from autodub.audio.recent_sound import RecentSound
from autodub.audio.sound import SAMPLE_RATE


def test_finds_the_sound_of_a_moment() -> None:
    recent = RecentSound()
    for tenth in range(20):
        recent.add(100 + (tenth + 1) / 10, np.full(SAMPLE_RATE // 10, tenth, np.float32))
    moment = recent.between(100.5, 100.8)
    assert len(moment) == pytest.approx(0.3 * SAMPLE_RATE, abs=3)
    assert set(np.unique(moment[10:-10])) == {5, 6, 7}


def test_returns_nothing_for_an_unknown_moment() -> None:
    recent = RecentSound()
    recent.add(100, np.zeros(4800, np.float32))
    assert len(recent.between(50, 60)) == 0
