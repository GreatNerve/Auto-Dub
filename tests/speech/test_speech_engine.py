import numpy as np

from autodub.audio.sound import SAMPLE_RATE
from autodub.speech.speech_engine import _without_silent_ends


def test_cuts_silence_around_a_line_but_not_inside() -> None:
    silence = np.zeros(SAMPLE_RATE // 5, np.float32)
    word = np.full(SAMPLE_RATE // 10, 0.1, np.float32)
    line = _without_silent_ends(np.concatenate([silence, word, silence, word, silence]))
    assert 0.4 <= len(line) / SAMPLE_RATE < 0.43
    assert len(_without_silent_ends(silence)) == len(silence)
