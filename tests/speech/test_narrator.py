import threading
import time

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.settings import SpeechSettings, VoiceChoiceSettings
from autodub.speech.narrator import Narrator, catch_up_factor
from autodub.speech.pace import SpeechPace
from autodub.speech.time_compression import compress_time
from autodub.speech.voice_chooser import VoiceChooser
from autodub.subtitle_line import SubtitleLine


class FakeEngine:
    """Speaks silence of a fixed length and remembers what it was given."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.spoken: list[str] = []

    def voices(self) -> list[str]:
        return ["him", "her"]

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        if voice == "her":
            self.spoken.append(text)
        return np.zeros(int(self.seconds * SAMPLE_RATE), np.float32)


def test_speaks_faster_only_when_behind() -> None:
    assert catch_up_factor(0, 1.25) == 1
    assert 1 < catch_up_factor(0.8, 1.25) < 1.25
    assert catch_up_factor(10, 1.25) == 1.25


def test_drops_the_oldest_waiting_lines() -> None:
    settings = SpeechSettings(male_voice="him", female_voice="her", longest_waiting_lines=2)
    engine, played = FakeEngine(seconds=1.4), threading.Event()
    chooser = VoiceChooser(VoiceChoiceSettings(), settings)
    narrator = Narrator(
        engine, chooser, SpeechPace(settings), settings, lambda _speech: played.set()
    )
    narrator.say(SubtitleLine("first", 0))
    assert played.wait(5)
    for line in ("old", "newer", "newest"):
        narrator.say(SubtitleLine(line, 0))
    time.sleep(1.5)
    narrator.close()
    assert engine.spoken[:2] == ["first", "newer"]
    assert narrator.dropped_lines == 1


@pytest.mark.parametrize("factor", [1.1, 1.25, 1.5])
def test_compression_shortens_speech_but_keeps_its_pitch(factor: float) -> None:
    moments = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 200 * moments)).astype(np.float32)
    shorter = compress_time(tone, factor)
    assert len(shorter) == pytest.approx(len(tone) / factor, rel=0.05)
    spectrum = np.abs(np.fft.rfft(shorter * np.hanning(len(shorter))))
    loudest_hz = np.argmax(spectrum) * SAMPLE_RATE / len(shorter)
    assert loudest_hz == pytest.approx(200, abs=4)
