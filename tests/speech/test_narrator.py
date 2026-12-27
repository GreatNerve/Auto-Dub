import threading
import time

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.time_compression import compress_time
from autodub.settings import SpeechSettings, VoiceChoiceSettings
from autodub.speech.narrator import Narrator, catch_up_factor, hurry_factor
from autodub.speech.pace import SpeechPace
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


def test_hurries_the_rest_of_a_line_only_when_much_is_left() -> None:
    assert hurry_factor(0.2) == 1
    assert 1 < hurry_factor(0.7) < 1.6
    assert hurry_factor(3) == 1.6


def test_drops_the_oldest_waiting_lines() -> None:
    settings = SpeechSettings(male_voice="him", female_voice="her", longest_waiting_lines=2)
    engine, played = FakeEngine(seconds=1.4), threading.Event()
    chooser = VoiceChooser(VoiceChoiceSettings(), settings)
    narrator = Narrator(
        engine,
        chooser,
        SpeechPace(settings),
        settings,
        lambda _speech: played.set(),
        lambda _factor: None,
    )
    narrator.say(SubtitleLine("first", time.time()))
    assert played.wait(5)
    for line in ("old", "newer", "newest"):
        narrator.say(SubtitleLine(line, time.time()))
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


def test_skips_a_line_that_is_far_too_late() -> None:
    settings = SpeechSettings(male_voice="him", female_voice="her", latest_start_seconds=2)
    engine, played = FakeEngine(seconds=0.1), threading.Event()
    chooser = VoiceChooser(VoiceChoiceSettings(), settings)
    narrator = Narrator(
        engine,
        chooser,
        SpeechPace(settings),
        settings,
        lambda _speech: played.set(),
        lambda _factor: None,
    )
    narrator.say(SubtitleLine("long ago", time.time() - 10))
    narrator.say(SubtitleLine("now", time.time()))
    assert played.wait(5)
    narrator.close()
    assert engine.spoken == ["now"]
    assert narrator.dropped_lines == 1


def test_a_new_line_hurries_the_last_one_only_once() -> None:
    settings = SpeechSettings(male_voice="him", female_voice="her")
    engine, played = FakeEngine(seconds=3), threading.Event()
    hurried: list[float] = []
    chooser = VoiceChooser(VoiceChoiceSettings(), settings)
    narrator = Narrator(
        engine,
        chooser,
        SpeechPace(settings),
        settings,
        lambda _speech: played.set(),
        hurried.append,
    )
    narrator.say(SubtitleLine("long line", time.time()))
    assert played.wait(5)
    time.sleep(0.1)
    narrator.say(SubtitleLine("next", time.time()))
    narrator.say(SubtitleLine("and another", time.time()))
    narrator.close()
    assert hurried == [1.6]
