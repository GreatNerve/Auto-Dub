import threading
import time

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.tempo import change_tempo
from autodub.settings import SpeechSettings
from autodub.speech.delivery import NEUTRAL, Delivery
from autodub.speech.narrator import Narrator, catch_up_factor, hurry_factor
from autodub.speech.pace import SpeechPace
from autodub.subtitle_line import SubtitleLine


class FakeEngine:
    """Speaks silence of a fixed length and remembers what it was given."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.spoken: list[str] = []

    def voices(self) -> list[str]:
        return ["him", "her"]

    def speak(self, text: str, voice: str, speed: float, delivery: Delivery = NEUTRAL) -> Samples:
        self.delivery = delivery
        if voice == "her":
            self.spoken.append(text)
        return np.zeros(int(self.seconds * SAMPLE_RATE), np.float32)


class FakeVoices:
    """Always lets the same voice speak."""

    def choose(self, _line: SubtitleLine) -> str:
        return "her"

    def delivery(self) -> Delivery:
        return Delivery(pitch_scale=1.05)


def test_speaks_faster_only_when_behind() -> None:
    assert catch_up_factor(0, 1.25) == 1
    assert 1 < catch_up_factor(0.8, 1.25) < 1.25
    assert catch_up_factor(10, 1.25) == 1.25


def test_hurries_the_rest_of_a_line_only_when_much_is_left() -> None:
    assert hurry_factor(0.2) == 1
    assert 1 < hurry_factor(0.45) < 1.35
    assert hurry_factor(3) == 1.35


def test_a_fast_line_is_not_sped_up_again_after_the_engine() -> None:
    settings = SpeechSettings(automatic_speed=False, manual_speed=2.6)
    played: list[Samples] = []
    narrator = Narrator(
        FakeEngine(seconds=1.0),
        FakeVoices(),
        SpeechPace(settings),
        settings,
        lambda speech, _overlap, _began_at: played.append(speech),
        lambda _factor: None,
    )
    narrator.say(SubtitleLine("quick", time.time()))
    time.sleep(0.3)
    narrator.close()
    assert [len(speech) for speech in played] == [SAMPLE_RATE]


def test_drops_the_oldest_waiting_lines() -> None:
    settings = SpeechSettings(male_voice="him", female_voice="her", longest_waiting_lines=2)
    engine, played = FakeEngine(seconds=1.4), threading.Event()
    narrator = Narrator(
        engine,
        FakeVoices(),
        SpeechPace(settings),
        settings,
        lambda _speech, _overlap, _began_at: played.set(),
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


@pytest.mark.parametrize("factor", [0.5, 0.75, 1.1, 1.25, 1.5])
def test_tempo_changes_the_length_but_not_the_pitch(factor: float) -> None:
    moments = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 200 * moments)).astype(np.float32)
    changed = change_tempo(tone, factor)
    assert len(changed) == pytest.approx(len(tone) / factor, rel=0.05)
    spectrum = np.abs(np.fft.rfft(changed * np.hanning(len(changed))))
    loudest_hz = np.argmax(spectrum) * SAMPLE_RATE / len(changed)
    assert loudest_hz == pytest.approx(200, abs=4)


def test_skips_a_line_that_is_far_too_late() -> None:
    settings = SpeechSettings(male_voice="him", female_voice="her", latest_start_seconds=2)
    engine, played = FakeEngine(seconds=0.1), threading.Event()
    narrator = Narrator(
        engine,
        FakeVoices(),
        SpeechPace(settings),
        settings,
        lambda _speech, _overlap, _began_at: played.set(),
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
    narrator = Narrator(
        engine,
        FakeVoices(),
        SpeechPace(settings),
        settings,
        lambda _speech, _overlap, _began_at: played.set(),
        hurried.append,
    )
    narrator.say(SubtitleLine("long line", time.time()))
    assert played.wait(5)
    time.sleep(0.1)
    narrator.say(SubtitleLine("next", time.time()))
    narrator.say(SubtitleLine("and another", time.time()))
    narrator.close()
    assert hurried == [1.35]


def test_only_different_people_speak_at_the_same_time() -> None:
    settings = SpeechSettings()
    speakers = iter(["her", "him", "him"])
    voices = FakeVoices()
    voices.choose = lambda _line: next(speakers)
    overlaps: list[float] = []
    narrator = Narrator(
        FakeEngine(seconds=0.6),
        voices,
        SpeechPace(settings),
        settings,
        lambda _speech, overlap, _began_at: overlaps.append(overlap),
        lambda _factor: None,
    )
    for text in ("one", "two", "three"):
        narrator.say(SubtitleLine(text, time.time()))
        time.sleep(0.25)
    time.sleep(1)
    narrator.close()
    assert overlaps == [0, pytest.approx(0.25, abs=0.05), 0]


@pytest.mark.parametrize("follow_acting", [True, False])
def test_a_line_is_acted_only_if_wanted(follow_acting: bool) -> None:
    settings = SpeechSettings(follow_acting=follow_acting)
    starts: list[float | None] = []
    played = threading.Event()
    engine = FakeEngine(seconds=0.1)
    narrator = Narrator(
        engine,
        FakeVoices(),
        SpeechPace(settings),
        settings,
        lambda _speech, _overlap, began_at: (starts.append(began_at), played.set()),
        lambda _factor: None,
    )
    line = SubtitleLine("hello", time.time())
    narrator.say(line)
    assert played.wait(5)
    narrator.close()
    assert starts == [line.appeared_at if follow_acting else None]
    assert engine.delivery == (Delivery(pitch_scale=1.05) if follow_acting else NEUTRAL)
