from types import SimpleNamespace

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.settings import SpeechSettings, VoiceChoiceSettings
from autodub.speech import voice_director
from autodub.speech.pace import SpeechPace
from autodub.speech.voice_chooser import VoiceChooser
from autodub.speech.voice_director import VoiceDirector
from autodub.speech.voiceprint import Voiceprint
from autodub.subtitle_line import SubtitleLine

WOMAN_HZ, MAN_HZ = 330, 190


class FakeRecogniser:
    """Tells people apart by the constant level of their made-up sound."""

    def describe(self, voice: Samples) -> Voiceprint:
        person = np.zeros(10, np.float32)
        person[round(float(np.median(voice)) * 10)] = 1
        return person


class Clock:
    """Time that only passes when a line is played."""

    now = 1000.0


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_time = SimpleNamespace(
        time=lambda: Clock.now, monotonic=lambda: Clock.now, sleep=lambda _seconds: None
    )
    monkeypatch.setattr(voice_director, "time", fake_time)


class Scene:
    """Plays lines of made-up people to a director."""

    def __init__(self, **settings: bool) -> None:
        speech = SpeechSettings(male_voice="am_michael", female_voice="af_heart", **settings)
        self.chooser = VoiceChooser(VoiceChoiceSettings(), speech)
        self.director = VoiceDirector(FakeRecogniser(), self.chooser, SpeechPace(speech), speech)

    def line(self, person: int, pitch_hz: float, position: int = 0) -> str:
        """Let somebody speak for a second and return the English voice chosen."""
        Clock.now += 2
        now = Clock.now
        self.director.hear(now, np.full(SAMPLE_RATE, person / 10, np.float32))
        self.chooser.hear(now - 0.5, pitch_hz)
        voice = self.director.choose(SubtitleLine("Hello", now - 1, position))
        self.director.line_finished(now - 1, now, 1)
        return voice


def test_every_character_keeps_an_own_voice() -> None:
    scene = Scene()
    first = [scene.line(1, WOMAN_HZ), scene.line(2, WOMAN_HZ), scene.line(3, MAN_HZ)]
    assert len(set(first)) == 3
    assert [voice[1] for voice in first] == ["f", "f", "m"]
    assert [scene.line(3, MAN_HZ), scene.line(1, WOMAN_HZ), scene.line(2, WOMAN_HZ)] == [
        first[2],
        first[0],
        first[1],
    ]


def test_prepares_voices_only_while_there_are_two_to_choose_from() -> None:
    assert Scene().director.likely_voices() == []
    simple = Scene(voice_for_each_character=False)
    assert simple.director.likely_voices() == ["af_heart", "am_michael"]


def test_one_shout_does_not_turn_a_boy_into_a_girl() -> None:
    scene = Scene()
    scene.line(1, WOMAN_HZ)
    scene.line(1, MAN_HZ)
    scene.line(1, MAN_HZ)
    assert scene.line(1, MAN_HZ).startswith("am_")
    assert scene.line(1, WOMAN_HZ).startswith("am_")


def test_the_second_speaker_of_one_subtitle_gets_the_other_voice() -> None:
    scene = Scene()
    first, second = scene.line(1, WOMAN_HZ), scene.line(2, WOMAN_HZ)
    assert scene.line(2, WOMAN_HZ, position=0) == second
    assert scene.line(2, WOMAN_HZ, position=1) == first


def test_switched_off_only_men_and_women_differ() -> None:
    scene = Scene(voice_for_each_character=False)
    voices = [scene.line(1, WOMAN_HZ), scene.line(2, WOMAN_HZ), scene.line(3, MAN_HZ)]
    assert voices == ["af_heart", "af_heart", "am_michael"]


def test_can_start_over() -> None:
    scene = Scene()
    scene.line(1, WOMAN_HZ)
    scene.line(2, WOMAN_HZ)
    scene.director.forget_characters()
    assert scene.director.character_count == 0
    assert scene.line(2, WOMAN_HZ) == "af_heart"


@pytest.mark.parametrize("people", [15])
def test_many_extras_do_not_fill_the_memory(people: int) -> None:
    scene = Scene()
    for person in range(people):
        scene.line(person % 10, WOMAN_HZ)
    assert scene.director.character_count <= 12
