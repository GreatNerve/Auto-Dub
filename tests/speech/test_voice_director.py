from types import SimpleNamespace

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.settings import SpeechSettings
from autodub.speech import voice_director
from autodub.speech.delivery import NEUTRAL, State, delivery_of
from autodub.speech.manner import Manner
from autodub.speech.pace import SpeechPace
from autodub.speech.voice_director import VoiceDirector
from autodub.speech.voiceprint import Voiceprint
from autodub.subtitle_line import SubtitleLine

WOMAN, MAN = 4.0, -4.0


class FakeRecogniser:
    """Tells people apart by the constant level of their made-up sound."""

    def describe(self, voice: Samples) -> Voiceprint:
        person = np.zeros(10, np.float32)
        person[round(float(np.median(voice)) * 10)] = 1
        return person


class FakeListener:
    """Hears whatever femininity the test wants."""

    heard = 0.0

    def femininity(self, _voice: Samples) -> float:
        return self.heard


class Clock:
    """Time that only passes when a line is played or somebody waits."""

    now = 1000.0

    @classmethod
    def wait(cls, seconds: float) -> None:
        cls.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_time = SimpleNamespace(
        time=lambda: Clock.now, monotonic=lambda: Clock.now, sleep=Clock.wait
    )
    monkeypatch.setattr(voice_director, "time", fake_time)


class Scene:
    """Plays lines of made-up people to a director."""

    def __init__(self, **settings: bool) -> None:
        speech = SpeechSettings(
            accent="American", male_voice="am_michael", female_voice="af_heart", **settings
        )
        self.listener = FakeListener()
        self.director = VoiceDirector(FakeRecogniser(), self.listener, SpeechPace(speech), speech)

    def line(self, person: int, femininity: float, position: int = 0) -> str:
        """Let somebody speak for a second and return the English voice chosen."""
        Clock.now += 2
        now = Clock.now
        self.director.hear(now, np.full(SAMPLE_RATE, person / 10, np.float32))
        self.listener.heard = femininity
        appeared_at = now - 1 + voice_director.SOUND_AHEAD_SECONDS
        voice = self.director.choose(SubtitleLine("Hello", appeared_at, position))
        self.director.line_finished(appeared_at, appeared_at + 1, 1)
        return voice


def test_every_character_keeps_an_own_voice() -> None:
    scene = Scene()
    first = [scene.line(1, WOMAN), scene.line(2, WOMAN), scene.line(3, MAN)]
    assert len(set(first)) == 3
    assert [voice[1] for voice in first] == ["f", "f", "m"]
    assert [scene.line(3, MAN), scene.line(1, WOMAN), scene.line(2, WOMAN)] == [
        first[2],
        first[0],
        first[1],
    ]


@pytest.mark.parametrize("own_voices", [True, False])
def test_women_and_men_always_get_different_voices(own_voices: bool) -> None:
    scene = Scene(voice_for_each_character=own_voices)
    voices = [scene.line(1, WOMAN), scene.line(2, MAN), scene.line(1, WOMAN), scene.line(2, MAN)]
    assert [voice[1] for voice in voices] == ["f", "m", "f", "m"]


def test_an_unclear_line_follows_what_is_known_about_the_character() -> None:
    scene = Scene(voice_for_each_character=False)
    for _ in range(3):
        scene.line(1, MAN)
        scene.line(2, WOMAN)
    assert scene.line(1, 0.5) == "am_michael"
    assert scene.line(2, -0.5) == "af_heart"


def test_a_silent_start_keeps_the_last_speaker() -> None:
    scene = Scene(voice_for_each_character=False)
    scene.line(1, MAN)
    scene.line(0, WOMAN)
    assert scene.line(0, WOMAN) == "am_michael"


def test_the_second_speaker_of_one_subtitle_gets_the_other_voice() -> None:
    scene = Scene()
    first, second = scene.line(1, WOMAN), scene.line(2, WOMAN)
    assert scene.line(2, WOMAN, position=0) == second
    assert scene.line(2, WOMAN, position=1) == first


def test_switched_off_only_men_and_women_differ() -> None:
    scene = Scene(voice_for_each_character=False)
    voices = [scene.line(1, WOMAN), scene.line(2, WOMAN), scene.line(3, MAN)]
    assert voices == ["af_heart", "af_heart", "am_michael"]


@pytest.mark.parametrize("handled_late_by", [0.0, 1.0])
def test_a_short_line_is_not_judged_by_the_next_speaker(
    monkeypatch: pytest.MonkeyPatch, handled_late_by: float
) -> None:
    scene = Scene(voice_for_each_character=False)
    monkeypatch.setattr(
        scene.listener, "femininity", lambda voice: MAN if np.median(voice) < 0.15 else WOMAN
    )
    Clock.now += 10
    man_ends = Clock.now
    scene.director.hear(man_ends, np.full(int(0.7 * SAMPLE_RATE), 0.1, np.float32))
    scene.director.hear(man_ends + 1, np.full(SAMPLE_RATE, 0.2, np.float32))
    Clock.now += handled_late_by
    # The subtitle is seen 0.35 seconds later than the sound of its line was recorded.
    subtitle = SubtitleLine("Yes.", man_ends - 0.7 + 0.35)
    assert scene.director.choose(subtitle) == "am_michael"


def test_a_line_of_the_other_sex_never_gets_the_voice_of_who_was_recognised() -> None:
    scene = Scene()
    assert scene.line(1, 0.6) == "af_heart"
    assert scene.line(1, -0.9) == "am_michael"


def test_somebody_new_gets_an_own_voice_once_and_only_when_sure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = Scene()
    assert [scene.line(1, WOMAN) for _ in range(3)] == ["af_heart"] * 3
    known, somebody_new = np.eye(10, dtype=np.float32)[[1, 2]]
    # Only the start of the first line sounds like the woman already known.
    heard = iter([known, *[somebody_new] * 5])
    with monkeypatch.context() as patch:
        patch.setattr(FakeRecogniser, "describe", lambda _self, _voice: next(heard))
        assert [scene.line(2, WOMAN) for _ in range(3)] == ["af_heart"] * 3
    later = [scene.line(person, WOMAN) for person in (2, 1, 2, 1)]
    assert later == ["af_bella", "af_heart"] * 2


def test_can_start_over() -> None:
    scene = Scene()
    scene.line(1, WOMAN)
    scene.line(2, WOMAN)
    scene.director.forget_characters()
    assert scene.director.character_count == 0
    assert scene.line(2, WOMAN) == "af_heart"


def test_a_line_spoken_unlike_the_usual_ones_is_acted(monkeypatch: pytest.MonkeyPatch) -> None:
    spoken = [Manner(level_db=-30, pitch_hz=200, brightness_db=-10)]
    monkeypatch.setattr(voice_director, "measure_manner", lambda _heard: spoken[0])
    scene = Scene()
    for _ in range(4):
        scene.line(1, WOMAN)
    assert scene.director.delivery() == NEUTRAL
    spoken[0] = Manner(level_db=-25, pitch_hz=200, brightness_db=-4)
    scene.line(1, WOMAN)
    assert scene.director.delivery() == delivery_of(State.RAISED)
    scene.director.forget_characters()
    scene.line(1, WOMAN)
    assert scene.director.delivery() == NEUTRAL
