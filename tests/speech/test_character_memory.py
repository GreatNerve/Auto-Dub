import numpy as np
import pytest

from autodub.speech.character_memory import Character, CharacterMemory, VoiceSound
from autodub.speech.voiceprint import normalised

WOMAN, MAN = 4.0, -4.0


class Cast:
    """People whose lines sound alike, but never exactly the same."""

    def __init__(self) -> None:
        self._random = np.random.default_rng(7)
        self._voices = normalised(self._random.normal(size=(8, 64)))

    def line(self, person: int, femininity: float, unlike: float = 0.6) -> VoiceSound:
        change = normalised(self._random.normal(size=64)) * unlike
        return VoiceSound(normalised(self._voices[person] + change), femininity)


def speak(memory: CharacterMemory, sound: VoiceSound) -> Character:
    """Recognise a line from its start, then learn from it, as the application does."""
    character = memory.recognise(sound) or memory.new_character()
    memory.learn(sound, character)
    return character


def test_somebody_who_returns_after_a_long_time_is_recognised() -> None:
    memory, cast = CharacterMemory(), Cast()
    first = [speak(memory, cast.line(0, WOMAN)) for _ in range(4)][-1]
    for _ in range(10):
        for person in (1, 2, 3):
            speak(memory, cast.line(person, WOMAN))
    assert speak(memory, cast.line(0, WOMAN)) is first


def test_finds_out_by_itself_how_many_people_speak() -> None:
    memory, cast = CharacterMemory(), Cast()
    for _ in range(8):
        for person, femininity in enumerate((WOMAN, WOMAN, MAN, MAN)):
            speak(memory, cast.line(person, femininity))
    assert len(memory.characters) == 4


def test_a_wrong_guess_is_corrected_by_what_is_heard_later() -> None:
    memory, cast = CharacterMemory(), Cast()
    first = memory.learn(cast.line(0, WOMAN), memory.new_character())
    # The first line of somebody else is taken for the first person.
    memory.learn(cast.line(1, WOMAN), first)
    for _ in range(5):
        for person in (0, 1):
            speak(memory, cast.line(person, WOMAN))
    assert speak(memory, cast.line(0, WOMAN)) is not speak(memory, cast.line(1, WOMAN))


def test_somebody_split_off_keeps_the_voice_they_were_heard_with() -> None:
    memory, cast = CharacterMemory(), Cast()
    first = memory.new_character()
    first.english_voice = "af_heart"
    for _ in range(3):
        memory.learn(cast.line(0, WOMAN), first)
    other = memory.learn(cast.line(1, WOMAN), first)
    assert other is not first
    assert other.english_voice == "af_heart"


def test_stands_out_after_several_lines_unlike_the_others() -> None:
    memory, cast = CharacterMemory(), Cast()
    first, other = memory.new_character(), memory.new_character()
    for _ in range(3):
        memory.learn(cast.line(0, WOMAN), first)
    stood_out = []
    for _ in range(3):
        memory.learn(cast.line(1, WOMAN), other)
        stood_out.append(memory.stands_out(other, [first]))
    assert stood_out == [False, False, True]


@pytest.mark.parametrize(("known", "heard"), [(WOMAN, MAN), (MAN, WOMAN)])
def test_never_takes_a_man_for_a_woman(known: float, heard: float) -> None:
    memory, cast = CharacterMemory(), Cast()
    speak(memory, cast.line(0, known))
    assert memory.recognise(cast.line(0, heard)) is None


def test_very_long_videos_do_not_fill_the_memory() -> None:
    memory, cast = CharacterMemory(), Cast()
    character = memory.new_character()
    for _ in range(250):
        character = memory.learn(cast.line(0, WOMAN), character)
    assert sum(len(memory.femininity(known)) for known in memory.characters) == 200
