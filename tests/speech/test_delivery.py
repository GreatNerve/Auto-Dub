import pytest

from autodub.speech.delivery import NEUTRAL, ActingMemory, State, delivery_of, judge
from autodub.speech.manner import Manner

USUAL = Manner(level_db=-30, pitch_hz=200, brightness_db=-10)


def manner(louder: float = 0, semitones: float = 0, brighter: float = 0) -> Manner:
    return Manner(-30 + louder, 200 * 2 ** (semitones / 12), -10 + brighter)


@pytest.mark.parametrize(
    ("spoken", "state"),
    [
        (manner(), State.NEUTRAL),
        # One sign alone is not enough, as music can give it.
        (manner(louder=6), State.NEUTRAL),
        (manner(brighter=8), State.NEUTRAL),
        (manner(semitones=6), State.NEUTRAL),
        (manner(louder=4, brighter=5), State.RAISED),
        (manner(louder=4, semitones=4), State.RAISED),
        (manner(louder=4, semitones=4, brighter=5), State.SHOUTED),
        (manner(louder=-4, brighter=-5), State.CALM),
        (manner(louder=-4, semitones=-4), State.CALM),
        (manner(louder=-4, semitones=-4, brighter=5), State.NEUTRAL),
        (manner(louder=-8), State.NEUTRAL),
    ],
)
def test_the_state_follows_what_clearly_differs_from_usual(spoken: Manner, state: State) -> None:
    assert judge(spoken, USUAL.level_db, USUAL.pitch_hz, USUAL.brightness_db) == state


def test_unknown_pitch_of_a_speaker_is_no_sign() -> None:
    assert judge(manner(louder=4, semitones=6), -30, None, -10) == State.NEUTRAL


def test_neutral_speaks_as_the_model_does_and_every_change_is_small() -> None:
    assert delivery_of(State.NEUTRAL) == NEUTRAL
    for state in State:
        delivery = delivery_of(state)
        assert 0.9 <= delivery.pitch_scale <= 1.12
        assert 0.7 <= delivery.pitch_range <= 1.35


def heard(memory: ActingMemory, speaker: int = 1, count: int = 6) -> None:
    for _ in range(count):
        memory.delivery(manner(), speaker)


def test_nothing_is_acted_before_the_usual_way_of_speaking_is_known() -> None:
    memory = ActingMemory()
    heard(memory, count=2)
    assert memory.delivery(manner(louder=8, semitones=6, brighter=8), 1) == NEUTRAL


def test_a_line_unlike_the_usual_ones_is_acted() -> None:
    memory = ActingMemory()
    heard(memory)
    assert memory.delivery(manner(louder=5, brighter=6), 1) == delivery_of(State.RAISED)


def test_pitch_is_compared_with_the_same_speaker() -> None:
    memory = ActingMemory()
    for _ in range(6):
        memory.delivery(manner(), 1)
        memory.delivery(manner(semitones=8), 2)
    high = manner(louder=4, semitones=8)
    assert memory.delivery(high, 2) == NEUTRAL
    assert memory.delivery(high, 1) == delivery_of(State.RAISED)


def test_a_line_that_could_not_be_measured_is_neutral() -> None:
    memory = ActingMemory()
    heard(memory)
    assert memory.delivery(None, 1) == NEUTRAL


def test_forgetting_starts_afresh() -> None:
    memory = ActingMemory()
    heard(memory)
    memory.forget()
    assert memory.delivery(manner(louder=8, brighter=8), 1) == NEUTRAL
