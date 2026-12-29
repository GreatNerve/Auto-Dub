import pytest

from autodub.audio.step_length import StepLength

CHOICES = (100, 150, 200)


def chosen_with(times_ms: dict[int, float]) -> tuple[StepLength, bool]:
    step_length = StepLength(CHOICES)
    is_fast_enough = step_length.choose(times_ms.__getitem__)
    return step_length, is_fast_enough


@pytest.mark.parametrize(
    ("times_ms", "step_ms"),
    [
        ({100: 76, 150: 90, 200: 100}, 100),
        # Keeps up, but with too little time to spare for the video and the speech.
        ({100: 92, 150: 101, 200: 103}, 150),
        ({100: 140, 150: 139, 200: 137}, 200),
    ],
)
def test_the_shortest_step_with_time_to_spare_is_used(
    times_ms: dict[int, float], step_ms: int
) -> None:
    step_length, is_fast_enough = chosen_with(times_ms)
    assert (step_length.step_ms, is_fast_enough) == (step_ms, True)


def test_a_very_slow_computer_gets_the_longest_step_and_is_told_so() -> None:
    step_length, is_fast_enough = chosen_with({100: 260, 150: 250, 200: 240})
    assert (step_length.step_ms, is_fast_enough) == (200, False)


def test_the_longest_step_is_enough_when_it_just_keeps_up() -> None:
    step_length, is_fast_enough = chosen_with({100: 190, 150: 190, 200: 190})
    assert (step_length.step_ms, is_fast_enough) == (200, True)


def test_often_being_late_moves_to_a_longer_step() -> None:
    step_length, _ = chosen_with({100: 70})
    changes = [step_length.changed_after(130) for _ in range(5)]
    assert changes == [False, False, False, False, True]
    assert step_length.step_ms == 150


def test_a_single_late_step_now_and_then_changes_nothing() -> None:
    step_length, _ = chosen_with({100: 70})
    for index in range(2000):
        assert not step_length.changed_after(130 if index % 20 == 0 else 70)
    assert step_length.step_ms == 100


def test_the_longest_step_is_never_left() -> None:
    step_length, _ = chosen_with({100: 300, 150: 300, 200: 300})
    assert not any(step_length.changed_after(300) for _ in range(100))
    assert step_length.step_ms == 200


def slowed_down() -> StepLength:
    step_length, _ = chosen_with({100: 70})
    while not step_length.changed_after(130):
        pass
    return step_length


def steps_until_change(step_length: StepLength, taken_ms: float) -> int:
    return next(count for count in range(1, 5000) if step_length.changed_after(taken_ms))


def test_a_shorter_step_returns_once_the_computer_has_kept_up_for_a_while() -> None:
    step_length = slowed_down()
    assert steps_until_change(step_length, 70) == 30_000 / 150
    assert step_length.step_ms == 100


def test_a_longer_step_stays_while_the_shorter_one_would_still_be_too_slow() -> None:
    step_length = slowed_down()
    for index in range(2000):
        assert not step_length.changed_after(114 if index % 20 == 0 else 74)
    assert step_length.step_ms == 150


def test_each_return_to_a_shorter_step_takes_longer_than_the_last() -> None:
    step_length = slowed_down()
    first = steps_until_change(step_length, 70)
    steps_until_change(step_length, 130)
    assert steps_until_change(step_length, 70) == 2 * first
