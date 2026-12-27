import pytest

from autodub.subtitles.line_tracker import LineTracker, clean_line


@pytest.mark.parametrize(
    ("shown", "spoken"),
    [
        ("[door slams] Who's there?", "Who's there?"),
        ("(sighs)", ""),
        ("♪ Fly high into the sky ♪", ""),
        ("TANAKA: Wait for me!", "Wait for me!"),
        ("The time is 10:30.", "The time is 10:30."),
        ("...", ""),
        ("I could,hook you up with a,job!", "I could hook you up with a job!"),
        ("Such commoner behavior. 1", "Such commoner behavior."),
        ("1", ""),
        ("41", ""),
        ("11 And it's best to look neat. 11", "And it's best to look neat."),
        ("12 years ago, we met.", "12 years ago, we met."),
        ("一 二", ""),
        ("Sure. 口", "Sure."),
        ("It costs 10,000 yen.", "It costs 10,000 yen."),
        ("0:01:48 / 0:23:40", ""),
        ("1:48", ""),
        ("3... 2... 1...", "3... 2... 1..."),
        ("I  think   so.", "I think so."),
    ],
)
def test_keeps_only_what_is_spoken(shown: str, spoken: str) -> None:
    assert clean_line(shown) == spoken


def test_joins_the_lines_of_one_sentence() -> None:
    lines = ["If we don't leave now,", "we'll be late."]
    assert LineTracker().update(lines) == ["If we don't leave now, we'll be late."]


def test_splits_two_speakers() -> None:
    assert LineTracker().update(["- Did you hear that?", "- Hear what?"]) == [
        "Did you hear that?",
        "Hear what?",
    ]


def test_speaks_each_line_once_despite_reading_mistakes() -> None:
    tracker = LineTracker()
    tracker.update(["I'll never forgive you!"])
    assert tracker.update(["I'll never forgive y0u!"]) == []


def test_speaks_only_the_line_that_was_added() -> None:
    tracker = LineTracker()
    tracker.update(["Wait!"])
    assert tracker.update(["Wait!", "I'm coming with you."]) == ["I'm coming with you."]


def test_repeats_a_line_after_the_screen_was_empty() -> None:
    tracker = LineTracker()
    tracker.update(["What?"])
    tracker.screen_is_empty()
    assert tracker.update(["What?"]) == ["What?"]


def test_short_different_answers_are_both_spoken() -> None:
    tracker = LineTracker()
    tracker.update(["Yes."])
    assert tracker.update(["No."]) == ["No."]
