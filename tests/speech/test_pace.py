from autodub.settings import SpeechSettings
from autodub.speech.pace import FASTEST_MATCHED_SPEED, SpeechPace

LINE = "This line has exactly forty characters.."


def pace_after(visible_seconds: float, *, match: bool = True, times: int = 4) -> float:
    pace = SpeechPace(SpeechSettings(playback_speed=1.7, match_original_pace=match))
    for _ in range(times):
        pace.learn(LINE, visible_seconds)
    return pace.speed()


def test_speaks_faster_when_subtitles_are_shorter() -> None:
    assert 1 < pace_after(2.0) < pace_after(1.5) <= FASTEST_MATCHED_SPEED


def test_stays_within_understandable_speeds() -> None:
    assert pace_after(30) == 1
    assert pace_after(0.1) == FASTEST_MATCHED_SPEED


def test_uses_the_chosen_speed_when_off_or_before_enough_lines() -> None:
    assert pace_after(1.5, match=False) == 1.7
    assert pace_after(1.5, times=1) == 1.7
