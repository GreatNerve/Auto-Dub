import pytest

from autodub.settings import SpeechSettings
from autodub.speech.pace import FASTEST_SPEED, SpeechPace

LINE = "This line has exactly forty characters.."


def pace_after(seconds_in_video: float, playback_speed: float | None, times: int = 4) -> SpeechPace:
    pace = SpeechPace(SpeechSettings())
    if playback_speed:
        pace.video_plays_at(playback_speed)
    for _ in range(times):
        pace.learn(LINE, seconds_in_video / (playback_speed or 1))
    return pace


@pytest.mark.parametrize("playback_speed", [1.0, 1.25, 1.5, 2.0])
def test_speaks_in_proportion_to_the_playback_speed(playback_speed: float) -> None:
    at_normal_speed = pace_after(2.6, 1.0).speed(LINE)
    assert pace_after(2.6, playback_speed).speed(LINE) == pytest.approx(
        at_normal_speed * playback_speed
    )


def test_follows_a_change_of_speed_at_once_without_learning_again() -> None:
    pace = pace_after(2.6, 1.0)
    before = pace.speed(LINE)
    pace.video_plays_at(2.0)
    assert pace.speed(LINE) == pytest.approx(2 * before)


def test_follows_the_video_from_the_very_first_line() -> None:
    pace = SpeechPace(SpeechSettings())
    pace.video_plays_at(2.0)
    at_double = pace.speed(LINE)
    pace.video_plays_at(1.0)
    assert at_double == pytest.approx(2 * pace.speed(LINE))


def test_speaks_faster_when_people_talk_faster() -> None:
    assert pace_after(1.5, 1.0).speed(LINE) > pace_after(3.0, 1.0).speed(LINE)


def test_never_becomes_too_fast_to_understand() -> None:
    assert pace_after(0.5, 4.0).speed(LINE) == FASTEST_SPEED


def test_learns_from_the_subtitles_when_the_player_reports_nothing() -> None:
    slow, fast = pace_after(3.0, None, times=12), pace_after(1.2, None, times=12)
    assert fast.speed(LINE) > 1.5 * slow.speed(LINE)


def test_long_and_short_lines_sound_about_equally_fast() -> None:
    pace = SpeechPace(SpeechSettings())
    pace.video_plays_at(2.0)
    # Taken from a real episode: number of characters, and seconds in the video.
    for length, seconds in ((13, 2.2), (41, 2.8), (62, 2.8), (80, 4.6), (30, 2.5)):
        pace.learn("x" * length, seconds / 2)
    speeds = [pace.speed("x" * length) for length in (10, 25, 53, 80)]
    assert 2.0 <= min(speeds)
    assert max(speeds) < 1.15 * min(speeds)


def test_uses_the_manual_speed_when_automatic_is_off() -> None:
    pace = SpeechPace(SpeechSettings(automatic_speed=False, manual_speed=1.7))
    pace.video_plays_at(2.0)
    assert pace.speed(LINE) == 1.7
