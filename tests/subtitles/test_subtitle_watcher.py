import cv2
import numpy as np

from autodub.settings import SubtitleSettings
from autodub.subtitles.subtitle_watcher import SubtitleWatcher

SETTINGS = SubtitleSettings(area=(0.0, 0.5, 1.0, 1.0))


class FakeReader:
    """Returns prepared text and counts how often it is asked."""

    def __init__(self) -> None:
        self.text = ""
        self.times_read = 0

    def read_lines(self, _picture: np.ndarray) -> list[str]:
        self.times_read += 1
        return [self.text]


def video_picture(subtitle: str, seed: int = 0) -> np.ndarray:
    """Draw outlined text over a busy, changing background."""
    colours = np.random.default_rng(seed).integers(0, 255, (6, 12, 3), np.uint8)
    picture = cv2.resize(colours, (1200, 400), interpolation=cv2.INTER_CUBIC)
    letters = np.zeros(picture.shape[:2], np.uint8)
    cv2.putText(letters, subtitle, (60, 330), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 5)
    picture[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = 0
    picture[letters > 127] = 255
    return picture


def test_reads_a_subtitle_once_while_the_background_moves() -> None:
    reader = FakeReader()
    reader.text = "Hello there"
    watcher = SubtitleWatcher(reader, SETTINGS)
    found = [
        line.text
        for frame in range(12)
        for line in watcher.look(
            video_picture("Hello there", seed=frame), now=frame * 0.033
        ).new_lines
    ]
    assert found == ["Hello there"]
    assert reader.times_read == 1


def test_reads_the_next_subtitle_within_two_pictures() -> None:
    reader = FakeReader()
    watcher = SubtitleWatcher(reader, SETTINGS)
    reader.text = "First line"
    for frame in range(3):
        watcher.look(video_picture("First line"), now=frame * 0.033)
    reader.text = "Second one"
    first, second = (
        watcher.look(video_picture("Second one"), now=1 + frame * 0.033) for frame in range(2)
    )
    assert first.new_lines == []
    assert [(line.text, line.appeared_at) for line in second.new_lines] == [("Second one", 1)]
    assert second.finished is not None
    assert second.finished.text == "First line"


def test_a_picture_without_subtitles_is_not_read() -> None:
    reader = FakeReader()
    watcher = SubtitleWatcher(reader, SETTINGS)
    for frame in range(10):
        watcher.look(video_picture("", seed=frame), now=frame * 0.033)
    assert reader.times_read == 0
