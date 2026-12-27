import numpy as np
import pytest

from autodub.audio import speakers
from autodub.audio.speakers import FollowingSpeakers


class FakeStream:
    """Stands in for a real output stream and remembers whether it is open."""

    opened: list["FakeStream"] = []
    fails = False

    def __init__(self, **_options: object) -> None:
        if FakeStream.fails:
            raise speakers.sounddevice.PortAudioError("not ready")
        self.latency, self.is_open = 0.02, True
        FakeStream.opened.append(self)

    def start(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


@pytest.fixture
def windows_choice(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str]]:
    FakeStream.opened, FakeStream.fails = [], False
    choice: list[tuple[str | None, str]] = [("speakers-id", "Speakers")]
    monkeypatch.setattr(speakers, "_windows_output_device", lambda: choice[0])
    monkeypatch.setattr(speakers.sounddevice, "OutputStream", FakeStream)
    monkeypatch.setattr(speakers.sounddevice, "_terminate", lambda: None)
    monkeypatch.setattr(speakers.sounddevice, "_initialize", lambda: None)
    return choice


def silence(sample_count: int) -> np.ndarray:
    return np.zeros((sample_count, 2), np.float32)


def test_moves_to_earbuds_when_windows_does(
    windows_choice: list[tuple[str | None, str]],
) -> None:
    output = FollowingSpeakers(silence)
    output.follow_windows()
    output.follow_windows()
    assert len(FakeStream.opened) == 1
    windows_choice[0] = ("earbuds-id", "Earbuds")
    output.follow_windows()
    assert output.device_name == "Earbuds"
    assert [stream.is_open for stream in FakeStream.opened] == [False, True]


def test_tries_again_when_earbuds_are_not_ready(
    windows_choice: list[tuple[str | None, str]],
) -> None:
    output = FollowingSpeakers(silence)
    windows_choice[0] = ("earbuds-id", "Earbuds")
    FakeStream.fails = True
    output.follow_windows()
    assert output.device_name == ""
    FakeStream.fails = False
    output.follow_windows()
    assert output.device_name == "Earbuds"
