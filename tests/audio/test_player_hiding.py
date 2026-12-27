from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autodub.audio import player_volume
from autodub.audio.player_capture import amplify_hidden_sound
from autodub.audio.player_volume import HIDDEN_VOLUME, PlayerVolume, VolumeRecord, restore_volumes


class FakeSession:
    def __init__(self, process_id: int, name: str, volume: float) -> None:
        self.ProcessId = process_id
        self.Process = SimpleNamespace(name=lambda: name)
        self.volume = volume
        self.SimpleAudioVolume = SimpleNamespace(
            GetMasterVolume=lambda: self.volume, SetMasterVolume=self._set_volume
        )

    def _set_volume(self, volume: float, _context: object) -> None:
        self.volume = volume


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> list[FakeSession]:
    found = [FakeSession(11, "browser.exe", 0.8), FakeSession(99, "music.exe", 0.5)]
    monkeypatch.setattr(player_volume.AudioUtilities, "GetAllSessions", lambda: found)
    monkeypatch.setattr(player_volume, "process_family", lambda process_id: {process_id, 11})
    return found


def test_hides_only_the_player_and_restores_it(sessions: list[FakeSession], tmp_path: Path) -> None:
    volume = PlayerVolume(10, VolumeRecord(tmp_path / "record.json"))
    assert volume.hide()
    assert [session.volume for session in sessions] == [HIDDEN_VOLUME, 0.5]
    assert volume.original_volume == 0.8
    volume.restore()
    assert [session.volume for session in sessions] == [0.8, 0.5]


def test_volume_is_restored_after_a_crash(sessions: list[FakeSession], tmp_path: Path) -> None:
    PlayerVolume(10, VolumeRecord(tmp_path / "record.json")).hide()
    # The application is gone here. A new one starts and reads the same file.
    record = VolumeRecord(tmp_path / "record.json")
    restore_volumes(record)
    assert sessions[0].volume == 0.8
    assert VolumeRecord(tmp_path / "record.json").volumes == {}


def test_hiding_again_keeps_the_first_volume(sessions: list[FakeSession], tmp_path: Path) -> None:
    volume = PlayerVolume(10, VolumeRecord(tmp_path / "record.json"))
    volume.hide()
    sessions[0].volume = 0.3
    volume.hide()
    assert sessions[0].volume == HIDDEN_VOLUME
    assert volume.original_volume == 0.8


def test_hidden_sound_is_amplified_back() -> None:
    original = np.array([[0.5, -0.25]], np.float32)
    assert amplify_hidden_sound(original * HIDDEN_VOLUME, 1.0) == pytest.approx(original)


def test_sound_that_is_not_hidden_is_never_amplified() -> None:
    loud = np.array([[0.5, -0.25]], np.float32)
    assert amplify_hidden_sound(loud, 1.0) == pytest.approx(loud)
