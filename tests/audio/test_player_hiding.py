from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import psutil
import pytest

from autodub.audio import player_volume
from autodub.audio.player_capture import amplify_hidden_sound
from autodub.audio.player_volume import (
    HIDDEN_VOLUME,
    ApplicationSound,
    PlayerVolume,
    VolumeRecord,
    list_application_sounds,
    restore_volumes,
)


def application_sound(
    process_id: int, name: str, volume: float, device: str = "speakers", *, playing: bool = True
) -> ApplicationSound:
    levels = [volume]
    control = SimpleNamespace(
        GetMasterVolume=lambda: levels[0],
        SetMasterVolume=lambda new, _context: levels.__setitem__(0, new),
    )
    return ApplicationSound(process_id, name, device, playing, control)


@pytest.fixture
def sounds(monkeypatch: pytest.MonkeyPatch) -> list[ApplicationSound]:
    found = [
        application_sound(11, "browser.exe", 0.8),
        application_sound(99, "music.exe", 0.5),
        application_sound(11, "browser.exe", 0.6, "earbuds", playing=False),
    ]
    monkeypatch.setattr(player_volume, "list_application_sounds", lambda: found)
    monkeypatch.setattr(player_volume, "process_family", lambda process_id: {process_id, 11})
    return found


def volumes(sounds: list[ApplicationSound]) -> list[float]:
    return [sound.volume for sound in sounds]


def test_hides_only_the_player_on_every_device_and_restores_each(
    sounds: list[ApplicationSound], tmp_path: Path
) -> None:
    volume = PlayerVolume(10, VolumeRecord(tmp_path / "record.json"))
    assert volume.hide()
    assert volumes(sounds) == [HIDDEN_VOLUME, 0.5, HIDDEN_VOLUME]
    assert volume.original_volume == 0.8
    volume.restore()
    assert volumes(sounds) == [0.8, 0.5, 0.6]


def test_volume_is_restored_after_a_crash(sounds: list[ApplicationSound], tmp_path: Path) -> None:
    PlayerVolume(10, VolumeRecord(tmp_path / "record.json")).hide()
    # The application is gone here. A new one starts and reads the same file.
    restore_volumes(VolumeRecord(tmp_path / "record.json"))
    assert volumes(sounds) == [0.8, 0.5, 0.6]
    assert VolumeRecord(tmp_path / "record.json").volumes == {}


def test_earbuds_that_were_disconnected_are_restored_when_they_return(
    sounds: list[ApplicationSound], tmp_path: Path
) -> None:
    volume = PlayerVolume(10, VolumeRecord(tmp_path / "record.json"))
    volume.hide()
    earbuds = sounds.pop()
    volume.restore()
    assert earbuds.volume == HIDDEN_VOLUME
    sounds.append(earbuds)
    restore_volumes(VolumeRecord(tmp_path / "record.json"))
    assert earbuds.volume == 0.6


def test_a_hidden_player_without_a_record_gets_full_volume(
    sounds: list[ApplicationSound], tmp_path: Path
) -> None:
    sounds[0].volume = HIDDEN_VOLUME
    restore_volumes(VolumeRecord(tmp_path / "record.json"))
    assert volumes(sounds) == [1.0, 0.5, 0.6]


def test_hiding_again_keeps_the_first_volume(
    sounds: list[ApplicationSound], tmp_path: Path
) -> None:
    volume = PlayerVolume(10, VolumeRecord(tmp_path / "record.json"))
    volume.hide()
    sounds[0].volume = 0.3
    volume.hide()
    assert sounds[0].volume == HIDDEN_VOLUME
    assert volume.original_volume == 0.8


def test_applications_that_have_ended_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    ended, running = MagicMock(ProcessId=1), MagicMock(ProcessId=2)
    ended.Process.name.side_effect = psutil.NoSuchProcess(1)
    running.Process.name.return_value = "browser.exe"
    utilities = MagicMock()
    devices = utilities.GetDeviceEnumerator.return_value.EnumAudioEndpoints.return_value
    devices.GetCount.return_value = 1
    manager = devices.Item.return_value.Activate.return_value.QueryInterface.return_value
    manager.GetSessionEnumerator.return_value.GetCount.return_value = 2
    monkeypatch.setattr(player_volume, "AudioUtilities", utilities)
    monkeypatch.setattr(player_volume, "AudioSession", MagicMock(side_effect=[ended, running]))
    assert [sound.application for sound in list_application_sounds()] == ["browser.exe"]


def test_hidden_sound_is_amplified_back() -> None:
    original = np.array([[0.5, -0.25]], np.float32)
    assert amplify_hidden_sound(original * HIDDEN_VOLUME, 1.0) == pytest.approx(original)


def test_sound_that_is_not_hidden_is_never_amplified() -> None:
    loud = np.array([[0.5, -0.25]], np.float32)
    assert amplify_hidden_sound(loud, 1.0) == pytest.approx(loud)
