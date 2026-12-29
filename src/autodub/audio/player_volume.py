"""Turns the video player down to near silence, and always gives its volume back.

Windows applies an application's volume before the sound can be recorded. A muted player
would record as silence, but one turned down very far can be amplified back without loss.

Windows remembers a separate volume for every output device, so all devices are handled.
"""

from __future__ import annotations

import json
from _ctypes import COMError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
from comtypes import CLSCTX_ALL
from pycaw.constants import DEVICE_STATE, EDataFlow
from pycaw.pycaw import AudioUtilities, IAudioSessionControl2, IAudioSessionManager2
from pycaw.utils import AudioSession

from autodub.settings import SETTINGS_FOLDER

HIDDEN_VOLUME = 0.001
HIDDEN_VOLUME_TOLERANCE = 1.05
FULL_VOLUME = 1.0
SESSION_IS_PLAYING = 1
VOLUME_RECORD_FILE = SETTINGS_FOLDER / "volumes_to_restore.json"


@dataclass
class ApplicationSound:
    """The volume control of one application on one output device."""

    process_id: int
    application: str
    device_id: str
    is_playing: bool
    control: Any

    @property
    def key(self) -> str:
        """Identifies this application on this device, also after a restart."""
        return f"{self.application}|{self.device_id}"

    @property
    def volume(self) -> float:
        """The volume as shown in the Windows volume mixer, from 0 to 1."""
        return float(self.control.GetMasterVolume())

    @volume.setter
    def volume(self, volume: float) -> None:
        self.control.SetMasterVolume(volume, None)

    @property
    def is_hidden(self) -> bool:
        """Whether this sound is turned down so far that only Auto-Dub can have done it."""
        return 0 < self.volume <= HIDDEN_VOLUME * HIDDEN_VOLUME_TOLERANCE


def list_application_sounds() -> list[ApplicationSound]:
    """Return the sounds of all applications on all connected output devices."""
    sounds = []
    devices = AudioUtilities.GetDeviceEnumerator().EnumAudioEndpoints(
        EDataFlow.eRender.value, DEVICE_STATE.ACTIVE.value
    )
    for device_number in range(devices.GetCount()):
        device = devices.Item(device_number)
        try:
            manager = device.Activate(IAudioSessionManager2._iid_, CLSCTX_ALL, None)
            sessions = manager.QueryInterface(IAudioSessionManager2).GetSessionEnumerator()
        except COMError:
            continue  # The device was disconnected just now.
        for session_number in range(sessions.GetCount()):
            control = sessions.GetSession(session_number).QueryInterface(IAudioSessionControl2)
            session = AudioSession(control)
            if not session.Process:
                continue
            try:
                application = session.Process.name()
            except psutil.NoSuchProcess:
                continue  # Windows can still list the sound of an application that has ended.
            sounds.append(
                ApplicationSound(
                    session.ProcessId,
                    application,
                    device.GetId(),
                    control.GetState() == SESSION_IS_PLAYING,
                    session.SimpleAudioVolume,
                )
            )
    return sounds


def process_family(process_id: int) -> set[int]:
    """Return a process and everything it started, since browsers play sound in a child."""
    try:
        children = psutil.Process(process_id).children(recursive=True)
    except psutil.NoSuchProcess:
        return set()
    return {process_id} | {child.pid for child in children}


class VolumeRecord:
    """Remembers on disk which applications still need their volume restored."""

    def __init__(self, path: Path = VOLUME_RECORD_FILE) -> None:
        """Read what an earlier run may have left behind."""
        self._path = path
        try:
            self.volumes: dict[str, float] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.volumes = {}

    def remember(self, key: str, volume: float) -> None:
        """Store the volume to restore, keeping an earlier one if there is one."""
        if key not in self.volumes:
            self.volumes[key] = volume
            self._save()

    def forget(self, key: str) -> None:
        """Drop an application whose volume has been restored."""
        if self.volumes.pop(key, None) is not None:
            self._save()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self.volumes), encoding="utf-8")


def restore_volumes(record: VolumeRecord) -> None:
    """Give every hidden application its own volume back, on all connected devices.

    Applications on a disconnected device stay in the record until the device is back.
    """
    for sound in list_application_sounds():
        if sound.is_hidden:
            sound.volume = record.volumes.get(sound.key, FULL_VOLUME)
        record.forget(sound.key)


class PlayerVolume:
    """Keeps one player hidden. Sounds the player starts later are hidden as well."""

    def __init__(self, process_id: int, record: VolumeRecord) -> None:
        """Prepare to hide the player with the given process."""
        self._process_id = process_id
        self._record = record
        self.original_volume = FULL_VOLUME

    def hide(self) -> bool:
        """Turn down all of the player's sounds. Returns whether it has any."""
        family = process_family(self._process_id)
        found = False
        for sound in list_application_sounds():
            if sound.process_id not in family:
                continue
            found = True
            if not sound.is_hidden:
                self._record.remember(sound.key, sound.volume)
                sound.volume = HIDDEN_VOLUME
            if sound.is_playing:
                self.original_volume = self._record.volumes.get(sound.key, FULL_VOLUME)
        return found

    def restore(self) -> None:
        """Give the player its own volume back."""
        restore_volumes(self._record)
