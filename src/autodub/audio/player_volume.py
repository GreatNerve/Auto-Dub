"""Turns the video player down to near silence, and always gives its volume back.

Windows applies an application's volume before the sound can be recorded. A muted player
would record as silence, but one turned down very far can be amplified back without loss.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psutil
from pycaw.pycaw import AudioUtilities

from autodub.settings import SETTINGS_FOLDER

HIDDEN_VOLUME = 0.001
HIDDEN_VOLUME_TOLERANCE = 1.05
VOLUME_RECORD_FILE = SETTINGS_FOLDER / "volumes_to_restore.json"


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

    def remember(self, application: str, volume: float) -> None:
        """Store the volume to restore, keeping an earlier one if there is one."""
        if application not in self.volumes:
            self.volumes[application] = volume
            self._save()

    def forget(self, application: str) -> None:
        """Drop an application whose volume has been restored."""
        if self.volumes.pop(application, None) is not None:
            self._save()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self.volumes), encoding="utf-8")


def restore_volumes(record: VolumeRecord) -> None:
    """Give every remembered application that is running now its own volume back."""
    for session in AudioUtilities.GetAllSessions():
        application = _application_name(session)
        if application in record.volumes:
            session.SimpleAudioVolume.SetMasterVolume(record.volumes[application], None)
            record.forget(application)


class PlayerVolume:
    """Keeps one player hidden. Sounds the player starts later are hidden as well."""

    def __init__(self, process_id: int, record: VolumeRecord) -> None:
        """Prepare to hide the player with the given process."""
        self._process_id = process_id
        self._record = record
        self.original_volume = 1.0

    def hide(self) -> bool:
        """Turn down all of the player's sounds. Returns whether it has any."""
        family = process_family(self._process_id)
        found = False
        for session in AudioUtilities.GetAllSessions():
            if session.ProcessId not in family:
                continue
            found = True
            application = _application_name(session)
            volume = session.SimpleAudioVolume.GetMasterVolume()
            if volume > HIDDEN_VOLUME * HIDDEN_VOLUME_TOLERANCE:
                self._record.remember(application, volume)
                session.SimpleAudioVolume.SetMasterVolume(HIDDEN_VOLUME, None)
            self.original_volume = self._record.volumes.get(application, 1.0)
        return found

    def restore(self) -> None:
        """Give the player its own volume back."""
        restore_volumes(self._record)


def _application_name(session: Any) -> str:  # noqa: ANN401
    return session.Process.name() if session.Process else ""
