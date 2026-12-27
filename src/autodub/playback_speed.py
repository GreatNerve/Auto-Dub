"""Asks Windows how fast the video is playing.

Browsers and many players report this for the media controls that Windows shows.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import PurePath

import psutil
from winrt.windows.media.control import (
    GlobalSystemMediaTransportControlsSession as MediaSession,
)
from winrt.windows.media.control import (
    GlobalSystemMediaTransportControlsSessionManager as MediaSessionManager,
)

logger = logging.getLogger(__name__)


class PlaybackSpeedReader:
    """Reads the playback speed of one player."""

    def __init__(self, player_process_id: int) -> None:
        """Prepare to read the speed of the given player."""
        self._player = _application_name(player_process_id)
        self._manager = asyncio.run(_media_session_manager())

    def read(self) -> float | None:
        """Return the speed, where 1.0 is normal, or None if paused or not reported."""
        try:
            session = self._find_session()
            playback = session.get_playback_info() if session else None
            speed = playback.playback_rate if playback else None
        except OSError:
            logger.exception("Could not read the playback speed")
            return None
        return float(speed) if speed and speed > 0 else None

    def _find_session(self) -> MediaSession | None:
        sessions = list(self._manager.get_sessions())
        for session in sessions:
            if self._player in session.source_app_user_model_id.casefold():
                return session
        # Some applications, such as Firefox, use a name that says nothing.
        return sessions[0] if len(sessions) == 1 else None


async def _media_session_manager() -> MediaSessionManager:
    return await MediaSessionManager.request_async()


def _application_name(process_id: int) -> str:
    try:
        return PurePath(psutil.Process(process_id).name()).stem.casefold()
    except psutil.Error:
        return ""
