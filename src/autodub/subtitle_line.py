"""The one thing that subtitle reading hands to speech."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubtitleLine:
    """One thing to say, and when it appeared in seconds since 1970."""

    text: str
    appeared_at: float
    # Zero, or higher when one subtitle holds lines of several speakers.
    speaker_position: int = 0
