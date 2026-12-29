"""Named settings for every tunable value, saved between runs."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

SETTINGS_FOLDER = Path(os.environ.get("APPDATA", Path.home())) / "AutoDub"
SETTINGS_FILE = SETTINGS_FOLDER / "settings.json"


@dataclass
class VoiceRemovalSettings:
    """How the original voices are separated from the music and effects."""

    # How much new sound is separated at a time. The shortest that the computer keeps up with is
    # used: a shorter one means less delay, but more work for the graphics card.
    step_choices_ms: tuple[int, int, int] = (100, 150, 200)
    crossfade_ms: int = 10
    # Where nobody speaks, the sound is left as it was. Somebody speaks where the voice found is
    # louder than this, and louder than this share of the whole sound.
    quietest_voice: float = 0.001
    quietest_voice_share: float = 0.02
    # A voice is already taken out this long before it starts and still this long after it ends.
    voice_look_ahead_ms: int = 100
    voice_hold_ms: int = 300


@dataclass
class MixerSettings:
    """Loudness of each part of the sound, where 1.0 is unchanged."""

    # A little lower all the time, so that the English is clear without the music moving.
    background_level: float = 0.75
    dub_level: float = 1.0
    original_voice_level: float = 0.0
    safety_buffer_ms: int = 40
    # Above zero, speech starts later. Below zero, the original sound waits for the speech.
    speech_shift_ms: int = 0


@dataclass
class SubtitleSettings:
    """Where the subtitles are and how changes in them are detected."""

    # Left, top, right and bottom as fractions of the video window.
    area: tuple[float, float, float, float] = (0.1, 0.72, 0.9, 0.97)
    letters_have_dark_outline: bool = True
    checks_per_second: int = 30
    changed_letter_fraction: float = 0.12
    longest_wait_for_steady_text_ms: int = 150


@dataclass
class SpeechSettings:
    """Which voices speak and how fast."""

    voice_for_each_character: bool = True
    # Speak each line as loud and as high as the original was. Off: every line sounds alike.
    follow_acting: bool = True
    accent: str = "American"
    male_voice: str = "am_michael"
    female_voice: str = "af_heart"
    # Follow the playback speed of the video. The manual speed is used when this is off.
    automatic_speed: bool = True
    manual_speed: float = 1.5
    fastest_catch_up: float = 1.35
    longest_waiting_lines: int = 2
    latest_start_seconds: float = 2.0


@dataclass
class HotkeySettings:
    """System-wide keyboard shortcuts."""

    bypass: str = "Ctrl+Alt+B"


@dataclass
class Settings:
    """All settings of the application."""

    voice_removal: VoiceRemovalSettings = field(default_factory=VoiceRemovalSettings)
    mixer: MixerSettings = field(default_factory=MixerSettings)
    subtitles: SubtitleSettings = field(default_factory=SubtitleSettings)
    speech: SpeechSettings = field(default_factory=SpeechSettings)
    hotkeys: HotkeySettings = field(default_factory=HotkeySettings)

    def save(self, path: Path = SETTINGS_FILE) -> None:
        """Write the settings to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> Settings:
        """Read saved settings, using defaults for anything missing or unreadable."""
        settings = cls()
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return settings
        if isinstance(saved, dict):
            _apply_saved_values(settings, saved)
        return settings


def _apply_saved_values(target: Any, saved: dict[str, Any]) -> None:  # noqa: ANN401
    """Copy known values from ``saved`` into the dataclass ``target``."""
    for setting in fields(target):
        if setting.name not in saved:
            continue
        current, new = getattr(target, setting.name), saved[setting.name]
        if is_dataclass(current):
            if isinstance(new, dict):
                _apply_saved_values(current, new)
        elif isinstance(current, tuple):
            if isinstance(new, list) and len(new) == len(current):
                setattr(target, setting.name, tuple(new))
        elif isinstance(new, type(current)) or (
            isinstance(current, float) and isinstance(new, int)
        ):
            setattr(target, setting.name, type(current)(new))
