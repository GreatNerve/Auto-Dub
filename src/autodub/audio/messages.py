"""Messages between the application and the audio process."""

from __future__ import annotations

from dataclasses import dataclass

from autodub.audio.sound import Samples
from autodub.settings import MixerSettings


@dataclass(frozen=True)
class StartDubbing:
    """Hide and record the player with this process."""

    player_process_id: int


@dataclass(frozen=True)
class StopDubbing:
    """Stop recording and give the player its volume back."""


@dataclass(frozen=True)
class PlaySpeech:
    """Play mono English speech after any speech still waiting."""

    speech: Samples


@dataclass(frozen=True)
class HurrySpeech:
    """Speed up the speech still waiting, to make room for the next line."""

    factor: float


@dataclass(frozen=True)
class ChangeMixer:
    """Use new loudness levels."""

    settings: MixerSettings


@dataclass(frozen=True)
class SetBypass:
    """Turn the untouched original sound on or off."""

    bypass: bool


@dataclass(frozen=True)
class Quit:
    """End the audio process."""


Command = StartDubbing | StopDubbing | PlaySpeech | HurrySpeech | ChangeMixer | SetBypass | Quit


@dataclass(frozen=True)
class EngineReady:
    """The voice remover is loaded."""

    uses_graphics_card: bool


@dataclass(frozen=True)
class VoicePitch:
    """Pitch of the original voice in one step of sound, or None if nobody spoke."""

    heard_at: float
    pitch_hz: float | None


@dataclass(frozen=True)
class HeardSound:
    """Original mono sound as it was recorded, before any delay."""

    ended_at: float
    sound: Samples


@dataclass(frozen=True)
class EngineStatus:
    """Live measurements, sent about once per second."""

    player_has_sound: bool
    player_is_paused: bool
    output_device: str
    total_delay_ms: float
    separation_ms: float
    late_steps: int
    dropouts: int
    missing_sound_ms: float


@dataclass(frozen=True)
class EngineFailed:
    """The audio process had a problem it cannot fix itself."""

    message: str


Event = EngineReady | VoicePitch | HeardSound | EngineStatus | EngineFailed
