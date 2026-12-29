"""Decides how to act a line, from how the original line is spoken.

Only a few clear states are told apart, each from at least two signs that agree, as the sound
heard still holds music. Whenever it is unclear, the line is spoken as the model speaks it.
"""

from __future__ import annotations

import statistics
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from autodub.speech.manner import Manner


class State(Enum):
    """The ways of speaking that are told apart."""

    CALM = "calm"
    NEUTRAL = "neutral"
    RAISED = "raised"
    SHOUTED = "shouted"


@dataclass(frozen=True)
class Delivery:
    """What is changed in the English voice. The defaults change nothing."""

    pitch_scale: float = 1.0
    # Above 1 the melody is wider, below 1 flatter.
    pitch_range: float = 1.0


NEUTRAL = Delivery()
# Small changes: the voice must stay that of the same person, and wrong acting must not stand out.
DELIVERIES = {
    State.CALM: Delivery(pitch_scale=0.98, pitch_range=0.85),
    State.NEUTRAL: NEUTRAL,
    State.RAISED: Delivery(pitch_scale=1.05, pitch_range=1.15),
    State.SHOUTED: Delivery(pitch_scale=1.10, pitch_range=1.25),
}
# How far from usual a sign must be to count.
CLEAR_LEVEL_DB = 3.0
CLEAR_PITCH_SEMITONES = 3.0
CLEAR_BRIGHTNESS_DB = 4.0
REMEMBERED_LINES = 20
# With fewer lines, the usual way of speaking is not yet known.
FEWEST_LINES = 3


def delivery_of(state: State) -> Delivery:
    """Return how the English voice speaks in a state."""
    return DELIVERIES[state]


def judge(
    spoken: Manner, usual_level: float, usual_pitch: float | None, usual_brightness: float
) -> State:
    """Return the state that a manner of speaking clearly shows, or neutral."""
    louder = spoken.level_db - usual_level
    higher = 0.0
    if spoken.pitch_hz is not None and usual_pitch is not None:
        higher = float(12 * np.log2(spoken.pitch_hz / usual_pitch))
    signs = (
        _sign(higher, CLEAR_PITCH_SEMITONES),
        _sign(spoken.brightness_db - usual_brightness, CLEAR_BRIGHTNESS_DB),
    )
    loudness = _sign(louder, CLEAR_LEVEL_DB)
    if loudness > 0 and -1 not in signs and 1 in signs:
        return State.SHOUTED if signs == (1, 1) else State.RAISED
    if loudness < 0 and 1 not in signs and -1 in signs:
        return State.CALM
    return State.NEUTRAL


def _sign(difference: float, clear: float) -> int:
    """Return 1 if clearly more than usual, -1 if clearly less, and 0 otherwise."""
    return (difference > clear) - (difference < -clear)


class ActingMemory:
    """Remembers how the scene and each speaker usually sound."""

    def __init__(self) -> None:
        """Start without knowing anything."""
        self._scene: deque[Manner] = deque(maxlen=REMEMBERED_LINES)
        self._pitches: defaultdict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=REMEMBERED_LINES)
        )

    def delivery(self, spoken: Manner | None, speaker: int) -> Delivery:
        """Return how to act a line of a speaker, and remember how it was spoken."""
        if spoken is None:
            return NEUTRAL
        state = State.NEUTRAL
        if len(self._scene) >= FEWEST_LINES:
            pitches = self._pitches[speaker]
            state = judge(
                spoken,
                statistics.median(line.level_db for line in self._scene),
                statistics.median(pitches) if len(pitches) >= FEWEST_LINES else None,
                statistics.median(line.brightness_db for line in self._scene),
            )
        self._scene.append(spoken)
        if spoken.pitch_hz is not None:
            self._pitches[speaker].append(spoken.pitch_hz)
        return delivery_of(state)

    def forget(self) -> None:
        """Start afresh, for example with another video."""
        self._scene.clear()
        self._pitches.clear()
