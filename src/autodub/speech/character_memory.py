"""Remembers the characters of a video by the sound of their voices."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

import numpy as np

from autodub.speech.voiceprint import Voiceprint, normalised, similarity

# The first moments of a line say less about a voice than the whole line does.
ALIKE_FROM_THE_START = 0.22
ALIKE_AS_A_WHOLE = 0.42
# Two characters this alike are one person who was split by mistake.
ALIKE_ENOUGH_TO_MERGE = 0.66
MOST_WEIGHT = 15
MOST_CHARACTERS = 12


@dataclass(eq=False)
class Character:
    """Somebody who speaks in the video, and the English voice they were given."""

    number: int
    voiceprint: Voiceprint
    english_voice: str
    lines_heard: int = 0
    last_spoke: int = 0
    # The typical pitch of each line, as one line alone can be a shout or a whisper.
    line_pitches: list[float] = field(default_factory=list)

    @property
    def pitch_hz(self) -> float | None:
        """The typical pitch of this character, if known."""
        return statistics.median(self.line_pitches) if self.line_pitches else None

    def learn(self, voiceprint: Voiceprint) -> None:
        """Improve the voiceprint with another whole line."""
        weight = min(self.lines_heard, MOST_WEIGHT)
        self.voiceprint = normalised(np.asarray(self.voiceprint * weight + voiceprint, np.float32))
        self.lines_heard += 1


class CharacterMemory:
    """The characters heard so far, most recent speaker first."""

    def __init__(self) -> None:
        """Start without any characters."""
        self._characters: list[Character] = []
        self._turn = 0
        self._next_number = 1

    @property
    def recent(self) -> list[Character]:
        """All characters, those who spoke last first."""
        return sorted(self._characters, key=lambda one: one.last_spoke, reverse=True)

    def find(self, voiceprint: Voiceprint, least_similarity: float) -> Character | None:
        """Return the most similar character, if anyone is similar enough."""
        best = max(
            self._characters,
            key=lambda character: similarity(character.voiceprint, voiceprint),
            default=None,
        )
        if best is None or similarity(best.voiceprint, voiceprint) < least_similarity:
            return None
        return best

    def add(self, voiceprint: Voiceprint, english_voice: str) -> Character:
        """Remember somebody new, forgetting who matters least if there are too many."""
        if len(self._characters) >= MOST_CHARACTERS:
            self.remove(min(self._characters, key=lambda one: (one.lines_heard, one.last_spoke)))
        character = Character(self._next_number, voiceprint, english_voice)
        self._next_number += 1
        self._characters.append(character)
        return character

    def remove(self, character: Character) -> None:
        """Forget somebody who turned out to be another character."""
        self._characters.remove(character)

    def merge_with_double(self, character: Character) -> None:
        """Join a character with another one that turns out to be the same person."""
        others = [other for other in self._characters if other is not character]
        double = max(
            others,
            key=lambda other: similarity(other.voiceprint, character.voiceprint),
            default=None,
        )
        if (
            double is None
            or similarity(double.voiceprint, character.voiceprint) < ALIKE_ENOUGH_TO_MERGE
        ):
            return
        kept, dropped = sorted((character, double), key=lambda one: one.lines_heard, reverse=True)
        lines = kept.lines_heard + dropped.lines_heard
        kept.voiceprint = normalised(
            np.asarray(
                kept.voiceprint * kept.lines_heard + dropped.voiceprint * dropped.lines_heard,
                np.float32,
            )
        )
        kept.line_pitches += dropped.line_pitches
        kept.lines_heard, kept.last_spoke = lines, max(kept.last_spoke, dropped.last_spoke)
        self.remove(dropped)

    def speaks_now(self, character: Character) -> None:
        """Note who speaks, as the same people usually speak next."""
        self._turn += 1
        character.last_spoke = self._turn

    def __contains__(self, character: Character) -> bool:
        """Whether this character is still remembered."""
        return character in self._characters
