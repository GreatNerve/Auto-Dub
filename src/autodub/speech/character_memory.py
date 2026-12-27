"""Learns the characters of a video by itself, by grouping lines that sound alike.

Every line heard is kept. After each new line all of them are grouped afresh, so that an early
mistake is corrected once more is known, and somebody who returns is recognised by everything
they have said before.
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage

from autodub.speech.voiceprint import Voiceprint, normalised

# Tuned with random conversations between 18 Japanese voice actors, see the design document.
FARTHEST_WITHIN_GROUP = 1.7
LEAST_ALIKE = 0.0
MOST_LINES = 200
# With few lines, their average is not yet typical for the voices of the video.
LINES_BEFORE_AVERAGE_COUNTS = 2
# How much it matters that two voices are both female or both male.
GENDER_WEIGHT = 0.39
GENDER_CLEARNESS = 1.5
# Beyond this, a voice is clearly a woman's or a man's.
CLEAR_FEMININITY = 1.0


@dataclass(frozen=True)
class VoiceSound:
    """What a piece of speech sounds like."""

    voiceprint: Voiceprint
    # Above zero for a woman, below zero for a man.
    femininity: float


@dataclass(eq=False)
class Character:
    """Somebody who speaks in the video, and the English voice they were given."""

    number: int
    english_voice: str = ""


class CharacterMemory:
    """The characters heard so far."""

    def __init__(self) -> None:
        """Start without any characters."""
        self._lines: list[tuple[VoiceSound, Character]] = []
        self._next_number = 1

    @property
    def characters(self) -> list[Character]:
        """All characters, those who spoke last first."""
        return list(dict.fromkeys(character for _, character in reversed(self._lines)))

    def new_character(self) -> Character:
        """Return somebody new, who is remembered from their first whole line on."""
        character = Character(self._next_number)
        self._next_number += 1
        return character

    def recognise(self, sound: VoiceSound) -> Character | None:
        """Return the known character who sounds most like this, or None if nobody does."""
        if not self._lines:
            return None
        average = self._average_voiceprint()
        known = _positions([line for line, _ in self._lines], average)
        heard = _positions([sound], average)[0]
        likeness = {}
        for character in self.characters:
            if self._clearly_differs(sound.femininity, character):
                continue
            theirs = [speaker is character for _, speaker in self._lines]
            likeness[character] = float(heard @ normalised(known[theirs].mean(axis=0)))
        best = max(likeness, key=lambda character: likeness[character], default=None)
        return best if best is not None and likeness[best] >= LEAST_ALIKE else None

    def learn(self, sound: VoiceSound, guess: Character) -> Character:
        """Remember a whole line, group all lines afresh and return who really said this one."""
        self._lines = [*self._lines, (sound, guess)][-MOST_LINES:]
        if len(self._lines) > 1:
            self._group()
        return self._lines[-1][1]

    def femininity(self, character: Character) -> list[float]:
        """Return how female each line of a character sounded."""
        return [sound.femininity for sound, speaker in self._lines if speaker is character]

    def _clearly_differs(self, femininity: float, character: Character) -> bool:
        """Whether one is clearly a woman and the other a man, who are never the same person."""
        typical = statistics.fmean(self.femininity(character))
        return abs(femininity) > CLEAR_FEMININITY and femininity * typical < 0

    def _group(self) -> None:
        sounds = [sound for sound, _ in self._lines]
        positions = _positions(sounds, self._average_voiceprint())
        groups = fcluster(linkage(positions, "ward"), FARTHEST_WITHIN_GROUP, "distance")
        speakers = [speaker for _, speaker in self._lines]
        taken: set[Character] = set()
        # The largest groups choose first who they are: whoever said most of their lines.
        for group, _ in Counter(groups.tolist()).most_common():
            members = np.flatnonzero(groups == group)
            candidates = Counter(self._lines[index][1] for index in members).most_common()
            free = [character for character, _ in candidates if character not in taken]
            character = free[0] if free else self.new_character()
            taken.add(character)
            for index in members:
                speakers[index] = character
        self._lines = list(zip(sounds, speakers, strict=True))

    def _average_voiceprint(self) -> NDArray[np.float32]:
        voiceprints = [sound.voiceprint for sound, _ in self._lines]
        total: NDArray[np.float32] = np.sum(voiceprints, axis=0)
        return total / np.float32(len(voiceprints) + LINES_BEFORE_AVERAGE_COUNTS)


def _positions(sounds: list[VoiceSound], average: NDArray[np.float32]) -> NDArray[np.float32]:
    """Place voices in space so that those of one person lie close together.

    What all voices of a video share is taken away, as it only hides who is who.
    """
    voiceprints = normalised(np.stack([sound.voiceprint for sound in sounds]) - average)
    femininity = np.array([sound.femininity for sound in sounds], np.float32)
    gender = GENDER_WEIGHT * np.tanh(femininity / GENDER_CLEARNESS)
    return np.column_stack([voiceprints, gender]).astype(np.float32)
