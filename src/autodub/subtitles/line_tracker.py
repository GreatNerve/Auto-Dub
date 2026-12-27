"""Decides which subtitle text is new and worth speaking."""

from __future__ import annotations

import difflib
import re

SAME_TEXT_SIMILARITY = 0.8

SOUND_NOTE = re.compile(r"\[[^\]]*\]?|\([^)]*\)?|（[^）]*）?")
MUSIC_LINE = re.compile(r"[♪♫♬]")
SPEAKER_LABEL = re.compile(r"^\s*[A-Z][A-Z0-9 .'-]{1,24}:\s*")
SPEAKER_DASH = re.compile(r"^\s*[-–—]\s*")
SPACES = re.compile(r"\s+")
PLAYER_CLOCK = re.compile(r"^[\d:/\s.]*\d:\d\d[\d:/\s.]*$")
# Reading sometimes sees a speck between two words as a comma or full stop.
SPECK_BETWEEN_WORDS = re.compile(r"(?<=[a-z])[.,](?=[a-z])")
STRAY_DIGIT = re.compile(r"^\d+$|(?<=[.!?]) \d{1,2}$")
# The edges of a decorated box around the text look like the same number on both sides.
BOX_EDGES = re.compile(r"^(\d{1,2}) (.+) \1$")
# Background drawings are sometimes misread as Chinese or Japanese characters.
NOT_ENGLISH = re.compile(r"[\u2e80-\u9fff\uac00-\ud7ff\uf900-\uffef]+")
ANY_LETTER_OR_DIGIT = re.compile(r"[^\W_]")


def clean_line(line: str) -> str:
    """Remove what is not spoken, such as sound notes, speaker names and the player's clock."""
    if MUSIC_LINE.search(line) or PLAYER_CLOCK.match(line):
        return ""
    spoken = NOT_ENGLISH.sub(" ", SPEAKER_LABEL.sub("", SOUND_NOTE.sub(" ", line)))
    spoken = SPACES.sub(" ", SPECK_BETWEEN_WORDS.sub(" ", spoken)).strip()
    spoken = STRAY_DIGIT.sub("", BOX_EDGES.sub(r"\2", spoken))
    return spoken if ANY_LETTER_OR_DIGIT.search(spoken) else ""


def is_same_text(first: str, second: str) -> bool:
    """Whether two readings are the same text apart from small reading mistakes."""
    first, second = (
        "".join(ANY_LETTER_OR_DIGIT.findall(text)).casefold() for text in (first, second)
    )
    if first == second:
        return True
    return (
        difflib.SequenceMatcher(None, first, second, autojunk=False).ratio() >= SAME_TEXT_SIMILARITY
    )


class LineTracker:
    """Remembers the lines on screen so that each is spoken once."""

    def __init__(self) -> None:
        """Start with an empty screen."""
        self._visible_lines: list[str] = []

    def update(self, lines: list[str]) -> list[str]:
        """Take the lines now on screen and return the new things to say, one per speaker."""
        spoken_lines = [cleaned for line in lines if (cleaned := clean_line(line))]
        new_lines = [
            line
            for line in spoken_lines
            if not any(is_same_text(line, visible) for visible in self._visible_lines)
        ]
        self._visible_lines = spoken_lines
        return _join_by_speaker(new_lines)

    def screen_is_empty(self) -> None:
        """Forget the visible lines, so that the same words can be spoken again."""
        self._visible_lines = []


def _join_by_speaker(lines: list[str]) -> list[str]:
    """Join lines into sentences, starting a new one wherever a dash marks a new speaker."""
    sentences: list[str] = []
    for line in lines:
        text = SPEAKER_DASH.sub("", line)
        if sentences and text == line:
            sentences[-1] += " " + text
        else:
            sentences.append(text)
    return sentences
