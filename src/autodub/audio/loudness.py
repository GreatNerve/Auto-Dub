"""Makes each English line as loud as the original line was, compared with the scene."""

from __future__ import annotations

import statistics
from collections import deque

import numpy as np

from autodub.audio.sound import Samples, milliseconds_to_samples

# Quieter than this, nobody is speaking.
QUIETEST_VOICE = 0.004
QUIETEST_SPEECH, LOUDEST_SPEECH = 0.012, 0.15
SPEECH_LOUDNESS_AT_START = 0.04
# The loudness of the scene is that of the last voiced pieces of this length.
SCENE_PIECE_MS = 200
REMEMBERED_STEPS = 60
# A line is measured in frames of this length, leaving out those without a voice.
FRAME_MS = 20
REMEMBERED_FRAMES = 1500
# Less voice than this says nothing about a line.
FEWEST_LINE_FRAMES = 5
# Players show a subtitle this much later than its sound can be recorded.
SOUND_AHEAD_SECONDS = 0.3
REMEMBERED_LINES = 20
# With fewer lines, nobody knows yet how loud a usual one is.
LINES_BEFORE_FOLLOWING = 3
# A line is measured without its pauses, speech with them, which makes it this much quieter.
PAUSES_DB = 1.6
# Only the start of a line has been heard, so only part of the difference is followed.
FOLLOWED_SHARE = 0.8
# A whisper must stay clear over the music, and a shout must not startle.
MOST_QUIETER_DB, MOST_LOUDER_DB = 5.0, 6.0
# Speech is never made so loud that its peaks pass this.
HIGHEST_PEAK = 0.9


def loudness(sound: Samples) -> float:
    """Return the average loudness, where 1.0 is the most possible."""
    return float(np.sqrt(np.mean(sound**2))) if len(sound) else 0.0


class VoiceLoudness:
    """Follows how loud the original voices are, in the scene and in each line."""

    def __init__(self) -> None:
        """Start with a typical loudness."""
        self._voice_levels: deque[float] = deque(maxlen=REMEMBERED_STEPS)
        self._unmeasured: list[Samples] = []
        # When each voiced frame ended, and its mean square.
        self._frames: deque[tuple[float, float]] = deque(maxlen=REMEMBERED_FRAMES)
        # In decibels.
        self._line_levels: deque[float] = deque(maxlen=REMEMBERED_LINES)
        self._line_began_at: float | None = None

    def hear(self, original_voice: Samples, ended_at: float) -> None:
        """Remember the loudness of the original voice that was recorded up to ``ended_at``."""
        self._hear_scene(original_voice)
        frame = milliseconds_to_samples(FRAME_MS)
        count = len(original_voice) // frame
        for index in range(count):
            part = original_voice[index * frame : (index + 1) * frame]
            if loudness(part) > QUIETEST_VOICE:
                frame_ended_at = ended_at - (count - 1 - index) * FRAME_MS / 1000
                self._frames.append((frame_ended_at, float(np.mean(part**2))))

    def match(self, speech: Samples, line_began_at: float | None = None) -> Samples:
        """Return the speech at the loudness of the original voices.

        With ``line_began_at``, the time at which the subtitle of the line appeared, the speech
        is also louder or quieter than usual, as the original line was.
        """
        spoken_level = loudness(speech)
        if spoken_level == 0:
            return speech
        wanted = (
            statistics.median(self._voice_levels)
            if self._voice_levels
            else SPEECH_LOUDNESS_AT_START
        )
        if line_began_at is not None:
            wanted = self._line_loudness(line_began_at, wanted)
        wanted = min(max(wanted, QUIETEST_SPEECH), LOUDEST_SPEECH)
        gain = min(wanted / spoken_level, HIGHEST_PEAK / float(np.abs(speech).max()))
        return speech * np.float32(gain)

    def forget(self) -> None:
        """Start afresh, for example with another video."""
        self._voice_levels.clear()
        self._unmeasured.clear()
        self._frames.clear()
        self._line_levels.clear()
        self._line_began_at = None

    def _hear_scene(self, original_voice: Samples) -> None:
        # In pieces of one length, however long the steps of the voice remover are.
        self._unmeasured.append(original_voice)
        if sum(map(len, self._unmeasured)) < milliseconds_to_samples(SCENE_PIECE_MS):
            return
        level = loudness(np.concatenate(self._unmeasured))
        self._unmeasured.clear()
        if level > QUIETEST_VOICE:
            self._voice_levels.append(level)

    def _line_loudness(self, began_at: float, scene_loudness: float) -> float:
        """Return how loud to speak a line that has just begun."""
        start = began_at - SOUND_AHEAD_SECONDS
        if self._line_began_at is not None and began_at > self._line_began_at:
            # The last line has been heard completely by now.
            last = self._level_between(self._line_began_at - SOUND_AHEAD_SECONDS, start)
            if last is not None:
                self._line_levels.append(last)
        self._line_began_at = began_at
        if len(self._line_levels) < LINES_BEFORE_FOLLOWING:
            return scene_loudness
        usual = statistics.median(self._line_levels)
        level = self._level_between(start, float("inf"))
        offset = 0.0 if level is None else FOLLOWED_SHARE * (level - usual)
        offset = min(max(offset, -MOST_QUIETER_DB), MOST_LOUDER_DB)
        return float(10 ** ((usual - PAUSES_DB + offset) / 20))

    def _level_between(self, start: float, end: float) -> float | None:
        """Return the level in decibels of the voice heard between two moments."""
        squares = [square for ended_at, square in self._frames if start < ended_at <= end]
        if len(squares) < FEWEST_LINE_FRAMES:
            return None
        return float(10 * np.log10(statistics.fmean(squares)))
