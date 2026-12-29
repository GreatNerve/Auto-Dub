"""Speaks lines in order and keeps up with the video."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.tempo import change_tempo
from autodub.settings import SpeechSettings
from autodub.speech.delivery import NEUTRAL, Delivery
from autodub.speech.pace import SpeechPace
from autodub.speech.speech_engine import SpeechEngine
from autodub.subtitle_line import SubtitleLine

BACKLOG_FOR_FULL_CATCH_UP_SECONDS = 1.5
IGNORED_BACKLOG_SECONDS = 0.2
# Lines wait here rather than in the mixer, so that outdated ones can still be dropped.
MOST_PREPARED_SECONDS = 1.0
# Preparing a line takes about this long, so the rest of the last line should end by then.
PREPARING_SECONDS = 0.4
# More than this is heard as a sudden jump in the middle of a sentence.
FASTEST_HURRY = 1.35
# Two different people may speak at the same time for this long, as in a real conversation.
LONGEST_OVERLAP_SECONDS = 0.25

logger = logging.getLogger(__name__)


def catch_up_factor(backlog_seconds: float, fastest: float) -> float:
    """Return how much faster than usual to speak when speech has fallen behind."""
    behind = max(0.0, backlog_seconds - IGNORED_BACKLOG_SECONDS)
    share = min(1.0, behind / (BACKLOG_FOR_FULL_CATCH_UP_SECONDS - IGNORED_BACKLOG_SECONDS))
    return 1 + share * (fastest - 1)


def hurry_factor(rest_seconds: float) -> float:
    """Return how much to speed up the rest of a line when the next one appears."""
    return min(max(rest_seconds / PREPARING_SECONDS, 1.0), FASTEST_HURRY)


class VoiceSource(Protocol):
    """Anything that can decide who speaks a line."""

    def choose(self, line: SubtitleLine) -> str:
        """Return the voice for a line that has just started."""

    def delivery(self) -> Delivery:
        """Return how to act the line for which a voice was chosen last."""


class Narrator:
    """Turns lines into speech in the background and passes the sound on."""

    def __init__(
        self,
        engine: SpeechEngine,
        voices: VoiceSource,
        pace: SpeechPace,
        settings: SpeechSettings,
        play: Callable[[Samples, float, float | None], None],
        hurry: Callable[[float], None],
    ) -> None:
        """Start the background thread."""
        self._engine = engine
        self._voices = voices
        self._pace = pace
        self._settings = settings
        self._play = play
        self._hurry = hurry
        self._is_hurried = False
        self._waiting: deque[SubtitleLine] = deque()
        self._changed = threading.Condition()
        self._closing = False
        self._speech_ends_at = 0.0
        self.dropped_lines = 0
        self.last_start_delay_ms = 0.0
        self.last_speed = 0.0
        self.last_voice = ""
        self._thread = threading.Thread(target=self._work, name="narrator", daemon=True)
        self._thread.start()

    def say(self, line: SubtitleLine) -> None:
        """Queue a line, dropping the oldest ones if too many are waiting."""
        with self._changed:
            self._hurry_last_line()
            self._waiting.append(line)
            while len(self._waiting) > self._settings.longest_waiting_lines:
                self._waiting.popleft()
                self.dropped_lines += 1
            self._changed.notify()

    def _hurry_last_line(self) -> None:
        """Speed up what is left of the last line, but only once, so it stays clear."""
        now = time.monotonic()
        rest_seconds = self._speech_ends_at - now
        factor = hurry_factor(rest_seconds)
        if factor > 1 and not self._is_hurried:
            self._is_hurried = True
            self._speech_ends_at = now + rest_seconds / factor
            self._hurry(factor)

    def forget_waiting_lines(self) -> None:
        """Drop everything not yet spoken."""
        with self._changed:
            self._waiting.clear()
        self._speech_ends_at = 0.0

    def close(self) -> None:
        """End the background thread."""
        with self._changed:
            self._closing = True
            self._changed.notify()
        self._thread.join()

    def _work(self) -> None:
        while (line := self._next_line()) is not None:
            if time.time() - line.appeared_at > self._settings.latest_start_seconds:
                self.dropped_lines += 1
                continue
            try:
                self._speak(line)
            except Exception:
                logger.exception("Could not speak a line")

    def _next_line(self) -> SubtitleLine | None:
        with self._changed:
            while not self._closing:
                too_early_by = self._speech_ends_at - time.monotonic() - MOST_PREPARED_SECONDS
                if self._waiting and too_early_by <= 0:
                    return self._waiting.popleft()
                self._changed.wait(too_early_by if self._waiting else None)
            return None

    def _speak(self, line: SubtitleLine) -> None:
        speed = self._pace.speed(line.text)
        voice = self._voices.choose(line)
        delivery = self._voices.delivery() if self._settings.follow_acting else NEUTRAL
        speech = self._engine.speak(line.text, voice, speed, delivery)

        with self._changed:
            now = time.monotonic()
            rest_seconds = max(0.0, self._speech_ends_at - now)
            overlap = min(rest_seconds, LONGEST_OVERLAP_SECONDS) if voice != self.last_voice else 0
            wait_seconds = rest_seconds - overlap
            catch_up = catch_up_factor(wait_seconds, self._settings.fastest_catch_up)
            if any(later.appeared_at > line.appeared_at for later in self._waiting):
                # The next subtitle is already there, so this line is late.
                catch_up = self._settings.fastest_catch_up
            speech = change_tempo(speech, catch_up)
            self._speech_ends_at = now + max(rest_seconds, wait_seconds + len(speech) / SAMPLE_RATE)
            self._is_hurried = False
            self._play(speech, overlap, line.appeared_at if self._settings.follow_acting else None)
        self.last_start_delay_ms = (time.time() - line.appeared_at + wait_seconds) * 1000
        self.last_speed = speed * catch_up
        self.last_voice = voice
