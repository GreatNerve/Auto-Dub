"""Speaks lines in order and keeps up with the video."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.settings import SpeechSettings
from autodub.speech.pace import SpeechPace
from autodub.speech.speech_engine import FASTEST_NATURAL_SPEED, SpeechEngine
from autodub.speech.time_compression import compress_time
from autodub.speech.voice_chooser import VoiceChooser
from autodub.subtitle_line import SubtitleLine

BACKLOG_FOR_FULL_CATCH_UP_SECONDS = 1.5
IGNORED_BACKLOG_SECONDS = 0.2
# Lines wait here rather than in the mixer, so that outdated ones can still be dropped.
MOST_PREPARED_SECONDS = 1.0

logger = logging.getLogger(__name__)


def catch_up_factor(backlog_seconds: float, fastest: float) -> float:
    """Return how much faster than usual to speak when speech has fallen behind."""
    behind = max(0.0, backlog_seconds - IGNORED_BACKLOG_SECONDS)
    share = min(1.0, behind / (BACKLOG_FOR_FULL_CATCH_UP_SECONDS - IGNORED_BACKLOG_SECONDS))
    return 1 + share * (fastest - 1)


class Narrator:
    """Turns lines into speech in the background and passes the sound on."""

    def __init__(
        self,
        engine: SpeechEngine,
        chooser: VoiceChooser,
        pace: SpeechPace,
        settings: SpeechSettings,
        play: Callable[[Samples], None],
    ) -> None:
        """Start the background thread."""
        self._engine = engine
        self._chooser = chooser
        self._pace = pace
        self._settings = settings
        self._play = play
        self._waiting: deque[SubtitleLine] = deque()
        self._changed = threading.Condition()
        self._closing = False
        self._speech_ends_at = 0.0
        self.dropped_lines = 0
        self.last_start_delay_ms = 0.0
        self._voice_workers = ThreadPoolExecutor(2, "voice")
        self._thread = threading.Thread(target=self._work, name="narrator", daemon=True)
        self._thread.start()

    def say(self, line: SubtitleLine) -> None:
        """Queue a line, dropping the oldest ones if too many are waiting."""
        with self._changed:
            self._waiting.append(line)
            while len(self._waiting) > self._settings.longest_waiting_lines:
                self._waiting.popleft()
                self.dropped_lines += 1
            self._changed.notify()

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
        self._voice_workers.shutdown()

    def _work(self) -> None:
        while (line := self._next_line()) is not None:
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
        # The original voice is heard too late to choose first, so both voices are prepared.
        speed = self._pace.speed()
        voices = {self._settings.male_voice, self._settings.female_voice}
        prepared = {
            voice: self._voice_workers.submit(self._engine.speak, line.text, voice, speed)
            for voice in voices
        }
        finished = {voice: speech.result() for voice, speech in prepared.items()}
        speech = finished[self._chooser.choose(line.appeared_at)]

        now = time.monotonic()
        catch_up = catch_up_factor(self._speech_ends_at - now, self._settings.fastest_catch_up)
        beyond_natural = max(1.0, speed / FASTEST_NATURAL_SPEED)
        speech = compress_time(speech, catch_up * beyond_natural)
        starts_at = max(now, self._speech_ends_at)
        self._speech_ends_at = starts_at + len(speech) / SAMPLE_RATE
        self.last_start_delay_ms = (time.time() - line.appeared_at + starts_at - now) * 1000
        self._play(speech)
