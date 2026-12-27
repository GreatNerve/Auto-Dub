"""Keeps the last seconds of sound, so that any moment of them can be looked up."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from autodub.audio.sound import SAMPLE_RATE, Samples

KEPT_SECONDS = 15


class RecentSound:
    """Mono sound with the time at which it was heard."""

    def __init__(self) -> None:
        """Start without any sound."""
        self._lock = threading.Lock()
        self._blocks: deque[tuple[float, Samples]] = deque()

    def add(self, ended_at: float, sound: Samples) -> None:
        """Add the newest sound and drop what is too old."""
        with self._lock:
            self._blocks.append((ended_at, sound))
            while self._blocks[0][0] < ended_at - KEPT_SECONDS:
                self._blocks.popleft()

    def between(self, start: float, end: float) -> Samples:
        """Return what was heard between two moments, as far as it is known."""
        with self._lock:
            parts = [
                (ended_at - len(sound) / SAMPLE_RATE, ended_at, sound)
                for ended_at, sound in self._blocks
                if ended_at > start and ended_at - len(sound) / SAMPLE_RATE < end
            ]
        if not parts:
            return np.zeros(0, np.float32)
        first_start, last_end = parts[0][0], parts[-1][1]
        sound = np.concatenate([sound for *_, sound in parts])
        skipped = max(0, round((start - first_start) * SAMPLE_RATE))
        extra = max(0, round((last_end - end) * SAMPLE_RATE))
        return sound[skipped : len(sound) - extra]
