"""Records the sound of one application."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np
from proctap.backends.windows import WindowsBackend

from autodub.audio.player_volume import HIDDEN_VOLUME
from autodub.audio.sound import CHANNELS, SAMPLE_RATE, Samples

# A hidden player cannot be louder than this, so anything louder has not been hidden yet.
LOUDEST_HIDDEN_SAMPLE = HIDDEN_VOLUME * 2
# Windows keeps only a few hundredths of a second, so sound must be fetched all the time.
FETCH_INTERVAL_SECONDS = 0.003


class CaptureError(Exception):
    """The application's sound cannot be recorded."""


def amplify_hidden_sound(recorded: Samples, original_volume: float) -> Samples:
    """Undo the hiding of the player, without ever amplifying sound that was not hidden."""
    if np.abs(recorded).max(initial=0) > LOUDEST_HIDDEN_SAMPLE:
        return recorded
    amplified: Samples = np.clip(recorded * (original_volume / HIDDEN_VOLUME), -1, 1)
    return amplified


class PlayerCapture:
    """Records a process and everything it started, but no other application."""

    def __init__(self, process_id: int) -> None:
        """Prepare to record the given process."""
        self._recorder = WindowsBackend(process_id)
        self._fetched: deque[Samples] = deque()
        self._stopping = threading.Event()
        self._fetcher = threading.Thread(target=self._fetch, name="recorder", daemon=True)
        self._first_sound_at: float | None = None
        self._recorded_samples = 0

    def start(self) -> None:
        """Start recording."""
        self._recorder.start()
        if not self._recorder._native.is_process_specific():
            self._recorder.stop()
            raise CaptureError("Windows cannot record this application separately.")
        self._fetcher.start()

    def read(self) -> Samples | None:
        """Return the next recorded stereo sound, or None if there is none yet."""
        return self._fetched.popleft() if self._fetched else None

    @property
    def missing_seconds(self) -> float:
        """How much less sound arrived than time has passed since the first sound."""
        if self._first_sound_at is None:
            return 0.0
        elapsed = time.perf_counter() - self._first_sound_at
        return max(0.0, elapsed - self._recorded_samples / SAMPLE_RATE)

    def stop(self) -> None:
        """Stop recording."""
        self._stopping.set()
        if self._fetcher.is_alive():
            self._fetcher.join()
        self._recorder.stop()

    def _fetch(self) -> None:
        while not self._stopping.wait(FETCH_INTERVAL_SECONDS):
            while recorded := self._recorder.read():
                if self._first_sound_at is None:
                    self._first_sound_at = time.perf_counter()
                sound = np.frombuffer(recorded, np.float32).reshape(-1, CHANNELS)
                self._recorded_samples += len(sound)
                self._fetched.append(sound)
