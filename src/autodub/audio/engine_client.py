"""Starts the audio process and talks to it.

This file must stay light: it never loads the large libraries that only the audio process needs.
"""

from __future__ import annotations

import atexit
import multiprocessing
import queue
from multiprocessing.queues import Queue
from pathlib import Path

from autodub.audio.messages import Command, Event, Quit
from autodub.settings import Settings


def _run_in_audio_process(
    model_path: Path, settings: Settings, commands: Queue[Command], events: Queue[Event]
) -> None:
    # Loaded here, inside the new process, so that the window opens without waiting for it.
    from autodub.audio.engine import run_audio_engine

    run_audio_engine(model_path, settings, commands, events)


class AudioEngineClient:
    """Starts the audio process and talks to it from the application."""

    def __init__(self, model_path: Path, settings: Settings) -> None:
        """Start the audio process, which then loads its model."""
        context = multiprocessing.get_context("spawn")
        self._commands: Queue[Command] = context.Queue()
        self._events: Queue[Event] = context.Queue()
        self._process = context.Process(
            target=_run_in_audio_process,
            args=(model_path, settings, self._commands, self._events),
            daemon=True,
        )
        self._process.start()
        # If the application fails, this runs before Python would end the audio process by force,
        # so that the player still gets its volume back.
        atexit.register(self.close)

    def send(self, command: Command) -> None:
        """Send a command to the audio process."""
        self._commands.put(command)

    def next_event(self, timeout_seconds: float) -> Event | None:
        """Return the next event, or None if there is none in time."""
        try:
            return self._events.get(timeout=timeout_seconds)
        except queue.Empty:
            return None

    @property
    def is_running(self) -> bool:
        """Whether the audio process is alive."""
        return self._process.is_alive()

    def close(self, timeout_seconds: float = 5) -> None:
        """End the audio process, letting it restore the player's volume first."""
        atexit.unregister(self.close)
        self.send(Quit())
        self._process.join(timeout_seconds)
        if self._process.is_alive():
            self._process.terminate()
