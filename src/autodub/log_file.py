"""Writes problems to a log file, one for each process."""

from __future__ import annotations

import logging

from autodub.settings import SETTINGS_FOLDER


def log_to_file(process_name: str) -> None:
    """Send this process's log messages to its own file, starting afresh."""
    SETTINGS_FOLDER.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=SETTINGS_FOLDER / f"{process_name}.log",
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
