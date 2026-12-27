"""Starts the application."""

from __future__ import annotations

import multiprocessing
import sys

from PySide6.QtWidgets import QApplication

from autodub.log_file import log_to_file
from autodub.settings import Settings
from autodub.ui.main_window import MainWindow


def main() -> None:
    """Open the main window and run until it is closed."""
    multiprocessing.freeze_support()
    log_to_file("app")
    application = QApplication(sys.argv)
    window = MainWindow(Settings.load())
    window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
