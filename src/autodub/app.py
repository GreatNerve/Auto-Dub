"""Starts the application."""

from __future__ import annotations

import ctypes
import multiprocessing
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from autodub.log_file import log_to_file
from autodub.settings import Settings
from autodub.ui.main_window import MainWindow

ICON_FILE = Path(__file__).parent / "ui" / "assets" / "app_icon.svg"
# Windows groups taskbar buttons by this name. Without it, Python's own icon would be shown.
WINDOWS_APPLICATION_NAME = "AutoDub.AutoDub"


def main() -> None:
    """Open the main window and run until it is closed."""
    multiprocessing.freeze_support()
    log_to_file("app")
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APPLICATION_NAME)
    application = QApplication(sys.argv)
    application.setWindowIcon(QIcon(str(ICON_FILE)))
    window = MainWindow(Settings.load())
    window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
