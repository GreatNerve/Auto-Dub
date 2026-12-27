"""A keyboard shortcut that works while another application is in front."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray, QCoreApplication

USER32 = ctypes.WinDLL("user32")
HOTKEY_MESSAGE = 0x0312
HOTKEY_NUMBER = 1
NO_REPEAT = 0x4000
MODIFIERS = {"ALT": 0x1, "CTRL": 0x2, "SHIFT": 0x4, "META": 0x8}
FIRST_FUNCTION_KEY = 0x70


def parse_hotkey(text: str) -> tuple[int, int] | None:
    """Turn text such as ``Ctrl+Alt+B`` into Windows modifier and key codes."""
    *modifier_names, key = text.upper().split("+")
    if any(name not in MODIFIERS for name in modifier_names):
        return None
    modifiers = sum(MODIFIERS[name] for name in modifier_names)
    if len(key) == 1 and key.isascii() and key.isalnum():
        return modifiers, ord(key)
    if key.startswith("F") and key[1:].isdigit():
        return modifiers, FIRST_FUNCTION_KEY + int(key[1:]) - 1
    return None


class GlobalHotkey(QAbstractNativeEventFilter):
    """Calls a function whenever the shortcut is pressed."""

    def __init__(self, pressed: Callable[[], None]) -> None:
        """Prepare without a shortcut."""
        super().__init__()
        self._pressed = pressed
        application = QCoreApplication.instance()
        if application is not None:
            application.installNativeEventFilter(self)

    def assign(self, text: str) -> bool:
        """Use a new shortcut. Returns False if it is invalid or already taken."""
        self.release()
        codes = parse_hotkey(text)
        if codes is None:
            return False
        modifiers, key = codes
        return bool(USER32.RegisterHotKey(None, HOTKEY_NUMBER, modifiers | NO_REPEAT, key))

    def release(self) -> None:
        """Give the shortcut back to Windows."""
        USER32.UnregisterHotKey(None, HOTKEY_NUMBER)

    def nativeEventFilter(  # noqa: N802
        self, _event_type: QByteArray | bytes | bytearray | memoryview, message: int
    ) -> tuple[bool, int]:
        """Look for the shortcut among the Windows messages."""
        if wintypes.MSG.from_address(int(message)).message == HOTKEY_MESSAGE:
            self._pressed()
            return True, 0
        return False, 0
