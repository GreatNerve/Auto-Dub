"""Lists the windows and applications that can be dubbed."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from dataclasses import dataclass

import psutil
from pycaw.pycaw import AudioUtilities

USER32 = ctypes.WinDLL("user32")
DESKTOP_WINDOW_MANAGER = ctypes.WinDLL("dwmapi")
ATTRIBUTE_CLOAKED = 14
EXTENDED_STYLE = -20
TOOL_WINDOW_STYLE = 0x80
WindowCallback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


@dataclass(frozen=True)
class VideoWindow:
    """A window that may show a video."""

    handle: int
    title: str
    process_id: int


@dataclass(frozen=True)
class SoundApplication:
    """An application that has played sound."""

    name: str
    process_id: int


def list_video_windows() -> list[VideoWindow]:
    """Return the visible windows of other applications."""
    windows: list[VideoWindow] = []

    def add_window(handle: int, _parameter: int) -> bool:
        title = _window_title(handle)
        process_id = _window_process(handle)
        if title and process_id != os.getpid() and _is_real_window(handle):
            windows.append(VideoWindow(handle, title, process_id))
        return True

    USER32.EnumWindows(WindowCallback(add_window), 0)
    return windows


def list_sound_applications() -> list[SoundApplication]:
    """Return the applications that have played sound, one entry for each."""
    applications: dict[int, SoundApplication] = {}
    for session in AudioUtilities.GetAllSessions():
        if not session.Process or session.ProcessId == os.getpid():
            continue
        try:
            first = _first_process_of_application(session.Process)
            applications[first.pid] = SoundApplication(first.name(), first.pid)
        except psutil.Error:
            continue
    return sorted(applications.values(), key=lambda application: application.name.casefold())


def _first_process_of_application(process: psutil.Process) -> psutil.Process:
    """Climb from a helper process, as browsers use for sound, to the main one."""
    while (parent := process.parent()) is not None and parent.name() == process.name():
        process = parent
    return process


def _window_title(handle: int) -> str:
    length = USER32.GetWindowTextLengthW(handle)
    title = ctypes.create_unicode_buffer(length + 1)
    USER32.GetWindowTextW(handle, title, length + 1)
    return title.value


def _window_process(handle: int) -> int:
    process_id = wintypes.DWORD()
    USER32.GetWindowThreadProcessId(handle, ctypes.byref(process_id))
    return process_id.value


def _is_real_window(handle: int) -> bool:
    """Whether a person would see this as a window, unlike hidden or helper windows."""
    cloaked = wintypes.DWORD()
    DESKTOP_WINDOW_MANAGER.DwmGetWindowAttribute(
        wintypes.HWND(handle), ATTRIBUTE_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
    )
    is_tool = USER32.GetWindowLongW(handle, EXTENDED_STYLE) & TOOL_WINDOW_STYLE
    return bool(USER32.IsWindowVisible(handle)) and not cloaked.value and not is_tool
