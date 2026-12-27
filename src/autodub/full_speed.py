"""Keeps Windows from slowing the application down while the video has the focus."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

import psutil

PROCESS_POWER_THROTTLING = 4
# Lower clock speed for windows in the background, and coarser timers for covered windows.
SLOWER_EXECUTION, COARSER_TIMERS = 1, 4


class _PowerThrottling(ctypes.Structure):
    _fields_ = (
        ("version", wintypes.ULONG),
        ("controlled", wintypes.ULONG),
        ("enabled", wintypes.ULONG),
    )


def run_at_full_speed() -> None:
    """Ask Windows to treat this process as if its window were in front."""
    psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    throttling = _PowerThrottling(1, SLOWER_EXECUTION | COARSER_TIMERS, 0)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    # Older versions of Windows do not know this option, and do not slow anything down either.
    kernel.SetProcessInformation(
        kernel.GetCurrentProcess(),
        PROCESS_POWER_THROTTLING,
        ctypes.byref(throttling),
        ctypes.sizeof(throttling),
    )
