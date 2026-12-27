"""Takes live pictures of one window, even while other windows cover it."""

from __future__ import annotations

import threading
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from windows_capture import CaptureControl, Frame, InternalCaptureControl, WindowsCapture

# Rows, columns, and blue, green and red.
Picture: TypeAlias = NDArray[np.uint8]
Area: TypeAlias = tuple[float, float, float, float]

DARKEST_VISIBLE_BRIGHTNESS = 8
SHORTEST_PICTURE_INTERVAL_MS = 30


def crop_to_area(picture: Picture, area: Area) -> Picture:
    """Cut out an area given as left, top, right and bottom fractions of the picture."""
    height, width = picture.shape[:2]
    left, top, right, bottom = area
    return picture[
        round(top * height) : max(round(bottom * height), round(top * height) + 1),
        round(left * width) : max(round(right * width), round(left * width) + 1),
    ]


def is_black(picture: Picture) -> bool:
    """Whether nothing at all is visible, as with copy-protected video."""
    return int(picture[::4, ::4].max(initial=0)) < DARKEST_VISIBLE_BRIGHTNESS


class WindowCapture:
    """Keeps the newest picture of a window."""

    def __init__(self, window_handle: int) -> None:
        """Prepare to capture the given window."""
        self._newest: Picture | None = None
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._control: CaptureControl | None = None
        self._capture = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=SHORTEST_PICTURE_INTERVAL_MS,
            window_hwnd=window_handle,
        )
        self._capture.frame_handler = self._keep_newest
        self._capture.closed_handler = self._closed.set

    def start(self) -> None:
        """Start taking pictures in the background."""
        self._control = self._capture.start_free_threaded()

    def stop(self) -> None:
        """Stop taking pictures."""
        if self._control is not None and not self._closed.is_set():
            self._control.stop()

    @property
    def window_was_closed(self) -> bool:
        """Whether the window no longer exists."""
        return self._closed.is_set()

    def newest_picture(self) -> Picture | None:
        """Return the newest picture, or None before the first one."""
        with self._lock:
            return self._newest

    def _keep_newest(self, frame: Frame, _control: InternalCaptureControl) -> None:
        picture = frame.frame_buffer[:, :, :3].copy()
        with self._lock:
            self._newest = picture
