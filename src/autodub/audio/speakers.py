"""Plays sound on the output device chosen in Windows, and follows when it changes."""

from __future__ import annotations

import logging
from _ctypes import COMError
from collections.abc import Callable

import sounddevice
from pycaw.pycaw import AudioUtilities

from autodub.audio.sound import CHANNELS, SAMPLE_RATE, Samples

BUFFER_SECONDS = 0.03

logger = logging.getLogger(__name__)


class FollowingSpeakers:
    """An output stream that moves along with the Windows default output device."""

    def __init__(self, next_sound: Callable[[int], Samples]) -> None:
        """Play what ``next_sound`` returns when asked for a number of samples."""
        self._next_sound = next_sound
        self._stream: sounddevice.OutputStream | None = None
        self._device_id: str | None = None
        self.device_name = ""

    def follow_windows(self) -> None:
        """Start playing, or move to another device if the user has chosen one."""
        wanted_id, wanted_name = _windows_output_device()
        if wanted_id == self._device_id:
            return
        self.stop()
        if wanted_id is None:
            return
        # The sound library only notices new devices when it starts, so it is restarted.
        sounddevice._terminate()
        sounddevice._initialize()
        host = next(api for api in sounddevice.query_hostapis() if "WASAPI" in api["name"])
        try:
            self._stream = sounddevice.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                latency=BUFFER_SECONDS,
                device=host["default_output_device"],
                extra_settings=sounddevice.WasapiSettings(auto_convert=True),
                callback=self._fill,
            )
            self._stream.start()
        except sounddevice.PortAudioError:
            # Bluetooth devices may need a moment after connecting. The next call tries again.
            logger.exception("Could not play on %s yet", wanted_name)
            self.stop()
            return
        self._device_id, self.device_name = wanted_id, wanted_name

    @property
    def delay_ms(self) -> float:
        """How long the device takes to play what it is given."""
        return float(self._stream.latency) * 1000 if self._stream else 0.0

    def stop(self) -> None:
        """Stop playing."""
        if self._stream is not None:
            self._stream.close()
        self._stream, self._device_id, self.device_name = None, None, ""

    def _fill(
        self,
        output: Samples,
        sample_count: int,
        _time: object,
        _status: sounddevice.CallbackFlags,
    ) -> None:
        output[:] = self._next_sound(sample_count)


def _windows_output_device() -> tuple[str | None, str]:
    """Return the identifier and name of the output device chosen in Windows."""
    try:
        device = AudioUtilities.GetSpeakers()
        return device.id, device.FriendlyName
    except COMError:
        return None, ""
