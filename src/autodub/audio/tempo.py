"""Makes sound faster or slower without making it higher or lower."""

from __future__ import annotations

import numpy as np

from autodub.audio.sound import Samples, milliseconds_to_samples

WINDOW_MS = 30
SEARCH_MS = 8


def change_tempo(speech: Samples, factor: float) -> Samples:
    """Play mono speech ``factor`` times as fast while keeping its pitch.

    Short overlapping windows are moved closer together or further apart. Each is shifted a
    little to where it best continues the previous one, so that no clicks or echoes appear.
    The first and last moments stay as they are, so that the result joins other sound smoothly.
    """
    window = milliseconds_to_samples(WINDOW_MS) // 2 * 2
    search = milliseconds_to_samples(SEARCH_MS)
    hop = window // 2
    window_count = int((len(speech) - window - 2 * search) / (hop * factor))
    if factor == 1 or window_count < 2:  # noqa: PLR2004
        return speech
    fade_in = np.hanning(window + 1)[:hop].astype(np.float32)
    parts = [speech[:hop]]
    position = 0
    for index in range(1, window_count):
        continuation = speech[position + hop : position + hop + window]
        earliest = int(index * hop * factor)
        region = speech[earliest : earliest + 2 * search + window]
        if len(continuation) < window or len(region) < window:
            break
        match = np.correlate(region, continuation, "valid")
        position = earliest + int(np.argmax(match))
        begins = speech[position : position + hop]
        parts.append(continuation[:hop] * (1 - fade_in) + begins * fade_in)
    parts.append(speech[position + hop :])
    return np.concatenate(parts)
