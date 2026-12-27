"""Makes speech faster without making it higher."""

from __future__ import annotations

import numpy as np

from autodub.audio.sound import Samples, milliseconds_to_samples

WINDOW_MS = 30
SEARCH_MS = 8


def compress_time(speech: Samples, factor: float) -> Samples:
    """Shorten mono speech by ``factor`` while keeping its pitch.

    Short overlapping windows are placed closer together. Each is shifted a little to where
    it best continues the previous one, so that no clicks or echoes appear.
    """
    window = milliseconds_to_samples(WINDOW_MS) // 2 * 2
    search = milliseconds_to_samples(SEARCH_MS)
    hop = window // 2
    window_count = int((len(speech) - window - 2 * search) / (hop * factor))
    if factor <= 1 or window_count < 2:  # noqa: PLR2004
        return speech
    shape = np.hanning(window + 1)[:window].astype(np.float32)
    output = np.zeros(window_count * hop + hop, np.float32)
    position = 0
    for index in range(window_count):
        if index:
            continuation = speech[position + hop : position + hop + window]
            earliest = int(index * hop * factor)
            region = speech[earliest : earliest + 2 * search + window]
            match = np.correlate(region, continuation[: len(region)], "valid")
            position = earliest + int(np.argmax(match))
        output[index * hop : index * hop + window] += speech[position : position + window] * shape
    return output
