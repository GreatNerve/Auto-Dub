"""Shared sound types and constants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

SAMPLE_RATE = 48_000
CHANNELS = 2

# Rows are moments in time; stereo sound has two columns, mono sound is one-dimensional.
Samples: TypeAlias = NDArray[np.float32]


@dataclass(frozen=True)
class SeparatedSound:
    """One step of sound, split in two. Adding both parts gives the original."""

    background: Samples
    voice: Samples


def milliseconds_to_samples(milliseconds: float) -> int:
    """Convert a duration to a number of samples."""
    return round(milliseconds * SAMPLE_RATE / 1000)


def samples_to_milliseconds(sample_count: int) -> float:
    """Convert a number of samples to a duration."""
    return sample_count * 1000 / SAMPLE_RATE
