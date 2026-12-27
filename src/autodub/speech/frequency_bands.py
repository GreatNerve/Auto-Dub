"""Turns sound into the frequency bands that voice models listen to."""

from __future__ import annotations

import numpy as np
from kaldi_native_fbank import FbankOptions, OnlineFbank
from numpy.typing import NDArray
from scipy.signal import resample_poly

from autodub.audio.sound import SAMPLE_RATE, Samples

MODEL_SAMPLE_RATE = 16_000


def measure_bands(voice: Samples, options: FbankOptions) -> NDArray[np.float32]:
    """Return one row for each hundredth of a second, with one column per band."""
    options.frame_opts.samp_freq = MODEL_SAMPLE_RATE
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    sound = resample_poly(voice, MODEL_SAMPLE_RATE, SAMPLE_RATE).astype(np.float32)
    analysis = OnlineFbank(options)
    analysis.accept_waveform(MODEL_SAMPLE_RATE, sound.tolist())
    analysis.input_finished()
    return np.stack([analysis.get_frame(index) for index in range(analysis.num_frames_ready)])
