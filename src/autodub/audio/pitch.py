"""Measures how high or low a voice is."""

from __future__ import annotations

import numpy as np

from autodub.audio.sound import SAMPLE_RATE, Samples

LOWEST_VOICE_HZ = 75
HIGHEST_VOICE_HZ = 450
QUIETEST_VOICE_LEVEL = 0.006
CLEAREST_REPEAT_NEEDED = 0.55
SHORTER_REPEAT_TOLERANCE = 0.9
DOWNSAMPLING = 6
FRAME_SECONDS = 0.04
HOP_SECONDS = 0.02


def estimate_pitch(voice: Samples) -> float | None:
    """Return the typical pitch in Hz of a mono voice recording, or None if nobody speaks.

    A voiced sound repeats itself once per pitch period, so each short frame is compared
    with delayed copies of itself to find the delay at which it matches best.
    """
    usable = len(voice) // DOWNSAMPLING * DOWNSAMPLING
    reduced = voice[:usable].reshape(-1, DOWNSAMPLING).mean(axis=1)
    rate = SAMPLE_RATE / DOWNSAMPLING
    frame_length, hop_length = int(FRAME_SECONDS * rate), int(HOP_SECONDS * rate)
    if len(reduced) < frame_length:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(reduced, frame_length)[::hop_length]
    loud = np.sqrt(np.mean(frames**2, axis=1)) > QUIETEST_VOICE_LEVEL
    frames = frames[loud]
    if len(frames) == 0:
        return None

    spectrum = np.fft.rfft(frames - frames.mean(axis=1, keepdims=True), 2 * frame_length)
    similarity = np.fft.irfft(np.abs(spectrum) ** 2)[:, :frame_length]
    overlap = 1 - np.arange(frame_length) / frame_length
    similarity = similarity / (similarity[:, :1] + 1e-9) / overlap

    shortest, longest = int(rate / HIGHEST_VOICE_HZ), int(rate / LOWEST_VOICE_HZ)
    candidates = similarity[:, shortest : longest + 1]
    best = candidates.max(axis=1)
    pitches = []
    for frame_similarity, best_similarity in zip(candidates, best, strict=True):
        if best_similarity < CLEAREST_REPEAT_NEEDED:
            continue
        # Multiples of the true period match almost as well, so take the first peak close to it.
        near_best = frame_similarity >= SHORTER_REPEAT_TOLERANCE * best_similarity
        first = int(np.argmax(near_best))
        while (
            first + 1 < len(frame_similarity)
            and frame_similarity[first + 1] > frame_similarity[first]
        ):
            first += 1
        pitches.append(rate / (shortest + first))
    return float(np.median(pitches)) if pitches else None
