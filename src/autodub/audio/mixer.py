"""Blends background, original voice and English speech into the sound you hear."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from autodub.audio.background_level import BackgroundLevel
from autodub.audio.loudness import loudness
from autodub.audio.room import Room
from autodub.audio.sound import (
    CHANNELS,
    SAMPLE_RATE,
    Samples,
    SeparatedSound,
    milliseconds_to_samples,
    samples_to_milliseconds,
)
from autodub.audio.tempo import change_tempo
from autodub.settings import MixerSettings

SPLICE_MS = 5
MOST_EXTRA_DELAY_MS = 80
# Louder samples are rounded off, as cutting them off at 1.0 would crackle.
PEAKS_START = 0.9


class SoundBuffer:
    """First-in, first-out store of sound."""

    def __init__(self, channels: int) -> None:
        """Create an empty buffer."""
        self._channels = channels
        self._blocks: deque[Samples] = deque()
        self.available = 0

    def push(self, block: Samples) -> None:
        """Add sound at the end."""
        if len(block):
            self._blocks.append(block)
            self.available += len(block)

    def pull(self, sample_count: int) -> Samples:
        """Remove and return up to ``sample_count`` samples from the front."""
        parts, needed = [], sample_count
        while needed and self._blocks:
            block = self._blocks.popleft()
            if len(block) > needed:
                self._blocks.appendleft(block[needed:])
                block = block[:needed]
            parts.append(block)
            needed -= len(block)
        self.available -= sample_count - needed
        return np.concatenate(parts) if parts else np.zeros((0, self._channels), np.float32)

    def skip(self, sample_count: int) -> None:
        """Remove sound from the front, blending over the cut so it does not click."""
        splice = min(milliseconds_to_samples(SPLICE_MS), sample_count)
        if splice <= 0 or self.available < sample_count + splice:
            return
        before = self.pull(splice)
        self.pull(sample_count - splice)
        after = self.pull(splice)
        fade = np.linspace(0, 1, splice, dtype=np.float32)[:, None]
        self._blocks.appendleft(before * (1 - fade) + after * fade)
        self.available += splice

    def clear(self) -> None:
        """Remove everything."""
        self._blocks.clear()
        self.available = 0


class Mixer:
    """Combines the sound sources; one thread adds sound while another plays it."""

    def __init__(self, settings: MixerSettings, step_samples: int) -> None:
        """Create a mixer for original sound that arrives ``step_samples`` at a time."""
        self._settings = settings
        self._step_samples = step_samples
        self._lock = threading.Lock()
        # Columns: background left and right, then original voice left and right.
        self._original = SoundBuffer(2 * CHANNELS)
        self._speech = SoundBuffer(1)
        self._room = Room()
        self._background_level = BackgroundLevel()
        self._levels = self._wanted_levels(bypass=False)
        self._bypass = False
        self._playing = False
        self._speech_is_held = False
        self.dropouts = 0

    def use_step(self, step_samples: int) -> None:
        """Expect original sound this much at a time from now on."""
        with self._lock:
            # Shorter steps need less sound waiting; otherwise the delay would stay as it was.
            self._original.skip(self._step_samples - step_samples)
            self._step_samples = step_samples

    def add_original(self, sound: SeparatedSound) -> None:
        """Queue the next step of separated original sound."""
        self._background_level.hear_background(sound.background * self._settings.background_level)
        with self._lock:
            safety = self._safety_samples()
            if not self._playing:
                # A little silence first absorbs steps that arrive late.
                self._original.push(np.zeros((safety, 2 * CHANNELS), np.float32))
                self._playing = True
            self._original.push(np.hstack([sound.background, sound.voice]))
            most = self._step_samples + safety + milliseconds_to_samples(MOST_EXTRA_DELAY_MS)
            if self._original.available > most:
                self._original.skip(self._original.available - self._step_samples - safety)

    def add_speech(self, speech: Samples, overlap_seconds: float = 0.0) -> None:
        """Queue English speech, starting shortly before the speech still waiting ends."""
        self._background_level.make_room_for(loudness(speech) * self._settings.dub_level)
        with self._lock:
            if self._bypass:
                return
            if not self._speech.available:
                later = milliseconds_to_samples(max(0, self._settings.speech_shift_ms))
                self._speech.push(np.zeros((later, 1), np.float32))
            waiting = self._speech.pull(self._speech.available)
            start = max(0, len(waiting) - int(overlap_seconds * SAMPLE_RATE))
            mixed = np.zeros((max(len(waiting), start + len(speech)), 1), np.float32)
            mixed[: len(waiting)] = waiting
            mixed[start : start + len(speech)] += speech.reshape(-1, 1)
            self._speech.push(mixed)

    def hurry_speech(self, factor: float) -> None:
        """Speed up the speech still waiting, to make room for the next line."""
        with self._lock:
            waiting = self._speech.pull(self._speech.available)
            self._speech.push(change_tempo(waiting[:, 0], factor).reshape(-1, 1))

    def change_settings(self, settings: MixerSettings) -> None:
        """Use new levels and timing."""
        with self._lock:
            safety_before = self._safety_samples()
            self._settings = settings
            extra = self._safety_samples() - safety_before
            if self._playing and extra > 0:
                self._original.push(np.zeros((extra, 2 * CHANNELS), np.float32))

    def set_bypass(self, bypass: bool) -> None:
        """Play the untouched original without dubbing, or go back to dubbing."""
        with self._lock:
            self._bypass = bypass
            if not bypass:
                self._speech.clear()

    def hold_speech(self, hold: bool) -> None:
        """Stop speech where it is while the video is paused, or let it continue."""
        self._speech_is_held = hold

    def clear(self) -> None:
        """Forget all waiting sound."""
        with self._lock:
            self._original.clear()
            self._speech.clear()
            self._room.clear()
            self._background_level.reset()
            self._playing = False
            self._speech_is_held = False

    @property
    def waiting_ms(self) -> float:
        """How much original sound waits to be played."""
        return samples_to_milliseconds(self._original.available)

    def render(self, sample_count: int) -> Samples:
        """Return the next stereo sound for the speakers."""
        with self._lock:
            original = self._original.pull(sample_count)
            speech = self._speech.pull(0 if self._speech_is_held else sample_count)
            bypass = self._bypass
            if bypass:
                # What was just taken still fades out, so that it does not click.
                self._speech.clear()
            wanted_levels = self._wanted_levels(bypass)
            if self._playing and len(original) < sample_count:
                self._playing = False
                self.dropouts += 1
        # Levels glide to their new value so that changes do not click.
        glide = np.linspace(0, 1, sample_count, dtype=np.float32)[:, None]
        levels = self._levels + (wanted_levels - self._levels) * glide
        self._levels = wanted_levels

        voice = np.zeros(sample_count, np.float32)
        voice[: len(speech)] = speech[:, 0] * levels[: len(speech), 2]
        output = self._room.place(voice)
        before, after = self._background_level.next_levels(sample_count, len(speech) > 0)
        if bypass:
            after = 1.0
            self._room.clear()
            self._background_level.reset()
        background_levels = levels[:, :1] * (before + (after - before) * glide)
        output[: len(original)] += original[:, :CHANNELS] * background_levels[: len(original)]
        output[: len(original)] += original[:, CHANNELS:] * levels[: len(original), 1:2]
        return np.clip(output, -1, 1) if bypass else soften_peaks(output)

    def _safety_samples(self) -> int:
        """How much original sound is kept waiting, including any wait for the speech."""
        wait_for_speech = max(0, -self._settings.speech_shift_ms)
        return milliseconds_to_samples(self._settings.safety_buffer_ms + wait_for_speech)

    def _wanted_levels(self, bypass: bool) -> Samples:
        """Return the levels of background, original voice and speech."""
        if bypass:
            return np.array([1, 1, 0], np.float32)
        return np.array(
            [
                self._settings.background_level,
                self._settings.original_voice_level,
                self._settings.dub_level,
            ],
            np.float32,
        )


def soften_peaks(sound: Samples) -> Samples:
    """Round off peaks close to the loudest possible sample."""
    size = np.abs(sound)
    if size.max(initial=0) <= PEAKS_START:
        return sound
    space = 1 - PEAKS_START
    # Starts as a straight line at the first peak and never quite reaches 1.
    rounded = np.sign(sound) * (1 - space**2 / (np.maximum(size, PEAKS_START) - 1 + 2 * space))
    return np.where(size > PEAKS_START, rounded, sound).astype(np.float32)
