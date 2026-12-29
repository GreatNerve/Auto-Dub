"""Splits live sound into the original voices and everything else."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime
from numpy.typing import NDArray
from scipy.signal import resample_poly

from autodub.audio.sound import (
    CHANNELS,
    SAMPLE_RATE,
    Samples,
    SeparatedSound,
    milliseconds_to_samples,
)
from autodub.audio.spectrum import frequencies_to_sound, sound_to_frequencies
from autodub.audio.voice_gate import VoiceGate
from autodub.settings import VoiceRemovalSettings

# The model runs at 44,100 samples per second: 147 for every 160 of ours.
MODEL_SAMPLES, OUR_SAMPLES = 147, 160
# Must match the model, which is made for this length by tools/export_voice_remover.py.
CONTEXT_SECONDS = 1
# Extra samples around the wanted part, so that converting the rate does not spoil its edges.
RATE_CONVERSION_MARGIN = 32
# The model needs some sound after the part it returns.
MODEL_LOOKAHEAD_MS = 93
SILENCE_LEVEL = 1e-4
# The graphics card falls asleep within seconds, and the first step after that takes 0.3 s. So
# the model goes on through a pause of up to this long.
LONGEST_AWAKE_SECONDS = 60
# The first runs are far slower than any later one and are not counted.
FIRST_WARM_UP_STEPS = 5
TIMED_WARM_UP_STEPS = 20
# Nine steps out of ten are faster than this.
SLOW_STEP_PERCENTILE = 90

logger = logging.getLogger(__name__)


class VoiceRemover(Protocol):
    """Separates sound that arrives in steps of a fixed length."""

    @property
    def step_samples(self) -> int:
        """Number of samples expected and returned at each step."""

    @property
    def lookahead_samples(self) -> int:
        """How far the returned sound lags behind the newest sound given."""

    def use_step(self, step_ms: float) -> None:
        """Expect steps of this length from now on. The sound continues without a gap."""

    def warm_up(self) -> float:
        """Prepare for the first real step, and return how many milliseconds a slow step takes."""

    def wake(self) -> None:
        """Run once without using the result, as the first run after a pause is very slow."""

    def separate(self, step: Samples) -> SeparatedSound:
        """Take the next step and return the separated sound."""

    def pass_through(self, step: Samples) -> SeparatedSound:
        """Take the next step but return its sound unseparated, which costs no time."""


class RoformerVoiceRemover:
    """Runs a small Mel-Band RoFormer repeatedly over the most recent seconds of sound."""

    def __init__(self, model_path: Path, settings: VoiceRemovalSettings) -> None:
        """Load the model onto the graphics card."""
        options = onnxruntime.SessionOptions()
        options.enable_mem_pattern = False
        # Merged operations are slightly faster but give completely wrong results for this model.
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        graphics_card = ("DmlExecutionProvider", {"performance_preference": "high_performance"})
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=[graphics_card, "CPUExecutionProvider"]
        )

        self._step = milliseconds_to_samples(settings.step_choices_ms[0])
        self._crossfade = milliseconds_to_samples(settings.crossfade_ms)
        self._lookahead = milliseconds_to_samples(MODEL_LOOKAHEAD_MS) + self._crossfade
        self._recent_sound = np.zeros((CONTEXT_SECONDS * SAMPLE_RATE, CHANNELS), np.float32)
        self._previous_voice_tail = np.zeros((self._crossfade, CHANNELS), np.float32)
        self._fade_in = np.linspace(0, 1, self._crossfade, dtype=np.float32)[:, None]
        self._gate = VoiceGate(settings)
        self._silent_samples = 0

    @property
    def step_samples(self) -> int:
        """Number of samples expected and returned at each step."""
        return self._step

    @property
    def lookahead_samples(self) -> int:
        """How far the returned sound lags behind the newest sound given."""
        return self._lookahead

    def use_step(self, step_ms: float) -> None:
        """Expect steps of this length from now on. The sound continues without a gap."""
        self._step = milliseconds_to_samples(step_ms)

    def warm_up(self) -> float:
        """Run on noise at the live rate, and return how many milliseconds a slow step takes.

        Without the pauses between steps the graphics card would run at its full clock and look
        faster than it is when live.
        """
        noise = np.random.default_rng(0).normal(0, 0.1, (self._step, CHANNELS)).astype(np.float32)
        step_seconds = self._step / SAMPLE_RATE
        durations = []
        for _ in range(FIRST_WARM_UP_STEPS + TIMED_WARM_UP_STEPS):
            started = time.perf_counter()
            self.separate(noise)
            taken = time.perf_counter() - started
            durations.append(taken * 1000)
            time.sleep(max(0.0, step_seconds - taken))
        self._recent_sound[:] = 0
        self._previous_voice_tail[:] = 0
        self._gate.forget()
        return float(np.percentile(durations[FIRST_WARM_UP_STEPS:], SLOW_STEP_PERCENTILE))

    def wake(self) -> None:
        """Run once without using the result, as the first run after a pause is very slow."""
        kept = self._recent_sound, self._previous_voice_tail
        noise = np.random.default_rng(0).normal(0, 0.1, (self._step, CHANNELS))
        self.separate(noise.astype(np.float32))
        self._recent_sound, self._previous_voice_tail = kept
        self._gate.forget()

    def separate(self, step: Samples) -> SeparatedSound:
        """Take the next step and return the separated sound."""
        original = self._advance(step)
        start = self._output_start()
        # The voice is also estimated in the sound that follows, to hear a word coming.
        voice = self._estimate_voice(start, len(self._recent_sound) - start)
        # The crossfade part is separated twice, now and at the next step, and blended.
        next_tail = voice[self._step : self._step + self._crossfade].copy()
        voice[: self._crossfade] = (
            self._fade_in * voice[: self._crossfade]
            + (1 - self._fade_in) * self._previous_voice_tail
        )
        self._previous_voice_tail = next_tail
        levels = self._gate.levels(self._recent_sound[start:], voice, self._step)
        taken = voice[: self._step] * levels[:, None]
        return SeparatedSound(background=original - taken, voice=taken)

    def pass_through(self, step: Samples) -> SeparatedSound:
        """Take the next step but return its sound unseparated, which costs no time."""
        original = self._advance(step)
        self._previous_voice_tail[:] = 0
        self._gate.forget()
        return SeparatedSound(background=original, voice=np.zeros_like(original))

    def _output_start(self) -> int:
        return len(self._recent_sound) - self._lookahead - self._step

    def _advance(self, step: Samples) -> Samples:
        """Add the newest sound and return the original sound of this step's output."""
        self._recent_sound = np.concatenate([self._recent_sound[len(step) :], step])
        start = self._output_start()
        return self._recent_sound[start : start + self._step].copy()

    def _estimate_voice(self, start: int, length: int) -> Samples:
        """Return only the voice in the given part of the recent sound."""
        if float(self._recent_sound.std()) < SILENCE_LEVEL:
            self._silent_samples += self._step
            if self._silent_samples <= LONGEST_AWAKE_SECONDS * SAMPLE_RATE:
                self._run_model(start, length)
            return np.zeros((length, CHANNELS), np.float32)
        self._silent_samples = 0
        voice = self._run_model(start, length)
        if not np.isfinite(voice).all():
            # Invalid numbers would silence everything, so the original is played instead.
            logger.warning("The model gave no usable result for one step")
            return np.zeros_like(voice)
        return voice

    def _run_model(self, start: int, length: int) -> Samples:
        sound = resample_poly(self._recent_sound.T, MODEL_SAMPLES, OUR_SAMPLES, axis=1)
        frequencies = sound_to_frequencies(np.ascontiguousarray(sound, np.float32))
        voice_frequencies = frequencies * self._voice_filter(frequencies)

        # Work in whole groups of samples, so that both sample rates line up exactly.
        first_group = start // OUR_SAMPLES - RATE_CONVERSION_MARGIN
        last_group = min(
            -(-(start + length) // OUR_SAMPLES) + RATE_CONVERSION_MARGIN,
            len(self._recent_sound) // OUR_SAMPLES,
        )
        begin, end = first_group * MODEL_SAMPLES, last_group * MODEL_SAMPLES
        voice = frequencies_to_sound(voice_frequencies, begin, end)
        converted = resample_poly(voice, OUR_SAMPLES, MODEL_SAMPLES, axis=1)
        offset = start - first_group * OUR_SAMPLES
        result: Samples = converted[:, offset : offset + length].T.astype(np.float32)
        return result

    def _voice_filter(self, frequencies: NDArray[np.complex64]) -> NDArray[np.complex64]:
        """Return by how much to multiply each frequency to keep only the voice."""
        # The model takes left and right side by side, each as a real and an imaginary part.
        given = np.ascontiguousarray(frequencies.transpose(1, 2, 0)).view(np.float32)
        [answer] = self._session.run(None, {"frequencies": given.reshape(1, len(given), -1)})
        parts = np.ascontiguousarray(answer, np.float32).view(np.complex64)
        result: NDArray[np.complex64] = parts.reshape(len(given), -1, CHANNELS).transpose(2, 0, 1)
        return result
