"""Splits live sound into the original voices and everything else."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from demucs.hf import load_safetensors_model
from julius.resample import resample_frac

from autodub.audio.sound import (
    CHANNELS,
    SAMPLE_RATE,
    Samples,
    SeparatedSound,
    milliseconds_to_samples,
)
from autodub.settings import VoiceRemovalSettings

MODEL_SAMPLE_RATE = 44_100
# Demucs needs one full spectrum window of sound after the part it returns. With less than
# that, quality drops sharply (arXiv 2609.35397).
MODEL_LOOKAHEAD_MS = 93
SILENCE_LEVEL = 1e-4


class VoiceRemover(Protocol):
    """Separates sound that arrives in steps of a fixed length."""

    @property
    def step_samples(self) -> int:
        """Number of samples expected and returned at each step."""

    @property
    def lookahead_samples(self) -> int:
        """How far the returned sound lags behind the newest sound given."""

    def warm_up(self) -> None:
        """Run once so that the first real step is not slow."""

    def separate(self, step: Samples) -> SeparatedSound:
        """Take the next step and return the separated sound."""

    def pass_through(self, step: Samples) -> SeparatedSound:
        """Take the next step but return its sound unseparated, which costs no time."""


class DemucsVoiceRemover:
    """Runs HT-Demucs repeatedly over the most recent seconds of sound."""

    def __init__(self, model_path: Path, settings: VoiceRemovalSettings) -> None:
        """Load the model onto the graphics card."""
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = True
        self._model = load_safetensors_model(model_path).to(self._device).eval()
        self._model.use_train_segment = False
        self._voice_index = self._model.sources.index("vocals")

        self._step = milliseconds_to_samples(settings.step_ms)
        self._crossfade = milliseconds_to_samples(settings.crossfade_ms)
        self._lookahead = milliseconds_to_samples(MODEL_LOOKAHEAD_MS) + self._crossfade
        self._recent_sound = np.zeros(
            (int(settings.context_seconds * SAMPLE_RATE), CHANNELS), np.float32
        )
        self._previous_voice_tail = np.zeros((self._crossfade, CHANNELS), np.float32)
        self._fade_in = np.linspace(0, 1, self._crossfade, dtype=np.float32)[:, None]

    @property
    def step_samples(self) -> int:
        """Number of samples expected and returned at each step."""
        return self._step

    @property
    def lookahead_samples(self) -> int:
        """How far the returned sound lags behind the newest sound given."""
        return self._lookahead

    def warm_up(self) -> None:
        """Run a few times on noise so that the first real step is not slow."""
        noise = np.random.default_rng(0).normal(0, 0.1, (self._step, CHANNELS)).astype(np.float32)
        for _ in range(5):
            self.separate(noise)
        self._recent_sound[:] = 0
        self._previous_voice_tail[:] = 0

    def separate(self, step: Samples) -> SeparatedSound:
        """Take the next step and return the separated sound."""
        original = self._advance(step)
        # The crossfade part is separated twice, now and at the next step, and blended.
        voice = self._estimate_voice()[self._output_start() :][: self._step + self._crossfade]
        blended = voice[: self._step].copy()
        blended[: self._crossfade] = (
            self._fade_in * blended[: self._crossfade]
            + (1 - self._fade_in) * self._previous_voice_tail
        )
        self._previous_voice_tail = voice[self._step :].copy()
        return SeparatedSound(background=original - blended, voice=blended)

    def pass_through(self, step: Samples) -> SeparatedSound:
        """Take the next step but return its sound unseparated, which costs no time."""
        original = self._advance(step)
        self._previous_voice_tail[:] = 0
        return SeparatedSound(background=original, voice=np.zeros_like(original))

    def _output_start(self) -> int:
        return len(self._recent_sound) - self._lookahead - self._step

    def _advance(self, step: Samples) -> Samples:
        """Add the newest sound and return the original sound of this step's output."""
        self._recent_sound = np.concatenate([self._recent_sound[len(step) :], step])
        start = self._output_start()
        return self._recent_sound[start : start + self._step].copy()

    @torch.inference_mode()
    def _estimate_voice(self) -> Samples:
        loudness = float(self._recent_sound.std())
        if loudness < SILENCE_LEVEL:
            return np.zeros_like(self._recent_sound)
        sound = torch.from_numpy(self._recent_sound.T / loudness).to(self._device)
        with torch.autocast(self._device.type, torch.float16, self._device.type == "cuda"):
            model_input = resample_frac(sound, SAMPLE_RATE, MODEL_SAMPLE_RATE)
            voice = self._model(model_input[None])[0, self._voice_index]
        voice = resample_frac(
            voice.float(), MODEL_SAMPLE_RATE, SAMPLE_RATE, output_length=sound.shape[-1]
        )
        result: Samples = (voice * loudness).cpu().numpy().T
        return result
