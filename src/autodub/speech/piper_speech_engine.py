"""Speaks with models made by Piper, which learned from real people with an accent."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from kokoro_onnx.tokenizer import Tokenizer
from scipy.signal import resample_poly

from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.tempo import change_tempo
from autodub.processor_model import open_processor_model
from autodub.speech.pronunciation import to_sounds
from autodub.speech.speech_engine import SPEAKING_THREADS, finish_speech
from autodub.speech.voices import INDIAN_SPEAKERS

# Beyond this the model swallows sounds, so the finished speech is sped up instead.
FASTEST_MODEL_SPEED = 1.4
START, END, GAP = "^", "$", "_"
# Two vowels that the model knows as one sound, or else any single sound.
SOUND = re.compile("aɪ|aʊ|eɪ|oʊ|ɔɪ|.")
PITCH_STEPS = 100


class PiperSpeechEngine:
    """Speaks English with the people of one Piper model."""

    def __init__(self, model_path: Path, description_path: Path) -> None:
        """Load the model and its description."""
        self._session = open_processor_model(str(model_path), SPEAKING_THREADS)
        description = json.loads(description_path.read_text(encoding="utf-8"))
        self._ids: dict[str, list[int]] = description["phoneme_id_map"]
        self._speakers: dict[str, int] = description["speaker_id_map"]
        self._rate: int = description["audio"]["sample_rate"]
        self._language: str = description["espeak"]["voice"]
        self._variation: dict[str, float] = description["inference"]
        self._spelling = Tokenizer(vocab=self._ids)

    def speak(self, text: str, voice: str, speed: float) -> Samples:
        """Return the text as mono sound, where speed 1.0 is normal."""
        speaker, pitch = INDIAN_SPEAKERS[voice]
        sounds = to_sounds(text, lambda part: self._spelling.phonemize(part, self._language))
        model_speed = min(speed, FASTEST_MODEL_SPEED)
        speech = self._run_model(sounds, self._speakers[speaker], pitch / model_speed)
        # Played faster, a voice is higher. The model spoke slower by as much to make up for it.
        resampled = resample_poly(
            speech, SAMPLE_RATE * PITCH_STEPS, self._rate * round(pitch * PITCH_STEPS)
        ).astype(np.float32)
        return change_tempo(finish_speech(resampled), speed / model_speed)

    def _run_model(self, sounds: str, speaker: int, length: float) -> Samples:
        """Return the sounds spoken by a person, where a length of 2 is twice as slow."""
        ids = self._ids[START] + self._ids[GAP]
        for sound in SOUND.findall(sounds):
            ids = ids + self._ids.get(sound, []) + self._ids[GAP]
        ids = ids + self._ids[END]
        scales = [self._variation["noise_scale"], length, self._variation["noise_w"]]
        speech: Samples = self._session.run(
            None,
            {
                "input": np.array([ids], np.int64),
                "input_lengths": np.array([len(ids)], np.int64),
                "scales": np.array(scales, np.float32),
                "sid": np.array([speaker], np.int64),
            },
        )[0].ravel()
        return speech
