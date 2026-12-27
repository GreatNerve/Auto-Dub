"""Uses the real model, so these tests need the model file and are slower."""

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE
from autodub.audio.voice_remover import DemucsVoiceRemover
from autodub.model_store import ModelStore
from autodub.settings import VoiceRemovalSettings


@pytest.fixture(scope="module")
def remover() -> DemucsVoiceRemover:
    return DemucsVoiceRemover(ModelStore().path("voice_remover"), VoiceRemovalSettings())


def test_both_parts_add_up_to_the_original_without_gaps(remover: DemucsVoiceRemover) -> None:
    remover.warm_up()
    moments = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    melody = 0.2 * np.sin(2 * np.pi * 330 * moments) + 0.1 * np.sin(2 * np.pi * 495 * moments)
    sound = np.column_stack([melody, melody * 0.7]).astype(np.float32)
    step, delay = remover.step_samples, remover.lookahead_samples
    parts = [remover.separate(sound[i : i + step]) for i in range(0, len(sound), step)]
    rebuilt = np.concatenate([part.background + part.voice for part in parts])
    assert rebuilt[delay:] == pytest.approx(sound[: len(rebuilt) - delay], abs=1e-5)


def test_letting_sound_through_keeps_it_unchanged(remover: DemucsVoiceRemover) -> None:
    remover.warm_up()
    noise = np.random.default_rng(1).normal(0, 0.1, (remover.step_samples * 3, 2))
    sound = noise.astype(np.float32)
    parts = [remover.pass_through(part) for part in np.split(sound, 3)]
    rebuilt = np.concatenate([part.background for part in parts])
    delay = remover.lookahead_samples
    assert rebuilt[delay:] == pytest.approx(sound[: len(rebuilt) - delay])
