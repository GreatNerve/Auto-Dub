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


def test_no_pitch_overflows_the_model(remover: DemucsVoiceRemover) -> None:
    remover.warm_up()
    moments = np.arange(remover.step_samples) / SAMPLE_RATE
    # Converting the rate makes 1000 Hz 0.1 % louder, which was once enough to overflow.
    for pitch_hz in (200, 1000, 5000):
        tone = 0.1 * np.sin(2 * np.pi * pitch_hz * moments)
        separated = remover.separate(np.column_stack([tone, tone]).astype(np.float32))
        assert np.isfinite(separated.voice).all()


def test_sound_is_let_through_when_the_model_gives_no_usable_result(
    remover: DemucsVoiceRemover, monkeypatch: pytest.MonkeyPatch
) -> None:
    remover.warm_up()
    step = np.full((remover.step_samples, 2), 0.1, np.float32)
    step[::2] *= -1
    monkeypatch.setattr(
        remover, "_run_model", lambda _start, length: np.full((length, 2), np.nan, np.float32)
    )
    separated = [remover.separate(step) for _ in range(3)][-1]
    assert np.abs(separated.background).max() == pytest.approx(0.1)
    assert not separated.voice.any()
