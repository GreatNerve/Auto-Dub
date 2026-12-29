"""Uses the real model, so these tests need the model file and are slower."""

import numpy as np
import pytest

from autodub.audio.sound import SAMPLE_RATE, samples_to_milliseconds
from autodub.audio.voice_remover import RoformerVoiceRemover
from autodub.model_store import ModelStore
from autodub.settings import VoiceRemovalSettings


@pytest.fixture(scope="module")
def remover() -> RoformerVoiceRemover:
    return RoformerVoiceRemover(ModelStore().path("voice_remover"), VoiceRemovalSettings())


def test_both_parts_add_up_to_the_original_without_gaps(remover: RoformerVoiceRemover) -> None:
    remover.warm_up()
    moments = np.arange(14 * remover.step_samples) / SAMPLE_RATE
    melody = 0.2 * np.sin(2 * np.pi * 330 * moments) + 0.1 * np.sin(2 * np.pi * 495 * moments)
    sound = np.column_stack([melody, melody * 0.7]).astype(np.float32)
    step, delay = remover.step_samples, remover.lookahead_samples
    parts = [remover.separate(sound[i : i + step]) for i in range(0, len(sound), step)]
    rebuilt = np.concatenate([part.background + part.voice for part in parts])
    assert rebuilt[delay:] == pytest.approx(sound[: len(rebuilt) - delay], abs=1e-5)


def test_sound_without_a_voice_is_left_exactly_as_it_was(remover: RoformerVoiceRemover) -> None:
    remover.warm_up()
    moments = np.arange(14 * remover.step_samples) / SAMPLE_RATE
    melody = 0.2 * np.sin(2 * np.pi * 330 * moments) + 0.1 * np.sin(2 * np.pi * 495 * moments)
    sound = np.column_stack([melody, melody * 0.7]).astype(np.float32)
    step = remover.step_samples
    parts = [remover.separate(sound[i : i + step]) for i in range(0, len(sound), step)]
    assert not np.concatenate([part.voice for part in parts])[SAMPLE_RATE:].any()


def test_letting_sound_through_keeps_it_unchanged(remover: RoformerVoiceRemover) -> None:
    remover.warm_up()
    noise = np.random.default_rng(1).normal(0, 0.1, (remover.step_samples * 3, 2))
    sound = noise.astype(np.float32)
    parts = [remover.pass_through(part) for part in np.split(sound, 3)]
    rebuilt = np.concatenate([part.background for part in parts])
    delay = remover.lookahead_samples
    assert rebuilt[delay:] == pytest.approx(sound[: len(rebuilt) - delay])


def test_the_step_length_can_change_without_a_gap(remover: RoformerVoiceRemover) -> None:
    remover.warm_up()
    noise = np.random.default_rng(2).normal(0, 0.1, (SAMPLE_RATE, 2)).astype(np.float32)
    short, position, parts = remover.step_samples, 0, []
    try:
        for step_ms in (100, 100, 200, 100):
            remover.use_step(step_ms)
            parts.append(remover.pass_through(noise[position : position + remover.step_samples]))
            position += remover.step_samples
    finally:
        remover.use_step(samples_to_milliseconds(short))
    rebuilt = np.concatenate([part.background for part in parts])
    delay = remover.lookahead_samples
    assert rebuilt[delay:] == pytest.approx(noise[: len(rebuilt) - delay])


def test_waking_the_graphics_card_leaves_no_trace_in_the_sound(
    remover: RoformerVoiceRemover,
) -> None:
    remover.warm_up()
    noise = np.random.default_rng(3).normal(0, 0.1, (remover.step_samples * 3, 2))
    first, second, third = np.split(noise.astype(np.float32), 3)
    remover.pass_through(first)
    remover.pass_through(second)
    remover.wake()
    delay = remover.lookahead_samples
    rebuilt = remover.pass_through(third).background
    assert rebuilt == pytest.approx(noise[-len(third) - delay : -delay], abs=1e-6)


def test_no_pitch_overflows_the_model(remover: RoformerVoiceRemover) -> None:
    remover.warm_up()
    moments = np.arange(remover.step_samples) / SAMPLE_RATE
    # Converting the rate makes 1000 Hz 0.1 % louder, which was once enough to overflow.
    for pitch_hz in (200, 1000, 5000):
        tone = 0.1 * np.sin(2 * np.pi * pitch_hz * moments)
        separated = remover.separate(np.column_stack([tone, tone]).astype(np.float32))
        assert np.isfinite(separated.voice).all()


def test_sound_is_let_through_when_the_model_gives_no_usable_result(
    remover: RoformerVoiceRemover, monkeypatch: pytest.MonkeyPatch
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


def test_a_pause_keeps_the_graphics_card_awake_but_not_forever(
    remover: RoformerVoiceRemover, monkeypatch: pytest.MonkeyPatch
) -> None:
    remover.warm_up()
    runs = []

    def run_model(_start: int, length: int) -> np.ndarray:
        runs.append(length)
        return np.full((length, 2), 0.1, np.float32)

    monkeypatch.setattr(remover, "_run_model", run_model)
    silence = np.zeros((remover.step_samples, 2), np.float32)
    steps_a_minute = 60 * SAMPLE_RATE // remover.step_samples
    separated = [remover.separate(silence) for _ in range(steps_a_minute + 50)]
    assert len(runs) == steps_a_minute
    assert not any(part.voice.any() or part.background.any() for part in separated)
