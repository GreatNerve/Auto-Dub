import numpy as np
import pytest

from autodub.audio.mixer import Mixer, SoundBuffer
from autodub.audio.sound import SeparatedSound, milliseconds_to_samples
from autodub.settings import MixerSettings

STEP = 9600
SAFETY = milliseconds_to_samples(MixerSettings().safety_buffer_ms)


def step_of_sound(background: float, voice: float) -> SeparatedSound:
    return SeparatedSound(
        np.full((STEP, 2), background, np.float32), np.full((STEP, 2), voice, np.float32)
    )


def test_removes_the_original_voice_and_adds_speech() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_original(step_of_sound(0.2, 0.5))
    mixer.render(SAFETY)
    mixer.add_speech(np.full(100, 0.3, np.float32))
    output = mixer.render(200)
    assert output[:100] == pytest.approx(0.5)
    assert output[100:] == pytest.approx(0.2)


def test_bypass_plays_the_untouched_original_without_speech() -> None:
    mixer = Mixer(MixerSettings(background_level=0.5), STEP)
    mixer.add_original(step_of_sound(0.2, 0.5))
    mixer.add_speech(np.full(5000, 0.3, np.float32))
    mixer.set_bypass(True)
    mixer.render(SAFETY)
    assert mixer.render(100) == pytest.approx(0.7)


def test_running_empty_plays_silence_and_counts_once() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_original(step_of_sound(0.2, 0))
    mixer.render(SAFETY + STEP)
    assert mixer.render(500) == pytest.approx(0)
    mixer.render(500)
    assert mixer.dropouts == 1


def test_delay_does_not_grow_when_sound_arrives_too_fast() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    for _ in range(20):
        mixer.add_original(step_of_sound(0.2, 0))
    assert mixer.waiting_ms < 400


def test_never_exceeds_full_loudness() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_original(step_of_sound(0.9, 0))
    mixer.add_speech(np.full(STEP, 0.9, np.float32))
    assert mixer.render(STEP).max() <= 1


def test_buffer_keeps_order_across_blocks() -> None:
    buffer = SoundBuffer(1)
    sound = np.arange(10, dtype=np.float32).reshape(-1, 1)
    buffer.push(sound[:3])
    buffer.push(sound[3:])
    pulled = np.concatenate([buffer.pull(4), buffer.pull(100)])
    assert pulled.tolist() == sound.tolist()
    assert buffer.available == 0


def test_skipping_shortens_the_buffer_by_exactly_that_much() -> None:
    buffer = SoundBuffer(1)
    buffer.push(np.ones((2000, 1), np.float32))
    buffer.skip(700)
    assert buffer.available == 1300
    assert buffer.pull(1300) == pytest.approx(1)


def test_speech_can_start_later() -> None:
    mixer = Mixer(MixerSettings(speech_shift_ms=100), STEP)
    mixer.add_speech(np.full(1000, 0.3, np.float32))
    later = milliseconds_to_samples(100)
    assert mixer.render(later) == pytest.approx(0)
    assert mixer.render(1000) == pytest.approx(0.3)


def test_original_can_wait_for_the_speech_while_playing() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_original(step_of_sound(0.2, 0))
    before = mixer.waiting_ms
    mixer.change_settings(MixerSettings(speech_shift_ms=-300))
    assert mixer.waiting_ms == before + 300
    mixer.change_settings(MixerSettings())
    mixer.add_original(step_of_sound(0.2, 0))
    assert mixer.waiting_ms < before + 300


def test_speech_waits_while_the_video_is_paused() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_speech(np.full(1000, 0.3, np.float32))
    assert mixer.render(400) == pytest.approx(0.3)
    mixer.hold_speech(True)
    assert mixer.render(5000) == pytest.approx(0)
    mixer.hold_speech(False)
    assert mixer.render(600) == pytest.approx(0.3)


def test_waiting_speech_can_be_hurried_to_make_room() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    second = 48_000
    mixer.add_speech(np.full(second, 0.2, np.float32))
    mixer.hurry_speech(1.5)
    mixer.add_speech(np.full(second, 0.4, np.float32))
    played = mixer.render(2 * second)[:, 0]
    assert np.count_nonzero(played > 0.35) == pytest.approx(second, rel=0.03)
    assert np.count_nonzero(played > 0.05) == pytest.approx(second + second / 1.5, rel=0.05)


def test_a_line_may_begin_before_the_last_one_ends() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_speech(np.full(4800, 0.3, np.float32))
    mixer.add_speech(np.full(4800, 0.2, np.float32), overlap_seconds=0.05)
    output = mixer.render(9600)
    assert output[:2400] == pytest.approx(0.3)
    assert output[2400:4800] == pytest.approx(0.5)
    assert output[4800:7200] == pytest.approx(0.2)
    assert output[7200:] == pytest.approx(0)
