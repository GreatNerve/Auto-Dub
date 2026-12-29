import numpy as np
import pytest

from autodub.audio.mixer import Mixer, SoundBuffer
from autodub.audio.sound import SeparatedSound, milliseconds_to_samples
from autodub.settings import MixerSettings

STEP = 9600
# Speech gets a quiet echo, so it is never exactly as loud as what was given.
ECHO = 0.04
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
    assert mixer.render(1000) == pytest.approx(0.3, abs=ECHO)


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
    assert mixer.render(400) == pytest.approx(0.3, abs=ECHO)
    mixer.hold_speech(True)
    assert mixer.render(5000) == pytest.approx(0, abs=ECHO)
    mixer.hold_speech(False)
    assert mixer.render(600) == pytest.approx(0.3, abs=ECHO)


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
    assert output[:2400] == pytest.approx(0.3, abs=ECHO)
    assert output[2400:4800] == pytest.approx(0.5, abs=ECHO)
    assert output[4800:7200] == pytest.approx(0.2, abs=ECHO)
    assert output[7200:] == pytest.approx(0, abs=ECHO)


def tone(level: float, sample_count: int, hertz: float = 300) -> np.ndarray:
    moments = np.arange(sample_count) / 48_000
    return (level * np.sin(2 * np.pi * hertz * moments)).astype(np.float32)


def render_in_blocks(mixer: Mixer, sample_count: int, block: int = 480) -> np.ndarray:
    return np.concatenate([mixer.render(block) for _ in range(sample_count // block)])


def test_hurrying_a_line_makes_no_click_and_no_hole() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    mixer.add_speech(tone(0.3, 24_000))
    before = render_in_blocks(mixer, 4_800)
    mixer.hurry_speech(1.25)
    played = np.concatenate([before, render_in_blocks(mixer, 9_600)])[:, 0]
    steepest = 0.3 * 2 * np.pi * 300 / 48_000
    assert np.abs(np.diff(played)).max() < 1.3 * steepest
    loudness = np.sqrt((played.reshape(-1, 480) ** 2).mean(axis=1))
    assert loudness.min() > 0.8 * loudness.max()


def background_under_speech(level: float) -> np.ndarray:
    """Return the level of a background at each step while low speech is played on top."""
    mixer = Mixer(MixerSettings(), STEP)
    sound = tone(level, STEP, 1000)
    step = SeparatedSound(np.stack([sound, sound], axis=1), np.zeros((STEP, 2), np.float32))
    played = []
    for index in range(20):
        mixer.add_original(step)
        if index == 3:
            mixer.add_speech(tone(0.1, 24_000, 100))
        played.append(render_in_blocks(mixer, STEP))
    sound = np.concatenate(played)[:, 0].reshape(-1, STEP)
    spectrum = np.abs(np.fft.rfft(sound, axis=1))
    return spectrum[:, round(1000 * STEP / 48_000)] / (level * STEP / 2)


def test_loud_music_makes_room_for_the_voice_and_comes_back() -> None:
    levels = background_under_speech(0.2)
    assert levels[2] == pytest.approx(1, abs=0.05)
    assert levels[5] == pytest.approx(0.5, abs=0.05)
    assert levels[-1] == pytest.approx(1, abs=0.05)
    # Never faster than the ear accepts as natural.
    assert np.abs(np.diff(levels)).max() < 0.55


def test_quiet_music_stays_as_it_is_under_the_voice() -> None:
    assert background_under_speech(0.02)[1:] == pytest.approx(1, abs=0.05)


def test_turning_dubbing_off_does_not_click_and_leaves_no_trace() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    sound = tone(0.95, STEP)
    step = SeparatedSound(np.stack([sound, sound], axis=1), np.zeros((STEP, 2), np.float32))
    mixer.add_original(step)
    mixer.add_speech(tone(0.1, 48_000, 325))
    before = mixer.render(SAFETY + 480)
    mixer.set_bypass(True)
    fading = np.concatenate([before, mixer.render(480)])[-960:, 0]
    assert np.abs(np.diff(fading)).max() < 0.06
    untouched = mixer.render(480)[:, 0]
    assert untouched == pytest.approx(sound[960:1440])


def test_peaks_are_rounded_off_instead_of_cut() -> None:
    mixer = Mixer(MixerSettings(), STEP)
    loud = tone(0.9, STEP, 100)
    step = SeparatedSound(np.stack([loud, loud], axis=1), np.zeros((STEP, 2), np.float32))
    mixer.add_original(step)
    mixer.render(SAFETY)
    mixer.add_speech(tone(0.7, STEP, 100))
    output = render_in_blocks(mixer, STEP)
    assert output.max() < 1
    assert np.count_nonzero(output > 0.9999) == 0


def test_a_shorter_step_also_shortens_the_wait() -> None:
    mixer = Mixer(MixerSettings(), milliseconds_to_samples(150))
    mixer.add_original(step_of_sound(0.1, 0.0))
    mixer.add_original(step_of_sound(0.1, 0.0))
    before = mixer.waiting_ms
    mixer.use_step(milliseconds_to_samples(100))
    assert mixer.waiting_ms == pytest.approx(before - 50)
