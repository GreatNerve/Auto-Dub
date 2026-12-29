"""Drives the audio process's work with a made-up player, so no sound is recorded or played."""

from collections import deque

import numpy as np
import pytest

from autodub.audio import engine
from autodub.audio.mixer import Mixer
from autodub.audio.player_volume import HIDDEN_VOLUME
from autodub.audio.sound import SeparatedSound, milliseconds_to_samples
from autodub.audio.step_length import StepLength
from autodub.settings import MixerSettings


class FakeCapture:
    def __init__(self, _process_id: int) -> None:
        self.sounds: deque = deque()
        self.missing_seconds = 0.0

    def read(self) -> np.ndarray | None:
        return self.sounds.popleft() if self.sounds else None


class FakeVolume:
    # Recorded sound needs no amplifying, as this player was never turned down.
    original_volume = HIDDEN_VOLUME

    def __init__(self, _process_id: int, _record: object) -> None:
        pass


class FakeRemover:
    """Lets sound through, taking as long as told."""

    def __init__(self, step_ms: int = 100) -> None:
        self.use_step(step_ms)
        self.lookahead_samples = milliseconds_to_samples(103)

    def use_step(self, step_ms: float) -> None:
        self.step_samples = milliseconds_to_samples(step_ms)

    def separate(self, step: np.ndarray) -> SeparatedSound:
        return SeparatedSound(step, np.zeros_like(step))

    def pass_through(self, step: np.ndarray) -> SeparatedSound:
        return SeparatedSound(step, np.zeros_like(step))

    def wake(self) -> None:
        self.was_woken = True


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> engine.DubbingSession:
    monkeypatch.setattr(engine, "PlayerCapture", FakeCapture)
    monkeypatch.setattr(engine, "PlayerVolume", FakeVolume)
    monkeypatch.setattr(engine, "VolumeRecord", object)
    remover = FakeRemover()
    step_length = StepLength((100, 200))
    step_length.choose(lambda _step_ms: 50)
    mixer = Mixer(MixerSettings(), remover.step_samples)
    return engine.DubbingSession(1, remover, mixer, step_length)


def sound(milliseconds: float, level: float = 0.001) -> np.ndarray:
    return np.full((milliseconds_to_samples(milliseconds), 2), level, np.float32)


def work(session: engine.DubbingSession) -> None:
    """Separate everything that has been recorded."""
    while session.process_next_step() or session.is_separating:
        pass


def test_the_graphics_card_is_woken_before_anything_is_recorded(
    session: engine.DubbingSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    woken_when_recording_began = []
    session._capture.start = lambda: woken_when_recording_began.append(session._remover.was_woken)
    monkeypatch.setattr(session._devices, "start", session._devices_ready.set)
    monkeypatch.setattr(engine, "SETTLE_AFTER_HIDING_SECONDS", 0)
    session.start()
    assert woken_when_recording_began == [True]


def test_a_computer_that_falls_behind_is_given_longer_steps(
    session: engine.DubbingSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    moments = iter(range(0, 10_000))
    # Every step seems to take 0.15 s.
    monkeypatch.setattr(engine.time, "perf_counter", lambda: next(moments) * 0.15)
    for _ in range(6):
        session._capture.sounds.append(sound(100))
        work(session)
    assert session._remover.step_samples == milliseconds_to_samples(200)


def test_a_short_pause_of_the_computer_does_not_let_the_voices_through(
    session: engine.DubbingSession,
) -> None:
    session._capture.sounds.append(sound(500))
    work(session)
    assert session.status().late_steps == 0


def test_voices_are_let_through_when_far_too_much_sound_waits(
    session: engine.DubbingSession,
) -> None:
    session._capture.sounds.append(sound(1000))
    work(session)
    assert session.status().late_steps > 0


def test_the_audio_process_asks_windows_for_full_speed_and_stays_above_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done: list[object] = []
    process = type("Process", (), {"nice": lambda _self, value: done.append(value)})
    monkeypatch.setattr(engine, "run_at_full_speed", lambda: done.append("full speed"))
    monkeypatch.setattr(engine.psutil, "Process", process)
    monkeypatch.setattr(engine, "log_to_file", lambda _name: None)
    monkeypatch.setattr(engine, "CoInitialize", lambda: None)
    fake_engine = type("Engine", (), {"run": lambda _self: None})
    monkeypatch.setattr(engine, "AudioEngine", lambda *_: fake_engine())
    engine.run_audio_engine(None, None, None, None)
    # Asking for full speed lowers the priority, so the high priority must come after it.
    assert done == ["full speed", engine.psutil.HIGH_PRIORITY_CLASS]
