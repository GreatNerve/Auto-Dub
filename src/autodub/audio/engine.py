"""The audio process: records the player, removes voices and plays the mixed result."""

from __future__ import annotations

import logging
import multiprocessing
import queue
import threading
import time
from _ctypes import COMError
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing.queues import Queue
from pathlib import Path

import numpy as np
import psutil
import sounddevice
from comtypes import CoInitialize, CoUninitialize

from autodub.audio.loudness import VoiceLoudness
from autodub.audio.messages import (
    ChangeMixer,
    Command,
    EngineFailed,
    EngineReady,
    EngineStatus,
    Event,
    HeardSound,
    HurrySpeech,
    PlaySpeech,
    Quit,
    SetBypass,
    StartDubbing,
    StopDubbing,
)
from autodub.audio.mixer import Mixer
from autodub.audio.player_capture import PlayerCapture, amplify_hidden_sound
from autodub.audio.player_volume import PlayerVolume, VolumeRecord, restore_volumes
from autodub.audio.sound import (
    CHANNELS,
    Samples,
    SeparatedSound,
    milliseconds_to_samples,
    samples_to_milliseconds,
)
from autodub.audio.speakers import FollowingSpeakers
from autodub.audio.step_length import StepLength
from autodub.audio.voice_remover import DemucsVoiceRemover, VoiceRemover
from autodub.full_speed import run_at_full_speed
from autodub.log_file import log_to_file
from autodub.settings import Settings

DEVICE_CHECK_SECONDS = 0.25
LONGEST_DEVICE_START_SECONDS = 5
SILENCE_WHEN_PAUSED_MS = 250
REPORTED_SOUND_MS = 20
PAUSED_LEVEL = 3e-5
SETTLE_AFTER_HIDING_SECONDS = 0.1
STATUS_SECONDS = 1.0
IDLE_WAIT_SECONDS = 0.003
IDLE_COMMAND_WAIT_SECONDS = 1.0
# With this much sound waiting, voice removal has fallen behind and steps are let through.
MOST_WAITING_MS = 600

logger = logging.getLogger(__name__)


class DubbingSession:
    """Everything that exists only while a player is being dubbed."""

    def __init__(
        self,
        player_process_id: int,
        remover: VoiceRemover,
        mixer: Mixer,
        step_length: StepLength,
    ) -> None:
        """Prepare to dub the given player."""
        self._remover = remover
        self._mixer = mixer
        self._step_length = step_length
        self._volume = PlayerVolume(player_process_id, VolumeRecord())
        self._capture = PlayerCapture(player_process_id)
        self._speakers = FollowingSpeakers(mixer.render)
        self._voice_loudness = VoiceLoudness()
        self._recorded = np.zeros((0, CHANNELS), np.float32)
        self._silent_samples = 0
        self._unreported: list[Samples] = []
        self._devices_ready = threading.Event()
        self._stopping = threading.Event()
        self._devices = threading.Thread(target=self._look_after_devices, daemon=True)
        self._player_has_sound = False
        # In the background, so that speech and heard sound never wait for a step to finish.
        self._separator = ThreadPoolExecutor(1, "separator")
        self._separating: Future[SeparatedSound] | None = None
        self._separation_ms = 0.0
        self._late_steps = 0
        self._slow_steps = 0
        self._slowest_ms = 0.0
        self._dropouts_before = mixer.dropouts
        self._logged_trouble = (0, 0, 0)

    def start(self) -> None:
        """Hide the player, then record it and play the mix."""
        self._mixer.clear()
        self._devices.start()
        self._devices_ready.wait(LONGEST_DEVICE_START_SECONDS)
        time.sleep(SETTLE_AFTER_HIDING_SECONDS)
        # Otherwise the first real step takes several times as long as the later ones.
        self._remover.wake()
        self._capture.start()

    def stop(self) -> None:
        """Stop playing and give the player its volume back."""
        self._stopping.set()
        self._separator.shutdown()
        self._devices.join()
        self._capture.stop()

    def play_speech(
        self, speech: Samples, overlap_seconds: float, line_began_at: float | None
    ) -> None:
        """Play English speech as loud as the voice it replaces."""
        self._mixer.add_speech(self._voice_loudness.match(speech, line_began_at), overlap_seconds)

    def process_next_step(self) -> bool:
        """Pass on a finished step and begin the next. Returns False if there was nothing to do."""
        self._collect_recorded_sound()
        if self._separating is not None:
            if not self._separating.done():
                return False
            separated, self._separating = self._separating.result(), None
            self._mixer.add_original(separated)
            waiting = len(self._recorded) + self._remover.lookahead_samples
            ended_at = time.time() - samples_to_milliseconds(waiting) / 1000
            self._voice_loudness.hear(separated.voice, ended_at)
            self._adjust_step_length()
        step_samples = self._remover.step_samples
        if len(self._recorded) < step_samples:
            return False
        step, self._recorded = self._recorded[:step_samples], self._recorded[step_samples:]
        if len(self._recorded) >= milliseconds_to_samples(MOST_WAITING_MS):
            self._late_steps += 1
            self._mixer.add_original(self._remover.pass_through(step))
            return True
        self._separating = self._separator.submit(self._separate, step)
        return True

    def _adjust_step_length(self) -> None:
        """Take longer steps while this computer is too slow, for example with a video."""
        if self._separation_ms > self._step_length.step_ms:
            self._slow_steps += 1
            self._slowest_ms = max(self._slowest_ms, self._separation_ms)
        if self._step_length.changed_after(self._separation_ms):
            step_ms = self._step_length.step_ms
            logger.warning("The graphics card's speed changed; separating %d ms at a time", step_ms)
            self._remover.use_step(step_ms)
            self._mixer.use_step(self._remover.step_samples)

    @property
    def is_separating(self) -> bool:
        """Whether a step is being worked on."""
        return self._separating is not None

    def _separate(self, step: Samples) -> SeparatedSound:
        started = time.perf_counter()
        separated = self._remover.separate(step)
        self._separation_ms = (time.perf_counter() - started) * 1000
        return separated

    def take_heard_sound(self) -> HeardSound | None:
        """Return the sound recorded since the last call, once there is enough of it."""
        if sum(map(len, self._unreported)) < milliseconds_to_samples(REPORTED_SOUND_MS):
            return None
        sound, self._unreported = np.concatenate(self._unreported), []
        return HeardSound(time.time(), sound.mean(axis=1))

    def log_trouble(self) -> None:
        """Log what could be heard as a gap or a voice, if there was any since the last call."""
        dropouts = self._mixer.dropouts - self._dropouts_before
        trouble = (self._slow_steps, self._late_steps, dropouts)
        if trouble != self._logged_trouble:
            self._logged_trouble = trouble
            logger.warning(
                "Slow steps %d (slowest %.0f ms), let through %d, dropouts %d",
                self._slow_steps,
                self._slowest_ms,
                self._late_steps,
                dropouts,
            )

    def status(self) -> EngineStatus:
        """Return the current measurements."""
        return EngineStatus(
            player_has_sound=self._player_has_sound,
            player_is_paused=self._player_is_paused,
            output_device=self._speakers.device_name,
            total_delay_ms=self._delay_ms,
            separation_ms=self._separation_ms,
            late_steps=self._late_steps,
            dropouts=self._mixer.dropouts,
            missing_sound_ms=self._capture.missing_seconds * 1000,
        )

    @property
    def _delay_ms(self) -> float:
        """How long after it was recorded the listener hears the player's sound."""
        waiting = len(self._recorded) + self._remover.lookahead_samples
        return samples_to_milliseconds(waiting) + self._mixer.waiting_ms + self._speakers.delay_ms

    @property
    def _player_is_paused(self) -> bool:
        # Judged by what the listener hears, so that English goes on until the video stops for
        # them, and through a short silence in the video itself.
        silent_ms = samples_to_milliseconds(self._silent_samples)
        return silent_ms >= SILENCE_WHEN_PAUSED_MS + self._delay_ms

    def _collect_recorded_sound(self) -> None:
        parts = [self._recorded]
        while (recorded := self._capture.read()) is not None:
            sound = amplify_hidden_sound(recorded, self._volume.original_volume)
            # Even quiet scenes have some sound, so complete silence means the video is paused.
            is_silent = np.abs(sound).max(initial=0) < PAUSED_LEVEL
            self._silent_samples = self._silent_samples + len(sound) if is_silent else 0
            parts.append(sound)
        if len(parts) > 1:
            self._recorded = np.concatenate(parts)
            self._unreported += parts[1:]
            self._mixer.hold_speech(self._player_is_paused)

    def _look_after_devices(self) -> None:
        """Keep the player hidden and play on the device chosen in Windows.

        Both can change at any time: the next episode starts, or earbuds are connected.
        """
        CoInitialize()
        try:
            while True:
                try:
                    self._player_has_sound = self._volume.hide()
                    self._speakers.follow_windows()
                except (OSError, COMError, psutil.Error, sounddevice.PortAudioError):
                    logger.exception("Could not check the sound devices")
                self._devices_ready.set()
                if self._stopping.wait(DEVICE_CHECK_SECONDS):
                    break
            self._speakers.stop()
            self._volume.restore()
        finally:
            CoUninitialize()


class AudioEngine:
    """Runs inside the audio process and carries out commands."""

    def __init__(
        self,
        model_path: Path,
        settings: Settings,
        commands: Queue[Command],
        events: Queue[Event],
    ) -> None:
        """Load the voice remover."""
        self._commands = commands
        self._events = events
        self._remover = DemucsVoiceRemover(model_path, settings.voice_removal)
        self._step_length = StepLength(settings.voice_removal.step_choices_ms)
        self._is_fast_enough = self._step_length.choose(self._time_slow_step)
        self._remover.use_step(self._step_length.step_ms)
        logger.info("Separating %d ms at a time", self._step_length.step_ms)
        self._mixer = Mixer(settings.mixer, self._remover.step_samples)
        self._session: DubbingSession | None = None

    def _time_slow_step(self, step_ms: int) -> float:
        self._remover.use_step(step_ms)
        return self._remover.warm_up()

    def run(self) -> None:
        """Work until told to quit."""
        restore_volumes(VolumeRecord())
        self._events.put(EngineReady(self._is_fast_enough))
        next_status_at = 0.0
        try:
            while self._carry_out_commands() and not _application_is_gone():
                if self._session is None:
                    continue
                was_busy = self._session.process_next_step()
                heard = self._session.take_heard_sound()
                if heard is not None:
                    self._events.put(heard)
                if was_busy:
                    continue
                time.sleep(IDLE_WAIT_SECONDS)
                # Only measured between steps, as the sound of the current one is not counted.
                if time.monotonic() >= next_status_at and not self._session.is_separating:
                    next_status_at = time.monotonic() + STATUS_SECONDS
                    self._events.put(self._session.status())
                    self._session.log_trouble()
        finally:
            self._end_session()

    def _carry_out_commands(self) -> bool:
        """Carry out all waiting commands. Returns False when told to quit."""
        while True:
            try:
                # Without a session there is nothing else to do, so wait for a command.
                command = self._commands.get(
                    block=self._session is None, timeout=IDLE_COMMAND_WAIT_SECONDS
                )
            except queue.Empty:
                if self._session is None:
                    # Earbuds that were away while dubbing stopped may be back by now.
                    restore_volumes(VolumeRecord())
                return True
            match command:
                case StartDubbing():
                    self._start_session(command.player_process_id)
                case StopDubbing():
                    self._end_session()
                case PlaySpeech():
                    if self._session is not None:
                        self._session.play_speech(
                            command.speech, command.overlap_seconds, command.line_began_at
                        )
                case HurrySpeech():
                    self._mixer.hurry_speech(command.factor)
                case ChangeMixer():
                    self._mixer.change_settings(command.settings)
                case SetBypass():
                    self._mixer.set_bypass(command.bypass)
                case Quit():
                    return False

    def _start_session(self, player_process_id: int) -> None:
        self._end_session()
        session = DubbingSession(player_process_id, self._remover, self._mixer, self._step_length)
        try:
            session.start()
        except Exception:
            session.stop()
            raise
        self._session = session

    def _end_session(self) -> None:
        if self._session is not None:
            self._session.stop()
            self._session = None


def _application_is_gone() -> bool:
    """Whether the application crashed, in which case the player must get its sound back."""
    application = multiprocessing.parent_process()
    return application is not None and not application.is_alive()


def run_audio_engine(
    model_path: Path,
    settings: Settings,
    commands: Queue[Command],
    events: Queue[Event],
) -> None:
    """Entry point of the audio process."""
    log_to_file("audio")
    # Playing sound does not stop Windows from slowing this process while the video has the focus.
    run_at_full_speed()
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    CoInitialize()
    try:
        AudioEngine(model_path, settings, commands, events).run()
    except Exception as problem:
        logger.exception("The audio process stopped")
        events.put(EngineFailed(f"Sound processing stopped: {problem}"))
