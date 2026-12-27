"""The audio process: records the player, removes voices and plays the mixed result."""

from __future__ import annotations

import logging
import multiprocessing
import queue
import threading
import time
from multiprocessing.queues import Queue
from pathlib import Path

import numpy as np
import psutil
import sounddevice
import torch
from comtypes import CoInitialize, CoUninitialize

from autodub.audio.messages import (
    ChangeMixer,
    Command,
    EngineFailed,
    EngineReady,
    EngineStatus,
    Event,
    PlaySpeech,
    Quit,
    SetBypass,
    StartDubbing,
    StopDubbing,
    VoicePitch,
)
from autodub.audio.mixer import Mixer
from autodub.audio.pitch import estimate_pitch
from autodub.audio.player_capture import PlayerCapture, amplify_hidden_sound
from autodub.audio.player_volume import PlayerVolume, VolumeRecord, restore_volumes
from autodub.audio.sound import (
    CHANNELS,
    SAMPLE_RATE,
    Samples,
    samples_to_milliseconds,
)
from autodub.audio.voice_remover import DemucsVoiceRemover, VoiceRemover
from autodub.log_file import log_to_file
from autodub.settings import Settings

SPEAKER_BUFFER_SECONDS = 0.03
HIDE_CHECK_SECONDS = 0.25
SETTLE_AFTER_HIDING_SECONDS = 0.1
STATUS_SECONDS = 1.0
IDLE_WAIT_SECONDS = 0.003
# With this much sound waiting, voice removal has fallen behind and steps are let through.
MOST_WAITING_STEPS = 3

logger = logging.getLogger(__name__)


class DubbingSession:
    """Everything that exists only while a player is being dubbed."""

    def __init__(self, player_process_id: int, remover: VoiceRemover, mixer: Mixer) -> None:
        """Prepare to dub the given player."""
        self._remover = remover
        self._mixer = mixer
        self._volume = PlayerVolume(player_process_id, VolumeRecord())
        self._capture = PlayerCapture(player_process_id)
        self._speakers = sounddevice.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            latency=SPEAKER_BUFFER_SECONDS,
            device=_default_wasapi_speakers(),
            extra_settings=sounddevice.WasapiSettings(auto_convert=True),
            callback=self._fill_speakers,
        )
        self._recorded = np.zeros((0, CHANNELS), np.float32)
        self._stopping = threading.Event()
        self._hider = threading.Thread(target=self._keep_hidden, daemon=True)
        self._player_has_sound = False
        self._separation_ms = 0.0
        self._late_steps = 0

    def start(self) -> None:
        """Hide the player, then record it and play the mix."""
        self._mixer.clear()
        self._player_has_sound = self._volume.hide()
        self._hider.start()
        time.sleep(SETTLE_AFTER_HIDING_SECONDS)
        self._capture.start()
        self._speakers.start()

    def stop(self) -> None:
        """Stop playing and give the player its volume back."""
        self._stopping.set()
        self._speakers.stop()
        self._speakers.close()
        self._capture.stop()
        if self._hider.is_alive():
            self._hider.join()
        self._volume.restore()

    def process_next_step(self) -> VoicePitch | None:
        """Separate one step of sound if enough was recorded, and report the voice pitch."""
        self._collect_recorded_sound()
        step_samples = self._remover.step_samples
        if len(self._recorded) < step_samples:
            return None
        step, self._recorded = self._recorded[:step_samples], self._recorded[step_samples:]
        if len(self._recorded) >= MOST_WAITING_STEPS * step_samples:
            self._late_steps += 1
            self._mixer.add_original(self._remover.pass_through(step))
            return None

        # The middle of the step that comes out now was played this long ago.
        age_samples = len(self._recorded) + self._remover.lookahead_samples + step_samples // 2
        heard_at = time.time() - age_samples / SAMPLE_RATE
        started = time.perf_counter()
        separated = self._remover.separate(step)
        self._separation_ms = (time.perf_counter() - started) * 1000
        self._mixer.add_original(separated)
        return VoicePitch(heard_at, estimate_pitch(separated.voice.mean(axis=1)))

    def status(self) -> EngineStatus:
        """Return the current measurements."""
        waiting = len(self._recorded) + self._remover.lookahead_samples
        speaker_delay_ms = float(self._speakers.latency) * 1000
        return EngineStatus(
            player_has_sound=self._player_has_sound,
            total_delay_ms=samples_to_milliseconds(waiting)
            + self._mixer.waiting_ms
            + speaker_delay_ms,
            separation_ms=self._separation_ms,
            late_steps=self._late_steps,
            dropouts=self._mixer.dropouts,
            missing_sound_ms=self._capture.missing_seconds * 1000,
        )

    def _collect_recorded_sound(self) -> None:
        parts = [self._recorded]
        while (recorded := self._capture.read()) is not None:
            parts.append(amplify_hidden_sound(recorded, self._volume.original_volume))
        if len(parts) > 1:
            self._recorded = np.concatenate(parts)

    def _keep_hidden(self) -> None:
        """Hide sounds that the player starts later, such as the next episode."""
        CoInitialize()
        try:
            while not self._stopping.wait(HIDE_CHECK_SECONDS):
                try:
                    self._player_has_sound = self._volume.hide()
                except (OSError, psutil.Error):
                    logger.exception("Could not check the player's volume")
        finally:
            CoUninitialize()

    def _fill_speakers(
        self,
        output: Samples,
        sample_count: int,
        _time: object,
        _status: sounddevice.CallbackFlags,
    ) -> None:
        output[:] = self._mixer.render(sample_count)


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
        self._remover.warm_up()
        self._mixer = Mixer(settings.mixer, self._remover.step_samples)
        self._session: DubbingSession | None = None

    def run(self) -> None:
        """Work until told to quit."""
        restore_volumes(VolumeRecord())
        self._events.put(EngineReady(uses_graphics_card=torch.cuda.is_available()))
        next_status_at = 0.0
        try:
            while self._carry_out_commands():
                if self._session is None:
                    continue
                pitch = self._session.process_next_step()
                if pitch is not None:
                    self._events.put(pitch)
                    continue
                time.sleep(IDLE_WAIT_SECONDS)
                # Only measured when idle, as sound recorded during a step is not counted yet.
                if time.monotonic() >= next_status_at:
                    next_status_at = time.monotonic() + STATUS_SECONDS
                    self._events.put(self._session.status())
        finally:
            self._end_session()

    def _carry_out_commands(self) -> bool:
        """Carry out all waiting commands. Returns False when told to quit."""
        while True:
            try:
                # Without a session there is nothing else to do, so wait for a command.
                command = self._commands.get(block=self._session is None)
            except queue.Empty:
                return True
            match command:
                case StartDubbing():
                    self._start_session(command.player_process_id)
                case StopDubbing():
                    self._end_session()
                case PlaySpeech():
                    self._mixer.add_speech(command.speech)
                case ChangeMixer():
                    self._mixer.change_settings(command.settings)
                case SetBypass():
                    self._mixer.set_bypass(command.bypass)
                case Quit():
                    return False

    def _start_session(self, player_process_id: int) -> None:
        self._end_session()
        session = DubbingSession(player_process_id, self._remover, self._mixer)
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


def _default_wasapi_speakers() -> int:
    host = next(api for api in sounddevice.query_hostapis() if "WASAPI" in api["name"])
    return int(host["default_output_device"])


def run_audio_engine(
    model_path: Path,
    settings: Settings,
    commands: Queue[Command],
    events: Queue[Event],
) -> None:
    """Entry point of the audio process."""
    log_to_file("audio")
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    # The graphics card does the work, so extra processor threads would only slow speech down.
    torch.set_num_threads(1)
    CoInitialize()
    try:
        AudioEngine(model_path, settings, commands, events).run()
    except Exception as problem:
        logger.exception("The audio process stopped")
        events.put(EngineFailed(f"Sound processing stopped: {problem}"))


class AudioEngineClient:
    """Starts the audio process and talks to it from the application."""

    def __init__(self, model_path: Path, settings: Settings) -> None:
        """Start the audio process, which then loads its model."""
        context = multiprocessing.get_context("spawn")
        self._commands: Queue[Command] = context.Queue()
        self._events: Queue[Event] = context.Queue()
        self._process = context.Process(
            target=run_audio_engine,
            args=(model_path, settings, self._commands, self._events),
            daemon=True,
        )
        self._process.start()

    def send(self, command: Command) -> None:
        """Send a command to the audio process."""
        self._commands.put(command)

    def next_event(self, timeout_seconds: float) -> Event | None:
        """Return the next event, or None if there is none in time."""
        try:
            return self._events.get(timeout=timeout_seconds)
        except queue.Empty:
            return None

    @property
    def is_running(self) -> bool:
        """Whether the audio process is alive."""
        return self._process.is_alive()

    def close(self, timeout_seconds: float = 5) -> None:
        """End the audio process, letting it restore the player's volume first."""
        self.send(Quit())
        self._process.join(timeout_seconds)
        if self._process.is_alive():
            self._process.terminate()
