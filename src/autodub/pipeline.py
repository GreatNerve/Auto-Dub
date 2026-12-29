"""Connects the parts: subtitles are read, spoken, and mixed with the cleaned sound."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from autodub.audio.engine_client import AudioEngineClient
from autodub.audio.messages import (
    ChangeMixer,
    EngineFailed,
    EngineReady,
    EngineStatus,
    HeardSound,
    HurrySpeech,
    PlaySpeech,
    SetBypass,
    StartDubbing,
    StopDubbing,
)
from autodub.audio.sound import Samples
from autodub.model_store import ModelStore
from autodub.playback_speed import PlaybackSpeedReader
from autodub.settings import Settings
from autodub.speech.narrator import Narrator
from autodub.speech.pace import SpeechPace
from autodub.speech.speech_engine import KokoroSpeechEngine
from autodub.speech.voice_director import VoiceDirector
from autodub.speech.voice_gender import CedGenderListener
from autodub.speech.voiceprint import SpeakerModelVoiceprintMaker
from autodub.subtitles.subtitle_watcher import SubtitleWatcher
from autodub.subtitles.text_reader import RapidOcrTextReader
from autodub.subtitles.window_capture import WindowCapture, is_black

LONGEST_LOADING_SECONDS = 120
EVENT_WAIT_SECONDS = 0.2
PLAYBACK_SPEED_CHECK_SECONDS = 0.3
BLACK_PICTURE_WARNING_SECONDS = 4
CLOSING_SECONDS = 5

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """The pipeline could not start."""


class PipelineListener(Protocol):
    """Receives news from the pipeline. Called from background threads."""

    def line_found(self, line: str) -> None:
        """Handle a subtitle line that is about to be spoken."""

    def status_changed(self, status: EngineStatus) -> None:
        """Handle new live measurements."""

    def problem_found(self, message: str) -> None:
        """Handle a problem the user should know about."""


class DubbingPipeline:
    """Runs all parts and starts or stops dubbing."""

    def __init__(self, settings: Settings, listener: PipelineListener) -> None:
        """Remember the settings. Call ``load`` before anything else."""
        self._settings = settings
        self._listener = listener
        self._closing = threading.Event()
        self._stop_watching = threading.Event()
        self._watching: threading.Thread | None = None
        self._learning = ThreadPoolExecutor(1, "learning")

    def load(self) -> None:
        """Load all models. Takes several seconds, so call it from a background thread."""
        store = ModelStore()
        self._audio = AudioEngineClient(store.path("voice_remover"), self._settings)
        speech_engine = KokoroSpeechEngine(store.path("speech_model"), store.path("speech_voices"))
        speech_engine.warm_up()
        self.speech_engine = speech_engine
        self._reader = RapidOcrTextReader()
        self._reader.warm_up()
        self._pace = SpeechPace(self._settings.speech)
        recogniser = SpeakerModelVoiceprintMaker(
            store.path("speaker_model"), store.path("second_speaker_model")
        )
        recogniser.warm_up()
        listener = CedGenderListener(store.path("sound_recogniser"))
        listener.warm_up()
        self._director = VoiceDirector(recogniser, listener, self._pace, self._settings.speech)
        self._narrator = Narrator(
            speech_engine,
            self._director,
            self._pace,
            self._settings.speech,
            self._play,
            self._hurry,
        )
        self._wait_for_audio_engine()
        threading.Thread(target=self._handle_audio_events, name="events", daemon=True).start()

    def start(self, window: WindowCapture, player_process_id: int) -> None:
        """Start dubbing a window whose sound comes from the given process."""
        self.stop()
        self._stop_watching = threading.Event()
        self._pace.forget()
        self._audio.send(StartDubbing(player_process_id))
        self._watching = threading.Thread(
            target=self._watch_subtitles, args=(window,), name="subtitles", daemon=True
        )
        self._watching.start()
        threading.Thread(
            target=self._follow_playback_speed,
            args=(player_process_id, self._stop_watching),
            name="playback speed",
            daemon=True,
        ).start()

    def stop(self) -> None:
        """Stop dubbing and give the player its own sound back."""
        if self._watching is None:
            return
        self._stop_watching.set()
        self._watching.join()
        self._watching = None
        self._narrator.forget_waiting_lines()
        self._audio.send(StopDubbing())

    @property
    def playback_speed(self) -> float | None:
        """How fast the video plays, if the player reports it."""
        return self._pace.playback_speed

    @property
    def last_voice(self) -> str:
        """The English voice that spoke the last line."""
        return self._narrator.last_voice

    @property
    def character_count(self) -> int:
        """How many characters have been recognised."""
        return self._director.character_count

    def forget_characters(self) -> None:
        """Give out the voices afresh, for example for another video."""
        self._director.forget_characters()

    @property
    def speaking_speed(self) -> float:
        """How fast the last line was spoken."""
        return self._narrator.last_speed

    @property
    def speech_start_delay_ms(self) -> float:
        """How long after its subtitle the last line was spoken."""
        return self._narrator.last_start_delay_ms

    def set_bypass(self, bypass: bool) -> None:
        """Play the untouched original without dubbing, or go back to dubbing."""
        self._audio.send(SetBypass(bypass))
        self._narrator.forget_waiting_lines()

    def mixer_settings_changed(self) -> None:
        """Pass changed loudness levels on to the audio process."""
        self._audio.send(ChangeMixer(self._settings.mixer))

    def close(self) -> None:
        """Stop everything."""
        self._closing.set()
        if hasattr(self, "_narrator"):
            self.stop()
            self._narrator.close()
        self._learning.shutdown()
        if hasattr(self, "_audio"):
            self._audio.close(CLOSING_SECONDS)

    def _play(self, speech: Samples, overlap_seconds: float, line_began_at: float | None) -> None:
        self._audio.send(PlaySpeech(speech, overlap_seconds, line_began_at))

    def _hurry(self, factor: float) -> None:
        self._audio.send(HurrySpeech(factor))

    def _wait_for_audio_engine(self) -> None:
        deadline = time.monotonic() + LONGEST_LOADING_SECONDS
        while time.monotonic() < deadline and self._audio.is_running:
            match self._audio.next_event(EVENT_WAIT_SECONDS):
                case EngineReady(is_fast_enough=False):
                    self._listener.problem_found(
                        "This graphics card is too slow to remove the voices live."
                    )
                    return
                case EngineReady():
                    return
                case EngineFailed(message=message):
                    raise PipelineError(message)
        raise PipelineError("The audio process did not start.")

    def _handle_audio_events(self) -> None:
        while not self._closing.is_set():
            match self._audio.next_event(EVENT_WAIT_SECONDS):
                case HeardSound(ended_at=ended_at, sound=sound):
                    self._director.hear(ended_at, sound)
                case EngineStatus() as status:
                    self._listener.status_changed(status)
                case EngineFailed(message=message):
                    self._listener.problem_found(message)

    def _follow_playback_speed(self, player_process_id: int, stopping: threading.Event) -> None:
        try:
            reader = PlaybackSpeedReader(player_process_id)
        except OSError:
            logger.exception("Windows cannot report playback speeds")
            return
        while True:
            playback_speed = reader.read()
            if playback_speed is not None and playback_speed != self._pace.playback_speed:
                self._pace.video_plays_at(playback_speed)
            if stopping.wait(PLAYBACK_SPEED_CHECK_SECONDS):
                return

    def _learn_from_line(self, start: float, end: float, speaker_count: int) -> None:
        try:
            self._director.line_finished(start, end, speaker_count)
        except Exception:
            logger.exception("Could not learn from a line")

    def _watch_subtitles(self, window: WindowCapture) -> None:
        watcher = SubtitleWatcher(self._reader, self._settings.subtitles)
        interval = 1 / self._settings.subtitles.checks_per_second
        black_since: float | None = None
        while not self._stop_watching.wait(interval):
            if window.window_was_closed:
                self._listener.problem_found("The video window was closed.")
                return
            picture = window.newest_picture()
            if picture is None:
                continue
            if is_black(picture):
                black_since = black_since or time.monotonic()
                if time.monotonic() - black_since > BLACK_PICTURE_WARNING_SECONDS:
                    self._listener.problem_found(
                        "The video looks completely black. It may be copy-protected, "
                        "in which case its subtitles cannot be read."
                    )
                    black_since = float("inf")
                continue
            black_since = None
            try:
                change = watcher.look(picture)
                if change.finished is not None:
                    self._pace.learn(change.finished.text, change.finished.visible_seconds)
                    # In the background, as it would delay the line that appears now.
                    self._learning.submit(
                        self._learn_from_line,
                        change.finished.appeared_at,
                        change.finished.disappeared_at,
                        change.finished.speaker_count,
                    )
                for line in change.new_lines:
                    self._listener.line_found(line.text)
                    self._narrator.say(line)
            except Exception:
                logger.exception("Could not read the subtitles")
