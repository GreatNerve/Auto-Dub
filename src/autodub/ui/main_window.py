"""The main window: choose a video, mark its subtitles and start dubbing."""

from __future__ import annotations

import threading
from collections.abc import Callable

import sounddevice
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from autodub.audio.messages import EngineStatus
from autodub.audio.sound import SAMPLE_RATE
from autodub.pipeline import DubbingPipeline
from autodub.settings import Settings
from autodub.sources import (
    SoundApplication,
    VideoWindow,
    list_sound_applications,
    list_video_windows,
)
from autodub.speech.pronunciation import AMERICAN, BRITISH
from autodub.speech.voices import display_name, voices_of
from autodub.subtitles.window_capture import WindowCapture, crop_to_area
from autodub.ui.global_hotkey import GlobalHotkey
from autodub.ui.pictures import to_pixmap
from autodub.ui.subtitle_area_selector import SubtitleAreaSelector

PREVIEW_INTERVAL_MS = 250
PREVIEW_WIDTH = 560
PREVIEW_HEIGHT = 100
PERCENT = 100
LOUDEST_PERCENT = 200
EARLIEST_SPEECH_MS, LATEST_SPEECH_MS, SPEECH_SHIFT_STEP_MS = -1000, 1000, 50
SLOWEST_SPEECH, FASTEST_SPEECH, SPEECH_SPEED_STEP = 0.5, 3.0, 0.25
LANGUAGES = {AMERICAN: "English (US)", BRITISH: "English (UK)"}
VOICE_SAMPLE_TEXT = "Hello! This is how I will sound."
VOICE_SAMPLE_SPEED = 1.2


class PipelineNews(QObject):
    """Carries news from the pipeline's threads to the window."""

    loaded = Signal()
    line = Signal(str)
    status = Signal(EngineStatus)
    problem = Signal(str)

    def line_found(self, line: str) -> None:
        """Pass on a subtitle line."""
        self.line.emit(line)

    def status_changed(self, status: EngineStatus) -> None:
        """Pass on live measurements."""
        self.status.emit(status)

    def problem_found(self, message: str) -> None:
        """Pass on a problem."""
        self.problem.emit(message)


class MainWindow(QMainWindow):
    """Everything the user sees."""

    def __init__(self, settings: Settings) -> None:
        """Build the window and load the models in the background."""
        super().__init__()
        self.setWindowTitle("Auto-Dub")
        self._settings = settings
        self._capture: WindowCapture | None = None
        self._is_dubbing = False
        self._is_bypassed = False

        self._news = PipelineNews()
        self._news.loaded.connect(self._models_loaded)
        self._news.line.connect(lambda line: self._last_line.setText(line))
        self._news.status.connect(self._show_status)
        self._news.problem.connect(lambda message: self._message.setText(message))
        self._pipeline = DubbingPipeline(settings, self._news)

        self._build()
        self._refresh_sources()
        self._bypass_hotkey = GlobalHotkey(self._toggle_bypass)
        self._assign_bypass_hotkey()

        self._preview_timer = QTimer(self, interval=PREVIEW_INTERVAL_MS)
        self._preview_timer.timeout.connect(self._update_preview)
        self._preview_timer.start()
        threading.Thread(target=self._load_models, name="loading", daemon=True).start()

    # Building the window

    def _build(self) -> None:
        layout = QVBoxLayout()
        layout.addWidget(self._build_sources())
        layout.addWidget(self._build_voices())
        layout.addWidget(self._build_loudness())
        layout.addLayout(self._build_controls())
        self._last_line = QLabel("")
        self._last_line.setWordWrap(True)
        self._measurements = QLabel("")
        self._message = QLabel("Loading models...")
        self._message.setWordWrap(True)
        for label in (self._last_line, self._measurements, self._message):
            layout.addWidget(label)
        content = QWidget()
        content.setLayout(layout)
        self.setCentralWidget(content)

    def _build_sources(self) -> QGroupBox:
        self._window_choice = QComboBox()
        self._window_choice.currentIndexChanged.connect(self._window_chosen)
        self._sound_choice = QComboBox()
        refresh = QPushButton("Refresh lists")
        refresh.clicked.connect(self._refresh_sources)
        self._select_area = QPushButton("Select subtitle area")
        self._select_area.clicked.connect(self._choose_subtitle_area)
        outlined = QCheckBox("Subtitles have a dark outline or box")
        outlined.setChecked(self._settings.subtitles.letters_have_dark_outline)
        outlined.toggled.connect(
            lambda on: setattr(self._settings.subtitles, "letters_have_dark_outline", on)
        )
        self._preview = QLabel("Choose a video window")
        self._preview.setFixedSize(PREVIEW_WIDTH, PREVIEW_HEIGHT)
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)

        buttons = QHBoxLayout()
        buttons.addWidget(refresh)
        buttons.addWidget(self._select_area)
        form = QFormLayout()
        form.addRow("Video window", self._window_choice)
        form.addRow("Sound from", self._sound_choice)
        form.addRow(buttons)
        form.addRow("Subtitle area", self._preview)
        form.addRow("", outlined)
        return _group("Video", form)

    def _build_voices(self) -> QGroupBox:
        self._voice_choices = {"female_voice": QComboBox(), "male_voice": QComboBox()}
        self._test_buttons = []
        self._accent_choice = QComboBox()
        for accent, language in LANGUAGES.items():
            self._accent_choice.addItem(language, accent)
        self._accent_choice.setCurrentIndex(
            self._accent_choice.findData(self._settings.speech.accent)
        )
        self._accent_choice.setEnabled(False)
        self._accent_choice.currentIndexChanged.connect(self._change_accent)
        form = QFormLayout()
        form.addRow("Language", self._accent_choice)
        for setting_name, choice in self._voice_choices.items():
            test = QPushButton("Test")
            test.setEnabled(False)
            test.clicked.connect(lambda _checked=False, box=choice: self._play_voice_sample(box))
            self._test_buttons.append(test)
            row = QHBoxLayout()
            row.addWidget(choice, stretch=1)
            row.addWidget(test)
            form.addRow(setting_name.replace("_", " ").capitalize(), row)
        self._list_voices()
        for setting_name, choice in self._voice_choices.items():
            choice.currentIndexChanged.connect(
                lambda _index, name=setting_name, box=choice: setattr(
                    self._settings.speech, name, box.currentData()
                )
            )

        characters = QCheckBox("A different voice for each character")
        characters.setChecked(self._settings.speech.voice_for_each_character)
        characters.toggled.connect(self._change_character_voices)
        self._forget_button = QPushButton("Start over")
        self._forget_button.setToolTip("Forget all characters, for example before another show")
        self._forget_button.setEnabled(False)
        self._forget_button.clicked.connect(self._pipeline.forget_characters)
        character_row = QHBoxLayout()
        character_row.addWidget(characters, stretch=1)
        character_row.addWidget(self._forget_button)
        form.addRow("Characters", character_row)

        acting = QCheckBox("Loudness and tone follow the original line")
        acting.setChecked(self._settings.speech.follow_acting)
        acting.toggled.connect(lambda on: setattr(self._settings.speech, "follow_acting", on))
        form.addRow("Acting", acting)

        automatic = QCheckBox("Follow the playback speed of the video")
        automatic.setChecked(self._settings.speech.automatic_speed)
        speed = QDoubleSpinBox(suffix="x")
        speed.setRange(SLOWEST_SPEECH, FASTEST_SPEECH)
        speed.setSingleStep(SPEECH_SPEED_STEP)
        speed.setValue(self._settings.speech.manual_speed)
        speed.setEnabled(not self._settings.speech.automatic_speed)
        speed.valueChanged.connect(
            lambda value: setattr(self._settings.speech, "manual_speed", value)
        )
        automatic.toggled.connect(lambda on: setattr(self._settings.speech, "automatic_speed", on))
        automatic.toggled.connect(speed.setDisabled)
        form.addRow("Speaking speed", automatic)
        form.addRow("Fixed speed instead", speed)

        shift = QSpinBox(suffix=" ms")
        shift.setRange(EARLIEST_SPEECH_MS, LATEST_SPEECH_MS)
        shift.setSingleStep(SPEECH_SHIFT_STEP_MS)
        shift.setValue(self._settings.mixer.speech_shift_ms)
        shift.setToolTip("Below zero, music and effects wait so that speech comes earlier in them")
        shift.valueChanged.connect(lambda value: self._change_mixer("speech_shift_ms", value))
        form.addRow("Speech later (+) or earlier (-)", shift)
        return _group("English voices", form)

    def _build_loudness(self) -> QGroupBox:
        form = QFormLayout()
        for title, setting_name in (
            ("Music and effects", "background_level"),
            ("English voice", "dub_level"),
            ("Original voice", "original_voice_level"),
        ):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, LOUDEST_PERCENT)
            slider.setValue(round(getattr(self._settings.mixer, setting_name) * PERCENT))
            slider.valueChanged.connect(self._loudness_changer(setting_name))
            form.addRow(title, slider)
        return _group("Loudness", form)

    def _build_controls(self) -> QHBoxLayout:
        self._start_button = QPushButton("Start dubbing")
        self._start_button.setEnabled(False)
        self._start_button.clicked.connect(self._start_or_stop)
        self._bypass_button = QPushButton("Play original")
        self._bypass_button.setCheckable(True)
        self._bypass_button.setEnabled(False)
        self._bypass_button.clicked.connect(self._toggle_bypass)
        self._hotkey_edit = QKeySequenceEdit(QKeySequence(self._settings.hotkeys.bypass))
        self._hotkey_edit.setMaximumSequenceLength(1)
        self._hotkey_edit.setToolTip("Shortcut for playing the original, for example during songs")
        self._hotkey_edit.editingFinished.connect(self._bypass_hotkey_edited)
        controls = QHBoxLayout()
        controls.addWidget(self._start_button, stretch=1)
        controls.addWidget(self._bypass_button)
        controls.addWidget(self._hotkey_edit)
        return controls

    # Loading

    def _load_models(self) -> None:
        try:
            self._pipeline.load()
        except Exception as problem:  # noqa: BLE001  (shown to the user)
            self._news.problem_found(f"Could not load: {problem}")
        else:
            self._news.loaded.emit()

    def _models_loaded(self) -> None:
        for button in self._test_buttons:
            button.setEnabled(True)
        self._accent_choice.setEnabled(True)
        self._forget_button.setEnabled(True)
        self._start_button.setEnabled(True)
        self._message.setText("Ready. Choose the video window and mark the subtitles.")

    # Choosing sources

    def _refresh_sources(self) -> None:
        chosen: VideoWindow | None = self._window_choice.currentData()
        self._window_choice.blockSignals(True)
        self._window_choice.clear()
        for window in list_video_windows():
            self._window_choice.addItem(window.title, window)
            if chosen is not None and window.handle == chosen.handle:
                self._window_choice.setCurrentIndex(self._window_choice.count() - 1)
        self._window_choice.blockSignals(False)
        if self._window_choice.currentData() != chosen:
            self._window_chosen()

        self._sound_choice.clear()
        self._sound_choice.addItem("Same as video window", None)
        for application in list_sound_applications():
            self._sound_choice.addItem(application.name, application)

    def _window_chosen(self) -> None:
        if self._is_dubbing:
            self._stop_dubbing()
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        window: VideoWindow | None = self._window_choice.currentData()
        if window is None:
            return
        self._capture = WindowCapture(window.handle)
        try:
            self._capture.start()
        except Exception as problem:  # noqa: BLE001  (shown to the user)
            self._capture = None
            self._message.setText(f"This window cannot be captured: {problem}")

    def _choose_subtitle_area(self) -> None:
        picture = self._capture.newest_picture() if self._capture else None
        if picture is None:
            self._message.setText("There is no picture yet. The window must not be minimised.")
            return
        selector = SubtitleAreaSelector(to_pixmap(picture), self._settings.subtitles.area, self)
        if selector.exec():
            self._settings.subtitles.area = selector.area
            self._settings.save()

    def _update_preview(self) -> None:
        picture = self._capture.newest_picture() if self._capture else None
        if picture is None or self.isMinimized():
            return
        area = to_pixmap(crop_to_area(picture, self._settings.subtitles.area))
        self._preview.setPixmap(
            area.scaled(self._preview.size(), Qt.AspectRatioMode.KeepAspectRatio)
        )

    # Dubbing

    def _start_or_stop(self) -> None:
        if self._is_dubbing:
            self._stop_dubbing()
            return
        window: VideoWindow | None = self._window_choice.currentData()
        application: SoundApplication | None = self._sound_choice.currentData()
        if window is None or self._capture is None:
            self._message.setText("Choose a video window first.")
            return
        self._settings.save()
        self._pipeline.start(
            self._capture, application.process_id if application else window.process_id
        )
        self._is_dubbing = True
        self._start_button.setText("Stop dubbing")
        self._bypass_button.setEnabled(True)
        self._message.setText("Dubbing.")

    def _stop_dubbing(self) -> None:
        if self._is_bypassed:
            self._toggle_bypass()
        self._pipeline.stop()
        self._is_dubbing = False
        self._start_button.setText("Start dubbing")
        self._bypass_button.setEnabled(False)
        self._measurements.setText("")
        self._message.setText("Stopped. The player has its own sound back.")

    def _toggle_bypass(self) -> None:
        if not self._is_dubbing:
            return
        self._is_bypassed = not self._is_bypassed
        self._bypass_button.setChecked(self._is_bypassed)
        self._pipeline.set_bypass(self._is_bypassed)
        self._message.setText("Playing the original." if self._is_bypassed else "Dubbing.")

    def _show_status(self, status: EngineStatus) -> None:
        if not self._is_dubbing:
            return
        self._measurements.setText(
            f"Playing on {status.output_device or 'no device'}\n"
            f"Video speed {self._playback_speed_text()}   "
            f"Speaking speed {self._pipeline.speaking_speed:.1f}x   "
            f"Voice {self._voice_text()}\n"
            f"Sound delay {status.total_delay_ms:.0f} ms   "
            f"Speech starts after {self._pipeline.speech_start_delay_ms:.0f} ms   "
            f"Voice removal {status.separation_ms:.0f} ms   "
            f"Late steps {status.late_steps}   Dropouts {status.dropouts}"
        )
        if status.player_is_paused:
            self._message.setText("The video is paused.")
        elif not self._is_bypassed:
            self._message.setText("Dubbing.")
        if not status.player_has_sound:
            self._message.setText("The chosen application is not playing any sound yet.")

    def _list_voices(self) -> None:
        """Offer the voices with the chosen accent, and use the first if the saved one is not."""
        speech = self._settings.speech
        for setting_name, choice in self._voice_choices.items():
            voices = voices_of(speech.accent, is_female=setting_name == "female_voice")
            if getattr(speech, setting_name) not in voices:
                setattr(speech, setting_name, voices[0])
            wanted = voices.index(getattr(speech, setting_name))
            choice.blockSignals(True)
            choice.clear()
            for voice in voices:
                choice.addItem(display_name(voice), voice)
            choice.setCurrentIndex(wanted)
            choice.blockSignals(False)

    def _change_accent(self) -> None:
        self._settings.speech.accent = self._accent_choice.currentData()
        self._list_voices()
        self._pipeline.forget_characters()

    def _change_character_voices(self, on: bool) -> None:
        self._settings.speech.voice_for_each_character = on

    def _voice_text(self) -> str:
        if not self._settings.speech.voice_for_each_character:
            return display_name(self._pipeline.last_voice)
        name = display_name(self._pipeline.last_voice)
        return f"{name} ({self._pipeline.character_count} characters so far)"

    def _playback_speed_text(self) -> str:
        speed = self._pipeline.playback_speed
        return f"{speed:g}x" if speed else "not reported by this player"

    # Settings

    def _play_voice_sample(self, choice: QComboBox) -> None:
        speech = self._pipeline.speech_engine.speak(
            VOICE_SAMPLE_TEXT, choice.currentData(), VOICE_SAMPLE_SPEED
        )
        sounddevice.play(speech, SAMPLE_RATE)

    def _loudness_changer(self, setting_name: str) -> Callable[[int], None]:
        return lambda percent: self._change_mixer(setting_name, percent / PERCENT)

    def _change_mixer(self, setting_name: str, value: float) -> None:
        setattr(self._settings.mixer, setting_name, value)
        if self._is_dubbing:
            self._pipeline.mixer_settings_changed()

    def _bypass_hotkey_edited(self) -> None:
        self._settings.hotkeys.bypass = self._hotkey_edit.keySequence().toString()
        self._assign_bypass_hotkey()

    def _assign_bypass_hotkey(self) -> None:
        shortcut = self._settings.hotkeys.bypass
        if shortcut and not self._bypass_hotkey.assign(shortcut):
            self._message.setText(f"{shortcut} cannot be used as a shortcut. Choose another one.")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Save the settings and give the player its sound back before closing."""
        self._preview_timer.stop()
        self._bypass_hotkey.release()
        self._settings.save()
        self._pipeline.close()
        if self._capture is not None:
            self._capture.stop()
        event.accept()


def _group(title: str, layout: QFormLayout) -> QGroupBox:
    group = QGroupBox(title)
    group.setLayout(layout)
    return group
