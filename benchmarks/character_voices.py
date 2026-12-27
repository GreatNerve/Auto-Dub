"""Checks with known speakers whether every character keeps an own voice.

Run with ``uv run python benchmarks/character_voices.py --music some_music.ogg``. Several
speakers talk in random order over music, sped up as a browser does. The director hears them
in simulated time, exactly as it does in the application.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from autodub.audio.pitch import estimate_pitch
from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.tempo import change_tempo
from autodub.model_store import ModelStore
from autodub.settings import SpeechSettings, VoiceChoiceSettings
from autodub.speech import voice_director
from autodub.speech.pace import SpeechPace
from autodub.speech.speech_engine import KokoroSpeechEngine
from autodub.speech.voice_chooser import VoiceChooser
from autodub.speech.voice_director import VoiceDirector
from autodub.speech.voiceprint import CampPlusVoiceprintMaker
from autodub.subtitle_line import SubtitleLine

SPEAKERS = (
    "jf_alpha",
    "jf_gongitsune",
    "jf_nezumi",
    "jf_tebukuro",
    "af_bella",
    "jm_kumo",
    "am_adam",
)
LINES = (
    "Good morning, did you sleep well?",
    "I never said that.",
    "Hurry up or we will miss the last train!",
    "Can I try a bite?",
    "My older sister works at the hospital.",
    "Wait for me!",
    "What on earth are you doing over there?",
    "The exam results come out tomorrow.",
)
MUSIC_BELOW_VOICE = 0.32
SECONDS_UNTIL_SUBTITLE_IS_READ = 0.2
SOUND_ARRIVES_LATE_SECONDS = 0.1
PITCH_STEP = SAMPLE_RATE // 5


class SimulatedClock:
    """Stands in for the time module. The scene goes on while somebody waits."""

    now = 1000.0
    on_sleep: Callable[[], None] = staticmethod(lambda: None)

    def time(self) -> float:
        """Return the simulated time."""
        return self.now

    monotonic = time

    def sleep(self, seconds: float) -> None:
        """Let simulated time pass."""
        self.now += seconds
        self.on_sleep()


def play_scene(speed: float, music: Samples, seed: int = 3, details: bool = True) -> None:
    """Play all lines and print how consistently the voices were given out."""
    clock = SimulatedClock()
    voice_director.time = clock  # type: ignore[assignment]
    store, random = ModelStore(), np.random.default_rng(seed)
    engine = KokoroSpeechEngine(store.path("speech_model"), store.path("speech_voices"))
    settings = SpeechSettings()
    pace, chooser = SpeechPace(settings), VoiceChooser(VoiceChoiceSettings(), settings)
    pace.video_plays_at(speed)
    recogniser = CampPlusVoiceprintMaker(store.path("speaker_model"))
    director = VoiceDirector(recogniser, chooser, pace, settings)

    script = [(speaker, line) for speaker in SPEAKERS for line in LINES]
    given: defaultdict[str, list[str]] = defaultdict(list)
    decision_seconds: list[float] = []
    for speaker, text in (script[index] for index in random.permutation(len(script))):
        voice = engine.speak(text, speaker, 1.0)
        start = random.integers(0, len(music) - len(voice))
        background = music[start : start + len(voice)]
        mixed = voice + background * (voice.std() / background.std() * MUSIC_BELOW_VOICE)
        heard = change_tempo(mixed.astype(np.float32), speed)
        appeared_at = clock.now
        for offset in range(0, len(heard), PITCH_STEP):
            pitch = estimate_pitch(heard[offset : offset + PITCH_STEP])
            if pitch:
                chooser.hear(appeared_at + offset / SAMPLE_RATE, pitch)
        given_so_far = [0]

        def let_sound_arrive(
            heard: Samples = heard,
            appeared_at: float = appeared_at,
            given_so_far: list[int] = given_so_far,
        ) -> None:
            arrived = clock.now - SOUND_ARRIVES_LATE_SECONDS - appeared_at
            until = min(max(int(arrived * SAMPLE_RATE), 0), len(heard))
            if until > given_so_far[0]:
                sound = heard[given_so_far[0] : until]
                director.hear(appeared_at + until / SAMPLE_RATE, sound)
                given_so_far[0] = until

        clock.on_sleep = let_sound_arrive
        clock.sleep(SECONDS_UNTIL_SUBTITLE_IS_READ)
        given[speaker].append(director.choose(SubtitleLine(text, appeared_at)))
        decision_seconds.append(clock.now - appeared_at)
        ended_at = appeared_at + len(heard) / SAMPLE_RATE
        clock.now = max(clock.now, ended_at + SOUND_ARRIVES_LATE_SECONDS)
        let_sound_arrive()
        director.line_finished(appeared_at, ended_at, 1)
        clock.now = ended_at + 0.3

    total = len(script)
    usual = {speaker: Counter(voices).most_common(1)[0] for speaker, voices in given.items()}
    consistent = sum(count for _, count in usual.values())
    print(
        f"playback {speed}x: {consistent}/{total} lines in the speaker's usual voice, "
        f"{len({voice for voice, _ in usual.values()})} different voices for "
        f"{len(SPEAKERS)} speakers, {director.character_count} characters remembered, "
        f"speaker known after {np.mean(decision_seconds):.2f} s"
    )
    for speaker, voices in given.items() if details else ():
        print(f"  {speaker:14}", dict(Counter(voices)))


def main() -> None:
    """Run the scene at one playback speed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=2.0)
    options = parser.parse_args()
    music, rate = soundfile.read(options.music, dtype="float32", always_2d=True)
    play_scene(options.speed, resample_poly(music.mean(axis=1), SAMPLE_RATE, rate))


if __name__ == "__main__":
    main()
