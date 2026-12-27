"""Dubs a made-up scene playing in a separate Chrome and measures the result.

Run with ``uv run python benchmarks/live_playback.py --speed 2 --music some_music.ogg``.
The sound that was played is saved to ``benchmarks/results`` for listening.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil
import soundfile
from pycaw.pycaw import AudioUtilities
from scipy.signal import resample_poly

from autodub.audio.messages import EngineStatus
from autodub.audio.player_capture import PlayerCapture
from autodub.audio.player_volume import process_family
from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.pipeline import DubbingPipeline
from autodub.settings import Settings, SubtitleSettings
from autodub.sources import list_video_windows
from autodub.subtitle_line import SubtitleLine
from autodub.subtitles.line_tracker import is_same_text
from autodub.subtitles.window_capture import WindowCapture

CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
RESULTS_FOLDER = Path(__file__).parent / "results"
PAGE_TITLE = "AutoDub live test"
TITLE_FIELDS = 3
# The speakers of the scene have normal voices, not anime voices.
NORMAL_FEMALE_VOICE_HZ = 165
PAUSE_BETWEEN_LINES_SECONDS = 0.35
SILENCE_BEFORE_SECONDS = 4.0
FEMALE, MALE = "af_bella", "am_adam"

# Who speaks, what the original voice says, and which subtitle is shown.
SCENE = [
    (FEMALE, "Good morning everyone, please take your seats.", "I'll never forgive you for this!"),
    (MALE, "I have been waiting here since the early morning.", "What are you doing here, Tanaka?"),
    (FEMALE, "There is nothing left in the kitchen cupboard.", "We'll be late for the ceremony."),
    (MALE, "Bring the wooden boxes over to the other side.", "The Demon King's army is here."),
    (MALE, "My brother used to live next to the river.", "Everyone, get behind me right now!"),
    (FEMALE, "Yes, of course.", "Wait!"),
    (FEMALE, "The weather has been lovely all of this week.", "You idiot! Why didn't you tell me?"),
    (MALE, "We should paint the garden fence tomorrow.", "Because I knew you would worry."),
    (FEMALE, "Could you pass me that blue notebook?", "It's all right. I understand."),
    (MALE, "The train to the harbour leaves at nine.", "Then let's finish this together."),
]

PAGE = """<!doctype html><title>{title}</title>
<style>body{{margin:0;overflow:hidden;background:#345}}canvas{{width:100vw;height:100vh}}
#line{{position:fixed;bottom:6vh;width:100%;text-align:center;color:white;
font:bold 40px Arial;-webkit-text-stroke:7px black;paint-order:stroke fill}}</style>
<canvas id=c width=320 height=180></canvas><div id=line></div>
<audio id=a src=scene.wav autoplay></audio>
<script>
const lines={lines}, a=document.getElementById('a'), box=document.getElementById('line');
const g=document.getElementById('c').getContext('2d'); let shown=-1;
a.playbackRate={speed};
function draw(){{
  const t=performance.now()/700;
  for(let i=0;i<24;i++){{g.fillStyle=`hsl(${{(i*37+t*40)%360}} 70% ${{35+30*Math.sin(t+i)}}%)`;
    g.fillRect(160+150*Math.sin(t+i*1.7)-30,90+80*Math.cos(t*1.3+i)-20,60,40);}}
  const now=lines.findIndex(l=>a.currentTime>=l.start&&a.currentTime<l.end);
  if(now!==shown){{shown=now;box.textContent=now<0?'':lines[now].text;
    document.title='{title}|'+now+'|'+Date.now();}}
  requestAnimationFrame(draw);
}}
draw();
</script>"""


@dataclass
class Observer:
    """Collects everything the pipeline reports."""

    lines: list[tuple[float, str]] = field(default_factory=list)
    statuses: list[EngineStatus] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def line_found(self, line: str) -> None:
        """Remember when a line was found."""
        self.lines.append((time.time(), line))

    def status_changed(self, status: EngineStatus) -> None:
        """Remember live measurements."""
        self.statuses.append(status)

    def problem_found(self, message: str) -> None:
        """Remember a problem."""
        self.problems.append(message)


def build_scene(pipeline: DubbingPipeline, folder: Path, music_path: Path, speed: float) -> float:
    """Write the web page and its sound, and return the length of the scene in seconds."""
    parts, shown_lines, position = [], [], SILENCE_BEFORE_SECONDS * speed
    parts.append(np.zeros(int(position * SAMPLE_RATE), np.float32))
    for voice, original, subtitle in SCENE:
        speech = pipeline.speech_engine.speak(original, voice, 1.0)
        length = len(speech) / SAMPLE_RATE + PAUSE_BETWEEN_LINES_SECONDS
        shown_lines.append({"text": subtitle, "start": position, "end": position + length - 0.1})
        parts += [speech, np.zeros(int(PAUSE_BETWEEN_LINES_SECONDS * SAMPLE_RATE), np.float32)]
        position += length
    voices = np.concatenate(parts)
    music, rate = soundfile.read(music_path, dtype="float32", always_2d=True)
    music = resample_poly(music.mean(axis=1), SAMPLE_RATE, rate)
    music = np.resize(music, len(voices)) * (0.05 / music.std())
    soundfile.write(folder / "scene.wav", np.clip(voices + music, -1, 1), SAMPLE_RATE)
    page = PAGE.format(title=PAGE_TITLE, lines=json.dumps(shown_lines), speed=speed)
    (folder / "scene.html").write_text(page, encoding="utf-8")
    return position


def open_browser(folder: Path) -> subprocess.Popen[bytes]:
    """Open the page in a Chrome that shares nothing with the user's own."""
    return subprocess.Popen(
        [
            str(CHROME),
            f"--user-data-dir={folder / 'profile'}",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            "--disable-features=CalculateNativeWinOcclusion",
            "--window-size=1280,800",
            (folder / "scene.html").as_uri(),
        ]
    )


def wait_for_window() -> tuple[int, int]:
    """Return the handle and process of the test window."""
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        for window in list_video_windows():
            if window.title.startswith(PAGE_TITLE):
                return window.handle, window.process_id
        time.sleep(0.05)
    raise TimeoutError("The test window did not open")


def follow_title(handle: int, shown_at: dict[int, float], finished: threading.Event) -> None:
    """Read from the window title when each subtitle really appeared."""
    title = ctypes.create_unicode_buffer(200)
    while not finished.wait(0.005):
        ctypes.windll.user32.GetWindowTextW(handle, title, len(title))
        fields = title.value.split("|")
        if len(fields) == TITLE_FIELDS:
            shown_at.setdefault(int(fields[1]), float(fields[2].split(" ")[0]) / 1000)


def record_output(process_id: int, recording: list[Samples], finished: threading.Event) -> None:
    """Record what the audio process plays."""
    capture = PlayerCapture(process_id)
    capture.start()
    while not finished.wait(0.01):
        while (sound := capture.read()) is not None:
            recording.append(sound.copy())
    capture.stop()


def player_volumes(process_id: int) -> list[float]:
    """Return the current volume of each of the player's sounds."""
    family = process_family(process_id)
    return [
        session.SimpleAudioVolume.GetMasterVolume()
        for session in AudioUtilities.GetAllSessions()
        if session.ProcessId in family
    ]


def report(observer: Observer, shown_at: dict[int, float], chosen: list[tuple[str, str]]) -> None:
    """Print how well the scene was dubbed."""
    found_correctly, reading_delays, right_voices = 0, [], 0
    for number, (speaker, _original, subtitle) in enumerate(SCENE):
        found = next((when for when, line in observer.lines if is_same_text(line, subtitle)), None)
        if found is not None:
            found_correctly += 1
            reading_delays.append((found - shown_at[number]) * 1000)
        voice = next((voice for voice, line in chosen if is_same_text(line, subtitle)), "")
        right_voices += voice[1:2] == speaker[1:2]
    print(f"subtitles found: {found_correctly}/{len(SCENE)}, reported {len(observer.lines)}")
    print(
        "exact text:",
        sum(
            line == subtitle
            for (_, line), (*_, subtitle) in zip(observer.lines, SCENE, strict=False)
        ),
    )
    print(
        f"reading delay: median {statistics.median(reading_delays):.0f} ms, "
        f"worst {max(reading_delays):.0f} ms"
    )
    print(f"right male or female voice: {right_voices}/{len(SCENE)}")
    delays = [status.total_delay_ms for status in observer.statuses]
    separation = [status.separation_ms for status in observer.statuses]
    print(f"sound delay: median {statistics.median(delays):.0f} ms, worst {max(delays):.0f} ms")
    print(
        f"voice removal: median {statistics.median(separation):.0f} ms, "
        f"worst {max(separation):.0f} ms"
    )
    print(
        f"late steps {observer.statuses[-1].late_steps}, "
        f"dropouts {observer.statuses[-1].dropouts}, "
        f"sound lost {observer.statuses[-1].missing_sound_ms:.0f} ms"
    )
    print("problems:", observer.problems or "none")


def main() -> None:
    """Run the test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--music", type=Path, required=True)
    options = parser.parse_args()

    settings = Settings(subtitles=SubtitleSettings(area=(0.02, 0.8, 0.98, 0.98)))
    settings.voice_choice.female_voice_from_hz = NORMAL_FEMALE_VOICE_HZ
    observer = Observer()
    pipeline = DubbingPipeline(settings, observer)
    pipeline.load()

    # Note which voice is used for each line, and how long speaking it takes.
    chosen: list[tuple[str, str]] = []
    speaking_ms: list[float] = []
    start_delays_ms: list[float] = []
    speeds: list[float] = []
    narrator, voices = pipeline._narrator, pipeline._director
    original_speak, original_choose = narrator._speak, voices.choose
    current_line = [""]

    def noted_speak(line: SubtitleLine) -> None:
        current_line[0], started = line.text, time.perf_counter()
        original_speak(line)
        start_delays_ms.append(narrator.last_start_delay_ms)
        speeds.append(narrator.last_speed)
        speaking_ms.append((time.perf_counter() - started) * 1000)

    def noted_choose(line: SubtitleLine) -> str:
        voice = original_choose(line)
        chosen.append((voice, current_line[0]))
        return voice

    narrator._speak, voices.choose = noted_speak, noted_choose

    folder = Path(tempfile.mkdtemp(prefix="autodub-live-"))
    length = build_scene(pipeline, folder, options.music, options.speed)
    browser = open_browser(folder)
    finished, shown_at, recording = threading.Event(), {}, []
    try:
        handle, process_id = wait_for_window()
        threading.Thread(target=follow_title, args=(handle, shown_at, finished)).start()
        capture = WindowCapture(handle)
        capture.start()
        pipeline.start(capture, process_id)
        audio_process = pipeline._audio._process.pid
        threading.Thread(target=record_output, args=(audio_process, recording, finished)).start()
        time.sleep(length / options.speed + 2)
        print("player volume while dubbing:", player_volumes(process_id))
        pipeline.stop()
        time.sleep(1)
        print("player volume after stopping:", player_volumes(process_id))
        capture.stop()
    finally:
        finished.set()
        pipeline.close()
        for member in process_family(browser.pid):
            try:
                psutil.Process(member).kill()
            except psutil.NoSuchProcess:
                continue
    print(
        f"speaking: median {statistics.median(speaking_ms):.0f} ms, worst {max(speaking_ms):.0f} "
        f"ms, dropped lines {narrator.dropped_lines}"
    )
    print(
        f"speech starts after its subtitle: median {statistics.median(start_delays_ms):.0f} ms, "
        f"worst {max(start_delays_ms):.0f} ms"
    )
    print("speaking speeds:", " ".join(f"{speed:.2f}" for speed in speeds))
    report(observer, shown_at, chosen)
    RESULTS_FOLDER.mkdir(exist_ok=True)
    output = RESULTS_FOLDER / f"live_playback_{options.speed}x.wav"
    soundfile.write(output, np.concatenate(recording), SAMPLE_RATE)
    soundfile.write(
        output.with_name(f"original_{options.speed}x_source.wav"),
        *soundfile.read(folder / "scene.wav"),
    )
    print("saved", output)


if __name__ == "__main__":
    main()
