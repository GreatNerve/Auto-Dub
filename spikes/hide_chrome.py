"""Spike: does the near-silent volume trick work on a real Chrome playing a web page?"""
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile
from hide_audio import SR, reference
from proctap.backends.windows import WindowsBackend
from pycaw.pycaw import AudioUtilities
from scipy.signal import correlate

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
folder = Path(tempfile.mkdtemp(prefix="autodub-chrome-"))
soundfile.write(folder / "test.wav", reference(), SR, subtype="FLOAT")
(folder / "page.html").write_text("<title>AutoDub sound test</title><audio src='test.wav' autoplay loop></audio>")
browser = subprocess.Popen([CHROME, f"--user-data-dir={folder / 'profile'}", "--no-first-run", "--no-default-browser-check",
                            "--autoplay-policy=no-user-gesture-required", "--window-size=400,300", (folder / "page.html").as_uri()])


def browser_process_ids() -> set:
    return {browser.pid} | {child.pid for child in psutil.Process(browser.pid).children(recursive=True)}


try:
    session, deadline = None, time.time() + 15
    while session is None and time.time() < deadline:
        time.sleep(0.2)
        ids = browser_process_ids()
        session = next((s for s in AudioUtilities.GetAllSessions() if s.ProcessId in ids), None)
    print("audio session belongs to browser root process:", session.ProcessId == browser.pid)
    volume = session.SimpleAudioVolume
    volume.SetMasterVolume(0.001, None)
    capture = WindowsBackend(browser.pid)
    capture.start()
    time.sleep(1)
    while capture.read():
        pass
    chunks, finish = [], time.time() + 3
    while time.time() < finish:
        data = capture.read()
        if data:
            chunks.append(np.frombuffer(data, np.float32).reshape(-1, 2)[:, 0])
        else:
            time.sleep(0.002)
    capture.stop()
    volume.SetMasterVolume(1.0, None)
finally:
    for process_id in browser_process_ids():
        try:
            psutil.Process(process_id).kill()
        except psutil.NoSuchProcess:
            pass

captured = np.concatenate(chunks).astype(np.float64)
print(f"captured level {20*np.log10(np.sqrt(np.mean(captured**2)) + 1e-12):.0f} dBFS, samples {captured.size}")
source = np.tile(reference()[:, 0].astype(np.float64), 2)
start = int(np.argmax(correlate(source, captured[:SR], mode="valid", method="fft")))
taps, length = 32, 9600
for offset in (4800, 48000, 96000):
    begin = start + offset
    columns = np.stack([source[begin + d:begin + d + length] for d in range(-taps, taps + 1)], 1)
    part = captured[offset:offset + length]
    fit = columns @ np.linalg.lstsq(columns, part, rcond=None)[0]
    print(f"at {offset/SR:.1f}s: clean match {10*np.log10(np.sum(part**2)/np.sum((part-fit)**2)):.0f} dB")
