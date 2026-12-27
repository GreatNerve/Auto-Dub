"""Spike: locate the error in the boosted capture (gaps, drift, gain ramp or filtering)."""
import subprocess
import sys
import time

import numpy as np
import psutil
from hide_audio import SR, reference
from proctap.backends.windows import WindowsBackend
from pycaw.pycaw import AudioUtilities
from scipy.signal import correlate

child = subprocess.Popen([sys.executable, "spikes/hide_audio.py", "play"])
try:
    found, deadline = None, time.time() + 10
    while found is None and time.time() < deadline:
        time.sleep(0.2)
        pids = {child.pid} | {c.pid for c in psutil.Process(child.pid).children(recursive=True)}
        found = next((s for s in AudioUtilities.GetAllSessions() if s.ProcessId in pids), None)
    vol = found.SimpleAudioVolume
    vol.SetMasterVolume(0.001, None)
    cap = WindowsBackend(child.pid)
    cap.start()
    time.sleep(0.5)
    while cap.read():
        pass
    chunks, end = [], time.time() + 6
    while time.time() < end:
        data = cap.read()
        if data:
            chunks.append(np.frombuffer(data, np.float32).reshape(-1, 2)[:, 0])
        else:
            time.sleep(0.002)
    cap.stop()
    vol.SetMasterVolume(1.0, None)
finally:
    for c in psutil.Process(child.pid).children(recursive=True):
        c.kill()
    child.kill()

y = np.concatenate(chunks).astype(np.float64)
ref = reference()[:, 0].astype(np.float64)
print("samples", y.size, "expected", 6 * SR, "chunk sizes", sorted({c.size for c in chunks}))
start = int(np.argmax(correlate(ref, y[:SR], mode="valid", method="fft")))
n = 4800
for i in range(0, y.size - n, n * 4):
    seg = y[i:i + n]
    lo = max(0, start + i - 2000)
    c = correlate(ref[lo:start + i + n + 2000], seg, mode="valid", method="fft")
    lag = lo + int(np.argmax(c)) - (start + i)
    r = ref[start + i + lag:start + i + lag + n]
    g = np.dot(seg, r) / np.dot(r, r)
    snr = 10 * np.log10(np.sum(r**2) / np.sum((seg / g - r) ** 2))
    # A best-fit short filter removes any fractional delay or fixed EQ.
    k = 32
    if start + i + lag - k < 0 or start + i + lag + n + k > ref.size:
        continue
    A = np.stack([ref[start + i + lag + d:start + i + lag + d + n] for d in range(-k, k + 1)], 1)
    h, *_ = np.linalg.lstsq(A, seg, rcond=None)
    fsnr = 10 * np.log10(np.sum(seg**2) / np.sum((seg - A @ h) ** 2))
    print(f"t={i/SR:.1f}s lag={lag} gain={g:.7f} snr={snr:.1f} snr_after_filter_fit={fsnr:.1f}")
