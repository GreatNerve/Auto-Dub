"""Spike: is recorded sound lost when it is only read every 160 ms? And which parts use the processor?"""
import subprocess
import sys
import time

import cv2
import numpy as np
from proctap.backends.windows import WindowsBackend

from autodub.subtitles.text_isolation import find_letters

child = subprocess.Popen([sys.executable, "spikes/hide_audio.py", "play"], stdout=subprocess.DEVNULL)
time.sleep(2.5)
capture = WindowsBackend(child.pid)
capture.start()
time.sleep(0.3)
for pause in (0.002, 0.05, 0.16):
    while capture.read():
        pass
    started, samples = time.perf_counter(), 0
    while time.perf_counter() - started < 2:
        time.sleep(pause)
        while data := capture.read():
            samples += len(data) // 8
    elapsed = time.perf_counter() - started
    print(f"read every {pause*1000:.0f} ms: {samples / (elapsed * 48000) * 100:.0f}% of the sound arrived")
capture.stop()
subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True)

area = cv2.resize(np.random.default_rng(0).integers(0, 255, (6, 12, 3), np.uint8), (1840, 300))
for threads in (None, 1):
    if threads:
        cv2.setNumThreads(threads)
    wall, processor = time.perf_counter(), time.process_time()
    for _ in range(60):
        find_letters(area)
    print(f"find letters, cv2 threads {cv2.getNumThreads()}: {(time.perf_counter()-wall)/60*1000:.1f} ms each, "
          f"processor {(time.process_time()-processor)/60*1000:.1f} ms each")
