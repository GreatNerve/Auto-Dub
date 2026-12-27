"""Spike: can a player be turned down to near silence, captured, and boosted back cleanly?"""
import subprocess
import sys
import time

import numpy as np
from scipy.signal import correlate

SR = 48000


def reference() -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(SR * 20) / SR
    x = 0.05 * np.sin(2 * np.pi * (200 + 150 * t) * t) + 0.02 * rng.standard_normal(t.size)
    return np.column_stack([x, x]).astype(np.float32)


def play() -> None:
    import sounddevice as sd

    wasapi = next(i for i, a in enumerate(sd.query_hostapis()) if "WASAPI" in a["name"])
    dev = sd.query_hostapis(wasapi)["default_output_device"]
    print(sd.query_devices(dev)["name"], sd.query_devices(dev)["default_samplerate"], flush=True)
    sd.play(reference(), SR, device=dev, extra_settings=sd.WasapiSettings(auto_convert=True))
    sd.wait()


def main() -> None:
    import psutil
    from proctap.backends.windows import WindowsBackend
    from pycaw.pycaw import AudioUtilities

    child = subprocess.Popen([sys.executable, __file__, "play"])
    try:
        time.sleep(2)
        pids = {child.pid} | {c.pid for c in psutil.Process(child.pid).children(recursive=True)}
        sessions = [s for s in AudioUtilities.GetAllSessions() if s.ProcessId in pids]
        print("sessions", [(s.ProcessId, s.State) for s in sessions])
        vol = sessions[0].SimpleAudioVolume
        ref = reference()[:, 0]
        cap = WindowsBackend(child.pid)
        print("native format", cap._native.get_format())
        cap.start()
        for level in (0.05, 0.01, 0.001, 0.0001, 0.0):
            vol.SetMasterVolume(level, None)
            time.sleep(0.4)
            while cap.read():
                pass
            chunks, end = [], time.time() + 1.5
            while time.time() < end:
                data = cap.read()
                if data:
                    chunks.append(np.frombuffer(data, np.float32).reshape(-1, 2)[:, 0])
                else:
                    time.sleep(0.002)
            y = np.concatenate(chunks)[4800:52800].astype(np.float64)
            rms = np.sqrt(np.mean(y**2))
            if rms == 0:
                print(f"level {level}: captured pure silence")
                continue
            start = int(np.argmax(np.abs(correlate(ref, y, mode="valid", method="fft"))))
            r = ref[start:start + y.size].astype(np.float64)
            gain = np.dot(y, r) / np.dot(r, r)
            err = y / gain - r
            snr = 10 * np.log10(np.sum(r**2) / np.sum(err**2))
            print(f"level {level}: rms {20*np.log10(rms):.1f} dBFS, gain {gain:.6f}, SNR after boost {snr:.1f} dB")
        cap.stop()
        vol.SetMasterVolume(1.0, None)
    finally:
        for c in psutil.Process(child.pid).children(recursive=True):
            c.kill()
        child.kill()


if __name__ == "__main__":
    play() if sys.argv[1:] == ["play"] else main()
