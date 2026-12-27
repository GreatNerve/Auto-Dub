"""Spike: Kokoro latency and real speaking rate at 1x to 2.5x; writes WAVs to listen to."""
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from ocr_compare import LINES

OUT = Path("spikes/out/speech")
OUT.mkdir(parents=True, exist_ok=True)
tts = Kokoro("models/kokoro-v1.0.onnx", "models/voices-v1.0.bin")
lines = [x.replace("\n", " ").replace("- ", "") for x in LINES[:5]]
tts.create("Warm up.", voice="af_heart")
for speed in (1.0, 1.5, 2.0, 2.5):
    for voice in ("af_heart", "am_michael"):
        clips, cost, spoken, chars = [], [], 0.0, 0
        try:
            for text in lines:
                t = time.perf_counter()
                wav, sr = tts.create(text, voice=voice, speed=speed, lang="en-us")
                cost.append((time.perf_counter() - t) * 1000)
                spoken += len(wav) / sr
                chars += len(text)
                clips += [wav, np.zeros(sr // 5, np.float32)]
        except (ValueError, AssertionError) as e:
            print(f"speed {speed} {voice}: rejected: {e}")
            continue
        sf.write(OUT / f"{voice}_{speed}x.wav", np.concatenate(clips), sr)
        print(f"speed {speed} {voice}: {chars/spoken:.1f} chars/s, make time median {np.median(cost):.0f} ms, worst {max(cost):.0f} ms")
