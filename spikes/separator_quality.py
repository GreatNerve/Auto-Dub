"""Spike: background quality of streamed HT-Demucs by context length, at 1x and 2x playback."""
import sys
import time

import numpy as np
import soundfile as sf
import torch
from demucs.pretrained import get_model
from scipy.signal import resample_poly

SR, WINDOW = 44100, 4096
OUT = "spikes/out/separation"


def load(path: str, seconds: float, offset: float = 0) -> np.ndarray:
    x, sr = sf.read(path, always_2d=True)
    x = resample_poly(x[int(offset * sr):], SR, sr)[: int(seconds * SR)]
    return np.repeat(x, 2, 1)[:, :2] if x.shape[1] == 1 else x


def wsola(mix: np.ndarray, parts: list, rate: float) -> list:
    """Speed up like a browser does, applying the mix's splice points to every part."""
    n, hop, search = 1764, 882, 400
    win = np.hanning(n + 1)[:n, None]
    mono, frames = mix.mean(1), int((len(mix) - n - 2 * search) / (hop * rate)) - 1
    outs = [np.zeros((frames * hop + n, 2)) for _ in parts]
    pos = 0
    for i in range(frames):
        if i:
            target = mono[pos + hop:pos + hop + n]
            base = max(0, int(i * hop * rate) - search)
            region = mono[base:base + 2 * search + n]
            pos = base + int(np.argmax(np.correlate(region, target[: len(region)], "valid")))
        for o, p in zip(outs, parts):
            o[i * hop:i * hop + n] += p[pos:pos + n] * win
    return outs


def stream(model, mix: np.ndarray, context: float, step_ms: int) -> np.ndarray:
    c, step = int(context * SR), int(step_ms * SR / 1000)
    x = torch.from_numpy(np.pad(mix, ((c, WINDOW + step), (0, 0))).T.astype(np.float32)).cuda()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(mix), step):
            end = start + step + WINDOW + c
            seg = x[:, end - c:end]
            scale = seg.std() + 1e-5
            voc = model((seg / scale)[None])[0, model.sources.index("vocals")].float() * scale
            out.append(voc[:, c - WINDOW - step:c - WINDOW].cpu().numpy())
    return np.concatenate(out, 1).T[: len(mix)]


def db(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * np.log10(np.sum(a**2) / (np.sum(b**2) + 1e-12))


import os

RATES = [float(r) for r in os.environ.get("RATES", "1,2").split(",")]
CONTEXTS = [c for c in ((7.8, 250), (5.0, 160), (3.0, 100)) if str(c[0]) in os.environ.get("CONTEXTS", "7.8,5.0,3.0")]
name = sys.argv[1]
bag = get_model(name)
models = list(getattr(bag, "models", [bag]))
model = models[bag.sources.index("vocals")] if len(models) > 1 else models[0]
model = model.cuda().eval()
model.use_train_segment = False
speech = load("spikes/out/speech/af_heart_1.0x.wav", 14)
for track in sys.argv[2:] or ("strings", "electronic"):
    music = load(f"spikes/out/music/{track}.ogg", 14, 8)
    n = min(len(speech), len(music))
    v, m = speech[:n], music[:n] * (speech[:n].std() / music[:n].std()) * 0.7
    for rate in RATES:
        a, b = (v, m) if rate == 1 else wsola(v + m, [v, m], rate)
        mix = a + b
        sf.write(f"{OUT}/{track}_{rate}x_0_original.wav", mix / np.abs(mix).max() * 0.8, SR)
        for context, step in CONTEXTS:
            t = time.time()
            bg = mix - stream(model, mix, context, step)
            sf.write(f"{OUT}/{track}_{rate}x_{name}_{context}s.wav", bg / np.abs(mix).max() * 0.8, SR)
            residual = np.sum(bg * a) / np.sum(a * a)
            print(f"{name} {track} {rate}x context {context}s: background SDR {db(b, bg - b):.1f} dB "
                  f"(before {db(b, a):.1f}), voice left {20*np.log10(abs(residual)+1e-6):.0f} dB, {time.time()-t:.0f}s", flush=True)
