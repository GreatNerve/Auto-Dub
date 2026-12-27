"""Spike: can a MelBand RoFormer vocal model run live here? Timing only, so random weights are fine."""
import time

import numpy as np
import torch
from bs_roformer import MelBandRoformer

model = MelBandRoformer(
    dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
    num_bands=60, dim_head=64, heads=8, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
    stft_win_length=2048, mask_estimator_depth=2,
).cuda().eval()
print(f"parameters: {sum(p.numel() for p in model.parameters())/1e6:.0f} M", flush=True)
for context_seconds in (3.0, 5.0, 8.0):
    audio = torch.randn(1, 2, int(context_seconds * 44100), device="cuda") * 0.1
    durations_ms = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for pass_number in range(5):
            started = time.perf_counter()
            model(audio)
            torch.cuda.synchronize()
            if pass_number >= 2:
                durations_ms.append((time.perf_counter() - started) * 1000)
    print(f"context {context_seconds}s: median {np.median(durations_ms):.0f} ms, "
          f"peak {torch.cuda.max_memory_allocated()/2**20:.0f} MB", flush=True)
