"""Spike: time per HT-Demucs pass on this GPU for different context lengths and precisions."""
import sys
import time

import numpy as np
import torch
from demucs.pretrained import get_model

torch.backends.cudnn.benchmark = True
name = sys.argv[1] if len(sys.argv) > 1 else "htdemucs"
bag = get_model(name)
models = list(bag.models) if hasattr(bag, "models") else [bag]
# In the fine-tuned bag each model specialises in one source; keep only the vocal one.
model = models[bag.sources.index("vocals")] if len(models) > 1 else models[0]
model = model.cuda().eval()
model.use_train_segment = False
sr = model.samplerate
print(name, torch.cuda.get_device_name(0), "sources", model.sources)

with torch.inference_mode():
    for seconds in (7.8, 5.0, 3.0, 2.0):
        x = torch.randn(1, 2, int(seconds * sr), device="cuda") * 0.1
        for half in (False, True):
            torch.cuda.reset_peak_memory_stats()
            times = []
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                for i in range(35):
                    t = time.perf_counter()
                    y = model(x)
                    torch.cuda.synchronize()
                    if i >= 10:
                        times.append((time.perf_counter() - t) * 1000)
            print(f"context {seconds}s {'fp16' if half else 'fp32'}: median {np.median(times):.0f} ms, "
                  f"p95 {np.percentile(times, 95):.0f} ms, peak {torch.cuda.max_memory_allocated()/2**20:.0f} MB, "
                  f"finite {bool(torch.isfinite(y).all())}", flush=True)
