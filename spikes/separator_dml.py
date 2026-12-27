"""Spike: time per HT-Demucs pass through DirectML on each graphics adapter."""
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort

path, dev = sys.argv[1], int(sys.argv[2])
so = ort.SessionOptions()
so.enable_mem_pattern = False
so.log_severity_level = 3
if "nofuse" in sys.argv:
    so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
s = ort.InferenceSession(path, so, providers=[("DmlExecutionProvider", {"device_id": dev}), "CPUExecutionProvider"])
print("providers", s.get_providers(), "inputs", [(i.name, i.shape, i.type) for i in s.get_inputs()], "outputs", [(o.name, o.shape) for o in s.get_outputs()])
feed = {i.name: np.random.default_rng(0).standard_normal([d if isinstance(d, int) else 1 for d in i.shape]).astype(np.float32) * 0.1 for i in s.get_inputs()}
times, end = [], time.time() + 15
while time.time() < end and len(times) < 40:
    t = time.perf_counter()
    s.run(None, feed)
    times.append((time.perf_counter() - t) * 1000)
used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print(f"adapter {dev}: first {times[0]:.0f} ms, median {np.median(times[2:]):.0f} ms, p95 {np.percentile(times[2:], 95):.0f} ms, runs {len(times)}; nvidia now: {used}")
