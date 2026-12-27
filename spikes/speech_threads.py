"""Spike: fastest way to prepare one or two voices on the CPU."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime
from kokoro_onnx import Kokoro

LINES = ["I'll never forgive you for this!", "What are you doing here, Tanaka?", "You idiot! Why didn't you tell me?"]
for threads, spinning in ((4, "0"), (5, "0"), (5, "1"), (6, "1"), (8, "1"), (10, "1")):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", spinning)
    session = onnxruntime.InferenceSession("models/kokoro-v1.0.onnx", options, providers=["CPUExecutionProvider"])
    model = Kokoro.from_session(session, "models/voices-v1.0.bin")
    pool = ThreadPoolExecutor(2)
    alone, together = [], []
    for repeat in range(2):
        for line in LINES:
            started = time.perf_counter()
            model.create(line, voice="af_heart", speed=2.0)
            alone.append(time.perf_counter() - started)
            started = time.perf_counter()
            list(pool.map(lambda voice: model.create(line, voice=voice, speed=2.0), ("af_heart", "am_michael")))
            together.append(time.perf_counter() - started)
    print(f"threads {threads} spinning {spinning}: one voice {np.median(alone[1:])*1000:.0f} ms, two voices {np.median(together[1:])*1000:.0f} ms", flush=True)
