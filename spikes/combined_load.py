"""Spike: does live voice removal keep up while speech is generated at the same time?"""
import subprocess
import sys
import time

import numpy as np

CONTEXT_AND_STEP_CHOICES = [(5.0, 0.200), (3.0, 0.150), (3.0, 0.125)]
SECONDS_PER_CHOICE = 7
SUBTITLE_LINES = [
    "I'll never forgive you for this!",
    "If we don't leave now, we'll be late for the entrance ceremony.",
    "You idiot! Why didn't you tell me earlier?!",
]


def generate_speech_repeatedly(processor: str, run_seconds: float) -> None:
    import onnxruntime
    import torch  # noqa: F401  (loads the CUDA libraries that ONNX Runtime needs)
    from kokoro_onnx import Kokoro

    provider = {"gpu": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}[processor]
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession("models/kokoro-v1.0.onnx", options, providers=[provider])
    speaker = Kokoro.from_session(session, "models/voices-v1.0.bin")
    for line in SUBTITLE_LINES * 2:
        speaker.create(line, voice="af_heart", speed=2.0)
    print("ready", session.get_providers()[0], flush=True)
    durations_ms, finish_time, line_number = [], time.time() + run_seconds, 0
    while time.time() < finish_time:
        started = time.perf_counter()
        speaker.create(SUBTITLE_LINES[line_number % 3], voice="af_heart", speed=2.0)
        durations_ms.append((time.perf_counter() - started) * 1000)
        line_number += 1
        time.sleep(0.8)
    print(f"speech on {processor}: median {np.median(durations_ms):.0f} ms, worst {max(durations_ms):.0f} ms", flush=True)


def main(processor: str) -> None:
    import torch
    from demucs.pretrained import get_model

    model = get_model("htdemucs").models[0].cuda().eval()
    model.use_train_segment = False
    speech = subprocess.Popen(
        [sys.executable, "-W", "ignore", __file__, "speech", processor, str(SECONDS_PER_CHOICE * 3)],
        stdout=subprocess.PIPE, text=True)
    print(speech.stdout.readline().strip())
    for context_seconds, step_seconds in CONTEXT_AND_STEP_CHOICES:
        audio = torch.randn(1, 2, int(context_seconds * 44100)) * 0.1
        durations_ms, late_passes = [], 0
        next_step_time = time.perf_counter()
        for step_number in range(int(SECONDS_PER_CHOICE / step_seconds)):
            next_step_time += step_seconds
            time.sleep(max(0, next_step_time - time.perf_counter()))
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                model(audio.cuda())[0, 3].float().cpu()
            if step_number > 5:
                durations_ms.append((time.perf_counter() - started) * 1000)
                late_passes += durations_ms[-1] > step_seconds * 1000
        print(f"voice removal {context_seconds}s context, {step_seconds*1000:.0f} ms step: median {np.median(durations_ms):.0f} ms, "
              f"p95 {np.percentile(durations_ms, 95):.0f} ms, worst {max(durations_ms):.0f} ms, late {late_passes}/{len(durations_ms)}", flush=True)
    print(speech.communicate()[0].strip())
    memory = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU memory and temperature after speech ended:", memory.stdout.strip())


if __name__ == "__main__":
    if sys.argv[1] == "speech":
        generate_speech_repeatedly(sys.argv[2], float(sys.argv[3]))
    else:
        main(sys.argv[1])
