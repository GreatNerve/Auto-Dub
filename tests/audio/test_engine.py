"""Uses the real model, so this test needs the model file and is slower."""

import subprocess
import sys
import time

import psutil

# Starts the audio process, says which one it is, then dies without closing it.
CRASHING_APPLICATION = """
import os
from autodub.audio import engine
from autodub.audio.engine_client import AudioEngineClient
from autodub.audio.messages import EngineReady
from autodub.model_store import ModelStore
from autodub.settings import Settings

# Also runs in the audio process. Without it, a player that is being dubbed would become loud.
engine.restore_volumes = lambda _record: None

if __name__ == "__main__":
    client = AudioEngineClient(ModelStore().path("voice_remover"), Settings())
    assert isinstance(client.next_event(60), EngineReady)
    print(client._process.pid, flush=True)
    os._exit(1)
"""


def test_audio_process_ends_when_the_application_crashes(tmp_path) -> None:  # noqa: ANN001
    script = tmp_path / "crashing_application.py"
    script.write_text(CRASHING_APPLICATION)
    application = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    audio_process = int(application.stdout.readline())
    deadline = time.monotonic() + 8
    while psutil.pid_exists(audio_process) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not psutil.pid_exists(audio_process)
