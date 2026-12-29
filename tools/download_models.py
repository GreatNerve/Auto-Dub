"""Fetches and checks every model in ``models.toml``: ``uv run tools/download_models.py``.

Files that are already there and correct are kept, so it is safe to run again.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MODELS_FOLDER = PROJECT / "models"
CHUNK_BYTES = 1 << 20
MOST_ATTEMPTS = 30
STALLED_SECONDS = 15
SLOWEST_BYTES_PER_SECOND = 200_000
# Models made from their download: what the download is saved as, and the script in tools/.
CONVERSIONS = {
    "voice_remover": ("htdemucs-955717e8.safetensors", "export_voice_remover.py"),
    "speech_model": ("kokoro-v1.0.onnx", "add_acting_controls.py"),
}


def is_correct(path: Path, sha256: str) -> bool:
    """Whether a file exists and has the expected contents."""
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == sha256


def download(url: str, target: Path) -> None:
    """Download a file, giving it its real name only once it is complete."""
    print(f"Downloading {target.name}", flush=True)
    unfinished = target.with_name(target.name + ".part")
    unfinished.unlink(missing_ok=True)
    for _ in range(MOST_ATTEMPTS):
        try:
            continue_download(url, unfinished)
        except OSError as problem:
            print(f"Continuing {target.name} after a problem: {problem}", flush=True)
        else:
            unfinished.replace(target)
            return
    sys.exit(f"{target.name} could not be downloaded from {url}")


def continue_download(url: str, unfinished: Path) -> None:
    """Download what is still missing, giving up when nothing arrives or it is far too slow."""
    done = unfinished.stat().st_size if unfinished.is_file() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    with urllib.request.urlopen(request, timeout=STALLED_SECONDS) as response:
        missing = int(response.headers["Content-Length"])
        can_continue = response.status == HTTPStatus.PARTIAL_CONTENT
        with unfinished.open("ab" if can_continue else "wb") as file:
            started, received = time.monotonic(), 0
            while chunk := response.read1(CHUNK_BYTES):
                file.write(chunk)
                received += len(chunk)
                seconds = time.monotonic() - started
                if seconds > STALLED_SECONDS:
                    if received < SLOWEST_BYTES_PER_SECOND * seconds:
                        raise OSError("the connection became too slow")
                    missing, received, started = missing - received, 0, time.monotonic()
        if received < missing:
            raise OSError("the connection was closed too early")


def convert(script: str, source: Path, target: Path) -> None:
    """Make a model from its download, in a separate environment that uv sets up."""
    print(f"Making {target.name}. This can take a few minutes.", flush=True)
    converter = PROJECT / "tools" / script
    subprocess.run(["uv", "run", "--quiet", converter, source, target], check=True)


def fetch(name: str, model: dict[str, str]) -> bool:
    """Make one model available. Returns whether it is correct."""
    target = MODELS_FOLDER / model["file"]
    if not is_correct(target, model["sha256"]):
        if name in CONVERSIONS:
            saved_as, script = CONVERSIONS[name]
            original = MODELS_FOLDER / saved_as
            if not original.is_file():
                download(model["source"], original)
            convert(script, original, target)
        else:
            download(model["source"], target)
    correct = is_correct(target, model["sha256"])
    print(f"{'Ready' if correct else 'WRONG CONTENTS'}: {target.name}", flush=True)
    return correct


def main() -> None:
    """Fetch all models at the same time."""
    MODELS_FOLDER.mkdir(exist_ok=True)
    models = tomllib.loads((PROJECT / "models.toml").read_text(encoding="utf-8"))
    with ThreadPoolExecutor() as workers:
        results = list(workers.map(fetch, models.keys(), models.values()))
    if not all(results):
        sys.exit("Some models are not correct. Delete them from models/ and try again.")


if __name__ == "__main__":
    main()
