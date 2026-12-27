"""Fetches every model in ``models.toml`` and checks it. Run with ``uv run tools/download_models.py``.

Files that are already there and correct are kept, so it is safe to run again.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MODELS_FOLDER = PROJECT / "models"
CHUNK_BYTES = 1 << 20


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
    with urllib.request.urlopen(url) as response, unfinished.open("wb") as file:
        while chunk := response.read(CHUNK_BYTES):
            file.write(chunk)
    unfinished.replace(target)


def convert_voice_remover(source: Path, target: Path) -> None:
    """Make the voice remover from its download, in a separate environment that uv sets up."""
    print("Converting the voice remover. This takes a few minutes.", flush=True)
    converter = PROJECT / "tools" / "export_voice_remover.py"
    subprocess.run(["uv", "run", "--quiet", converter, source, target], check=True)


def fetch(name: str, model: dict[str, str]) -> bool:
    """Make one model available. Returns whether it is correct."""
    target = MODELS_FOLDER / model["file"]
    if not is_correct(target, model["sha256"]):
        if name == "voice_remover":
            original = MODELS_FOLDER / "htdemucs-955717e8.safetensors"
            if not original.is_file():
                download(model["source"], original)
            convert_voice_remover(original, target)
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
