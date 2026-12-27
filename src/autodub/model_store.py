"""Finds the model files listed in ``models.toml`` and checks they are the right ones."""

from __future__ import annotations

import hashlib
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


class ModelFileError(Exception):
    """A model file is missing or is not the expected one."""


@dataclass(frozen=True)
class ModelFile:
    """One entry of ``models.toml``."""

    file: str
    version: str
    source: str
    licence: str
    sha256: str


def application_folder() -> Path:
    """Return the folder that holds ``models.toml`` and ``models/``."""
    packaged_folder = getattr(sys, "_MEIPASS", None)
    return Path(packaged_folder) if packaged_folder else Path(__file__).resolve().parents[2]


class ModelStore:
    """Gives verified paths to model files."""

    def __init__(self, folder: Path | None = None) -> None:
        """Read the model list found in ``folder``, by default the application folder."""
        self._folder = folder or application_folder()
        with (self._folder / "models.toml").open("rb") as model_list:
            self._models = {
                name: ModelFile(**entry) for name, entry in tomllib.load(model_list).items()
            }

    def path(self, name: str) -> Path:
        """Return the path of a model after checking its contents."""
        model = self._models[name]
        path = self._folder / "models" / model.file
        if not path.is_file():
            raise ModelFileError(f"{model.file} is missing. Download it from {model.source}")
        with path.open("rb") as model_file:
            checksum = hashlib.file_digest(model_file, "sha256").hexdigest()
        if checksum != model.sha256:
            raise ModelFileError(f"{model.file} is damaged or is not {model.version}")
        return path
