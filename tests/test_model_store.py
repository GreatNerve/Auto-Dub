import hashlib
from pathlib import Path

import pytest

from autodub.model_store import ModelFileError, ModelStore

CONTENT = b"model weights"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    checksum = hashlib.sha256(CONTENT).hexdigest()
    (tmp_path / "models.toml").write_text(
        f'[voice]\nfile = "voice.bin"\nversion = "1"\nsource = "web"\nlicence = "MIT"\n'
        f'sha256 = "{checksum}"\n'
    )
    (tmp_path / "models").mkdir()
    return tmp_path


def test_accepts_the_expected_file(folder: Path) -> None:
    (folder / "models" / "voice.bin").write_bytes(CONTENT)
    assert ModelStore(folder).path("voice").name == "voice.bin"


def test_refuses_a_missing_or_changed_file(folder: Path) -> None:
    with pytest.raises(ModelFileError, match="missing"):
        ModelStore(folder).path("voice")
    (folder / "models" / "voice.bin").write_bytes(b"something else")
    with pytest.raises(ModelFileError, match="damaged"):
        ModelStore(folder).path("voice")
