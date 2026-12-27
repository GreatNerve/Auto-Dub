import subprocess
import sys


def test_window_opens_without_loading_the_audio_engine() -> None:
    code = "import sys, autodub.app; print('autodub.audio.engine' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
