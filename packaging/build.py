"""Builds ``dist/AutoDub-Setup.exe``. Run with ``uv run python packaging/build.py``.

Needs Inno Setup 6 (``winget install JRSoftware.InnoSetup``) and the files of ``models.toml``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
INNO_SETUP_FOLDERS = (
    Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Inno Setup 6",
    Path(os.environ["PROGRAMFILES(X86)"]) / "Inno Setup 6",
)


def make_icon(target: Path) -> None:
    """Draw the icon in every size that Windows uses."""
    from PIL import Image
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    application = QGuiApplication.instance() or QGuiApplication(["build", "-platform", "offscreen"])
    renderer = QSvgRenderer(str(PROJECT / "src/autodub/ui/assets/app_icon.svg"))
    pictures = []
    for size in ICON_SIZES:
        image = QImage(size, size, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        pictures.append(Image.frombytes("RGBA", (size, size), bytes(image.constBits())))
    target.parent.mkdir(exist_ok=True)
    pictures[-1].save(target, append_images=pictures[:-1], sizes=[(s, s) for s in ICON_SIZES])
    del application


def main() -> None:
    """Build the application folder and then the setup file."""
    version = tomllib.loads((PROJECT / "pyproject.toml").read_text())["project"]["version"]
    make_icon(PROJECT / "build" / "app_icon.ico")
    if "--setup-only" not in sys.argv:
        recipe = PROJECT / "packaging" / "autodub.spec"
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", "--noconfirm", str(recipe)],
            cwd=PROJECT,
            check=True,
        )
    if "--folder-only" in sys.argv:
        return
    compiler = next(
        folder / "ISCC.exe" for folder in INNO_SETUP_FOLDERS if (folder / "ISCC.exe").is_file()
    )
    recipe = PROJECT / "packaging" / "installer.iss"
    subprocess.run([str(compiler), "/Qp", f"/DVersion={version}", str(recipe)], check=True)


if __name__ == "__main__":
    main()
