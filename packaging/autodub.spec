# PyInstaller recipe: turns the application into a folder that needs no Python.
# Run it through ``packaging/build.py``.

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

PROJECT = Path(SPECPATH).parent
MODELS_NOT_NEEDED = {"htdemucs-955717e8.safetensors"}

datas = [
    (str(PROJECT / "models.toml"), "."),
    (str(PROJECT / "src/autodub/ui/assets"), "autodub/ui/assets"),
]
datas += [
    (str(model), "models")
    for model in (PROJECT / "models").iterdir()
    if model.name not in MODELS_NOT_NEEDED
]
binaries, hiddenimports = [], collect_submodules("winrt")
for package in ("rapidocr", "kokoro_onnx", "espeakng_loader", "proctap", "windows_capture"):
    package_datas, package_binaries, package_imports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_imports
for package in ("phonemizer", "language_tags", "segments", "csvw"):
    datas += collect_data_files(package)

analysis = Analysis(
    [str(PROJECT / "packaging/start.py")],
    pathex=[str(PROJECT / "src")],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "torch"],
)
executable = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    exclude_binaries=True,
    name="AutoDub",
    icon=str(PROJECT / "build/app_icon.ico"),
    console=False,
)
COLLECT(executable, analysis.binaries, analysis.datas, name="AutoDub")
