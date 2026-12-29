# PyInstaller recipe: turns the application into a folder that needs no Python.
# Run it through ``packaging/build.py``.

from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

PROJECT = Path(SPECPATH).parent
# Downloads that the other files in models/ are made from.
MODELS_NOT_NEEDED = {"htdemucs-955717e8.safetensors", "kokoro-v1.0.onnx"}

datas = [
    (str(PROJECT / "LICENSE"), "."),
    (str(PROJECT / "models.toml"), "."),
    (str(PROJECT / "src/autodub/ui/assets"), "autodub/ui/assets"),
]
datas += [
    (str(model), "models")
    for model in (PROJECT / "models").iterdir()
    if model.name not in MODELS_NOT_NEEDED
]
# The licences of the included packages must be passed on with them.
datas += [
    (str(file.locate()), f"licences/{package.name}")
    for package in distributions()
    for file in package.files or []
    if "dist-info" in str(file) and file.name.upper().startswith(("LICEN", "COPYING", "NOTICE"))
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
