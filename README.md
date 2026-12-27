# Auto-Dub

A Windows app that reads on-screen anime subtitles aloud in English and removes the original voices, live and fully offline. This is a working prototype.

## Use it

1. Double-click `.venv\Scripts\autodub.exe` and wait for "Ready".
2. Play the video with subtitles on, press **Refresh lists**, and choose its window.
3. Press **Select subtitle area** and drag a box around the subtitles. Do this again after switching to or from full screen.
4. Press **Start dubbing**.

`Ctrl+Alt+B` plays the untouched original, for example during songs. All tabs of a browser are dubbed together, so close other tabs that play sound.

The speaking speed follows the video. Each character gets an own voice; press **Start over** before another show, or switch this off under **Characters**.

Keep at least part of the video visible: browsers stop drawing a window that is completely covered.

If the player is ever left silent, start Auto-Dub again: it restores the volume. Logs are in `%APPDATA%\AutoDub`.

## Development

Needs Windows 11, an NVIDIA graphics card and [uv](https://docs.astral.sh/uv/). Download the files listed in `models.toml` into `models/`.

```
uv sync
uv run ruff check src tests benchmarks
uv run mypy
uv run pytest
uv run python benchmarks/live_playback.py --speed 2 --music some_music.ogg
```

The design is in [docs/plans/2026-12-27-auto-dub-design.md](docs/plans/2026-12-27-auto-dub-design.md).
