# Auto-Dub

A Windows app that reads on-screen anime subtitles aloud in English and removes the original voices, live and fully offline.

The design is in [docs/plans/2026-12-27-auto-dub-design.md](docs/plans/2026-12-27-auto-dub-design.md). The app is not built yet; `spikes/` holds the early feasibility tests.

## Development

Needs Windows 11, an NVIDIA graphics card and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run ruff check src tests
uv run pytest
```
