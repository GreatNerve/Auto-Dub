from pathlib import Path

from autodub.settings import Settings


def test_settings_survive_saving(tmp_path: Path) -> None:
    settings = Settings()
    settings.subtitles.area = (0.2, 0.7, 0.8, 0.9)
    settings.speech.playback_speed = 1.5
    settings.save(tmp_path / "settings.json")
    assert Settings.load(tmp_path / "settings.json") == settings


def test_damaged_or_wrong_settings_fall_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("not json")
    assert Settings.load(path) == Settings()
    path.write_text('{"speech": {"playback_speed": "fast", "unknown": 1}, "mixer": 3}')
    assert Settings.load(path) == Settings()
