from pathlib import Path

from autodub.settings import Settings


def test_settings_survive_saving(tmp_path: Path) -> None:
    settings = Settings()
    settings.subtitles.area = (0.2, 0.7, 0.8, 0.9)
    settings.speech.manual_speed = 1.25
    settings.save(tmp_path / "settings.json")
    assert Settings.load(tmp_path / "settings.json") == settings


def test_damaged_or_wrong_settings_fall_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("not json")
    assert Settings.load(path) == Settings()
    path.write_text('{"speech": {"manual_speed": "fast", "unknown": 1}, "mixer": 3}')
    assert Settings.load(path) == Settings()


def test_voices_saved_before_there_were_accents_become_indian(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"speech": {"female_voice": "af_heart", "manual_speed": 2.0}}')
    speech = Settings.load(path).speech
    assert (speech.accent, speech.female_voice, speech.manual_speed) == ("Indian", "hf_asha", 2.0)
    path.write_text('{"speech": {"accent": "American", "female_voice": "af_bella"}}')
    assert Settings.load(path).speech.female_voice == "af_bella"
