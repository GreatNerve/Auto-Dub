import pytest

from autodub.settings import SpeechSettings
from autodub.speech.pronunciation import ACCENTS
from autodub.speech.voices import MIXED_VOICES, VOICES, display_name, voices_of


@pytest.mark.parametrize("accent", ACCENTS)
def test_every_accent_has_women_and_men(accent: str) -> None:
    women, men = voices_of(accent, is_female=True), voices_of(accent, is_female=False)
    assert women and men
    assert {voice[1] for voice in women} == {"f"}
    assert {voice[1] for voice in men} == {"m"}


def test_default_voices_are_the_best_indian_ones() -> None:
    speech = SpeechSettings()
    assert speech.female_voice == voices_of(speech.accent, is_female=True)[0]
    assert speech.male_voice == voices_of(speech.accent, is_female=False)[0]


def test_voices_are_whole_and_have_different_names() -> None:
    assert all(sum(parts.values()) == pytest.approx(1) for parts in MIXED_VOICES.values())
    assert len({display_name(voice) for voice in VOICES}) == len(VOICES)
