from autodub.settings import SpeechSettings, VoiceChoiceSettings
from autodub.speech.voice_chooser import VoiceChooser

SPEECH = SpeechSettings(male_voice="him", female_voice="her")


def test_chooses_by_the_pitch_just_heard() -> None:
    chooser = VoiceChooser(VoiceChoiceSettings(), SPEECH)
    chooser.hear(1.0, 330)
    assert chooser.choose(line_appeared_at=0.9) == "her"
    chooser.hear(5.0, 110)
    assert chooser.choose(line_appeared_at=4.9) == "him"


def test_ignores_whoever_spoke_before_the_line() -> None:
    chooser = VoiceChooser(VoiceChoiceSettings(), SPEECH)
    for heard_at in (1.0, 1.2, 1.4):
        chooser.hear(heard_at, 110)
    chooser.hear(1.8, 330)
    assert chooser.choose(line_appeared_at=1.7) == "her"


def test_keeps_the_last_voice_when_nothing_was_heard() -> None:
    chooser = VoiceChooser(VoiceChoiceSettings(), SPEECH)
    chooser.hear(1.0, 110)
    chooser.choose(line_appeared_at=0.9)
    assert chooser.choose(line_appeared_at=60) == "him"
