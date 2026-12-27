import pytest

from autodub.speech.pronunciation import AMERICAN, INDIAN, readable, to_sounds, with_indian_sounds


@pytest.mark.parametrize(
    ("subtitle", "spoken"),
    [
        ("Especially the cha... chashu!", "Especially the cha, chashu!"),
        ("W-What? I-I don't know.", "What? I don't know."),
        ("WHAT are you DOING? The TV!", "what are you doing? The TV!"),
        ("Nooooo! Hmmmm...", "No! hmm..."),
        ("Wait \u2014 really\u2014no", "Wait, really, no"),
        ("Mr. Lee vs. Dr. Ito", "Mister Lee versus Doctor Ito"),
        ("No. 5 costs $20 at 3:30", "number 5 costs 20 dollars at 3 30"),
        ("\u266a La la \u266a", "La la"),
        ("Now that's a tempting off?r", "Now that's a tempting offer"),
        ("Itill be fine. Really?", "It'll be fine. Really?"),
        ("Me too...", "Me too..."),
        ("a well-known bad-tempered co-op", "a well-known bad-tempered co-op"),
    ],
)
def test_subtitles_become_readable(subtitle: str, spoken: str) -> None:
    assert readable(subtitle) == spoken


def test_japanese_names_are_read_in_japanese_syllables() -> None:
    def spell(words: str) -> str:
        return f"<{words.strip()}>"

    assert to_sounds("Hello Komaro-san!", AMERICAN, spell) == "<Hello> koʊˈmɑːɹoʊ sɑːn <!>"
    assert to_sounds("Excited, Michinoku", INDIAN, str.strip) == ("Excited, mitʃiˈnoːku")
    assert to_sounds("Potato soup", AMERICAN, spell) == "<Potato soup>"


def test_indian_english_has_its_own_sounds() -> None:
    assert with_indian_sounds("bˈɛɾɚ dˈeɪ") == "bˈɛtəɹ dˈeː"
    assert with_indian_sounds("tʃˈɜːtʃ dʒˈʌdʒ") == "tʃˈɜːɹtʃ dʒˈʌdʒ"
