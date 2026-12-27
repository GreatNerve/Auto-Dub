"""Decides how English words are pronounced, so that speech has the wanted accent.

Subtitles are first tidied into words that can be read aloud. The espeak library then writes them
in sounds, and for Indian English some of those sounds are swapped for the ones used in India.
"""

from __future__ import annotations

import re
from collections.abc import Callable

INDIAN, AMERICAN, BRITISH = "Indian", "American", "British"
ACCENTS = (INDIAN, AMERICAN, BRITISH)

SHORT_FORMS = {"vs.": "versus", "vs": "versus", "Dr.": "Doctor", "Mr.": "Mister", "Mrs.": "Missus"}
# Exclamations that espeak would spell letter by letter.
EXCLAMATIONS = {
    "hm": "hmm",
    "tch": "tsk",
    "shh": "shush",
    "hmph": "humph",
    "pfft": "puh",
    "psst": "pist",
}
# Capitals up to this length may be an abbreviation such as TV.
LONGEST_ABBREVIATION = 3

JAPANESE_SYLLABLE = r"(?:sh|ch|ts|[kgnhbpmr]y|[kgsztdnhbpmrwjfy])?[aeiou](?:n(?![aeiouy]))?"
JAPANESE_TITLES = {
    "san": "sɑːn",
    "chan": "tʃɑːn",
    "kun": "kuːn",
    "sama": "sɑːmə",
    "senpai": "sˈɛnpaɪ",
    "sensei": "sˈɛnseɪ",
}
JAPANESE_SOUNDS = {
    **{"a": "ɑː", "e": "ɛ", "i": "i", "o": "oʊ", "u": "u", "r": "ɹ", "g": "ɡ"},
    **{"sh": "ʃ", "ch": "tʃ", "j": "dʒ", "y": "j"},
}
# A word with a title such as "-san", or a long one with a capital inside a sentence.
JAPANESE_NAME = re.compile(
    rf"((?=\b[A-Z])(?i:(?:{JAPANESE_SYLLABLE})+)-(?:{'|'.join(JAPANESE_TITLES)})\b"
    rf"|(?<=[a-z,] )(?=[A-Z])(?i:(?:{JAPANESE_SYLLABLE}){{3,}})\b)"
)

# Sounds of American English and what they become in India, applied from first to last.
INDIAN_SOUNDS = (
    ("ɾ", "t"),  # "better" has a real t
    ("ᵻ", "ɪ"),
    ("ɚ", "əɹ"),  # every written r is heard
    ("ɜː(?!ɹ)", "ɜːɹ"),
    ("ɹɹ", "ɹ"),
    ("eɪ", "eː"),  # "day" and "go" have one steady vowel
    ("oʊ", "oː"),
    ("t(?!ʃ)", "ʈ"),  # t and d with the tongue curled back
    ("d(?!ʒ)", "ɖ"),
    ("ɹ", "ɾ"),  # a tapped r
)


def readable(text: str) -> str:
    """Return subtitle text with everything that would be read out wrongly put into words."""
    text = text.replace("’", "'").replace("…", "...")
    text = re.sub(r"[♪♫~*_#<>\[\]()\"“”]", " ", text)
    # Slips of the text reader: "off?r" is "offer" and "Itill" is "It'll".
    text = re.sub(r"(?<=[a-z])\?(?=[a-z])", "e", text)
    text = re.sub(r"\b(It|it|That|that)ill\b", r"\1'll", text)
    # A cut-off start such as "W-What" or "cha... chashu" is one short sound, not a letter name.
    text = re.sub(r"\b([A-Za-z])-(?=\1)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\w{1,4})\.{2,}\s*(?=\1\w)", r"\1, ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*(?:—|–|--+)\s*", ", ", text)
    text = re.sub(r"([A-Za-z])\1{2,}", r"\1", text)  # "Nooooo"
    text = re.sub(r"\bNo\. ?(?=\d)", "number ", text)
    text = re.sub(r"(\d):(?=\d\d\b)", r"\1 ", text)  # "3:30"
    text = re.sub(r"\$([\d,.]*\d)", r"\1 dollars", text)
    return " ".join(_readable_word(word) for word in text.strip(" ,").split())


def to_sounds(text: str, accent: str, spell: Callable[[str], str]) -> str:
    """Return the sounds of a text. ``spell`` turns ordinary English words into sounds."""
    parts = JAPANESE_NAME.split(readable(text))
    # Every second part is a name.
    sounds = " ".join(
        _name_sounds(part) if index % 2 else spell(part)
        for index, part in enumerate(parts)
        if part.strip()
    )
    sounds = re.sub(r" (?=[.,!?;:])", "", sounds)
    return with_indian_sounds(sounds) if accent == INDIAN else sounds


def with_indian_sounds(sounds: str) -> str:
    """Return American English sounds as they are spoken in India."""
    for sound, indian_sound in INDIAN_SOUNDS:
        sounds = re.sub(sound, indian_sound, sounds)
    return sounds


def _name_sounds(name: str) -> str:
    """Return the sounds of a Japanese name, which espeak would read like an English word."""
    name, _, title = name.lower().partition("-")
    syllables = [
        "".join(
            JAPANESE_SOUNDS.get(letter, letter) for letter in re.split("(sh|ch|[a-z])", syllable)
        )
        for syllable in re.findall(JAPANESE_SYLLABLE, name)
    ]
    stressed = max(0, len(syllables) - 2)
    sounds = "".join(syllables[:stressed]) + "ˈ" + "".join(syllables[stressed:])
    return f"{sounds} {JAPANESE_TITLES[title]}" if title else sounds


def _readable_word(word: str) -> str:
    if word in SHORT_FORMS:
        return SHORT_FORMS[word]
    letters = word.strip(".,!?'")
    if letters.lower() in EXCLAMATIONS:
        return word.replace(letters, EXCLAMATIONS[letters.lower()])
    is_shouted = letters.isupper() and len(letters) > LONGEST_ABBREVIATION
    return word.lower() if is_shouted else word
