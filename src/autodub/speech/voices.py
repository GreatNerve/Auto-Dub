"""The English voices to choose from.

The second letter of every name tells whether it is a woman (f) or a man (m), the first one the
accent.
"""

from __future__ import annotations

from autodub.speech.pronunciation import AMERICAN, BRITISH, INDIAN

ACCENT_LETTERS = {"h": INDIAN, "a": AMERICAN, "b": BRITISH}

# People from India whose speech a model has learned, and how much higher than in reality they
# speak. Moving a voice up or down a little makes it sound like somebody else. Unchanged, SVBI is
# not clearly a woman and RRBI not clearly a man to a listening model.
INDIAN_SPEAKERS = {
    "hf_asha": ("TNI", 1.0),
    "hf_meera": ("SVBI", 1.08),
    "hf_kavya": ("TNI", 1.1),
    "hf_priya": ("SVBI", 1.16),
    "hm_arjun": ("ASI", 1.0),
    "hm_kabir": ("RRBI", 0.95),
    "hm_vikram": ("ASI", 0.9),
    "hm_dev": ("RRBI", 0.82),
}
# From the best sounding voices to the plainest. Voices that a listening model could not clearly
# tell to be a woman or a man are left out (am_fenrir, am_echo, am_eric, bm_fable), and so are
# women with a voice as low as that of a man (af_nicole, af_kore).
AMERICAN_VOICES = (
    *("af_heart", "af_bella", "af_aoede", "af_sarah", "af_nova"),
    *("am_michael", "am_puck", "am_liam", "am_onyx"),
)
BRITISH_VOICES = (
    *("bf_emma", "bf_isabella", "bf_alice", "bf_lily"),
    *("bm_george", "bm_daniel", "bm_lewis"),
)
VOICES = (*INDIAN_SPEAKERS, *AMERICAN_VOICES, *BRITISH_VOICES)


def voices_of(accent: str, is_female: bool) -> list[str]:
    """Return the voices of women or men with an accent, the best sounding first."""
    return [
        voice for voice in VOICES if accent_of(voice) == accent and (voice[1] == "f") == is_female
    ]


def accent_of(voice: str) -> str:
    """Return the accent with which a voice speaks."""
    return ACCENT_LETTERS.get(voice[0], AMERICAN)


def display_name(voice: str) -> str:
    """Return the name shown in the window, such as "Asha"."""
    return voice.partition("_")[2].capitalize()
