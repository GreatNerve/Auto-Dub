"""The English voices to choose from.

The second letter of every name tells whether it is a woman (f) or a man (m), the first one the
accent. The Indian ones are mixed from the model's voices from India, which are hard to understand
at high speed, and from clearer ones.
"""

from __future__ import annotations

from autodub.speech.pronunciation import AMERICAN, BRITISH, INDIAN

ACCENT_LETTERS = {"h": INDIAN, "a": AMERICAN, "b": BRITISH}

# How much of each of the model's voices goes into our own ones.
MIXED_VOICES = {
    "hf_asha": {"hf_alpha": 0.25, "af_heart": 0.75},
    "hf_meera": {"hf_beta": 0.25, "af_bella": 0.75},
    "hf_kavya": {"hf_alpha": 0.25, "af_sarah": 0.75},
    "hf_priya": {"hf_beta": 0.25, "af_nova": 0.75},
    "hf_divya": {"hf_alpha": 0.25, "bf_emma": 0.75},
    "hf_neha": {"hf_beta": 0.25, "af_aoede": 0.75},
    "hm_arjun": {"hm_omega": 0.25, "am_michael": 0.75},
    "hm_kabir": {"hm_psi": 0.25, "bm_george": 0.75},
    "hm_anand": {"hm_psi": 0.25, "am_liam": 0.75},
    "hm_vikram": {"hm_omega": 0.25, "am_onyx": 0.75},
    "hm_dev": {"hm_omega": 0.25, "bm_daniel": 0.75},
}

# From the best sounding voices to the plainest. Voices that a listening model could not clearly
# tell to be a woman or a man are left out (am_fenrir, am_echo, am_eric, bm_fable), and so are
# women with a voice as low as that of a man (af_nicole, af_kore).
VOICES = (
    *MIXED_VOICES,
    *("af_heart", "af_bella", "af_aoede", "af_sarah", "af_nova"),
    *("am_michael", "am_puck", "am_liam", "am_onyx"),
    *("bf_emma", "bf_isabella", "bf_alice", "bf_lily"),
    *("bm_george", "bm_daniel", "bm_lewis"),
)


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
