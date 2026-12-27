"""Decides which English voice speaks each line."""

from __future__ import annotations

import threading
import time
from collections import Counter

from autodub.audio.recent_sound import RecentSound
from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.tempo import change_tempo
from autodub.settings import SpeechSettings
from autodub.speech.character_memory import (
    ALIKE_AS_A_WHOLE,
    ALIKE_FROM_THE_START,
    Character,
    CharacterMemory,
)
from autodub.speech.pace import SpeechPace
from autodub.speech.voice_chooser import VoiceChooser
from autodub.speech.voiceprint import Voiceprint, VoiceprintMaker
from autodub.subtitle_line import SubtitleLine

# From the best sounding voices to the plainest. Those not listed are used last.
FEMALE_VOICES = (
    "af_heart",
    "af_bella",
    "bf_emma",
    "af_nicole",
    "af_aoede",
    "af_kore",
    "af_sarah",
    "bf_isabella",
    "af_nova",
    "af_sky",
    "af_alloy",
    "af_jessica",
)
MALE_VOICES = (
    "am_michael",
    "am_fenrir",
    "bm_george",
    "am_puck",
    "bm_fable",
    "am_echo",
    "am_eric",
    "am_liam",
    "am_onyx",
    "bm_daniel",
)
# Sound needed to recognise somebody, in seconds of the video itself.
SHORTEST_START_SECONDS = 0.65
SHORTEST_LINE_SECONDS = 0.9
LONGEST_WAIT_SECONDS = 0.7
WAIT_STEP_SECONDS = 0.02
LINES_BEFORE_VOICE_IS_FINAL = 5


class VoiceDirector:
    """Gives every character an own voice, or only tells men and women apart."""

    def __init__(
        self,
        recogniser: VoiceprintMaker,
        chooser: VoiceChooser,
        pace: SpeechPace,
        settings: SpeechSettings,
    ) -> None:
        """Start without knowing any characters."""
        self._recogniser = recogniser
        self._chooser = chooser
        self._pace = pace
        self._settings = settings
        self._sound = RecentSound()
        self._lock = threading.RLock()
        self._memory = CharacterMemory()
        self._speaking: tuple[float, Character] | None = None

    def hear(self, ended_at: float, sound: Samples) -> None:
        """Listen to the original sound."""
        self._sound.add(ended_at, sound)

    def forget_characters(self) -> None:
        """Start afresh, for example with another video."""
        with self._lock:
            self._memory = CharacterMemory()
            self._speaking = None

    @property
    def character_count(self) -> int:
        """How many characters are known."""
        return len(self._memory.recent)

    def likely_voices(self) -> list[str]:
        """Return the voices worth preparing before it is known who speaks.

        With many characters a guess is mostly wrong, and recognising them takes less time than
        preparing a line, so nothing is prepared then.
        """
        if self._settings.voice_for_each_character:
            return []
        return [self._settings.female_voice, self._settings.male_voice]

    def choose(self, line: SubtitleLine) -> str:
        """Return the voice for a line that has just started."""
        if not self._settings.voice_for_each_character:
            return self._chooser.choose(line.appeared_at)
        start = self._wait_for_start_of_line(line)
        with self._lock:
            character = self._recognise(line, start)
            self._memory.speaks_now(character)
            if line.speaker_position == 0:
                self._speaking = (line.appeared_at, character)
            return character.english_voice

    def line_finished(self, appeared_at: float, disappeared_at: float, speaker_count: int) -> None:
        """Learn from a whole line, which describes a voice better than its start did."""
        if not self._settings.voice_for_each_character or speaker_count > 1:
            return
        pitch_hz = self._chooser.typical_pitch(appeared_at, disappeared_at)
        if pitch_hz is None:
            return
        voiceprint = self._describe(
            self._sound.between(appeared_at, disappeared_at), SHORTEST_LINE_SECONDS
        )
        if voiceprint is None:
            return
        with self._lock:
            guessed = self._guessed_character(appeared_at)
            is_guess_new = guessed is not None and guessed.lines_heard == 0
            character = self._memory.find(voiceprint, ALIKE_AS_A_WHOLE)
            if character is None:
                if guessed is not None and is_guess_new:
                    character = guessed
                else:
                    is_female = self._chooser.is_female(pitch_hz)
                    character = self._memory.add(voiceprint, self._unused_voice(is_female))
            elif guessed is not None and is_guess_new and character is not guessed:
                self._memory.remove(guessed)
            character.line_pitches.append(pitch_hz)
            character.learn(voiceprint)
            self._memory.merge_with_double(character)
            if character in self._memory:
                self._correct_voice(character)

    def _recognise(self, line: SubtitleLine, start: Voiceprint | None) -> Character:
        recent = self._memory.recent
        if line.speaker_position > 0 and len(recent) > 1:
            # The second speaker of a subtitle is most likely the other one in the conversation.
            return recent[1]
        if start is None and recent:
            return recent[0]
        known = self._memory.find(start, ALIKE_FROM_THE_START) if start is not None else None
        if known is not None:
            return known
        voice = self._unused_voice(self._chooser.sounds_female(line.appeared_at))
        if start is None:
            start = self._recogniser.describe(self._sound.between(0, time.time())[-SAMPLE_RATE:])
        return self._memory.add(start, voice)

    def _wait_for_start_of_line(self, line: SubtitleLine) -> Voiceprint | None:
        """Describe the first moments of a line, waiting briefly if too little was heard."""
        deadline = time.monotonic() + LONGEST_WAIT_SECONDS
        while True:
            heard = self._sound.between(line.appeared_at, time.time())
            if self._seconds_in_video(heard) >= SHORTEST_START_SECONDS:
                break
            if time.monotonic() > deadline:
                return None
            time.sleep(WAIT_STEP_SECONDS)
        if self._chooser.typical_pitch(line.appeared_at, time.time()) is None:
            return None
        return self._describe(heard, SHORTEST_START_SECONDS)

    def _describe(self, heard: Samples, shortest_seconds: float) -> Voiceprint | None:
        if self._seconds_in_video(heard) < shortest_seconds:
            return None
        # Voices are recognised best at the speed at which people really speak.
        return self._recogniser.describe(change_tempo(heard, 1 / self._playback_speed))

    def _seconds_in_video(self, heard: Samples) -> float:
        return len(heard) / SAMPLE_RATE * self._playback_speed

    @property
    def _playback_speed(self) -> float:
        return self._pace.playback_speed or 1.0

    def _guessed_character(self, appeared_at: float) -> Character | None:
        if self._speaking is None or self._speaking[0] != appeared_at:
            return None
        character = self._speaking[1]
        return character if character in self._memory else None

    def _correct_voice(self, character: Character) -> None:
        """Swap the voice of a new character whose lines show it is a man or a woman after all."""
        if character.pitch_hz is None or character.lines_heard > LINES_BEFORE_VOICE_IS_FINAL:
            return
        is_female = self._chooser.is_female(character.pitch_hz)
        if (character.english_voice[1] == "f") != is_female:
            character.english_voice = self._unused_voice(is_female)

    def _unused_voice(self, is_female: bool) -> str:
        """Return the best voice that nobody has yet, or the one used least."""
        if is_female:
            voices = dict.fromkeys((self._settings.female_voice, *FEMALE_VOICES))
        else:
            voices = dict.fromkeys((self._settings.male_voice, *MALE_VOICES))
        taken = Counter(character.english_voice for character in self._memory.recent)
        return min(voices, key=lambda voice: taken[voice])
