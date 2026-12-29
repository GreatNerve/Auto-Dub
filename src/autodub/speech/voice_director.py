"""Decides which English voice speaks each line."""

from __future__ import annotations

import statistics
import threading
import time
from collections import Counter

from autodub.audio.recent_sound import RecentSound
from autodub.audio.sound import SAMPLE_RATE, Samples
from autodub.audio.tempo import change_tempo
from autodub.settings import SpeechSettings
from autodub.speech.character_memory import Character, CharacterMemory, VoiceSound
from autodub.speech.delivery import NEUTRAL, ActingMemory, Delivery
from autodub.speech.manner import Manner, measure_manner
from autodub.speech.pace import SpeechPace
from autodub.speech.voice_gender import GenderListener
from autodub.speech.voiceprint import VoiceprintMaker
from autodub.speech.voices import voices_of
from autodub.subtitle_line import SubtitleLine

# Sound needed to recognise somebody, in seconds of the video itself.
WANTED_START_SECONDS = 0.9
SHORTEST_START_SECONDS = 0.5
SHORTEST_LINE_SECONDS = 0.9
LONGEST_WAIT_SECONDS = 0.6
WAIT_STEP_SECONDS = 0.02
# Below this loudness nobody is speaking.
QUIETEST_SPEECH = 0.002
# Lines of a character that count when deciding whether it is a woman or a man.
LINES_FOR_GENDER = 6
# Closer to zero than this, a character keeps the voice they have.
LEAST_DOUBTFUL_FEMININITY = 0.5
# Players show a subtitle this much later than its sound can be recorded. Without this, a short
# line would be judged by the voice of the next speaker.
SOUND_AHEAD_SECONDS = 0.35
# Seconds of the video. When a line is handled late, the next speaker may be heard after this.
LONGEST_START_SECONDS = 1.2


class VoiceDirector:
    """Recognises who speaks and gives them a fitting English voice.

    Women and men always get different voices. If wanted, every character has an own one.
    """

    def __init__(
        self,
        recogniser: VoiceprintMaker,
        listener: GenderListener,
        pace: SpeechPace,
        settings: SpeechSettings,
    ) -> None:
        """Start without knowing any characters."""
        self._recogniser = recogniser
        self._listener = listener
        self._pace = pace
        self._settings = settings
        self._sound = RecentSound()
        self._lock = threading.RLock()
        self._memory = CharacterMemory()
        self._speaking: tuple[float, Character] | None = None
        self._last_was_female = True
        self._acting = ActingMemory()
        self._manner: Manner | None = None
        self._delivery = NEUTRAL

    def hear(self, ended_at: float, sound: Samples) -> None:
        """Listen to the original sound."""
        self._sound.add(ended_at, sound)

    def forget_characters(self) -> None:
        """Start afresh, for example with another video."""
        with self._lock:
            self._memory = CharacterMemory()
            self._speaking = None
            self._acting.forget()

    @property
    def character_count(self) -> int:
        """How many characters are known."""
        return len(self._memory.characters)

    def choose(self, line: SubtitleLine) -> str:
        """Return the voice for a line that has just started."""
        knows_by_position = line.speaker_position > 0 and self.character_count > 1
        self._manner = None
        start = None if knows_by_position else self._listen_to_start(line)
        with self._lock:
            character = self._recognise(line, start)
            if line.speaker_position == 0:
                self._speaking = (line.appeared_at, character)
            self._last_was_female = self._is_female(character, start)
            self._delivery = self._acting.delivery(self._manner, character.number)
            if not self._settings.voice_for_each_character:
                return self._common_voice(self._last_was_female)
            if not character.english_voice:
                character.english_voice = self._unused_voice(self._last_was_female)
            return self._fitting_voice(character, self._last_was_female)

    def delivery(self) -> Delivery:
        """Return how to act the line for which a voice was chosen last."""
        return self._delivery

    def line_finished(self, appeared_at: float, disappeared_at: float, speaker_count: int) -> None:
        """Learn from a whole line, which describes a voice better than its start did."""
        if speaker_count > 1:
            return
        # Looked up first, because the next line may start while this one is being described.
        guess = self._guess_for(appeared_at)
        heard = self._sound.between(
            appeared_at - SOUND_AHEAD_SECONDS, disappeared_at - SOUND_AHEAD_SECONDS
        )
        if self._seconds_in_video(heard) < SHORTEST_LINE_SECONDS or _is_silent(heard):
            return
        sound = self._describe(heard)
        with self._lock:
            self._memory.learn(sound, guess)
            for character in self._memory.characters:
                self._correct_voice(character)
                self._give_own_voice(character)

    def _recognise(self, line: SubtitleLine, start: VoiceSound | None) -> Character:
        known = self._memory.characters
        if line.speaker_position > 0 and len(known) > 1:
            # The second speaker of a subtitle is most likely the other one in the conversation.
            return known[1]
        if start is None:
            return known[0] if known else self._memory.new_character()
        return self._memory.recognise(start) or self._memory.new_character()

    def _listen_to_start(self, line: SubtitleLine) -> VoiceSound | None:
        """Describe the first moments of a line, waiting briefly if too little was heard."""
        deadline = time.monotonic() + LONGEST_WAIT_SECONDS
        started_at = line.appeared_at - SOUND_AHEAD_SECONDS
        latest_end = started_at + LONGEST_START_SECONDS / self._playback_speed
        while True:
            heard = self._sound.between(started_at, min(time.time(), latest_end))
            if self._seconds_in_video(heard) >= WANTED_START_SECONDS:
                break
            if time.monotonic() > deadline:
                break
            time.sleep(WAIT_STEP_SECONDS)
        if self._seconds_in_video(heard) < SHORTEST_START_SECONDS or _is_silent(heard):
            return None
        self._manner = measure_manner(heard)
        return self._describe(heard)

    def _describe(self, heard: Samples) -> VoiceSound:
        # Voices are recognised best at the speed at which people really speak.
        voice = change_tempo(heard, 1 / self._playback_speed)
        return VoiceSound(self._recogniser.describe(voice), self._listener.femininity(voice))

    def _seconds_in_video(self, heard: Samples) -> float:
        return len(heard) / SAMPLE_RATE * self._playback_speed

    @property
    def _playback_speed(self) -> float:
        return self._pace.playback_speed or 1.0

    def _guess_for(self, appeared_at: float) -> Character:
        """Return who was thought to speak the line that appeared at this moment."""
        if self._speaking is not None and self._speaking[0] == appeared_at:
            return self._speaking[1]
        return self._memory.new_character()

    def _is_female(self, character: Character, start: VoiceSound | None = None) -> bool:
        """Judge by the last lines of a character, and by the start of the one spoken now."""
        opinions = self._memory.femininity(character)[-LINES_FOR_GENDER:]
        if start is not None:
            opinions.append(start.femininity)
        return statistics.fmean(opinions) > 0 if opinions else self._last_was_female

    def _correct_voice(self, character: Character) -> None:
        """Swap the voice of a character whose lines show it is a man or a woman after all."""
        typical = statistics.fmean(self._memory.femininity(character)[-LINES_FOR_GENDER:])
        if not character.english_voice or abs(typical) < LEAST_DOUBTFUL_FEMININITY:
            return
        if (character.english_voice[1] == "f") != (typical > 0):
            character.english_voice = self._unused_voice(typical > 0)

    def _give_own_voice(self, character: Character) -> None:
        """Let a character stop sharing the voice of an earlier one once they clearly differ."""
        known = self._memory.characters
        earlier = [
            who
            for who in known
            if who.number < character.number and who.english_voice == character.english_voice
        ]
        if not character.english_voice or not earlier:
            return
        voice = self._unused_voice(character.english_voice[1] == "f")
        is_free = all(who.english_voice != voice for who in known)
        if is_free and self._memory.stands_out(character, earlier):
            character.english_voice = voice

    def _fitting_voice(self, character: Character, is_female: bool) -> str:
        """Return the voice of a character, unless it does not suit who speaks this line.

        Then the wrong character was recognised, and the last speaker it suits is more likely.
        """
        voices = [character.english_voice, *(who.english_voice for who in self._memory.characters)]
        fitting = (voice for voice in voices if voice and (voice[1] == "f") == is_female)
        return next(fitting, "") or self._unused_voice(is_female)

    def _common_voice(self, is_female: bool) -> str:
        return self._settings.female_voice if is_female else self._settings.male_voice

    def _unused_voice(self, is_female: bool) -> str:
        """Return the best voice that nobody has yet, or the one used least."""
        voices = voices_of(self._settings.accent, is_female)
        taken = Counter(character.english_voice for character in self._memory.characters)
        choices = dict.fromkeys((self._common_voice(is_female), *voices))
        return min(choices, key=lambda voice: taken[voice])


def _is_silent(heard: Samples) -> bool:
    return float(abs(heard).max(initial=0)) < QUIETEST_SPEECH
