import math

from topa_voice.audio_processing.config import (
    CHUNK_MS,
    END_MS,
    SPEECH_THRESHOLD,
    START_MS,
)
from topa_voice.audio_processing.events import SpeechEvent


class SpeechDetector:
    def __init__(self):

        self._speech_threshold = SPEECH_THRESHOLD
        self._start_chunks = math.ceil(START_MS / CHUNK_MS)
        self._end_chunks = math.ceil(END_MS / CHUNK_MS)

        self.reset()

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def start_chunks(self) -> int:
        return self._start_chunks

    @property
    def end_chunks(self) -> int:
        return self._end_chunks

    def process(self, speech_prob: float) -> SpeechEvent | None:
        if not 0.0 <= speech_prob <= 1.0:
            raise ValueError(f"speech_prob must be between 0 and 1, got {speech_prob}")

        is_speech = speech_prob >= self._speech_threshold

        if self._is_speaking:
            return self._process_while_speaking(is_speech)

        return self._process_while_silent(is_speech)

    def reset(self) -> None:
        self._is_speaking = False
        self._speech_run = 0
        self._silence_run = 0

    def _process_while_silent(self, is_speech: bool) -> SpeechEvent | None:
        if not is_speech:
            self._speech_run = 0
            return None

        self._speech_run += 1
        if self._speech_run < self._start_chunks:
            return None

        self._switch_state(speaking=True)
        return SpeechEvent.START

    def _process_while_speaking(self, is_speech: bool) -> SpeechEvent | None:
        if is_speech:
            self._silence_run = 0
            return None

        self._silence_run += 1
        if self._silence_run < self._end_chunks:
            return None

        self._switch_state(speaking=False)
        return SpeechEvent.END

    def _switch_state(self, speaking: bool) -> None:
        self._is_speaking = speaking
        self._speech_run = 0
        self._silence_run = 0
