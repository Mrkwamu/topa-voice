from dataclasses import dataclass

from topa_voice.config import AUDIO_BYTES_PER_SECOND


@dataclass(frozen=True, slots=True)
class SpeechStartedEvent:
    speech_id: str


@dataclass(frozen=True, slots=True)
class AudioChunkEvent:
    data: bytes

    @property
    def duration_ms(self) -> int:
        return round(len(self.data) / AUDIO_BYTES_PER_SECOND * 1000)

    def __repr__(self) -> str:
        return (
            f"AudioChunkEvent(bytes={len(self.data)}, duration_ms={self.duration_ms})"
        )


@dataclass(frozen=True)
class SpeechFinishedEvent:
    speech_id: str
    audio_duration_ms: int


@dataclass(frozen=True, slots=True)
class TTSWarningEvent:
    code: str
    description: str


@dataclass(frozen=True, slots=True)
class SessionFinishedEvent:
    total_audio_duration_ms: int
    total_billable_character_count: int


TTSEvent = SpeechStartedEvent | AudioChunkEvent | SpeechFinishedEvent | TTSWarningEvent
