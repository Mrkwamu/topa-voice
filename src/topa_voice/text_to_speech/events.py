from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechFinishedEvent:
    speech_id: str
    audio_duration_ms: int
