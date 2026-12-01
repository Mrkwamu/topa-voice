from dataclasses import dataclass
from enum import Enum


class SpeechEvent(Enum):
    START = "speech_started"
    END = "speech_ended"


@dataclass(frozen=True)
class TimedSpeechEvent:
    event: SpeechEvent
    at_ms: int
    detected_at_ms: int
