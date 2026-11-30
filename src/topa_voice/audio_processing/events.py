from enum import Enum


class SpeechEvent(Enum):
    START = "speech_started"
    END = "speech_ended"
