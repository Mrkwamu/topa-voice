from enum import Enum


class DeepgramClientMessage(str, Enum):
    SPEAK = "Speak"
    FLUSH = "Flush"


class DeepgramServerMessage(str, Enum):
    SPEECH_STARTED = "SpeechStarted"
    FLUSHED = "Flushed"
    SPEECH_METADATA = "SpeechMetadata"
    WARNING = "Warning"
    ERROR = "Error"