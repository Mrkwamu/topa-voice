from enum import Enum


class DeepgramClientMessage(str, Enum):
    SPEAK = "Speak"
    FLUSH = "Flush"
    CLOSE = "Close"


class DeepgramServerMessage(str, Enum):
    SPEECH_STARTED = "SpeechStarted"
    FLUSHED = "Flushed"
    SESSION_METADATA = "SessionMetadata"
    SPEECH_METADATA = "SpeechMetadata"
    WARNING = "Warning"
    ERROR = "Error"
