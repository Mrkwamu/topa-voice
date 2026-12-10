from enum import Enum


class StopReason(Enum):
    FINISHED = "finished"
    END_CALL = "end_call"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    UNKNOWN = "unknown"


class Speaker(Enum):
    AGENT = "agent"
    CALLER = "caller"
