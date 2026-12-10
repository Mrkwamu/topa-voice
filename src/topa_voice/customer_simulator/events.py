from dataclasses import dataclass
from enum import Enum


class StopReason(Enum):
    FINISHED = "finished"
    END_CALL = "end_call"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ReplyFinished:
    stop_reason: StopReason
    raw_stop_reason: str | None
