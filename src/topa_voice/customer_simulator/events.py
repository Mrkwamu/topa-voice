from dataclasses import dataclass

from topa_voice.customer_simulator.customer_simulator_enum import StopReason


@dataclass(frozen=True, slots=True)
class ReplyFinished:
    stop_reason: StopReason
    raw_stop_reason: str | None
    end_call_reason: str | None = None
