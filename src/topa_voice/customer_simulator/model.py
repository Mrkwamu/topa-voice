from dataclasses import dataclass

from topa_voice.customer_simulator.customer_simulator_enum import Speaker


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: Speaker
    text: str
