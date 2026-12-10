from topa_voice.customer_simulator.customer_simulator_enum import Speaker
from topa_voice.customer_simulator.model import Turn


class Conversation:
    def __init__(self):
        self._turns: list[Turn] = []

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(self._turns)

    def add_agent(self, text: str):
        text = text.strip()
        if not text:
            return

        if self._turns and self._turns[-1].speaker is Speaker.AGENT:
            last = self._turns[-1]
            self._turns[-1] = Turn(speaker=Speaker.AGENT, text=f"{last.text} {text}")
            return

        self._turns.append(Turn(speaker=Speaker.AGENT, text=text))

    def add_caller(self, text: str) -> None:
        text = text.strip()
        if not text:
            return

        self._turns.append(Turn(speaker=Speaker.CALLER, text=text))
