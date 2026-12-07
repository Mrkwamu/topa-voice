from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    text: str
    confidence: float
    start_ms: int
    end_ms: int
    is_final: bool

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms
