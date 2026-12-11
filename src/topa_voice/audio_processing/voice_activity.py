from topa_voice.audio_processing.chunker import AudioChunker
from topa_voice.audio_processing.config import CHUNK_MS
from topa_voice.audio_processing.events import SpeechEvent, TimedSpeechEvent
from topa_voice.audio_processing.model import AudioFormat
from topa_voice.audio_processing.speech_detector import SpeechDetector
from topa_voice.audio_processing.vad import VoiceDetector


class VoiceActivityDetector:
    def __init__(self, audio_format: AudioFormat):
        self._chunker = AudioChunker(audio_format, chunk_ms=32)
        self._voice_detector = VoiceDetector(audio_format)
        self._speech_detector = SpeechDetector()
        self._chunks_processed = 0

    def process(self, audio_data: bytes) -> list[TimedSpeechEvent]:
        return self._process_chunks(self._chunker.add_audio(audio_data))

    def flush(self) -> list[TimedSpeechEvent]:
        return self._process_chunks(self._chunker.flush())

    def reset(self) -> None:
        self._chunker.reset()
        self._voice_detector.reset()
        self._speech_detector.reset()
        self._chunks_processed = 0

    def _process_chunks(self, chunks: bytes) -> list[TimedSpeechEvent]:
        events: list[TimedSpeechEvent] = []
        for chunk in chunks:
            timed_event = self._process_chunk(chunk)
            if timed_event is not None:
                events.append(timed_event)
        return events

    def _process_chunk(self, chunk: bytes) -> TimedSpeechEvent | None:
        speech_prob = self._voice_detector.score_audio(chunk)
        event = self._speech_detector.process(speech_prob)

        self._chunks_processed += 1
        detected_at_ms = self._chunks_processed * CHUNK_MS

        if event is None:
            return None

        return TimedSpeechEvent(
            event=event,
            at_ms=detected_at_ms - self._confirmation_delay_ms(event),
            detected_at_ms=detected_at_ms,
        )

    def _confirmation_delay_ms(self, event: SpeechEvent) -> int:
        if event is SpeechEvent.START:
            return self._speech_detector.start_chunks * CHUNK_MS
        return self._speech_detector.end_chunks * CHUNK_MS
