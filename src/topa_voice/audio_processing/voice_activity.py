from topa_voice.audio_processing.chunker import AudioChunker
from topa_voice.audio_processing.events import SpeechEvent
from topa_voice.audio_processing.model import AudioFormat
from topa_voice.audio_processing.speech_detector import SpeechDetector
from topa_voice.audio_processing.vad import VoiceDetector


class VoiceActivityDetector:
    def __init__(self, audio_format: AudioFormat):
        self._chunker = AudioChunker(audio_format)
        self._voice_detector = VoiceDetector(audio_format)
        self._speech_detector = SpeechDetector()

    def process(self, audio_data: bytes) -> list[SpeechEvent]:
        chunk_data = self._chunker.add_audio(audio_data=audio_data)

        events: list[SpeechEvent] = []
        for chunk in chunk_data:
            speech_prob = self._voice_detector.score_audio(audio_chunk=chunk)

            event = self._speech_detector.process(speech_prob=speech_prob)

            if event is not None:
                events.append(event)

        return events

    def reset(self) -> None:
        self._chunker.reset()
        self._voice_detector.reset()
        self._speech_detector.reset()
