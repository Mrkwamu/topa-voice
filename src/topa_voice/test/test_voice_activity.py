import wave

from topa_voice.audio_processing.events import TimedSpeechEvent
from topa_voice.audio_processing.model import AudioFormat
from topa_voice.audio_processing.voice_activity import VoiceActivityDetector

AUDIO_PATH = "/Users/macbookpro/Desktop/projects/topa-voice/samples/sample2.wav"
PACKET_FRAMES = 320


def run_vad_on_wav():
    with wave.open(AUDIO_PATH, "rb") as reader:
        audio_format: AudioFormat = AudioFormat(
            sample_rate=reader.getframerate(),
            channels=reader.getnchannels(),
            sample_width=reader.getsampwidth(),
        )

        vad = VoiceActivityDetector(audio_format=audio_format)

        events: list[TimedSpeechEvent] = []

        while True:
            audio_data = reader.readframes(PACKET_FRAMES)

            if not audio_data:
                break

            events.extend(vad.process(audio_data))

        events.extend(vad.flush())

        return events


for e in run_vad_on_wav():
    print(f"{e.event.name:<5} at {e.at_ms:>6}ms   (detected at {e.detected_at_ms}ms)")
