import numpy as np
import torch
from silero_vad import load_silero_vad

from topa_voice.audio_processing.model import AudioFormat


class VoiceDetector:
    def __init__(self, audio_format: AudioFormat):
        self.audio_format = audio_format
        self.model = load_silero_vad()

        frames_per_chunk = audio_format.sample_rate * 32 // 1000
        bytes_per_frame = audio_format.channels * audio_format.sample_width
        self._chunk_size = frames_per_chunk * bytes_per_frame

    def score_audio(self, audio_chunk: bytes) -> float:
        actual_chunk_size = len(audio_chunk)

        if actual_chunk_size != self._chunk_size:
            raise ValueError(
                f"Invalid audio chunk size expected: {self._chunk_size} bytes, "
                f"received: {actual_chunk_size} bytes"
            )
        samples = np.frombuffer(audio_chunk, dtype=np.int16)
        samples = samples.astype(np.float32) / 32768.0

        audio_tensor = torch.from_numpy(samples)

        with torch.no_grad():
            speech_probability = self.model(audio_tensor, self.audio_format.sample_rate)

        speech_probability = speech_probability.item()

        return speech_probability

    def reset(self) -> None:
        self.model.reset_states()
