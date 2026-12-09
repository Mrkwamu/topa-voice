import asyncio
import wave
from pathlib import Path

from topa_voice.config import (
    AUDIO_BYTES_PER_SECOND,
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    AUDIO_SAMPLE_WIDTH,
    get_deepgram_api_key,
)
from topa_voice.text_to_speech.deepgram import DeepgramTTS

SENTENCE = "Hello! Welcome to Topa. This is a test of real-time speech generation."
TOKENS = [
    "Hello!",
    " Welcome",
    " to",
    " Topa.",
    " This",
    " is",
    " a",
    " test",
    " of",
    " real-time",
    " speech",
    " generation.",
]

DURATION_TOLERANCE_MS = 50
OUTPUT_DIR = Path("samples")


async def run_turn(tts: DeepgramTTS, pieces: list[str], name: str) -> None:
    print(f"\n--- {name} ---")

    for piece in pieces:
        await tts.send_text(piece)
    await tts.flush()

    chunks = [chunk async for chunk in tts.receive_audio()]
    audio = b"".join(chunks)

    assert audio, "No audio received."
    assert len(audio) % AUDIO_SAMPLE_WIDTH == 0

    finished = tts.last_speech_finished
    assert finished is not None, "No SpeechFinishedEvent after the turn."

    my_ms = round(len(audio) / AUDIO_BYTES_PER_SECOND * 1000)
    their_ms = finished.audio_duration_ms
    print(f"chunks: {len(chunks)} | bytes: {len(audio)}")
    print(f"duration: mine {my_ms} ms | Deepgram {their_ms} ms")
    assert abs(my_ms - their_ms) <= DURATION_TOLERANCE_MS, (
        f"Durations differ by {abs(my_ms - their_ms)} ms: "
        "check sample rate / encoding in config."
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"tts_{name}.wav"
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(AUDIO_CHANNELS)
        wav_file.setsampwidth(AUDIO_SAMPLE_WIDTH)
        wav_file.setframerate(AUDIO_SAMPLE_RATE)
        wav_file.writeframes(audio)
    print(f"saved: {path} (speech_id {finished.speech_id})")


async def main() -> None:
    tts = DeepgramTTS(get_deepgram_api_key())
    try:
        await tts.create_connection()
        print("connected | request_id:", tts.request_id)

        await run_turn(tts, [SENTENCE], "whole")
        await run_turn(tts, TOKENS, "streamed")

        print(
            "\nPASSED. Listen to both WAVs, then run test_stt.py on tts_streamed.wav."
        )
    finally:
        await tts.close()


if __name__ == "__main__":
    asyncio.run(main())
