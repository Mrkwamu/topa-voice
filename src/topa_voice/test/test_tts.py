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
from topa_voice.text_to_speech.events import (
    AudioChunkEvent,
    SpeechFinishedEvent,
    SpeechStartedEvent,
)

SENTENCE = (
    "Hello! Welcome to Topa, an open-source toolkit designed to test AI-powered voice agents. "
    "Topa simulates real conversations between a customer and a voice agent, "
    "helping developers understand how their systems perform in real-world situations. "
    "It evaluates important aspects of voice interactions, including response latency, "
    "speech recognition accuracy, interruptions, and task completion."
)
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

    started: SpeechStartedEvent | None = None
    finished: SpeechFinishedEvent | None = None
    audio_parts: list[bytes] = []

    # 1. Events arrive in order: started -> audio chunks -> finished.
    async for event in tts.receive_events():
        match event:
            case SpeechStartedEvent():
                assert started is None and not audio_parts, (
                    "SpeechStarted must come first, once."
                )
                started = event
            case AudioChunkEvent():
                assert started is not None, "Audio arrived before SpeechStarted."
                audio_parts.append(event.data)
            case SpeechFinishedEvent():
                assert started is not None, (
                    "SpeechFinished arrived before SpeechStarted."
                )
                finished = event

    assert started is not None, "No SpeechStartedEvent."
    assert finished is not None, "No SpeechFinishedEvent: turn didn't finish."
    assert audio_parts, "No audio received."

    # 2. Both events belong to the same turn.
    assert started.speech_id == finished.speech_id, (
        f"speech_id mismatch: started {started.speech_id}, finished {finished.speech_id}"
    )

    # 3. Audio fits 16-bit samples, and our duration matches Deepgram's.
    audio = b"".join(audio_parts)
    assert len(audio) % AUDIO_SAMPLE_WIDTH == 0, "Odd byte count: not 16-bit PCM."

    my_ms = round(len(audio) / AUDIO_BYTES_PER_SECOND * 1000)
    their_ms = finished.audio_duration_ms
    print(f"chunks: {len(audio_parts)} | bytes: {len(audio)}")
    print(f"duration: mine {my_ms} ms | Deepgram {their_ms} ms")
    assert abs(my_ms - their_ms) <= DURATION_TOLERANCE_MS, (
        f"Durations differ by {abs(my_ms - their_ms)} ms: "
        "check sample rate / encoding in config."
    )

    # 4. Save it to listen to.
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
