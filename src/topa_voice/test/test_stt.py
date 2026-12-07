import asyncio
from pathlib import Path
import sys
import wave

from topa_voice.audio_processing.model import AudioFormat
from topa_voice.config import get_deepgram_api_key
from topa_voice.speech_to_text.deepgram import DeepgramSTT

SAMPLE_PATH = Path(sys.argv[1])
CHUNK_SECONDS = 0.032


def read_wav(path: Path) -> tuple[bytes, int, int, int]:
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        pcm = wav.readframes(wav.getnframes())
    return pcm, sample_rate, channels, sample_width


async def send_job(stt: DeepgramSTT, pcm: bytes, chunk_size: int) -> None:
    for start in range(0, len(pcm), chunk_size):
        await stt.send_audio(pcm[start : start + chunk_size])
        await asyncio.sleep(CHUNK_SECONDS)

    await stt.finish()
    print("--- all audio sent, CloseStream sent ---")


async def receive_job(stt: DeepgramSTT) -> None:
    async for event in stt.receive_transcript():
        print(
            f"[{event.start_ms:>6} - {event.end_ms:>6} ms] "
            f"({event.confidence:.2f}) {event.text}"
        )
    print("--- receive loop ended ---")


async def main() -> None:
    pcm, sample_rate, channels, sample_width = read_wav(SAMPLE_PATH)
    print(
        f"WAV: {sample_rate} Hz, {channels} channel(s), {sample_width * 8}-bit, "
        f"{len(pcm) / (sample_rate * channels * sample_width):.1f} s"
    )

    audio_format = AudioFormat(
        sample_rate=sample_rate, channels=channels, sample_width=sample_width
    )
    chunk_size = int(sample_rate * CHUNK_SECONDS) * channels * sample_width

    stt = DeepgramSTT(api_key=get_deepgram_api_key(), audio_format=audio_format)
    await stt.create_connection()
    print("--- connected ---")

    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(send_job(stt, pcm, chunk_size))
            tg.create_task(receive_job(stt))
    finally:
        await stt.close()


if __name__ == "__main__":
    asyncio.run(main())
