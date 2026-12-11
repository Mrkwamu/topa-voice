import asyncio
import time
import wave
from pathlib import Path

from topa_voice.audio_processing.chunker import AudioChunker
from topa_voice.audio_processing.model import AudioFormat
from topa_voice.customer_simulator.claude import ClaudeLLM
from topa_voice.customer_simulator.conversation import Conversation
from topa_voice.customer_simulator.events import ReplyFinished
from topa_voice.customer_simulator.prompt import build_system_prompt
from topa_voice.customer_simulator.schema import ScenarioData
from topa_voice.text_to_speech.deepgram import DeepgramTTS
from topa_voice.text_to_speech.events import AudioChunkEvent

FRAME_MS = 20
FRAME_SECONDS = FRAME_MS / 1000


class Speak:
    def __init__(self, deepgram_api_key: str, llm_api_key: str, scenario: ScenarioData):
        self.llm_api_key = llm_api_key
        self.deepgram_api_key = deepgram_api_key
        self.scenario = scenario
        self.audio_format = AudioFormat()

    async def connect(self, agent_line: str, wav_path: Path):
        llm = ClaudeLLM(self.llm_api_key)
        conversation = Conversation()
        system = build_system_prompt(self.scenario)

        tts = DeepgramTTS(api_key=self.deepgram_api_key)
        await tts.create_connection()

        try:
            conversation.add_agent(agent_line)

            stream_pieces = []
            async for item in llm.stream_response(system, turns=conversation.turns):
                if isinstance(item, ReplyFinished):
                    print(item)
                else:
                    await tts.send_text(item)
                    stream_pieces.append(item)
                    print(item, end="", flush=True)

            reply_text = "".join(stream_pieces)
            conversation.add_caller(reply_text)

            if not reply_text.strip():
                return

            await tts.flush()

            frames: asyncio.Queue[bytes | None] = asyncio.Queue()
            sent_frames: list[bytes] = []

            started = time.perf_counter()
            await asyncio.gather(
                self.receive(tts, frames),
                self.send(frames, sent_frames),
            )
            elapsed = time.perf_counter() - started

            audio_seconds = len(sent_frames) * FRAME_SECONDS
            print(f"audio: {audio_seconds:.2f}s, sent over: {elapsed:.2f}s")

            self.save_wav(sent_frames, wav_path)
            print(f"saved: {wav_path}")

            return reply_text
        finally:
            await tts.finish()

    async def receive(self, tts: DeepgramTTS, frames: asyncio.Queue[bytes | None]):
        chunker = AudioChunker(AudioFormat(), chunk_ms=20)

        try:
            async for event in tts.receive_events():
                if isinstance(event, AudioChunkEvent):
                    for frame in chunker.add_audio(event.data):
                        await frames.put(frame)

            for frame in chunker.flush():
                await frames.put(frame)
        finally:
            await frames.put(None)

    async def send(
        self, frames: asyncio.Queue[bytes | None], sent_frames: list[bytes]
    ) -> None:
        loop = asyncio.get_running_loop()
        next_time = loop.time()

        while True:
            frame = await frames.get()
            if frame is None:
                break

            sent_frames.append(frame)  # later: send to the agent

            next_time += FRAME_SECONDS
            await asyncio.sleep(max(0.0, next_time - loop.time()))

    def save_wav(self, frames: list[bytes], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(self.audio_format.channels)
            wav.setsampwidth(self.audio_format.sample_width)
            wav.setframerate(self.audio_format.sample_rate)
            wav.writeframes(b"".join(frames))
