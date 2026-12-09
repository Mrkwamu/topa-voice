import asyncio
import json
from collections.abc import AsyncIterator
from enum import Enum
from urllib.parse import urlencode

from websockets import (
    ClientConnection,
    ConnectionClosed,
    InvalidHandshake,
    InvalidStatus,
    connect,
)

from topa_voice.config import (
    AUDIO_SAMPLE_RATE,
    DEEPGRAM_CONNECTION_TIMEOUT,
    DEEPGRAM_TTS_BASE_URL,
    DEEPGRAM_TTS_MODEL,
)
from topa_voice.text_to_speech.errors import (
    TTSAuthenticationError,
    TTSConnectionError,
    TTSError,
    TTSRequestError,
    TTSServerError,
    TTSStateError,
)
from topa_voice.text_to_speech.events import (
    AudioChunkEvent,
    SpeechFinishedEvent,
    SpeechStartedEvent,
    TTSEvent,
)
from topa_voice.text_to_speech.tts_enum import (
    DeepgramClientMessage,
    DeepgramServerMessage,
)

_DEEPGRAM_ENCODING = "linear16"


def error_class_for_status(status_code: int) -> type[TTSError]:
    if status_code in (401, 403):
        return TTSAuthenticationError
    if status_code in (408, 429) or status_code >= 500:
        return TTSConnectionError
    return TTSRequestError


def parsed_deepgram_tts_message(
    message: dict,
) -> SpeechStartedEvent | SpeechFinishedEvent | None:
    message_type = message.get("type")

    if message_type == DeepgramServerMessage.SPEECH_STARTED:
        return SpeechStartedEvent(speech_id=_require_speech_id(message))

    if message_type == DeepgramServerMessage.SPEECH_METADATA:
        duration = message.get("audio_duration_ms")
        if not isinstance(duration, (int, float)) or duration < 0:
            raise TTSConnectionError(
                f"Deepgram sent SpeechMetadata with an invalid audio_duration_ms: {duration!r}"
            )
        return SpeechFinishedEvent(
            speech_id=_require_speech_id(message), audio_duration_ms=round(duration)
        )

    if message_type == DeepgramServerMessage.ERROR:
        raise TTSServerError(
            message.get("code", "UNKNOWN"),
            message.get("description", "No description given."),
        )
    if message_type == DeepgramServerMessage.WARNING:
        print(f"Deepgram warning {message.get('code')}: {message.get('description')}")

    return None


def _require_speech_id(message: dict) -> str:
    speech_id = message.get("speech_id")
    if not isinstance(speech_id, str) or not speech_id:
        raise TTSConnectionError(
            f"Deepgram sent {message.get('type')!r} without a speech_id."
        )

    return speech_id


class DeepgramTTS:
    def __init__(self, api_key: str):
        self._api_key = api_key
        self._base_url = DEEPGRAM_TTS_BASE_URL
        self._sample_rate = AUDIO_SAMPLE_RATE
        self._model = DEEPGRAM_TTS_MODEL
        self._encoding = _DEEPGRAM_ENCODING

        self._connection: ClientConnection | None = None
        self._request_id: str | None = None
        self._last_speech_finished: SpeechFinishedEvent | None = None

    @property
    def request_id(self) -> str | None:
        return self._request_id

    @property
    def last_speech_finished(self) -> SpeechFinishedEvent | None:
        return self._last_speech_finished

    def __repr__(self) -> str:
        return (
            f"DeepgramTTS("
            f"model={self._model!r}, "
            f"sample_rate={self._sample_rate!r}, "
            f"encoding={self._encoding!r}, "
            f"connected={self._connection is not None})"
        )

    async def create_connection(self) -> None:
        if self._connection is not None:
            raise TTSStateError(
                "create_connection() was already called on this DeepgramTTS."
            )

        uri = self._build_uri()
        headers = {"authorization": f"Token {self._api_key}"}

        try:
            websocket: ClientConnection = await connect(
                uri,
                additional_headers=headers,
                open_timeout=DEEPGRAM_CONNECTION_TIMEOUT,
            )
        except InvalidStatus as e:
            status = e.response.status_code
            error_class = error_class_for_status(status)
            raise error_class(
                f"Deepgram rejected the connection (HTTP {status})."
            ) from e
        except InvalidHandshake as e:
            raise TTSConnectionError(f"WebSocket handshake failed: {e}") from e
        except (TimeoutError, OSError) as e:
            raise TTSConnectionError(f"Could not connect to Deepgram: {e}") from e

        try:
            connected = await self._wait_for_connected(websocket)
        except TTSError:
            await websocket.close()
            raise

        self._connection = websocket
        self._request_id = connected.get("request_id")

    async def send_text(self, text: str) -> None:
        connection = self._require_connection()

        if not text:
            raise ValueError("Text is needed for the DeepgramTTS ")

        data: dict[str, str] = {"type": DeepgramClientMessage.SPEAK.value, "text": text}

        await connection.send(json.dumps(data))

    async def receive_events(self) -> AsyncIterator[TTSEvent]:
        connection = self._require_connection()

        try:
            async for frame in connection:
                if isinstance(frame, bytes):
                    yield AudioChunkEvent(frame)
                    continue

                event = parsed_deepgram_tts_message(self._parse_message(frame))

                if event is None:
                    continue

                yield event

                if isinstance(event, SpeechFinishedEvent):
                    return

        except ConnectionClosed as e:
            raise TTSConnectionError(
                f"Connection to Deepgram closed while receiving: {e}"
            ) from e

    async def flush(self):
        connection = self._require_connection()

        await connection.send(json.dumps({"type": DeepgramClientMessage.FLUSH.value}))

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()

    def _require_connection(self) -> ClientConnection:
        if self._connection is None:
            raise TTSStateError(
                "Not connected to Deepgram. Call create_connection() first."
            )
        return self._connection

    async def _wait_for_connected(self, websocket: ClientConnection) -> dict:
        try:
            first = await asyncio.wait_for(
                websocket.recv(), timeout=DEEPGRAM_CONNECTION_TIMEOUT
            )
        except TimeoutError as e:
            raise TTSConnectionError(
                "Deepgram did not send 'Connected' in time."
            ) from e
        except ConnectionClosed as e:
            raise TTSConnectionError(
                f"Deepgram closed the connection before 'Connected': {e}"
            ) from e

        if isinstance(first, bytes):
            raise TTSConnectionError(
                "Expected 'Connected' from Deepgram, got audio bytes."
            )

        try:
            message = json.loads(first)
        except json.JSONDecodeError as e:
            raise TTSConnectionError(
                "Deepgram sent a message that isn't valid JSON."
            ) from e

        message_type = message.get("type")
        if message_type == "Error":
            raise TTSServerError(
                message.get("code", "UNKNOWN"),
                message.get("description", "No description given."),
            )
        if message_type != "Connected":
            raise TTSConnectionError(
                f"Expected 'Connected' from Deepgram, got {message_type!r}."
            )

        return message

    def _build_uri(self) -> str:

        query_params = {
            "model": self._model,
            "sample_rate": self._sample_rate,
            "encoding": self._encoding,
        }

        return f"{self._base_url}?{urlencode(query_params)}"

    @staticmethod
    def _parse_message(frame: str) -> dict:
        try:
            return json.loads(frame)
        except json.JSONDecodeError as e:
            raise TTSConnectionError(
                "Deepgram sent a message that isn't valid JSON."
            ) from e
