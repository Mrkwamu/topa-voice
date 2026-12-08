import asyncio
import json
from urllib.parse import urlencode

from websockets import ClientConnection, ConnectionClosed, InvalidStatus, connect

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


_DEEPGRAM_ENCODING = "linear16"


def error_class_for_status(status_code: int) -> type[TTSError]:
    if status_code in (401, 403):
        return TTSAuthenticationError
    if status_code in (408, 429) or status_code >= 500:
        return TTSConnectionError
    return TTSRequestError


class DeepgramTTS:
    def __init__(self, api_key: str):
        self._api_key = api_key
        self._base_url = DEEPGRAM_TTS_BASE_URL
        self._sample_rate = AUDIO_SAMPLE_RATE
        self._model = DEEPGRAM_TTS_MODEL
        self._encoding = _DEEPGRAM_ENCODING

        self._connection: ClientConnection | None = None
        self._request_id: str | None = None

    @property
    def request_id(self) -> str | None:
        return self._request_id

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
        except (TimeoutError, OSError) as e:
            raise TTSConnectionError(f"Could not connect to Deepgram: {e}") from e

        try:
            connected = await self._wait_for_connected(websocket)
        except TTSError:
            await websocket.close()
            raise

        self._connection = websocket
        self._request_id = connected.get("request_id")

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()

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
