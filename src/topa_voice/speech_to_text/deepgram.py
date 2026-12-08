import json
from collections.abc import AsyncIterator
from urllib.parse import urlencode

from websockets import (
    ClientConnection,
    ConnectionClosed,
    ConnectionClosedError,
    InvalidStatus,
    connect,
)

from topa_voice.audio_processing.model import AudioFormat
from topa_voice.config import (
    DEEPGRAM_CONNECTION_TIMEOUT,
    DEEPGRAM_STT_BASE_URL,
    DEEPGRAM_STT_MODEL,
)
from topa_voice.speech_to_text.errors import (
    STTAuthenticationError,
    STTConnectionError,
    STTError,
    STTRequestError,
    STTStateError,
)
from topa_voice.speech_to_text.events import TranscriptEvent


def error_class_for_status(status_code: int) -> STTError:
    if status_code in (401, 403):
        return STTAuthenticationError
    if status_code in (408, 429) or status_code >= 500:
        return STTConnectionError
    return STTRequestError


def seconds_to_ms(seconds: float) -> int:
    return round(seconds * 1000)


def parse_deepgram_message(message: str | bytes) -> TranscriptEvent | None:
    data = json.loads(message)

    if data.get("type") != "Results":
        return None

    best = data["channel"]["alternatives"][0]
    transcript = best["transcript"]

    if not transcript:
        return None

    return TranscriptEvent(
        text=transcript,
        confidence=best["confidence"],
        is_final=data["is_final"],
        start_ms=seconds_to_ms(data["start"]),
        end_ms=seconds_to_ms(data["start"] + data["duration"]),
    )


def closed_error(error: ConnectionClosed, request_id: str | None) -> STTError:
    if isinstance(error, ConnectionClosedError):
        return STTConnectionError(
            f"Deepgram closed the connection unexpectedly: {error}",
            request_id=request_id,
        )

    return STTStateError(
        "The Deepgram connection is already closed.",
        request_id=request_id,
    )


class DeepgramSTT:
    def __init__(self, api_key: str, audio_format: AudioFormat):
        self.api_key = api_key
        self.audio_format = audio_format
        self.request_id: str | None = None
        self._connection = None

    def __repr__(self) -> str:
        return (
            f"DeepgramSTT(model={DEEPGRAM_STT_MODEL!r}, "
            f"audio_format={self.audio_format!r}, "
            f"request_id={self.request_id!r})"
        )

    async def create_connection(self) -> None:
        if self._connection is not None:
            raise STTStateError(
                "create_connection() was already called on this DeepgramSTT."
            )

        uri = self._build_uri()
        headers = {"authorization": f"Token {self.api_key}"}

        try:
            websocket: ClientConnection = await connect(
                uri,
                additional_headers=headers,
                open_timeout=DEEPGRAM_CONNECTION_TIMEOUT,
            )
        except InvalidStatus as e:
            status_code = e.response.status_code
            reason = e.response.headers.get("dg-error") or "no reason given"
            request_id = e.response.headers.get("dg-request-id")

            error_class = error_class_for_status(status_code)

            raise error_class(
                f"Deepgram rejected the connection (HTTP {status_code}): {reason}",
                status_code=status_code,
                request_id=request_id,
            ) from e
        except (OSError, TimeoutError) as e:
            raise STTConnectionError(f"Could not reach Deepgram: {e}") from e

        self._connection = websocket
        self.request_id = websocket.response.headers.get("dg-request-id")

    async def send_audio(self, audio_chunk: bytes) -> None:
        connection = self._require_connection()

        if not audio_chunk:
            return

        try:
            await self._connection.send(audio_chunk)
        except ConnectionClosed as e:
            raise closed_error(e, self.request_id) from e

    async def receive_transcript(self) -> AsyncIterator[TranscriptEvent]:
        connection = self._require_connection()

        try:
            async for message in connection:
                event = parse_deepgram_message(message)
                if event is not None:
                    yield event
        except ConnectionClosedError as e:
            raise closed_error(e, self.request_id) from e

    async def finalize(self) -> None:
        await self._send_control("Finalize")

    async def finish(self) -> None:
        await self._send_control("CloseStream")

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()

    async def _send_control(self, message_type: str) -> None:
        connection = self._require_connection()

        try:
            await connection.send(json.dumps({"type": message_type}))
        except ConnectionClosed as e:
            raise closed_error(e, self.request_id) from e

    def _require_connection(self) -> ClientConnection:
        if self._connection is None:
            raise STTStateError(
                "Not connected to Deepgram. Call create_connection() first."
            )
        return self._connection

    def _build_uri(self) -> str:
        query_params = {
            "encoding": "linear16",
            "model": DEEPGRAM_STT_MODEL,
            "sample_rate": self.audio_format.sample_rate,
            "channels": self.audio_format.channels,
            "interim_results": "false",
        }

        uri = f"{DEEPGRAM_STT_BASE_URL}?{urlencode(query_params)}"

        return uri
