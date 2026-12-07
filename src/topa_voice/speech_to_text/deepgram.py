from urllib.parse import urlencode

from websockets import ClientConnection, InvalidStatus, connect

from topa_voice.audio_processing.model import AudioFormat
from topa_voice.config import (
    DEEPGRAM_BASE_URL,
    DEEPGRAM_CONNECTION_TIMEOUT,
    DEEPGRAM_MODEL,
)
from topa_voice.speech_to_text.errors import (
    STTAuthenticationError,
    STTConnectionError,
    STTError,
    STTRequestError,
)


def error_class_for_status(status_code: int) -> STTError:
    if status_code in (401, 403):
        return STTAuthenticationError
    if status_code in (408, 429) or status_code >= 500:
        return STTConnectionError
    return STTRequestError


class DeepgramSTT:
    def __init__(self, api_key: str, audio_format: AudioFormat):
        self.api_key = api_key
        self.audio_format = audio_format
        self._connection = None

    async def create_connection(self):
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

    def _build_uri(self) -> str:
        query_params = {
            "encoding": "linear16",
            "model": DEEPGRAM_MODEL,
            "sample_rate": self.audio_format.sample_rate,
            "channels": self.audio_format.channels,
            "interim_results": "false",
        }

        uri = f"{DEEPGRAM_BASE_URL}?{urlencode(query_params)}"

        return uri
