from topa_voice.errors import TopaError


class STTError(TopaError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class STTConnectionError(STTError):
    """Could not reach the provider."""


class STTAuthenticationError(STTError):
    """The provider rejected the API key (401/403). Not retried."""


class STTRequestError(STTError):
    """The provider rejected the request, e.g. a bad model or audio settings (other 4xx). Not retried."""


class STTStateError(STTError):
    """The STT object was used wrongly, e.g. connecting twice."""
