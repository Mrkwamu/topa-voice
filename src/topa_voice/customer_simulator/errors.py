from topa_voice.errors import TopaError


class LLMError(TopaError):
    """Base error for the LLM provider."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        request_id: str | None = None,
    ):
        self.message = message
        self.status_code = status_code
        self.request_id = request_id

        super().__init__(message)


class LLMAuthenticationError(LLMError):
    """API key is wrong or has no access."""


class LLMRequestError(LLMError):
    """The request we sent was invalid."""


class LLMRateLimitError(LLMError):
    """Too many requests, or the spend limit was hit."""


class LLMServerError(LLMError):
    """The provider failed on its side."""


class LLMConnectionError(LLMError):
    """Could not reach the provider, or the stream dropped."""
