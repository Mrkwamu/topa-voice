from topa_voice.errors import TopaError


class TTSError(TopaError):
    """Base error for every text-to-speech problem."""


class TTSConnectionError(TTSError):
    """Could not reach the TTS provider, or the connection dropped."""


class TTSAuthenticationError(TTSError):
    """The provider rejected the API key."""


class TTSRequestError(TTSError):
    """The provider rejected the settings (model, encoding, sample rate)."""


class TTSStateError(TTSError):
    """A method was called at the wrong time, e.g. connecting twice."""


class TTSServerError(TTSError):
    """The provider sent a fatal Error message during the session."""

    def __init__(self, code: str, description: str):
        super().__init__(f"{code}: {description}")
        self.code = code
        self.description = description
