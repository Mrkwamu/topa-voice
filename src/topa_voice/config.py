import os

from dotenv import load_dotenv

DEEPGRAM_STT_MODEL = "nova-3"
DEEPGRAM_STT_BASE_URL = "wss://api.deepgram.com/v1/listen"


DEEPGRAM_TTS_MODEL = "flux-jordan-en"
DEEPGRAM_TTS_BASE_URL = "wss://api.deepgram.com/v2/speak"


DEEPGRAM_CONNECTION_TIMEOUT = 10

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
AUDIO_SAMPLE_WIDTH = 2
AUDIO_BYTES_PER_SECOND = AUDIO_SAMPLE_RATE * AUDIO_CHANNELS * AUDIO_SAMPLE_WIDTH


def get_deepgram_api_key() -> str:
    load_dotenv()

    api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "DEEPGRAM_API_KEY is not set. "
            "Add it to your .env file or export it in your terminal."
        )
    return api_key
