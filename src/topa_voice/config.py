import os

from dotenv import load_dotenv

DEEPGRAM_MODEL = "nova-33"
DEEPGRAM_BASE_URL = "wss://api.deepgram.com/v1/listen"

DEEPGRAM_CONNECTION_TIMEOUT = 10


def get_deepgram_api_key() -> str:
    load_dotenv()

    api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "DEEPGRAM_API_KEY is not set. "
            "Add it to your .env file or export it in your terminal."
        )
    return api_key
