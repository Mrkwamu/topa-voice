import os

from dotenv import load_dotenv

LLM_MODEL_ID = "claude-sonnet-5-5"
MAX_TOKENS = 250
LLM_THINKING = {"type": "between_tools"}


def get_ant_api_key() -> str:
    load_dotenv()

    api_key = os.getenv("ANT_API_KEY").strip()

    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. "
            "Add it to your .env file or export it in your terminal."
        )

    return api_key
