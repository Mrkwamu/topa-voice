from collections.abc import AsyncIterator

import anthropic
import httpx2
from anthropic import AsyncAnthropic

from topa_voice.customer_simulator.config import LLM_MODEL_ID, LLM_THINKING, MAX_TOKENS
from topa_voice.customer_simulator.customer_simulator_enum import Speaker
from topa_voice.customer_simulator.errors import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMServerError,
)
from topa_voice.customer_simulator.events import ReplyFinished, StopReason
from topa_voice.customer_simulator.model import Turn

_STOP_REASONS = {
    "end_turn": StopReason.FINISHED,
    "tool_use": StopReason.END_CALL,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


def stop_reason_from_claude(raw: str | None) -> StopReason:
    return _STOP_REASONS.get(raw, StopReason.UNKNOWN)


def _from_status_error(
    error_class: type[LLMError], e: anthropic.APIStatusError
) -> LLMError:
    return error_class(
        message=e.api_message,
        status_code=e.status_code,
        request_id=e.request_id,
    )


_ROLES = {
    Speaker.AGENT: "user",
    Speaker.CALLER: "assistant",
}


def messages_for_claude(turns: tuple[Turn, ...]) -> list[dict[str, str]]:
    return [{"role": _ROLES[turn.speaker], "content": turn.text} for turn in turns]


END_CALL_TOOL = {
    "name": "end_call",
    "description": (
        "Hang up the phone call. Only use it after you have said a short goodbye. "
        "Hang up when you got what you called for and the agent confirmed it, "
        "or when you can't get any further, for example the agent keeps repeating "
        "itself or can't help you."
        ""
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Short reason for ending, e.g. 'goal achieved' or 'agent could not help'.",
            }
        },
        "required": ["reason"],
    },
}

_END_CALL_TOOL_NAME = END_CALL_TOOL["name"]


def end_call_reason(content: list) -> str | None:
    for block in content:
        if block.type == "tool_use" and block.name == _END_CALL_TOOL_NAME:
            reason = block.input.get("reason")
            if isinstance(reason, str) and reason.strip():
                return reason.strip()
            return "no reason given"
    return None


class ClaudeLLM:
    def __init__(self, api_key: str):
        self._max_tokens = MAX_TOKENS
        self._model = LLM_MODEL_ID
        self._client = AsyncAnthropic(api_key=api_key)
        self._thinking = LLM_THINKING

    async def stream_response(
        self, system: str, turns: tuple[Turn, ...]
    ) -> AsyncIterator[str | ReplyFinished]:

        try:
            async with self._client.messages.stream(
                max_tokens=self._max_tokens,
                model=self._model,
                system=system,
                thinking=self._thinking,
                tools=[END_CALL_TOOL],
                messages=messages_for_claude(turns),
            ) as stream:
                async for text in stream.text_stream:
                    if not text:
                        continue
                    yield text

                message = await stream.get_final_message()

                yield ReplyFinished(
                    stop_reason=stop_reason_from_claude(message.stop_reason),
                    raw_stop_reason=message.stop_reason,
                    end_call_reason=end_call_reason(message.content),
                )

        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise _from_status_error(LLMAuthenticationError, e) from e
        except anthropic.BadRequestError as e:
            raise _from_status_error(LLMRequestError, e) from e
        except anthropic.RateLimitError as e:
            raise _from_status_error(LLMRateLimitError, e) from e
        except anthropic.APIStatusError as e:
            raise _from_status_error(LLMServerError, e) from e
        except anthropic.APIConnectionError as e:
            raise LLMConnectionError("Could not reach Claude.") from e
        except httpx2.TransportError as e:
            raise LLMConnectionError("Connection to Claude dropped mid-stream.") from e
