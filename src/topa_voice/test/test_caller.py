import asyncio

from topa_voice.customer_simulator.claude import ClaudeLLM, stop_reason_from_claude
from topa_voice.customer_simulator.config import get_ant_api_key

ai_agent = "Hello, how many I help you today my name is splich"


print(stop_reason_from_claude(raw="end_turn"))


async def main():
    print(type(ai_agent))
    claude = ClaudeLLM(api_key="38indjejd")

    result = claude.stream_response(
        system="You are a customer, you made an other", content=ai_agent
    )

    async for data in result:
        print(data)


asyncio.run(main())
