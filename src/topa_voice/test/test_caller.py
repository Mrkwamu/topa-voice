import asyncio

from topa_voice.customer_simulator.claude import ClaudeLLM
from topa_voice.customer_simulator.config import get_ant_api_key
from topa_voice.customer_simulator.conversation import Conversation
from topa_voice.customer_simulator.events import ReplyFinished
from topa_voice.customer_simulator.prompt import build_system_prompt
from topa_voice.customer_simulator.schema import PersonaData, ScenarioData

persona = PersonaData(
    name="Jeffrey",
    personality=["angry", "rude"],
    communication_style="short, direct answers",
)

scenario = ScenarioData(
    persona=persona,
    goal="Move my flight from Tuesday to Friday",
    known_info={
        "booking_code": "X7K2",
        "date_of_birth": "11 March 1998",
        "current_flight": "Lagos to Abuja, Tuesday 9am",
    },
    expected_outcome=(
        "Agent asks for the booking code, verifies date of birth, "
        "and confirms the new Friday flight"
    ),
)


async def main():
    llm = ClaudeLLM(api_key=get_ant_api_key())
    conversation = Conversation()
    system = build_system_prompt(scenario)

    while True:
        agent_line = input("\nAgent: ")
        if agent_line.lower() in {"quit", "exit"}:
            break

        conversation.add_agent(agent_line)

        pieces: list[str] = []
        end_call_reason: str | None = None
        print("Caller: ", end="", flush=True)
        async for item in llm.stream_response(system=system, turns=conversation.turns):
            if isinstance(item, ReplyFinished):
                print(f"\n[{item.stop_reason.name}]")
                end_call_reason = item.end_call_reason
            else:
                pieces.append(item)
                print(item, end="", flush=True)

        conversation.add_caller("".join(pieces))

        if end_call_reason is not None:
            print(f"[call ended: {end_call_reason}]")
            break


asyncio.run(main())
