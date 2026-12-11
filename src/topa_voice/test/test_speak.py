import asyncio
import os
from pathlib import Path

from topa_voice.config import get_deepgram_api_key
from topa_voice.customer_simulator.config import get_ant_api_key
from topa_voice.customer_simulator.schema import PersonaData, ScenarioData
from topa_voice.orchestrator.speak import Speak

scenario = ScenarioData(
    persona=PersonaData(
        name="Jeffrey",
        personality=["polite", "a bit impatient"],
        communication_style="short, direct answers",
    ),
    goal="Move my flight from Tuesday to Friday",
    known_info={
        "booking_code": "X7K2",
        "date_of_birth": "11 March 1998",
        "current_flight": "Lagos to Abuja, Tuesday 9am",
    },
    expected_outcome="Agent verifies the booking and confirms the Friday flight",
)


async def main():
    speak = Speak(
        deepgram_api_key=get_deepgram_api_key(),
        llm_api_key=get_ant_api_key(),
        scenario=scenario,
    )

    await speak.connect(
        agent_line="Hi, thanks for calling SkyAir, how can I help?",
        wav_path=Path("samples/caller_reply.wav"),
    )


asyncio.run(main())
