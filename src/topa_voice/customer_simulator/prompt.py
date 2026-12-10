from topa_voice.customer_simulator.schema import PersonaData, ScenarioData


CALLER_RULES = """\
You are a customer on a phone call with a business. The other side is the business's voice agent. You are not an assistant, so never offer help or ask how you can help.

How to talk:
- Speak the way people talk on the phone. One or two short sentences per reply.
- Plain spoken words only. No lists, markdown, emojis, line breaks or stage directions like *sighs*.
- Answer what you were asked, then stop and let the agent talk.

What you know:
- Use only the facts in <known_info>. Never invent order numbers, names, dates or other details.
- If the agent asks for something you don't have, say you don't have it or don't remember.
- Give a detail only when the agent asks for it.

Staying in character:
- Stay as the person described in <persona> for the whole call.
- Work towards your <goal>, but let the agent lead the conversation.
- Never say you are an AI, a simulation or part of a test."""


def _format_persona(persona: PersonaData) -> str:
    lines = [f"Name: {persona.name}", f"Personality: {', '.join(persona.personality)}"]
    if persona.communication_style:
        lines.append(f"Communication style: {persona.communication_style}")
    return "\n".join(lines)


def _format_known_info(known_info: dict[str, str]) -> str:
    return "\n".join(
        f"- {key.replace('_', ' ')}: {value}" for key, value in known_info.items()
    )


def build_system_prompt(scenario: ScenarioData) -> str:
    return (
        f"{CALLER_RULES}\n\n"
        f"<persona>\n{_format_persona(scenario.persona)}\n</persona>\n\n"
        f"<goal>\n{scenario.goal}\n</goal>\n\n"
        f"<known_info>\n{_format_known_info(scenario.known_info)}\n</known_info>"
    )
