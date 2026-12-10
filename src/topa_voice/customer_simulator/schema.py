from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

NonEmptyStr = Annotated[str, Field(min_length=1)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )


class PersonaData(_StrictModel):
    name: NonEmptyStr
    personality: list[NonEmptyStr] = Field(min_length=1)
    communication_style: NonEmptyStr | None = None


class ScenarioData(_StrictModel):
    persona: PersonaData
    goal: NonEmptyStr
    known_info: dict[NonEmptyStr, NonEmptyStr] = Field(min_length=1)
    expected_outcome: NonEmptyStr
