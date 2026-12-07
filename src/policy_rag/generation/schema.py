"""The shape of an answer. Claude must return exactly this (structured output)."""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: int = Field(description="Number of the source passage, e.g. 2 for [Source 2]")
    quote: str = Field(
        description="A sentence copied word for word from that source that supports the answer"
    )


class Answer(BaseModel):
    answer_found: bool = Field(
        description="True only if the sources contain the information needed to answer"
    )
    answer: str = Field(
        description="The answer in plain English, or a short explanation of what is missing"
    )
    citations: list[Citation] = Field(
        description="Sources for every fact in the answer. Empty if answer_found is false"
    )
