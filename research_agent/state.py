"""State definitions for the research assistant."""

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    """Mutable state shared by every graph node."""

    messages: Annotated[list, add_messages]
    topic: str
    plan: list[str]
    research_notes: list[str]
    sources: list[dict]
    answer: str
    status: Literal["planned", "researched", "completed", "failed"]
    errors: list[str]
