"""State definitions for the research assistant."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .tools import ResearchSource


class ResearchState(TypedDict, total=False):
    """Mutable state shared by every graph node."""

    # New turns get added to the old messages instead of replacing them.
    messages: Annotated[list[AnyMessage], add_messages]
    topic: str
    search_query: str
    plan: list[str]
    research_notes: list[str]
    sources: list[ResearchSource]
    answer: str
    status: Literal["planned", "researched", "completed", "partial", "failed"]
    errors: list[str]
