"""LangGraph workflow for the research assistant."""

from collections.abc import Callable
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .state import ResearchState
from .tools import (
    ResearchSource,
    ResearchToolError,
    ToolResult,
    search_local_documents,
    search_wikipedia,
)


def planner_node(state: ResearchState) -> ResearchState:
    """Create a plan from the latest user message or supplied topic."""
    messages = state.get("messages", [])
    # Grab the last thing the user asked, not one of our old replies.
    latest_question = next(
        (message for message in reversed(messages) if isinstance(message, HumanMessage)),
        None,
    )
    message_text = (
        latest_question.content
        if latest_question is not None and isinstance(latest_question.content, str)
        else ""
    )
    topic = (message_text or state.get("topic") or "").strip()
    if not topic:
        return {
            "topic": topic,
            "plan": [],
            "status": "failed",
            "errors": ["A research topic is required."],
        }

    return {
        "topic": topic,
        "plan": [
            f"Identify reliable sources about: {topic}",
            "Collect the key findings and source URLs",
            "Summarize findings while separating facts from uncertainty",
        ],
        "status": "planned",
        "errors": [],
    }


def researcher_node(
    state: ResearchState,
    wikipedia_search: Callable[[str], ToolResult] = search_wikipedia,
    document_search: Callable[[str], ToolResult] = search_local_documents,
) -> ResearchState:
    """Gather findings from web search and the local knowledge base."""
    topic = (state.get("topic") or "").strip()
    notes: list[str] = []
    sources: list[ResearchSource] = []
    errors: list[str] = []

    # If one tool is down, don't throw away whatever the other found.
    for tool in (wikipedia_search, document_search):
        try:
            result = tool(topic)
        except ResearchToolError as error:
            errors.append(str(error))
            continue
        notes.extend(result["notes"])
        sources.extend(result["sources"])

    # Both tools can point at the same page, so keep each URL just once.
    unique_sources = list(
        {source["url"]: source for source in sources}.values()
    )
    return {
        "research_notes": notes,
        "sources": unique_sources,
        "errors": errors,
        "status": "researched",
    }


def responder_node(state: ResearchState) -> ResearchState:
    """Format findings, sources, and any tool warnings into a response."""
    if state.get("status") == "failed":
        errors = state.get("errors", [])
        answer = "I couldn't start the research workflow."
        if errors:
            answer += "\n\n" + "\n".join(f"- {error}" for error in errors)
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    plan = state.get("plan", [])
    notes = state.get("research_notes", [])
    answer = "Research findings:\n"
    if plan:
        answer += "\nPlan:\n" + "\n".join(f"- {item}" for item in plan)
    if notes:
        answer += "\n\nFindings:\n" + "\n".join(
            f"- {item}" for item in notes
        )
    sources = state.get("sources", [])
    if sources:
        answer += "\n\nSources:\n" + "\n".join(
            f"- [{source['title']}]({source['url']})" for source in sources
        )
    errors = state.get("errors", [])
    if errors:
        answer += "\n\nTool warnings:\n" + "\n".join(
            f"- {error}" for error in errors
        )

    return {
        "answer": answer,
        "status": "completed",
        "messages": [AIMessage(content=answer)],
    }


def route_after_planning(state: ResearchState) -> Literal["researcher", "responder"]:
    """Stop at the responder if the planner found an invalid topic."""
    # No point searching if the user didn't give us a topic.
    if state.get("status") == "failed":
        return "responder"
    return "researcher"


def build_research_graph(
    wikipedia_search: Callable[[str], ToolResult] = search_wikipedia,
    document_search: Callable[[str], ToolResult] = search_local_documents,
) -> tuple:
    """Build and compile the graph with an in-memory conversation checkpointer."""
    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)

    def run_researcher(state: ResearchState) -> ResearchState:
        return researcher_node(state, wikipedia_search, document_search)

    builder.add_node("researcher", run_researcher)
    builder.add_node("responder", responder_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        route_after_planning,
        {
            "researcher": "researcher",
            "responder": "responder",
        },
    )
    builder.add_edge("researcher", "responder")
    builder.add_edge("responder", END)

    # This demo keeps conversation history in memory while it is running.
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    return graph, checkpointer
