"""LangGraph workflow for the research assistant."""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .state import ResearchState


def planner_node(state: ResearchState) -> ResearchState:
    """Turn the requested topic into a small, explicit research plan."""
    topic = (state.get("topic") or "").strip()
    if not topic:
        return {
            "plan": [],
            "status": "failed",
            "errors": ["A research topic is required."],
        }

    return {
        "plan": [
            f"Identify reliable sources about: {topic}",
            "Collect the key findings and source URLs",
            "Summarize findings while separating facts from uncertainty",
        ],
        "status": "planned",
        "errors": [],
    }


def researcher_node(state: ResearchState) -> ResearchState:
    """Placeholder research stage used while the graph foundation is reviewed."""
    topic = (state.get("topic") or "").strip()
    return {
        "research_notes": [
            f"Skeleton result: research gathering is not implemented yet for '{topic}'."
        ],
        "sources": [],
        "status": "researched",
    }


def responder_node(state: ResearchState) -> ResearchState:
    """Placeholder response stage used while the graph foundation is reviewed."""
    if state.get("status") == "failed":
        errors = state.get("errors", [])
        answer = "I couldn't start the research workflow."
        if errors:
            answer += "\n\n" + "\n".join(f"- {error}" for error in errors)
        return {"answer": answer}

    plan = state.get("plan", [])
    notes = state.get("research_notes", [])
    answer = "Research workflow initialized.\n\n"
    if plan:
        answer += "Plan:\n" + "\n".join(f"- {item}" for item in plan)
    if notes:
        answer += "\n\nNotes:\n" + "\n".join(f"- {item}" for item in notes)

    return {"answer": answer, "status": "completed"}


def route_after_planning(state: ResearchState) -> Literal["researcher", "responder"]:
    """Stop at the responder if the planner found an invalid topic."""
    if state.get("status") == "failed":
        return "responder"
    return "researcher"


def build_research_graph() -> tuple:
    """Build and compile the graph with an in-memory conversation checkpointer."""
    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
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

    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    return graph, checkpointer
