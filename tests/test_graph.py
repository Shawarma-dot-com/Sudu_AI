from langchain_core.messages import AIMessage, HumanMessage

from research_agent.graph import build_research_graph
from research_agent.tools import ResearchToolError, ToolResult


def fake_wikipedia_search(topic: str) -> ToolResult:
    return {
        "notes": [f"Web result about {topic}"],
        "sources": [
            {
                "title": f"{topic} overview",
                "url": "https://example.com/overview",
                "source_type": "Test",
            }
        ],
    }


def fake_document_search(_topic: str) -> ToolResult:
    return {"notes": [], "sources": []}


def test_valid_topic_runs_all_nodes():
    graph, _ = build_research_graph(fake_wikipedia_search, fake_document_search)
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Impact of retrieval-augmented generation")
            ]
        },
        config={"configurable": {"thread_id": "valid-topic"}},
    )

    assert result["status"] == "completed"
    assert len(result["plan"]) == 3
    assert result["research_notes"]
    assert "Impact of retrieval-augmented generation" in result["answer"]
    assert result["sources"][0]["url"] == "https://example.com/overview"
    assert "Sources:" in result["answer"]


def test_missing_topic_routes_to_error_response():
    graph, _ = build_research_graph(fake_wikipedia_search, fake_document_search)
    result = graph.invoke(
        {"messages": [HumanMessage(content="")]},
        config={"configurable": {"thread_id": "missing-topic"}},
    )

    assert result["status"] == "failed"
    assert result["errors"] == ["A research topic is required."]


def test_thread_state_is_persistent():
    graph, _ = build_research_graph(fake_wikipedia_search, fake_document_search)
    config = {"configurable": {"thread_id": "persisted-thread"}}

    first = graph.invoke(
        {"messages": [HumanMessage(content="First topic")]},
        config=config,
    )
    second = graph.invoke(
        {"messages": [HumanMessage(content="Second topic")]},
        config=config,
    )

    assert "First topic" not in second["answer"]
    assert "Second topic" in second["answer"]
    assert first["topic"] == "First topic"
    assert second["topic"] == "Second topic"
    # Each turn should have a user message and a reply, in order.
    assert [type(message) for message in second["messages"]] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]


def test_web_tool_failure_does_not_prevent_local_search():
    def failed_wikipedia_search(_topic):
        raise ResearchToolError("Wikipedia is unavailable")

    def local_document_search(_topic: str) -> ToolResult:
        return {"notes": ["A local finding"], "sources": []}

    graph, _ = build_research_graph(
        failed_wikipedia_search,
        local_document_search,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="Research methods")]},
        config={"configurable": {"thread_id": "tool-failure"}},
    )

    assert result["status"] == "completed"
    assert result["research_notes"] == ["A local finding"]
    assert result["errors"] == ["Wikipedia is unavailable"]
    assert "Tool warnings" in result["answer"]


def test_local_document_search_returns_a_relevant_source(tmp_path):
    from research_agent.tools import search_local_documents

    # Use a temp file so this test doesn't depend on the bundled docs.
    document = tmp_path / "research.md"
    document.write_text(
        "Source quality\n\nCheck source quality, dates, and evidence.",
        encoding="utf-8",
    )

    result = search_local_documents("source quality", tmp_path)

    assert result["notes"]
    assert result["sources"][0]["title"] == "Research"
    assert result["sources"][0]["url"] == document.resolve().as_uri()
