from unittest.mock import Mock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from openai import OpenAIError

from research_agent.graph import _format_openai_error, build_research_graph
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


def build_test_graph(responses: list[str]):
    return build_research_graph(
        fake_wikipedia_search,
        fake_document_search,
        FakeListChatModel(responses=responses),
    )


def test_valid_topic_runs_all_nodes():
    graph, _ = build_test_graph(
        ["A concise overview of retrieval-augmented generation [1]."]
    )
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
    graph, _ = build_test_graph([])
    result = graph.invoke(
        {"messages": [HumanMessage(content="")]},
        config={"configurable": {"thread_id": "missing-topic"}},
    )

    assert result["status"] == "failed"
    assert result["errors"] == ["A research topic is required."]
    assert result["answer"].count("A research topic is required.") == 1


def test_thread_state_is_persistent():
    graph, _ = build_test_graph(
        [
            "First topic summary.",
            "Second topic risks",
            "Second topic risks are described here [1].",
        ]
    )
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
    assert second["search_query"] == "Second topic risks"
    assert second["research_notes"] == ["Web result about Second topic risks"]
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
        FakeListChatModel(responses=["A local finding was retrieved."]),
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="Research methods")]},
        config={"configurable": {"thread_id": "tool-failure"}},
    )

    assert result["status"] == "completed"
    assert result["research_notes"] == ["A local finding"]
    assert result["errors"] == ["Wikipedia is unavailable"]
    assert "Warnings" in result["answer"]
    assert result["answer"].count("Wikipedia is unavailable") == 1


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


def test_missing_openai_key_returns_an_explicit_partial_result(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    graph, _ = build_research_graph(
        fake_wikipedia_search,
        fake_document_search,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="A test topic")]},
        config={"configurable": {"thread_id": "missing-openai-key"}},
    )

    assert result["status"] == "partial"
    assert "OPENAI_API_KEY" in result["answer"]
    assert "Web result about A test topic" in result["answer"]


def test_followup_without_openai_reuses_previous_topic_for_pronouns(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    searched_topics = []

    def recording_search(topic: str) -> ToolResult:
        searched_topics.append(topic)
        return fake_wikipedia_search(topic)

    graph, _ = build_research_graph(
        recording_search,
        fake_document_search,
    )
    config = {"configurable": {"thread_id": "offline-follow-up"}}

    graph.invoke(
        {"messages": [HumanMessage(content="baseball")]},
        config=config,
    )
    graph.invoke(
        {"messages": [HumanMessage(content="skin cancer")]},
        config=config,
    )
    follow_up = graph.invoke(
        {"messages": [HumanMessage(content="what are the symptoms for it?")]},
        config=config,
    )

    expected_query = "skin cancer what are the symptoms for it?"
    assert follow_up["search_query"] == expected_query
    assert searched_topics[-1] == expected_query
    assert "used the previous topic as basic follow-up context" in follow_up["answer"]


def test_openai_error_includes_api_response_message():
    error = OpenAIError("Error code: 400")
    setattr(error, "status_code", 400)
    setattr(
        error,
        "body",
        {"error": {"message": "The requested model is not available."}},
    )

    assert _format_openai_error(error) == (
        "HTTP 400: The requested model is not available."
    )


def test_openai_failure_is_shown_once_with_findings_preserved():
    model = Mock(spec=BaseChatModel)
    error = OpenAIError("Error code: 429")
    setattr(error, "status_code", 429)
    setattr(
        error,
        "body",
        {"error": {"message": "No API credits remain."}},
    )
    model.invoke.side_effect = error

    graph, _ = build_research_graph(
        fake_wikipedia_search,
        fake_document_search,
        model,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="A test topic")]},
        config={"configurable": {"thread_id": "openai-failure-once"}},
    )

    assert result["status"] == "partial"
    assert result["answer"].count("No API credits remain.") == 1
    assert "Web result about A test topic" in result["answer"]
    assert result["errors"] == [
        "Could not synthesize the research findings: "
        "HTTP 429: No API credits remain."
    ]
