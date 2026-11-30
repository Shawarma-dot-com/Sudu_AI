from research_agent.graph import build_research_graph


def test_valid_topic_runs_all_nodes():
    graph, _ = build_research_graph()
    result = graph.invoke(
        {"topic": "Impact of retrieval-augmented generation"},
        config={"configurable": {"thread_id": "valid-topic"}},
    )

    assert result["status"] == "completed"
    assert len(result["plan"]) == 3
    assert result["research_notes"]
    assert "Impact of retrieval-augmented generation" in result["answer"]


def test_missing_topic_routes_to_error_response():
    graph, _ = build_research_graph()
    result = graph.invoke(
        {"topic": ""},
        config={"configurable": {"thread_id": "missing-topic"}},
    )

    assert result["status"] == "failed"
    assert result["errors"] == ["A research topic is required."]


def test_thread_state_is_persistent():
    graph, _ = build_research_graph()
    config = {"configurable": {"thread_id": "persisted-thread"}}

    first = graph.invoke({"topic": "First topic"}, config=config)
    second = graph.invoke({"topic": "Second topic"}, config=config)

    assert "First topic" not in second["answer"]
    assert "Second topic" in second["answer"]
    assert first["topic"] == "First topic"
