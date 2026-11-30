"""Simple command-line demo for the graph skeleton."""

from langchain_core.messages import HumanMessage

from research_agent.graph import build_research_graph


def main() -> None:
    graph, _ = build_research_graph()
    # Reuse this thread id so the chat history sticks around while we run.
    thread_id = "cli-review"
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        question = input("Research topic (or 'quit'): ").strip()
        if question.lower() in {"quit", "exit"}:
            break

        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=config,
        )
        print("\n" + (result.get("answer") or ""))
        if result.get("errors"):
            print("Errors:")
            print("\n".join(f"- {error}" for error in result["errors"]))
        print()


if __name__ == "__main__":
    main()
