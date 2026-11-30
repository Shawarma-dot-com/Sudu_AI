"""Simple command-line demo for the graph skeleton."""

from research_agent.graph import build_research_graph


def main() -> None:
    graph, _ = build_research_graph()
    thread_id = "cli-review"
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        topic = input("Research topic (or 'quit'): ").strip()
        if topic.lower() in {"quit", "exit"}:
            break

        result = graph.invoke({"topic": topic}, config=config)
        print("\n" + (result.get("answer") or ""))
        if result.get("errors"):
            print("Errors:")
            print("\n".join(f"- {error}" for error in result["errors"]))
        print()


if __name__ == "__main__":
    main()
