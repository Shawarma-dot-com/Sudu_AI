"""Command-line demo for the research assistant."""

import getpass
import os

from langchain_core.messages import HumanMessage

from research_agent.graph import build_research_graph


def configure_openai_api() -> bool:
    """Ask whether to use OpenAI, reading a new key without echoing it."""
    existing_key = os.getenv("OPENAI_API_KEY", "").strip()
    if existing_key:
        use_existing = input("OpenAI key found. Use it? [Y/n]: ").strip().lower()
        if use_existing not in {"n", "no"}:
            return True
        os.environ.pop("OPENAI_API_KEY", None)
    else:
        has_key = input("Do you have an OpenAI API key? [y/N]: ").strip().lower()
        if has_key in {"y", "yes"}:
            api_key = getpass.getpass("Paste your key (input is hidden): ").strip()
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
                return True

    print("Starting retrieval-only demo mode (no AI-generated summary).")
    return False


def main() -> None:
    use_openai = configure_openai_api()
    graph, _ = build_research_graph()
    if use_openai:
        print("OpenAI mode is on. Your key is only used for this run.")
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
