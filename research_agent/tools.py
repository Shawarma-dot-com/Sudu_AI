"""Research tools used by the LangGraph researcher node."""

import html
import json
import re
from pathlib import Path
from typing import TypedDict
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ResearchSource(TypedDict):
    """A source that can be cited in the final answer."""

    title: str
    url: str
    source_type: str


class ToolResult(TypedDict):
    """Findings and citations returned by a research tool."""

    notes: list[str]
    sources: list[ResearchSource]


class ResearchToolError(Exception):
    """Raised when a research tool cannot complete its request."""


def search_wikipedia(topic: str) -> ToolResult:
    """Search Wikipedia and return result snippets with source URLs."""
    params = urlencode(
        {
            "action": "query",
            "format": "json",
            "list": "search",
            "srlimit": 3,
            "srsearch": topic,
        }
    )
    request = Request(
        f"https://en.wikipedia.org/w/api.php?{params}",
        headers={"User-Agent": "SuduResearchAssistant/0.1 (educational project)"},
    )

    try:
        with urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ResearchToolError(f"Wikipedia search failed: {error}") from error

    query_data = payload.get("query") if isinstance(payload, dict) else None
    results = query_data.get("search") if isinstance(query_data, dict) else None
    if not isinstance(results, list):
        raise ResearchToolError("Wikipedia returned an unexpected response.")

    notes: list[str] = []
    sources: list[ResearchSource] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        title = result.get("title")
        snippet = result.get("snippet")
        if not isinstance(title, str) or not isinstance(snippet, str):
            continue

        # Wikipedia adds HTML tags to snippets sometimes, clean those out first.
        clean_snippet = html.unescape(re.sub(r"<[^>]*>", "", snippet)).strip()
        if clean_snippet:
            notes.append(f"{title}: {clean_snippet}")
        sources.append(
            {
                "title": title,
                "url": "https://en.wikipedia.org/wiki/"
                + title.replace(" ", "_"),
                "source_type": "Wikipedia",
            }
        )

    return {"notes": notes, "sources": sources}


def search_local_documents(
    query: str, documents_dir: Path | None = None
) -> ToolResult:
    """Find the most relevant paragraphs in Markdown files in the local knowledge base."""
    directory = documents_dir or Path(__file__).with_name("knowledge_base")
    query_terms = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower()))
    if not query_terms or not directory.is_dir():
        return {"notes": [], "sources": []}

    matches: list[tuple[int, str, str, Path]] = []
    for document_path in sorted(directory.glob("*.md")):
        try:
            content = document_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise ResearchToolError(
                f"Could not read local document '{document_path.name}': {error}"
            ) from error
        paragraphs = [
            " ".join(line.strip() for line in block.splitlines() if line.strip())
            for block in re.split(r"\n\s*\n", content)
        ]
        for paragraph in paragraphs:
            words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", paragraph.lower()))
            # Just count shared words for now, nothing fancy.
            score = len(query_terms & words)
            if score:
                matches.append((score, paragraph, document_path.stem, document_path))

    matches.sort(key=lambda match: match[0], reverse=True)
    # We only need a few useful snippets in the answer.
    notes = [
        f"{title}: {paragraph[:400]}"
        for _, paragraph, title, _ in matches[:3]
    ]
    source_paths = dict.fromkeys(match[3] for match in matches[:3])
    sources: list[ResearchSource] = [
        {
            "title": path.stem.replace("_", " ").title(),
            "url": path.resolve().as_uri(),
            "source_type": "Local document",
        }
        for path in source_paths
    ]
    return {"notes": notes, "sources": sources}
