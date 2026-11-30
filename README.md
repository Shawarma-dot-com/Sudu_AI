# Research Assistant Agent

A small LangGraph CLI that searches Wikipedia and a local Markdown knowledge
base, then uses OpenAI to synthesize a sourced answer. Follow-up questions in the
same CLI run can use earlier messages to form a more specific search query.

See [WRITEUP.md](WRITEUP.md) for the architecture diagram, design choices,
trade-offs, and next improvements. The UML sequence diagram is available as
[SVG](uml_sequence.svg), with editable [PlantUML source](uml_sequence.puml).

## Setup

Use Python 3.13, then install the project dependencies:

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

When the CLI starts, it asks whether to use an OpenAI API key. You can enter a
key at the hidden prompt, or decline and use retrieval-only demo mode. A key
already set in `OPENAI_API_KEY` can be used without re-entering it. Keys entered
at the prompt are only kept in process memory; don't commit or share them.

```powershell
python cli.py
```

The default model is `gpt-4o-mini`. To use another compatible OpenAI model, set
`OPENAI_MODEL` before running the app.

Without an API key the app can still gather research and show its findings, but
it won't generate an AI summary. It uses a simple previous-topic heuristic for
follow-ups with references such as "it"; more nuanced follow-up rewriting
requires the LLM. Conversation history is kept in memory for the current run
and is cleared when the CLI exits.

## Tests

```powershell
python -m pytest -q
```

Tests use fake chat model responses, so they do not call the OpenAI API.
