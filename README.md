# Research Assistant Agent

A small LangGraph CLI that searches Wikipedia and a local Markdown knowledge
base, then uses OpenAI to synthesize a sourced answer. Follow-up questions in the
same CLI run can use earlier messages to form a more specific search query.

## Setup

Use Python 3.13, then install the project dependencies:

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set your OpenAI API key in the shell before starting the CLI. Do not commit the
key to the repository.

```powershell
$env:OPENAI_API_KEY = "your-api-key"
python cli.py
```

The default model is `gpt-4o-mini`. To use another compatible OpenAI model, set
`OPENAI_MODEL` before running the app.

If `OPENAI_API_KEY` is not set, the app can still gather research, but it will
report that AI synthesis is unavailable. Conversation history is kept in memory
for the current run and is cleared when the CLI exits.

## Tests

```powershell
python -m pytest -q
```

Tests use fake chat model responses, so they do not call the OpenAI API.
