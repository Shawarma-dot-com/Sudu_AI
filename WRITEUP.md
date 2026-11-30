# Research Assistant Agent - Architecture and Design

## Architecture

The application is a Python command-line research assistant built with
LangGraph. Each conversation turn moves through a planner, a researcher, and a
responder. The graph uses a conditional edge to skip research when the user
submits an empty topic.

![Research assistant LangGraph architecture](architecture.svg)

Solid arrows show the graph flow. The researcher calls Wikipedia and local
document search as functions inside its node, in sequence. Dashed arrows show
shared state and optional model calls; they are not extra graph nodes.

A UML sequence view of a conversation turn is available in
[uml_sequence.svg](uml_sequence.svg), with its editable
[PlantUML source](uml_sequence.puml).

The planner reads the latest user message and creates a short research plan. If
an OpenAI model is configured, it can also rewrite a follow-up question into a
standalone search query using recent conversation messages. The researcher
calls the Wikipedia API and searches paragraphs in the local Markdown
knowledge base. It gathers notes and source links, removing duplicate URLs.
The responder formats the evidence and sources, and uses OpenAI to synthesize
an answer when a model is available.

LangGraph's `MemorySaver` checkpointer and the message reducer keep turns
together under the same thread while the CLI process is running. This memory is
temporary: restarting the CLI starts a new conversation.

## Design decisions and trade-offs

- **Three small graph nodes:** Planner, researcher, and responder make the
  workflow easy to follow and provide clear places to extend. Planning is
  currently a fixed checklist rather than a model-generated multi-step plan.
- **Two simple tools:** Wikipedia provides web search snippets, while local
  Markdown retrieval makes the agent usable with bundled or user-provided
  notes. Local matching uses word overlap, so it is lightweight and
  understandable, but less accurate than semantic or vector search.
- **Continue when a tool fails:** Each tool failure is recorded while the
  researcher keeps any results returned by the other tool. This makes partial
  results possible, though the answer may be incomplete.
- **Optional OpenAI integration:** The API key is requested privately by the
  CLI and is not stored in the repository. Without a key, the app still
  retrieves findings and clearly labels the result as retrieval-only; it does
  not pretend that an LLM generated a summary. A simple previous-topic
  heuristic helps with obvious follow-ups such as "what are its symptoms";
  more nuanced query rewriting and AI synthesis require a working OpenAI
  account.
- **In-memory checkpointing:** `MemorySaver` keeps the first version simple and
  avoids a database setup. The trade-off is that conversation state is lost
  when the process exits.

## What I would improve with more time

I would add a persistent SQLite checkpointer, so a conversation could resume
after restarting the CLI. I would also replace keyword-overlap retrieval with
stronger ranking, add another source provider, and improve citation validation
so generated claims can be checked against the retrieved material. A small web
interface and clearer structured logging would make the demo easier to use and
debug. Finally, I would validate the OpenAI path with a funded test account and
add tests for rate limits, invalid model configuration, and network failures.

## Challenge faced

One challenge was keeping the current research topic available to later graph
nodes when user input arrived as conversation messages. The planner could read
the latest message, but the researcher needed the selected topic in the shared
state. I fixed this by having the planner write the topic back into the graph
state and added a multi-turn test that checks both the retained messages and
the topic used on the next turn.

The OpenAI integration is implemented, but a live synthesized answer has not
yet been verified: the test account returned an HTTP 429 indicating it had no
API credits. The application now surfaces that API explanation and still
returns the research findings and citations it was able to collect.
