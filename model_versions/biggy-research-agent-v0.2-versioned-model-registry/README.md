# Qwen Coding Research Agent

Command-line research agent for coding questions. It uses Qwen through
DashScope's OpenAI-compatible API, searches GitHub and papers, and stores
source-backed evidence in SQLite before synthesis.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure

The local `.env` file is loaded automatically by `agent.py`.

```bash
QWEN_API_KEY=...
QWEN_MODEL=qwen-plus
```

Optional:

```bash
GITHUB_TOKEN=...
MAX_TOOL_STEPS=20
RESEARCH_MEMORY_DB=research_memory.db
PROJECT_WIKI_DIR=project_memory/wiki
```

`GITHUB_TOKEN` is recommended for GitHub code search rate limits.

## Run

```bash
python agent.py
```

Type `exit` or `quit` to stop.

CLI commands:

```text
/new      Start a fresh chat. Old messages are no longer sent to Qwen.
/forget   Delete saved SQLite evidence and wiki memory, then start fresh.
/help     Show commands.
```

## What It Does

For each question, the agent starts a research run and can:

- search GitHub repositories
- search GitHub code
- fetch GitHub file line ranges
- search GitHub issues and pull requests
- search papers through the current arXiv adapter
- save evidence with support, contradiction, or unclear stance
- list saved evidence before final synthesis
- search, read, and update cross-chat Markdown wiki memory

The local SQLite database is `research_memory.db`.
The distilled project wiki is stored under `project_memory/wiki/`.

`/new` resets the in-memory chat transcript only. The next question can still
retrieve relevant cross-chat wiki memory. Use `/forget` when you also want to
delete saved evidence and wiki memory.

## Memory Model

The agent uses two durable memory layers:

- SQLite evidence memory: raw source-backed notes, claims, stances, confidence,
  and citations.
- Markdown wiki memory: compact project-level summaries, current beliefs,
  contradictions, and open questions for future chats.

SQLite remains the source of truth for cited evidence. Wiki pages are distilled
context that the agent can read at the start of later research turns.

## Model Versions

Agent implementation versions are stored under `model_versions/`.

Current saved version:

```text
biggy-research-agent-v0.1-cross-chat-memory
biggy-research-agent-v0.2-versioned-model-registry
```

For this project, a "model version" means the named agent build: prompt, tools,
memory system, and CLI behavior around the Qwen base model. It does not copy or
modify Qwen's model weights.

Save a future version with:

```bash
python save_model_version.py <feature-name> --version <number> --notes "<what changed>"
```

## MCP Note

The tool layer is intentionally adapter-shaped. `research_tools.py` currently
uses public GitHub/arXiv HTTP APIs so the agent works as a standalone script.
If you add GitHub MCP or Scholar MCP clients to the Python runtime, replace the
corresponding adapter functions without changing the Qwen tool schemas.
