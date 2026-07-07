# Qwen Coding Research Agent

Command-line research agent for coding questions. It uses Qwen through
DashScope's OpenAI-compatible API, searches GitHub and papers, and stores
source-backed evidence in SQLite before synthesis.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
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
MAX_CURATOR_STEPS=6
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
/new       Curate this session into wiki memory, then start a fresh chat.
/new fast  Start a fresh chat without curating this session.
/curate    Curate this session into wiki memory without clearing chat.
/forget    Delete saved SQLite evidence and wiki memory, then start fresh.
/help      Show commands.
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
- search and read cross-chat Markdown wiki memory

The local SQLite database is `research_memory.db`.
The distilled project wiki is stored under `project_memory/wiki/`.

During a research session, papers, repos, tool outputs, and user clarification
stay in the active chat context. The research agent saves raw source-backed
evidence to SQLite, but it does not write the wiki directly.

`/new` first runs a dedicated memory-curator pass over the completed session,
updates the wiki if the session contains durable knowledge, then resets the
in-memory chat transcript. Use `/new fast` to skip curation. Use `/forget` when
you also want to delete saved evidence and wiki memory.

## Memory Model

The agent uses two durable memory layers:

- SQLite evidence memory: raw source-backed notes, claims, stances, confidence,
  and citations.
- Markdown wiki memory: compact project-level summaries, current beliefs,
  contradictions, and open questions for future chats.

SQLite remains the source of truth for cited evidence. Wiki pages are distilled
context that the agent can read at the start of later research turns. Wiki pages
are written by the session-end memory curator, not by the active research agent.

## Model Versions

Agent implementation versions are stored under `model_versions/`.

Current saved version:

```text
biggy-research-agent-v0.1-cross-chat-memory
biggy-research-agent-v0.2-versioned-model-registry
biggy-research-agent-v0.3-session-end-memory-curator
```

For this project, a "model version" means the named agent build: prompt, tools,
memory system, and CLI behavior around the Qwen base model. It does not copy or
modify Qwen's model weights.

Save a future version with:

```bash
python save_model_version.py <feature-name> --version <number> --notes "<what changed>"
```

## Tests

Run the offline unit suite:

```bash
pytest -q
```

These tests do not call Qwen, GitHub, or arXiv. They cover deterministic memory
storage, wiki storage, memory-query routing, session helper behavior, and tool
permission separation between the research agent and memory curator.
Pytest is configured to collect only the top-level `tests/` directory so copied
tests inside `model_versions/` do not run during normal development.

Run the offline memory benchmark:

```bash
python evals/run_memory_benchmark.py
```

The benchmark uses controlled synthetic memory scenarios and does not call Qwen,
GitHub, or arXiv. It writes:

```text
evals/reports/latest-memory/results.json
evals/reports/latest-memory/summary.md
```

Benchmark reports are ignored by git by default.

The `ready_for_feature_testing` flag is true only when every benchmark question
passes and the average score is at least `0.85`. The benchmark is intentionally
not expected to score perfectly: it should expose weaknesses so new memory
features have a meaningful target. The current benchmark has 34 scenarios and
172 questions, including a supplemental long-term stress suite loaded from
`evals/scenarios/memory_benchmark_long_term_stress.json`.

Current benchmark categories:

```text
knowledge update
project recall
abstention
similar-name interference
user focus
contradiction tracking
temporal/latest preference
multi-hop synthesis
source grounding
long-term forgetting
long-term user preference forgetting
long-term project identity
long-term method supersession
long-term protocol rotation
long-term topic interference
```

Current baseline:

```text
average_score: 0.8418
passed_questions: 136/172
passed_scenarios: 22/34
ready_for_feature_testing: false
```

## MCP Note

The tool layer is intentionally adapter-shaped. `research_tools.py` currently
uses public GitHub/arXiv HTTP APIs so the agent works as a standalone script.
If you add GitHub MCP or Scholar MCP clients to the Python runtime, replace the
corresponding adapter functions without changing the Qwen tool schemas.
