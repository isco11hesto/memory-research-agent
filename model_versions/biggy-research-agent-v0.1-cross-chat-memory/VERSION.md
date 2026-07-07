# biggy-research-agent-v0.1-cross-chat-memory

## Purpose

MVP coding research agent that can research GitHub projects and papers, save
source-backed evidence, and reuse distilled project memory across CLI sessions.

## Base Model

```text
qwen-plus
```

The base model is accessed through DashScope's OpenAI-compatible API. This
version snapshots the surrounding agent code, not the model weights.

## Capabilities

- Interactive CLI research agent
- Bounded tool loop with `MAX_TOOL_STEPS`
- GitHub repository search
- GitHub code search
- GitHub issue/PR search
- GitHub file fetch
- arXiv paper search
- SQLite evidence memory
- Markdown wiki project memory
- Cross-session prior-research lookup
- `/new` and `/forget` commands

## Source Snapshot

```text
agent.py
memory.py
research_tools.py
wiki_memory.py
requirements.txt
README.md
.gitignore
```

## Validation

Checked with:

```bash
.venv/bin/python -m py_compile agent.py memory.py research_tools.py wiki_memory.py
```

Also tested cross-session paper memory:

1. Session A researched a PagedAttention paper and wrote SQLite/wiki memory.
2. Session B retrieved the previous paper research without GitHub/arXiv search.

