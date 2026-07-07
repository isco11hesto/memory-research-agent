# biggy-research-agent-v1.0-linked-evidence-memory-retrieval

## Notes

Fixes memory lookup by expanding wiki evidence_ids into exact SQLite evidence rows, ranking linked evidence before search fallback, printing evidence snippets, recording displayed fact IDs, and tightening hallucination phrase matching.

## Metadata

- saved_at: 1783446255
- git_commit: 77e4727
- base_model: qwen-plus

## Source Snapshot

- `agent.py`
- `memory.py`
- `research_tools.py`
- `wiki_memory.py`
- `requirements.txt`
- `requirements-dev.txt`
- `pytest.ini`
- `README.md`
- `.gitignore`
- `save_model_version.py`
- `tests/`
- `evals/`
