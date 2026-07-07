# Model Index

## biggy-research-agent-v0.1-cross-chat-memory

Current MVP coding research agent.

Implements:

- Qwen/OpenAI-compatible CLI agent loop
- GitHub repository/code/issue search adapters
- arXiv paper search adapter
- SQLite evidence memory for source-backed claims
- Markdown wiki memory for cross-chat project knowledge
- `/new` chat reset
- `/forget` saved-memory reset
- local memory lookup for prior-research questions

Validation:

```bash
.venv/bin/python -m py_compile agent.py memory.py research_tools.py wiki_memory.py
```

## biggy-research-agent-v0.2-versioned-model-registry

Adds the model-version registry workflow.

Implements:

- `model_versions/` directory convention
- `MODEL_INDEX.md`
- per-version `VERSION.md`
- `save_model_version.py` helper
- naming convention for future iterative improvements

Validation:

```bash
.venv/bin/python save_model_version.py versioned-model-registry --version 0.2 --notes 'Adds named model-version snapshots and helper workflow for iterative agent improvements.'
```

## biggy-research-agent-v0.3-session-end-memory-curator

Implements option B: session-end wiki curation.

Implements:

- Research agent can save raw SQLite evidence during the session
- Research agent cannot write wiki memory directly
- Dedicated memory curator writes wiki memory on `/new`
- `/curate` checkpoints wiki memory without clearing chat
- `/new fast` clears chat without curation
- Curator tool set excludes GitHub/arXiv search tools

Validation:

```bash
.venv/bin/python -m py_compile agent.py memory.py research_tools.py wiki_memory.py save_model_version.py
```

End-to-end smoke test:

1. Research PagedAttention paper evidence.
2. Ask a follow-up focusing on KV cache fragmentation.
3. Use `/new` to trigger curator.
4. Ask for previous PagedAttention research in the new chat.
5. Agent answers from wiki/evidence memory without GitHub/arXiv search.

## biggy-research-agent-v0.4-unit-test-foundation

Adds the first deterministic pytest suite.

Implements:

- `requirements-dev.txt`
- unit tests for SQLite evidence memory
- unit tests for Markdown wiki memory
- unit tests for research/curator tool permissions
- unit tests for memory-query routing
- unit tests for session helper behavior

Validation:

```bash
.venv/bin/python -m pytest -q
```

Current result:

```text
13 passed
```

## biggy-research-agent-v0.5-memory-benchmark-foundation

Adds the first offline memory benchmark harness.

Implements:

- controlled synthetic memory scenarios
- hard-check scoring for expected terms, sources, forbidden terms, and abstention
- benchmark report generation under `evals/reports/`
- pytest coverage for benchmark execution
- retrieval precision fix for weak wiki/evidence matches

Validation:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python evals/run_memory_benchmark.py --report-dir evals/reports/latest-memory
```

Initial result before hardening:

```text
14 passed
ready_for_feature_testing: true
4/4 scenarios passed
4/4 questions passed
average_score: 1.0
```

Hardened result:

```text
9 scenarios
9 questions
average_score: 0.836
passed_questions: 6/9
ready_for_feature_testing: false
```

## biggy-research-agent-v0.6-hardened-memory-benchmark

Replaces the too-easy first memory benchmark with a harder benchmark that leaves
headroom for evaluating new memory features.

Implements:

- 9 benchmark scenarios across key memory failure modes
- category-level score reporting
- `perfect_score` indicator
- stricter `ready_for_feature_testing` threshold
- calibrated pytest expectation that the benchmark is non-perfect

Current result:

```text
9 scenarios
9 questions
average_score: 0.836
passed_questions: 6/9
ready_for_feature_testing: false
weak categories: contradiction, temporal preference, grounding, user focus
```

## biggy-research-agent-v0.7-expanded-memory-benchmark

Expands the benchmark from one question per scenario to three questions per
scenario.

Implements:

- 27 total benchmark questions
- more abstention checks
- per-scenario source recall questions
- contrast and comparison questions
- user-focus and temporal follow-up questions
- stronger multi-hop and contradiction checks

Current result:

```text
9 scenarios
27 questions
average_score: 0.7611
passed_questions: 14/27
passed_scenarios: 1/9
ready_for_feature_testing: false
weak categories: user_focus, contradiction, multi_hop, temporal, knowledge_update
```
