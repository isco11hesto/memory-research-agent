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

## biggy-research-agent-v0.8-rigorous-memory-benchmark

Adds the rigorous deterministic memory benchmark for comparing future long-term
memory changes.

Implements:

- instrumented benchmark memory lookup metrics
- `evidence_rows_fetched`, `wiki_pages_read`, and prompt-token estimates
- weighted sub-scores for content, precision, recall, source attribution,
  hallucination, confidence, conciseness, and efficiency
- 21 scenarios and 105 questions across seven memory failure categories
- per-category, per-dimension, and readiness-gate reporting

Validation:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python evals/run_memory_benchmark.py
```

Current result:

```text
21 scenarios
105 questions
average_weighted_score: 0.6763
average_efficiency_score: 0.4716
passed_questions: 44/105
ready_for_feature_testing: false
```

## biggy-research-agent-v0.9-universal-memory-benchmark

Refactors the memory benchmark into a backend-agnostic, scalable evaluation
harness.

Implements:

- `MemoryBackend` abstract interface
- `AnswerWithMetrics` result object
- `SQLiteWikiMemoryBackend` adapter for the current SQLite evidence and
  Markdown wiki memory system
- schema v3 scenario format using universal `facts`
- deterministic `noise_facts_generator` support for large synthetic memory
- `simulated_time_steps` for lifelong ingestion/query/update scenarios
- temporal preference scoring
- scalability comparison reporting for small vs massive memory runs
- large-memory degradation scenarios including 10k generated noise facts

Validation:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python evals/run_memory_benchmark.py
```

Current result:

```text
28 scenarios
142 questions
average_weighted_score: 0.6787
average_efficiency_score: 0.5618
average_latency_proxy: 9.4458
passed_questions: 105/142
ready_for_feature_testing: false
small-vs-massive weighted_score_drop: 0.3935
```

## biggy-research-agent-v1.0-linked-evidence-memory-retrieval

Fixes the memory retrieval regression exposed by comparing v0.1 against the
universal benchmark.

Implements:

- direct SQLite lookup by wiki `evidence_ids`
- memory answers that expand matching wiki pages into exact linked evidence rows
- linked evidence ranking before free-text search fallback
- evidence snippets in local memory answers
- benchmark metrics for both retrieved and displayed fact IDs
- stricter hallucination phrase matching that avoids slug/negation false positives

Validation:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python evals/run_memory_benchmark.py
```

Current result:

```text
28 scenarios
142 questions
average_weighted_score: 0.8619
average_efficiency_score: 0.6545
average_latency_proxy: 7.9951
passed_questions: 136/142
ready_for_feature_testing: false
```

Comparison against v0.1 on the same updated benchmark:

```text
v0.1 average_weighted_score: 0.6937
v0.1 passed_questions: 109/142
v1.0 average_weighted_score: 0.8619
v1.0 passed_questions: 136/142
```
