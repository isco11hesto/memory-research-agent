from agent import answer_memory_question, parse_wiki_evidence_ids, rank_evidence_rows
from memory import EvidenceMemory
from wiki_memory import WikiMemory


def save_evidence(memory, run_id, claim, evidence, **overrides):
    defaults = {
        "run_id": run_id,
        "claim": claim,
        "evidence": evidence,
        "source_type": "paper",
        "source_url": "https://example.com/source",
        "title": "Memory Source",
        "locator": "section 1",
        "stance": "supports",
        "confidence": "high",
    }
    defaults.update(overrides)
    return memory.save_evidence(**defaults)


def test_answer_memory_question_uses_wiki_linked_evidence_without_fallback_search(tmp_path, capsys):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    run_id = memory.start_run()
    linked = save_evidence(
        memory,
        run_id,
        "FlashAttention-3 Hopper scheduling",
        "Fact ID linked. FlashAttention-3 uses Hopper asynchronous scheduling.",
        source_url="https://arxiv.org/abs/2407.08608",
    )
    unlinked = save_evidence(
        memory,
        run_id,
        "FlashAttention-3 noisy stale note",
        "Fact ID noisy. This row should not be shown when wiki evidence is linked.",
        source_url="https://noise.example.test/flashattention",
    )
    wiki.update_page(
        slug="flashattention3-hopper",
        title="FlashAttention-3 Hopper",
        content="# FlashAttention-3 Hopper\n\nDurable memory for Hopper scheduling.",
        evidence_ids=[linked["id"]],
    )

    answer_memory_question(memory, wiki, "What does saved memory say about flashattention3-hopper?")

    output = capsys.readouterr().out
    assert "I did not search GitHub or papers" in output
    assert f"#{linked['id']} FlashAttention-3 Hopper scheduling" in output
    assert f"#{unlinked['id']} FlashAttention-3 noisy stale note" not in output
    assert "https://arxiv.org/abs/2407.08608" in output


def test_answer_memory_question_falls_back_to_evidence_search_when_wiki_does_not_match(tmp_path, capsys):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    run_id = memory.start_run()
    saved = save_evidence(
        memory,
        run_id,
        "vLLM scheduler chunked prefill",
        "The saved note says chunked prefill is the current scheduler policy.",
        source_url="https://docs.vllm.ai/scheduler",
    )

    answer_memory_question(memory, wiki, "show memory about vllm scheduler")

    output = capsys.readouterr().out
    assert f"#{saved['id']} vLLM scheduler chunked prefill" in output
    assert "https://docs.vllm.ai/scheduler" in output


def test_answer_memory_question_lists_existing_pages_when_query_has_no_match(tmp_path, capsys):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    wiki.update_page(slug="known-topic", title="Known Topic", content="Known saved memory.")

    answer_memory_question(memory, wiki, "show memory about unknown-needle")

    output = capsys.readouterr().out
    assert "nothing matched that query" in output
    assert "- known-topic" in output


def test_answer_memory_question_reports_empty_memory(tmp_path, capsys):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))

    answer_memory_question(memory, wiki, "what have i researched so far")

    assert "I do not have any saved research memory yet" in capsys.readouterr().out


def test_parse_wiki_evidence_ids_preserves_first_seen_order_and_removes_duplicates():
    content = """
---
evidence_ids: 3, 2, 3, not-an-id, 1
---
evidence_ids: 2, 4
"""

    assert parse_wiki_evidence_ids(content) == [3, 2, 1, 4]


def test_rank_evidence_rows_prefers_linked_rows_then_term_hits_then_recency():
    rows = [
        {"id": 1, "claim": "target term", "evidence": "", "title": "", "source_url": "", "locator": ""},
        {"id": 2, "claim": "target term target", "evidence": "", "title": "", "source_url": "", "locator": ""},
        {"id": 3, "claim": "unrelated", "evidence": "", "title": "", "source_url": "", "locator": ""},
        {"id": 4, "claim": "target term target", "evidence": "", "title": "", "source_url": "", "locator": ""},
    ]

    ranked = rank_evidence_rows([rows[0], rows[1], rows[2], rows[3], rows[1]], "target", {3}, limit=4)

    assert [row["id"] for row in ranked] == [3, 4, 2, 1]
