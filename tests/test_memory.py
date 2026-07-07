from memory import EvidenceMemory


def save_test_evidence(memory, run_id, claim, **overrides):
    defaults = {
        "run_id": run_id,
        "claim": claim,
        "evidence": f"Evidence for {claim}",
        "source_type": "paper",
        "source_url": "https://example.com/source",
        "title": "Test Source",
        "locator": "section 1",
        "stance": "supports",
        "confidence": "medium",
    }
    defaults.update(overrides)
    return memory.save_evidence(**defaults)


def test_save_list_search_summarize_and_clear_evidence():
    memory = EvidenceMemory(":memory:")
    run_a = memory.start_run()
    run_b = memory.start_run()

    first = memory.save_evidence(
        run_id=run_a,
        claim="PagedAttention reduces KV cache fragmentation",
        evidence="The paper describes paging KV cache blocks.",
        source_type="paper",
        source_url="https://example.com/paper",
        title="PagedAttention Paper",
        locator="abstract",
        stance="supports",
        confidence="high",
    )
    memory.save_evidence(
        run_id=run_a,
        claim="PagedAttention always improves latency",
        evidence="The benchmark is workload dependent.",
        source_type="paper",
        source_url="https://example.com/paper",
        title="PagedAttention Paper",
        locator="section 5",
        stance="unclear",
        confidence="medium",
    )
    memory.save_evidence(
        run_id=run_b,
        claim="Unrelated claim",
        evidence="Different run",
        source_type="other",
        stance="contradicts",
        confidence="low",
    )

    assert first["id"] == 1
    run_a_rows = memory.list_evidence(run_id=run_a, limit=10)
    assert len(run_a_rows) == 2
    assert {row["run_id"] for row in run_a_rows} == {run_a}

    search_rows = memory.search_evidence(query="KV cache", limit=10)
    assert any("KV cache" in row["claim"] for row in search_rows)

    by_id_rows = memory.get_evidence_by_ids([first["id"], 999], limit=10)
    assert [row["id"] for row in by_id_rows] == [first["id"]]
    assert by_id_rows[0]["source_url"] == "https://example.com/paper"

    claims = memory.summarize_claims(run_id=run_a)
    by_claim = {row["claim"]: row for row in claims}
    assert by_claim["PagedAttention reduces KV cache fragmentation"]["supports"] == 1
    assert by_claim["PagedAttention always improves latency"]["unclear"] == 1

    assert memory.clear() == 3
    assert memory.list_evidence(limit=10) == []


def test_list_evidence_orders_newest_first_filters_claims_and_clamps_limit():
    memory = EvidenceMemory(":memory:")
    run_id = memory.start_run()

    for index in range(105):
        prefix = "Target" if index % 10 == 0 else "Noise"
        save_test_evidence(memory, run_id, f"{prefix} claim {index:03d}")

    assert [row["claim"] for row in memory.list_evidence(limit=0)] == ["Noise claim 104"]
    assert len(memory.list_evidence(limit=500)) == 100

    target_rows = memory.list_evidence(claim_query="Target", limit=20)
    assert [row["claim"] for row in target_rows[:3]] == [
        "Target claim 100",
        "Target claim 090",
        "Target claim 080",
    ]
    assert all("Target" in row["claim"] for row in target_rows)


def test_search_evidence_ignores_short_terms_and_searches_source_fields():
    memory = EvidenceMemory(":memory:")
    run_id = memory.start_run()
    save_test_evidence(
        memory,
        run_id,
        "Unrelated claim",
        evidence="The body does not include the lookup phrase.",
        title="FlashAttention Kernel Notes",
        locator="appendix b",
    )

    assert memory.search_evidence(query="kv") == []

    rows = memory.search_evidence(query="kernel appendix", limit=10)
    assert [row["claim"] for row in rows] == ["Unrelated claim"]


def test_get_evidence_by_ids_deduplicates_preserves_requested_order_and_ignores_invalid_ids():
    memory = EvidenceMemory(":memory:")
    run_id = memory.start_run()
    first = save_test_evidence(memory, run_id, "First claim")
    second = save_test_evidence(memory, run_id, "Second claim")
    third = save_test_evidence(memory, run_id, "Third claim")

    assert memory.get_evidence_by_ids(["bad-id", None]) == []

    rows = memory.get_evidence_by_ids(
        [third["id"], "bad-id", first["id"], third["id"], None, second["id"]],
        limit=2,
    )

    assert [row["id"] for row in rows] == [third["id"], first["id"]]


def test_file_backed_memory_persists_saved_evidence(tmp_path):
    db_path = tmp_path / "memory.db"
    first_memory = EvidenceMemory(str(db_path))
    run_id = first_memory.start_run()
    saved = save_test_evidence(first_memory, run_id, "Persistent claim")
    first_memory.conn.close()

    second_memory = EvidenceMemory(str(db_path))
    rows = second_memory.list_evidence(limit=10)

    assert [row["id"] for row in rows] == [saved["id"]]
    assert rows[0]["claim"] == "Persistent claim"
