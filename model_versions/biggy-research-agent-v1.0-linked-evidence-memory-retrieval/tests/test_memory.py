from memory import EvidenceMemory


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
