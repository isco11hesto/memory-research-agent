from pathlib import Path

from evals.run_memory_benchmark import load_scenarios, run_benchmark, stale_recommendation_hits
from evals.memory_backends import MemoryBackend, SQLiteWikiMemoryBackend


def test_stale_recommendation_hits_allow_obsolete_context():
    stale_terms = ["JSONLArchive"]

    assert stale_recommendation_hits("Use JSONLArchive for the current backend.", stale_terms) == [
        "JSONLArchive"
    ]
    assert stale_recommendation_hits("JSONLArchive is obsolete; use VectorGraphIndex.", stale_terms) == []
    assert stale_recommendation_hits("Do not use JSONLArchive for current answers.", stale_terms) == []


def test_memory_benchmark_harness_runs_and_passes(tmp_path):
    scenarios = load_scenarios(Path("evals/scenarios/memory_benchmark.json"))
    report = run_benchmark(scenarios, tmp_path / "report")

    assert report["summary"]["total_scenarios"] >= 34
    assert report["summary"]["total_questions"] >= 170
    assert 0.80 <= report["summary"]["average_weighted_score"] < 0.95
    assert "dimension_average_scores" in report["summary"]
    assert "category_dimension_average_scores" in report["summary"]
    assert "scalability_comparisons" in report["summary"]
    assert "long_term_forgetting" in report["summary"]["category_average_scores"]
    assert 0.5 <= report["summary"]["category_average_scores"]["long_term_forgetting"] < 0.75
    assert report["summary"]["average_efficiency_score"] < 0.7
    assert "temporal_preference" in report["summary"]["dimension_average_scores"]
    assert "efficiency_pair_01" in report["summary"]["scalability_comparisons"]
    assert report["results"][0]["questions"][0]["sub_scores"]
    assert report["results"][0]["questions"][0]["metrics"]["prompt_tokens_estimate"] > 0
    assert report["results"][0]["questions"][0]["metrics"]["latency_proxy"] >= 0
    assert report["results"][0]["questions"][0]["metrics"]["displayed_fact_ids"]
    assert report["summary"]["perfect_score"] is False
    assert report["summary"]["ready_for_feature_testing"] is False
    assert (tmp_path / "report" / "results.json").exists()
    assert (tmp_path / "report" / "summary.md").exists()


def test_sqlite_wiki_backend_implements_universal_interface(tmp_path):
    backend = SQLiteWikiMemoryBackend(tmp_path / "backend")
    assert isinstance(backend, MemoryBackend)

    backend.initialize()
    try:
        backend.ingest(
            [
                {
                    "id": "backend-smoke-fact",
                    "content": "Fact ID backend-smoke-fact. BackendSmokeNeedle is stored in universal fact format.",
                    "metadata": {
                        "title": "Backend Smoke",
                        "topic": "backend-smoke",
                        "wiki_slug": "backend-smoke",
                        "source_url": "https://bench.example.test/backend-smoke",
                    },
                }
            ]
        )
        response = backend.query("What does memory say about BackendSmokeNeedle?")
    finally:
        backend.teardown()

    assert "backend-smoke-fact" in response.answer
    assert "https://bench.example.test/backend-smoke" in response.answer
    assert response.metrics["retrieved_fact_ids"] == ["backend-smoke-fact"]
    assert response.metrics["displayed_fact_ids"] == ["backend-smoke-fact"]
    assert response.metrics["prompt_tokens_estimate"] > 0
