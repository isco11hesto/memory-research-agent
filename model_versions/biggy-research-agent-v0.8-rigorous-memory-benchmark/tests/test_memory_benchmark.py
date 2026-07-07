from pathlib import Path

from evals.run_memory_benchmark import load_scenarios, run_benchmark


def test_memory_benchmark_harness_runs_and_passes(tmp_path):
    scenarios = load_scenarios(Path("evals/scenarios/memory_benchmark.json"))
    report = run_benchmark(scenarios, tmp_path / "report")

    assert report["summary"]["total_scenarios"] >= 21
    assert report["summary"]["total_questions"] >= 100
    assert 0.2 <= report["summary"]["average_weighted_score"] < 0.95
    assert "dimension_average_scores" in report["summary"]
    assert "category_dimension_average_scores" in report["summary"]
    assert report["summary"]["average_efficiency_score"] < 0.7
    assert report["results"][0]["questions"][0]["sub_scores"]
    assert report["results"][0]["questions"][0]["metrics"]["prompt_tokens_estimate"] > 0
    assert report["summary"]["perfect_score"] is False
    assert report["summary"]["ready_for_feature_testing"] is False
    assert (tmp_path / "report" / "results.json").exists()
    assert (tmp_path / "report" / "summary.md").exists()
