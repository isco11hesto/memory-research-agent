from pathlib import Path

from evals.run_memory_benchmark import load_scenarios, run_benchmark


def test_memory_benchmark_harness_runs_and_passes(tmp_path):
    scenarios = load_scenarios(Path("evals/scenarios/memory_benchmark.json"))
    report = run_benchmark(scenarios, tmp_path / "report")

    assert report["summary"]["total_scenarios"] >= 9
    assert report["summary"]["total_questions"] >= 27
    assert report["summary"]["average_score"] >= 0.7
    assert report["summary"]["perfect_score"] is False
    assert report["summary"]["ready_for_feature_testing"] is False
    assert (tmp_path / "report" / "results.json").exists()
    assert (tmp_path / "report" / "summary.md").exists()
