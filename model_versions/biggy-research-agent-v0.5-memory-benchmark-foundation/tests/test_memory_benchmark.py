from pathlib import Path

from evals.run_memory_benchmark import load_scenarios, run_benchmark


def test_memory_benchmark_harness_runs_and_passes(tmp_path):
    scenarios = load_scenarios(Path("evals/scenarios/memory_benchmark.json"))
    report = run_benchmark(scenarios, tmp_path / "report")

    assert report["summary"]["total_scenarios"] == 4
    assert report["summary"]["total_questions"] == 4
    assert report["summary"]["ready_for_feature_testing"] is True
    assert (tmp_path / "report" / "results.json").exists()
    assert (tmp_path / "report" / "summary.md").exists()
