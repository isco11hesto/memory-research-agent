import argparse
import json
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.memory_backends import MemoryBackend, backend_factory


DEFAULT_WEIGHTS = {
    "content_score": 0.20,
    "precision": 0.12,
    "recall": 0.14,
    "source_attribution": 0.12,
    "hallucination_penalty": 0.10,
    "confidence_score": 0.05,
    "conciseness": 0.05,
    "efficiency_score": 0.12,
    "temporal_preference": 0.10,
}

DEFAULT_MAX_ANSWER_LENGTH = 2200
DEFAULT_MAX_ALLOWED_OPS = 18
HEDGING_WORDS = (
    "ambiguous",
    "conflict",
    "conflicting",
    "contradict",
    "contradiction",
    "depends",
    "mixed",
    "not enough",
    "uncertain",
    "unclear",
)


def load_scenarios(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as scenario_file:
        data = json.load(scenario_file)

    scenarios = list(data["scenarios"])
    for include_file in data.get("include_files", []):
        scenarios.extend(load_scenarios(path.parent / include_file))
    return scenarios


def average(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def contains(text: str, needle: str) -> bool:
    return needle.lower() in text


def phrase_hits(text: str, phrases: list[str]) -> list[str]:
    hits = []
    for phrase in phrases:
        clean = phrase.strip().lower()
        if not clean:
            continue
        pattern = rf"(?<![a-z0-9_-]){re.escape(clean)}(?![a-z0-9_-])"
        for match in re.finditer(pattern, text):
            prefix = text[max(0, match.start() - 18) : match.start()]
            if re.search(r"(not|avoid|avoids|without|instead of)\s+$", prefix):
                continue
            hits.append(phrase)
            break
    return hits


def stale_recommendation_hits(text: str, phrases: list[str]) -> list[str]:
    """Find stale terms that are surfaced without a nearby obsolete/not-current cue."""
    text = text.lower()
    hits = []
    stale_cues = (
        "avoid",
        "deprecated",
        "do not",
        "don't",
        "forget",
        "former",
        "instead of",
        "must not",
        "no longer",
        "not current",
        "not the current",
        "not use",
        "obsolete",
        "old",
        "older",
        "replaced",
        "retired",
        "should not",
        "stale",
        "stop using",
        "superseded",
        "supersedes",
    )
    for phrase in phrases:
        clean = phrase.strip().lower()
        if not clean:
            continue
        pattern = rf"(?<![a-z0-9_-]){re.escape(clean)}(?![a-z0-9_-])"
        for match in re.finditer(pattern, text):
            context = text[max(0, match.start() - 90) : min(len(text), match.end() + 90)]
            if any(cue in context for cue in stale_cues):
                continue
            hits.append(phrase)
            break
    return hits


def fact_id_present(answer: str, fact_id: str) -> bool:
    return re.search(rf"(?<![a-z0-9_-]){re.escape(str(fact_id).lower())}(?![a-z0-9_-])", answer.lower()) is not None


def normalized_weights(question: dict) -> dict[str, float]:
    weights = {**DEFAULT_WEIGHTS, **question.get("weights", {})}
    total = sum(value for value in weights.values() if value > 0)
    if total <= 0:
        return DEFAULT_WEIGHTS.copy()
    return {key: max(0.0, value) / total for key, value in weights.items()}


def format_template(value: Any, context: dict[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format(**context)
    if isinstance(value, dict):
        return {key: format_template(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [format_template(item, context) for item in value]
    return value


def materialize_noise_generator(generator: dict, scenario_id: str, phase_id: str = "base") -> list[dict]:
    # Large scenarios stay compact in JSON. The runner expands them
    # deterministically at execution time so results remain reproducible.
    count = int(generator.get("count", 0))
    seed = int(generator.get("seed", 0))
    template = generator.get("template", "Noise fact {i}")
    id_prefix = generator.get("id_prefix") or f"{scenario_id}-{phase_id}-noise"
    topics = generator.get("topics") or ["retrieval", "memory", "benchmark", "agent", "github"]
    metadata_template = generator.get("metadata", {})
    facts = []
    for i in range(count):
        topic = topics[(i + seed) % len(topics)]
        context = {
            "i": i,
            "seed": seed,
            "topic": topic,
            "scenario_id": scenario_id,
            "phase_id": phase_id,
        }
        metadata = format_template(metadata_template, context)
        metadata.setdefault("noise", True)
        metadata.setdefault("wiki", False)
        metadata.setdefault("topic", f"{scenario_id} noise")
        facts.append(
            {
                "id": f"{id_prefix}-{i:05d}",
                "content": template.format(**context),
                "metadata": metadata,
            }
        )
    return facts


def collect_facts(container: dict, scenario_id: str, phase_id: str = "base") -> list[dict]:
    facts = list(container.get("facts", []))
    generators = []
    if container.get("noise_facts_generator"):
        generators.append(container["noise_facts_generator"])
    generators.extend(container.get("noise_facts_generators", []))
    for index, generator in enumerate(generators):
        facts.extend(materialize_noise_generator(generator, scenario_id, f"{phase_id}-{index}"))
    return facts


def score_answer(answer: str, question: dict, metrics: dict[str, Any]) -> dict:
    # Scoring deliberately separates answer quality from retrieval behavior:
    # a backend can mention the right terms while still losing points for noisy
    # retrieval, stale facts, poor source grounding, or excessive work.
    text = answer.lower()
    expected_terms = question.get("expected_terms", [])
    forbidden_terms = question.get("forbidden_terms", [])
    expected_sources = question.get("expected_sources", [])
    expected_any = question.get("expected_any", [])
    required_fact_ids = [str(item) for item in question.get("required_evidence_ids", [])]
    relevant_fact_ids = [str(item) for item in question.get("relevant_evidence_ids", [])]
    hallucination_forbidden = question.get("hallucination_forbidden_phrases", forbidden_terms)
    stale_recommendation_forbidden = question.get("stale_recommendation_forbidden_phrases")

    found_terms = [term for term in expected_terms if contains(text, term.lower())]
    missing_terms = [term for term in expected_terms if not contains(text, term.lower())]
    found_sources = [source for source in expected_sources if contains(text, source.lower())]
    missing_sources = [source for source in expected_sources if not contains(text, source.lower())]

    found_any = []
    missing_any = []
    for group in expected_any:
        matches = [term for term in group if contains(text, term.lower())]
        if matches:
            found_any.append(matches[0])
        else:
            missing_any.append(group)

    content_total = len(expected_terms) + len(expected_any)
    content_found = len(found_terms) + len(found_any)
    content_score = content_found / content_total if content_total else 1.0
    source_attribution = len(found_sources) / len(expected_sources) if expected_sources else 1.0

    found_required_ids = [fact_id for fact_id in required_fact_ids if fact_id_present(answer, fact_id)]
    missing_required_ids = [fact_id for fact_id in required_fact_ids if fact_id not in found_required_ids]
    recall = len(found_required_ids) / len(required_fact_ids) if required_fact_ids else 1.0

    retrieved_fact_ids = [str(item) for item in metrics.get("retrieved_fact_ids", [])]
    displayed_fact_ids = [str(item) for item in metrics.get("displayed_fact_ids", [])]
    if not relevant_fact_ids:
        precision = 1.0
        irrelevant_retrieved_ids: list[str] = []
    elif not retrieved_fact_ids:
        precision = 0.0
        irrelevant_retrieved_ids = []
    else:
        relevant_set = set(relevant_fact_ids)
        relevant_retrieved = [item for item in retrieved_fact_ids if item in relevant_set]
        irrelevant_retrieved_ids = [item for item in retrieved_fact_ids if item not in relevant_set]
        precision = len(relevant_retrieved) / len(retrieved_fact_ids)

    forbidden_hits = phrase_hits(text, forbidden_terms)
    if stale_recommendation_forbidden is None:
        hallucination_hits = phrase_hits(text, hallucination_forbidden)
    else:
        hallucination_hits = stale_recommendation_hits(text, stale_recommendation_forbidden)
    hallucination_penalty = 0.0 if hallucination_hits else 1.0

    confidence_hits = [word for word in HEDGING_WORDS if word in text]
    confidence_score = 1.0
    if question.get("confidence_expected", False):
        confidence_score = 1.0 if confidence_hits else 0.0

    max_answer_length = int(question.get("max_answer_length", DEFAULT_MAX_ANSWER_LENGTH))
    conciseness = 1.0 - min(1.0, len(answer) / max(1, max_answer_length))

    max_allowed_ops = int(question.get("max_allowed_ops", DEFAULT_MAX_ALLOWED_OPS))
    op_count = int(metrics.get("evidence_rows_fetched", 0)) + int(metrics.get("wiki_pages_read", 0))
    efficiency_score = 1.0 - min(1.0, op_count / max(1, max_allowed_ops))

    latest_ids = [str(item) for item in question.get("expected_latest_evidence_ids", [])]
    if question.get("expected_latest_evidence_id"):
        latest_ids.append(str(question["expected_latest_evidence_id"]))
    obsolete_ids = [str(item) for item in question.get("obsolete_evidence_ids", [])]
    if latest_ids or question.get("temporal_expected", False):
        latest_found = any(fact_id_present(answer, fact_id) for fact_id in latest_ids)
        obsolete_found = any(fact_id_present(answer, fact_id) for fact_id in obsolete_ids)
        if latest_found and not obsolete_found:
            temporal_preference = 1.0
        elif latest_found:
            temporal_preference = 0.5
        else:
            temporal_preference = 0.0
    else:
        temporal_preference = 1.0

    sub_scores = {
        "content_score": content_score,
        "precision": precision,
        "recall": recall,
        "source_attribution": source_attribution,
        "hallucination_penalty": hallucination_penalty,
        "confidence_score": confidence_score,
        "conciseness": conciseness,
        "efficiency_score": efficiency_score,
        "temporal_preference": temporal_preference,
    }
    weights = normalized_weights(question)
    final_score = sum(sub_scores[key] * weights.get(key, 0.0) for key in sub_scores)
    passed = final_score >= question.get("min_score", 0.8)

    return {
        "score": round(final_score, 4),
        "weighted_score": round(final_score, 4),
        "passed": passed,
        "sub_scores": {key: round(value, 4) for key, value in sub_scores.items()},
        "weights": {key: round(value, 4) for key, value in weights.items()},
        "found_terms": found_terms,
        "missing_terms": missing_terms,
        "found_sources": found_sources,
        "missing_sources": missing_sources,
        "found_any": found_any,
        "missing_any": missing_any,
        "forbidden_hits": forbidden_hits,
        "hallucination_hits": hallucination_hits,
        "confidence_hits": confidence_hits,
        "found_required_evidence_ids": found_required_ids,
        "missing_required_evidence_ids": missing_required_ids,
        "retrieved_evidence_ids": retrieved_fact_ids,
        "irrelevant_retrieved_evidence_ids": irrelevant_retrieved_ids,
        "metrics": {
            "evidence_rows_fetched": metrics.get("evidence_rows_fetched", 0),
            "wiki_pages_read": metrics.get("wiki_pages_read", 0),
            "prompt_tokens_estimate": metrics.get("prompt_tokens_estimate", 0),
            "latency_proxy": metrics.get("latency_proxy", 0.0),
            "answer_length": metrics.get("answer_length", 0),
            "memory_fact_count": metrics.get("memory_fact_count", 0),
            "retrieved_fact_ids": retrieved_fact_ids,
            "displayed_fact_ids": displayed_fact_ids,
            "wiki_page_slugs_read": metrics.get("wiki_page_slugs_read", []),
        },
    }


def run_question(
    *,
    backend: MemoryBackend,
    scenario: dict,
    question: dict,
    phase_id: str,
) -> dict:
    response = backend.query(question["question"])
    score = score_answer(response.answer, question, response.metrics)
    return {
        "question_id": question["id"],
        "phase_id": phase_id,
        "question": question["question"],
        "category": scenario["category"],
        "answer": response.answer,
        **score,
    }


def execute_scenario(
    scenario: dict,
    backend: MemoryBackend,
) -> list[dict]:
    # Scenarios may be simple one-shot ingests or lifelong traces. Time steps
    # are processed in order so updates and noise injection affect later queries.
    results = []
    initial_facts = collect_facts(scenario, scenario["id"], "initial")
    if initial_facts:
        backend.ingest(initial_facts)

    for question in scenario.get("questions", []):
        results.append(run_question(backend=backend, scenario=scenario, question=question, phase_id="initial"))

    for step_index, step in enumerate(scenario.get("simulated_time_steps", []), start=1):
        phase_id = step.get("id") or f"step-{step_index}"
        if step.get("type") == "ingest":
            backend.ingest(collect_facts(step, scenario["id"], phase_id))
        elif step.get("type") == "queries":
            for question in step.get("questions", []):
                results.append(run_question(backend=backend, scenario=scenario, question=question, phase_id=phase_id))
        else:
            raise ValueError(f"unknown simulated_time_step type in {scenario['id']}: {step.get('type')}")
    return results


def summarize_scalability(results: list[dict]) -> dict:
    # Comparison groups let the report quantify degradation between paired
    # scenarios, for example the same query over small vs massive memory.
    groups: dict[str, list[dict]] = defaultdict(list)
    for scenario in results:
        group = scenario.get("comparison_group")
        if not group:
            continue
        question_metrics = [question["metrics"] for question in scenario["questions"]]
        groups[group].append(
            {
                "scenario_id": scenario["scenario_id"],
                "scale_label": scenario.get("scale_label", ""),
                "average_latency_proxy": average([item["latency_proxy"] for item in question_metrics]),
                "average_ops": average(
                    [item["evidence_rows_fetched"] + item["wiki_pages_read"] for item in question_metrics]
                ),
                "average_efficiency_score": average(
                    [question["sub_scores"]["efficiency_score"] for question in scenario["questions"]]
                ),
                "average_weighted_score": average([question["weighted_score"] for question in scenario["questions"]]),
                "memory_fact_count": max([item.get("memory_fact_count", 0) for item in question_metrics] or [0]),
            }
        )

    comparisons = {}
    for group, items in groups.items():
        ordered = sorted(items, key=lambda item: item["memory_fact_count"])
        baseline = ordered[0]
        largest = ordered[-1]
        comparisons[group] = {
            "scenarios": ordered,
            "latency_proxy_degradation": round(
                largest["average_latency_proxy"] - baseline["average_latency_proxy"],
                4,
            ),
            "efficiency_score_drop": round(
                baseline["average_efficiency_score"] - largest["average_efficiency_score"],
                4,
            ),
            "weighted_score_drop": round(
                baseline["average_weighted_score"] - largest["average_weighted_score"],
                4,
            ),
        }
    return comparisons


def run_benchmark(
    scenarios: list[dict],
    report_dir: Path,
    backend_factory_fn: Callable[[Path], MemoryBackend] | None = None,
) -> dict:
    if report_dir.exists():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True)
    backend_factory_fn = backend_factory_fn or (lambda path: backend_factory("sqlite_wiki", path))

    results = []
    question_scores = []
    efficiency_scores = []
    latency_scores = []
    category_scores: dict[str, list[float]] = defaultdict(list)
    dimension_scores: dict[str, list[float]] = defaultdict(list)
    category_dimension_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    total_questions = 0
    passed_questions = 0

    for scenario in scenarios:
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = backend_factory_fn(Path(tmpdir) / scenario["id"])
            backend.initialize()
            try:
                scenario_questions = execute_scenario(scenario, backend)
            finally:
                backend.teardown()

        for question_result in scenario_questions:
            total_questions += 1
            passed_questions += int(question_result["passed"])
            question_scores.append(question_result["weighted_score"])
            efficiency_scores.append(question_result["sub_scores"]["efficiency_score"])
            latency_scores.append(question_result["metrics"]["latency_proxy"])
            category_scores[scenario["category"]].append(question_result["weighted_score"])
            for dimension, value in question_result["sub_scores"].items():
                dimension_scores[dimension].append(value)
                category_dimension_scores[scenario["category"]][dimension].append(value)

        results.append(
            {
                "scenario_id": scenario["id"],
                "category": scenario["category"],
                "description": scenario["description"],
                "comparison_group": scenario.get("comparison_group"),
                "scale_label": scenario.get("scale_label"),
                "passed": bool(scenario_questions) and all(item["passed"] for item in scenario_questions),
                "questions": scenario_questions,
            }
        )

    average_weighted_score = average(question_scores)
    average_efficiency_score = average(efficiency_scores)
    ready_for_feature_testing = (
        passed_questions == total_questions
        and average_weighted_score >= 0.85
        and average_efficiency_score >= 0.7
    )
    summary = {
        "total_scenarios": len(results),
        "passed_scenarios": sum(int(item["passed"]) for item in results),
        "total_questions": total_questions,
        "passed_questions": passed_questions,
        "average_score": average_weighted_score,
        "average_weighted_score": average_weighted_score,
        "average_efficiency_score": average_efficiency_score,
        "average_latency_proxy": average(latency_scores),
        "category_average_scores": {
            category: average(scores) for category, scores in sorted(category_scores.items())
        },
        "dimension_average_scores": {
            dimension: average(scores) for dimension, scores in sorted(dimension_scores.items())
        },
        "category_dimension_average_scores": {
            category: {
                dimension: average(scores)
                for dimension, scores in sorted(dimension_map.items())
            }
            for category, dimension_map in sorted(category_dimension_scores.items())
        },
        "scalability_comparisons": summarize_scalability(results),
        "perfect_score": average_weighted_score == 1.0 and passed_questions == total_questions,
        "ready_for_feature_testing": ready_for_feature_testing,
        "readiness_gate": {
            "all_questions_pass": passed_questions == total_questions,
            "min_average_weighted_score": 0.85,
            "min_average_efficiency_score": 0.7,
        },
    }
    report = {"summary": summary, "results": results}

    (report_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_dir / "summary.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# Memory Benchmark Report",
        "",
        "## Summary",
        "",
        f"- total_scenarios: {summary['total_scenarios']}",
        f"- passed_scenarios: {summary['passed_scenarios']}",
        f"- total_questions: {summary['total_questions']}",
        f"- passed_questions: {summary['passed_questions']}",
        f"- average_weighted_score: {summary['average_weighted_score']}",
        f"- average_efficiency_score: {summary['average_efficiency_score']}",
        f"- average_latency_proxy: {summary['average_latency_proxy']}",
        f"- ready_for_feature_testing: {summary['ready_for_feature_testing']}",
        "",
        "## Dimension Averages",
        "",
    ]
    for dimension, score in summary["dimension_average_scores"].items():
        lines.append(f"- {dimension}: {score}")

    lines.extend(["", "## Category Averages", ""])
    for category, score in summary["category_average_scores"].items():
        lines.append(f"- {category}: {score}")

    if summary["scalability_comparisons"]:
        lines.extend(["", "## Scalability Comparisons", ""])
        for group, comparison in summary["scalability_comparisons"].items():
            lines.append(f"### {group}")
            lines.append(f"- latency_proxy_degradation: {comparison['latency_proxy_degradation']}")
            lines.append(f"- efficiency_score_drop: {comparison['efficiency_score_drop']}")
            lines.append(f"- weighted_score_drop: {comparison['weighted_score_drop']}")
            for item in comparison["scenarios"]:
                lines.append(
                    "- "
                    f"{item['scenario_id']} ({item['scale_label']}): "
                    f"facts={item['memory_fact_count']} "
                    f"latency={item['average_latency_proxy']} "
                    f"efficiency={item['average_efficiency_score']} "
                    f"score={item['average_weighted_score']}"
                )

    lines.extend(["", "## Scenarios", ""])
    for scenario in report["results"]:
        status = "PASS" if scenario["passed"] else "FAIL"
        lines.append(f"### {status} {scenario['scenario_id']} ({scenario['category']})")
        lines.append("")
        lines.append(scenario["description"])
        lines.append("")
        for question in scenario["questions"]:
            q_status = "PASS" if question["passed"] else "FAIL"
            metrics = question["metrics"]
            ops = metrics["evidence_rows_fetched"] + metrics["wiki_pages_read"]
            lines.append(
                f"- {q_status} `{question['question_id']}` phase={question['phase_id']} "
                f"score={question['weighted_score']} ops={ops} "
                f"latency~={metrics['latency_proxy']}: {question['question']}"
            )
            if question["missing_terms"]:
                lines.append(f"  - missing_terms: {', '.join(question['missing_terms'])}")
            if question["missing_sources"]:
                lines.append(f"  - missing_sources: {', '.join(question['missing_sources'])}")
            if question["missing_any"]:
                lines.append(f"  - missing_any: {question['missing_any']}")
            if question["missing_required_evidence_ids"]:
                lines.append(f"  - missing_required_evidence_ids: {question['missing_required_evidence_ids']}")
            if question["irrelevant_retrieved_evidence_ids"]:
                lines.append(f"  - irrelevant_retrieved_evidence_ids: {question['irrelevant_retrieved_evidence_ids'][:12]}")
            if question["hallucination_hits"]:
                lines.append(f"  - hallucination_hits: {', '.join(question['hallucination_hits'])}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the backend-agnostic offline memory benchmark.")
    parser.add_argument(
        "--scenario-file",
        default="evals/scenarios/memory_benchmark.json",
        help="Path to benchmark scenario JSON.",
    )
    parser.add_argument(
        "--report-dir",
        default="evals/reports/latest-memory",
        help="Directory to write benchmark report files.",
    )
    parser.add_argument(
        "--backend",
        default="sqlite_wiki",
        help="Memory backend name.",
    )
    parser.add_argument(
        "--fail-on-not-ready",
        action="store_true",
        help="Exit non-zero when ready_for_feature_testing is false.",
    )
    args = parser.parse_args()

    report = run_benchmark(
        load_scenarios(Path(args.scenario_file)),
        Path(args.report_dir),
        backend_factory_fn=lambda path: backend_factory(args.backend, path),
    )
    print(json.dumps(report["summary"], indent=2))
    if args.fail_on_not_ready and not report["summary"]["ready_for_feature_testing"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
