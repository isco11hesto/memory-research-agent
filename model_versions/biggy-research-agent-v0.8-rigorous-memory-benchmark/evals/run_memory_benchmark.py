import argparse
import contextlib
import io
import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent import answer_memory_question
from memory import EvidenceMemory
from wiki_memory import WikiMemory


DEFAULT_WEIGHTS = {
    "content_score": 0.25,
    "precision": 0.15,
    "recall": 0.15,
    "source_attribution": 0.15,
    "hallucination_penalty": 0.10,
    "confidence_score": 0.05,
    "conciseness": 0.05,
    "efficiency_score": 0.10,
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


class InstrumentedEvidenceMemory:
    def __init__(self, db_path: str, metrics: dict[str, Any]) -> None:
        self._memory = EvidenceMemory(db_path)
        self.metrics = metrics

    def __getattr__(self, name: str) -> Any:
        return getattr(self._memory, name)

    def list_evidence(self, **kwargs: Any) -> list[dict]:
        rows = self._memory.list_evidence(**kwargs)
        self._record_rows(rows)
        return rows

    def search_evidence(self, **kwargs: Any) -> list[dict]:
        rows = self._memory.search_evidence(**kwargs)
        self._record_rows(rows)
        return rows

    def _record_rows(self, rows: list[dict]) -> None:
        self.metrics["evidence_rows_fetched"] += len(rows)
        fetched_ids = self.metrics.setdefault("fetched_evidence_ids", [])
        for row in rows:
            row_id = row.get("id")
            if row_id is not None and row_id not in fetched_ids:
                fetched_ids.append(row_id)


class InstrumentedWikiMemory:
    def __init__(self, root_dir: str, metrics: dict[str, Any]) -> None:
        self._wiki = WikiMemory(root_dir)
        self.metrics = metrics

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wiki, name)

    def list_pages(self) -> list[dict]:
        pages = self._wiki.list_pages()
        self.metrics["wiki_pages_read"] += len(pages)
        self._record_pages(page["slug"] for page in pages)
        return pages

    def read_page(self, slug: str) -> dict:
        page = self._wiki.read_page(slug)
        self.metrics["wiki_pages_read"] += 1
        self._record_pages([page["slug"]])
        return page

    def search(self, query: str, limit: int = 5) -> list[dict]:
        pages = self._wiki.search(query, limit)
        self.metrics["wiki_pages_read"] += len(pages)
        self._record_pages(page["slug"] for page in pages)
        return pages

    def _record_pages(self, slugs: Any) -> None:
        read_slugs = self.metrics.setdefault("wiki_page_slugs_read", [])
        for slug in slugs:
            if slug not in read_slugs:
                read_slugs.append(slug)


def blank_metrics() -> dict[str, Any]:
    return {
        "evidence_rows_fetched": 0,
        "wiki_pages_read": 0,
        "prompt_tokens_estimate": 0,
        "fetched_evidence_ids": [],
        "wiki_page_slugs_read": [],
    }


def load_scenarios(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as scenario_file:
        return json.load(scenario_file)["scenarios"]


def ingest_scenario(memory: EvidenceMemory, wiki: WikiMemory, scenario: dict) -> None:
    for session in scenario["sessions"]:
        run_id = session["id"]
        for item in session.get("evidence", []):
            memory.save_evidence(run_id=run_id, **item)
        for page in session.get("wiki_pages", []):
            wiki.update_page(
                slug=page["slug"],
                title=page["title"],
                content=page["content"],
                update_note=f"benchmark fixture {scenario['id']}/{session['id']}",
                evidence_ids=page.get("evidence_ids", []),
            )


def answer_from_memory(memory: EvidenceMemory, wiki: WikiMemory, question: str, metrics: dict[str, Any]) -> str:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        answer_memory_question(memory, wiki, question)
    answer = output.getvalue()
    metrics["prompt_tokens_estimate"] = estimate_tokens(question, answer, metrics)
    metrics["answer_length"] = len(answer)
    return answer


def estimate_tokens(question: str, answer: str, metrics: dict[str, Any]) -> int:
    retrieval_overhead = 18 * metrics.get("evidence_rows_fetched", 0) + 35 * metrics.get("wiki_pages_read", 0)
    return max(1, math.ceil((len(question) + len(answer)) / 4) + retrieval_overhead)


def normalized_weights(question: dict) -> dict[str, float]:
    weights = {**DEFAULT_WEIGHTS, **question.get("weights", {})}
    total = sum(value for value in weights.values() if value > 0)
    if total <= 0:
        return DEFAULT_WEIGHTS.copy()
    return {key: max(0.0, value) / total for key, value in weights.items()}


def contains(text: str, needle: str) -> bool:
    return needle.lower() in text


def evidence_id_present(answer: str, evidence_id: int) -> bool:
    return re.search(rf"#\s*{re.escape(str(evidence_id))}\b", answer) is not None


def score_answer(answer: str, question: dict, metrics: dict[str, Any]) -> dict:
    text = answer.lower()
    expected_terms = question.get("expected_terms", [])
    forbidden_terms = question.get("forbidden_terms", [])
    expected_sources = question.get("expected_sources", [])
    expected_any = question.get("expected_any", [])
    required_evidence_ids = question.get("required_evidence_ids")
    relevant_evidence_ids = question.get("relevant_evidence_ids")
    hallucination_forbidden = question.get("hallucination_forbidden_phrases", forbidden_terms)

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

    if required_evidence_ids is None:
        recall = 1.0
        found_required_ids: list[int] = []
        missing_required_ids: list[int] = []
    else:
        found_required_ids = [item for item in required_evidence_ids if evidence_id_present(answer, item)]
        missing_required_ids = [item for item in required_evidence_ids if item not in found_required_ids]
        recall = len(found_required_ids) / len(required_evidence_ids) if required_evidence_ids else 1.0

    fetched_ids = metrics.get("fetched_evidence_ids", [])
    if relevant_evidence_ids is None:
        precision = 1.0
        irrelevant_fetched_ids: list[int] = []
    elif not fetched_ids:
        precision = 0.0 if relevant_evidence_ids else 1.0
        irrelevant_fetched_ids = []
    else:
        relevant_set = set(relevant_evidence_ids)
        relevant_fetched = [item for item in fetched_ids if item in relevant_set]
        irrelevant_fetched_ids = [item for item in fetched_ids if item not in relevant_set]
        precision = len(relevant_fetched) / len(fetched_ids)

    forbidden_hits = [term for term in forbidden_terms if contains(text, term.lower())]
    hallucination_hits = [phrase for phrase in hallucination_forbidden if contains(text, phrase.lower())]
    hallucination_penalty = 0.0 if hallucination_hits else 1.0

    confidence_hits = [word for word in HEDGING_WORDS if word in text]
    if question.get("confidence_expected", False):
        confidence_score = 1.0 if confidence_hits else 0.0
    else:
        confidence_score = 1.0

    max_answer_length = question.get("max_answer_length", DEFAULT_MAX_ANSWER_LENGTH)
    conciseness = 1.0 - min(1.0, len(answer) / max(1, max_answer_length))

    max_allowed_ops = question.get("max_allowed_ops", DEFAULT_MAX_ALLOWED_OPS)
    op_count = metrics.get("evidence_rows_fetched", 0) + metrics.get("wiki_pages_read", 0)
    efficiency_score = 1.0 - min(1.0, op_count / max(1, max_allowed_ops))

    weights = normalized_weights(question)
    sub_scores = {
        "content_score": content_score,
        "precision": precision,
        "recall": recall,
        "source_attribution": source_attribution,
        "hallucination_penalty": hallucination_penalty,
        "confidence_score": confidence_score,
        "conciseness": conciseness,
        "efficiency_score": efficiency_score,
    }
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
        "retrieved_evidence_ids": fetched_ids,
        "irrelevant_retrieved_evidence_ids": irrelevant_fetched_ids,
        "metrics": {
            "evidence_rows_fetched": metrics.get("evidence_rows_fetched", 0),
            "wiki_pages_read": metrics.get("wiki_pages_read", 0),
            "prompt_tokens_estimate": metrics.get("prompt_tokens_estimate", 0),
            "answer_length": metrics.get("answer_length", 0),
            "wiki_page_slugs_read": metrics.get("wiki_page_slugs_read", []),
        },
    }


def average(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def run_benchmark(scenarios: list[dict], report_dir: Path) -> dict:
    if report_dir.exists():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True)

    results = []
    question_scores = []
    efficiency_scores = []
    category_scores: dict[str, list[float]] = defaultdict(list)
    dimension_scores: dict[str, list[float]] = defaultdict(list)
    category_dimension_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    total_questions = 0
    passed_questions = 0

    for scenario in scenarios:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ingest_metrics = blank_metrics()
            memory = InstrumentedEvidenceMemory(str(tmp_path / "memory.db"), ingest_metrics)
            wiki = InstrumentedWikiMemory(str(tmp_path / "wiki"), ingest_metrics)
            ingest_scenario(memory, wiki, scenario)

            scenario_results = []
            for question in scenario["questions"]:
                metrics = blank_metrics()
                memory.metrics = metrics
                wiki.metrics = metrics
                answer = answer_from_memory(memory, wiki, question["question"], metrics)
                score = score_answer(answer, question, metrics)

                total_questions += 1
                passed_questions += int(score["passed"])
                question_scores.append(score["weighted_score"])
                efficiency_scores.append(score["sub_scores"]["efficiency_score"])
                category_scores[scenario["category"]].append(score["weighted_score"])
                for dimension, value in score["sub_scores"].items():
                    dimension_scores[dimension].append(value)
                    category_dimension_scores[scenario["category"]][dimension].append(value)

                scenario_results.append(
                    {
                        "question_id": question["id"],
                        "question": question["question"],
                        "category": scenario["category"],
                        "answer": answer,
                        **score,
                    }
                )

            scenario_passed = all(item["passed"] for item in scenario_results)
            results.append(
                {
                    "scenario_id": scenario["id"],
                    "category": scenario["category"],
                    "description": scenario["description"],
                    "passed": scenario_passed,
                    "questions": scenario_results,
                }
            )

    average_weighted_score = average(question_scores)
    average_efficiency_score = average(efficiency_scores)
    category_average_scores = {
        category: average(scores) for category, scores in sorted(category_scores.items())
    }
    dimension_average_scores = {
        dimension: average(scores) for dimension, scores in sorted(dimension_scores.items())
    }
    category_dimension_average_scores = {
        category: {
            dimension: average(scores)
            for dimension, scores in sorted(dimension_map.items())
        }
        for category, dimension_map in sorted(category_dimension_scores.items())
    }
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
        "category_average_scores": category_average_scores,
        "dimension_average_scores": dimension_average_scores,
        "category_dimension_average_scores": category_dimension_average_scores,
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
    lines.extend(["", "## Scenarios", ""])
    for scenario in report["results"]:
        status = "PASS" if scenario["passed"] else "FAIL"
        lines.append(f"### {status} {scenario['scenario_id']} ({scenario['category']})")
        lines.append("")
        lines.append(scenario["description"])
        lines.append("")
        for question in scenario["questions"]:
            q_status = "PASS" if question["passed"] else "FAIL"
            metric_bits = (
                f"ops={question['metrics']['evidence_rows_fetched'] + question['metrics']['wiki_pages_read']} "
                f"rows={question['metrics']['evidence_rows_fetched']} "
                f"wiki={question['metrics']['wiki_pages_read']} "
                f"tokens~={question['metrics']['prompt_tokens_estimate']}"
            )
            lines.append(
                f"- {q_status} `{question['question_id']}` score={question['weighted_score']} "
                f"({metric_bits}): {question['question']}"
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
                lines.append(f"  - irrelevant_retrieved_evidence_ids: {question['irrelevant_retrieved_evidence_ids']}")
            if question["hallucination_hits"]:
                lines.append(f"  - hallucination_hits: {', '.join(question['hallucination_hits'])}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline memory benchmark.")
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
        "--fail-on-not-ready",
        action="store_true",
        help="Exit non-zero when ready_for_feature_testing is false.",
    )
    args = parser.parse_args()

    report = run_benchmark(load_scenarios(Path(args.scenario_file)), Path(args.report_dir))
    print(json.dumps(report["summary"], indent=2))
    if args.fail_on_not_ready and not report["summary"]["ready_for_feature_testing"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
