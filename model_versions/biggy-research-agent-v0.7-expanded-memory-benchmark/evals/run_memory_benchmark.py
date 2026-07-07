import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent import answer_memory_question
from memory import EvidenceMemory
from wiki_memory import WikiMemory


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


def answer_from_memory(memory: EvidenceMemory, wiki: WikiMemory, question: str) -> str:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        answer_memory_question(memory, wiki, question)
    return output.getvalue()


def score_answer(answer: str, question: dict) -> dict:
    text = answer.lower()
    expected_terms = question.get("expected_terms", [])
    forbidden_terms = question.get("forbidden_terms", [])
    expected_sources = question.get("expected_sources", [])
    expected_any = question.get("expected_any", [])

    found_terms = [term for term in expected_terms if term.lower() in text]
    missing_terms = [term for term in expected_terms if term.lower() not in text]
    found_sources = [source for source in expected_sources if source.lower() in text]
    missing_sources = [source for source in expected_sources if source.lower() not in text]
    found_any = []
    missing_any = []
    for group in expected_any:
        matches = [term for term in group if term.lower() in text]
        if matches:
            found_any.append(matches[0])
        else:
            missing_any.append(group)
    forbidden_hits = [term for term in forbidden_terms if term.lower() in text]

    expected_total = len(expected_terms) + len(expected_sources) + len(expected_any)
    expected_found = len(found_terms) + len(found_sources) + len(found_any)
    recall = expected_found / expected_total if expected_total else 1.0
    penalty = min(1.0, 0.25 * len(forbidden_hits))
    score = max(0.0, recall - penalty)
    passed = score >= question.get("min_score", 0.8)

    return {
        "score": round(score, 4),
        "passed": passed,
        "found_terms": found_terms,
        "missing_terms": missing_terms,
        "found_sources": found_sources,
        "missing_sources": missing_sources,
        "found_any": found_any,
        "missing_any": missing_any,
        "forbidden_hits": forbidden_hits,
    }


def run_benchmark(scenarios: list[dict], report_dir: Path) -> dict:
    if report_dir.exists():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True)

    results = []
    total_questions = 0
    passed_questions = 0
    total_score = 0.0
    category_scores: dict[str, list[float]] = {}

    for scenario in scenarios:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            memory = EvidenceMemory(str(tmp_path / "memory.db"))
            wiki = WikiMemory(str(tmp_path / "wiki"))
            ingest_scenario(memory, wiki, scenario)

            scenario_results = []
            for question in scenario["questions"]:
                answer = answer_from_memory(memory, wiki, question["question"])
                score = score_answer(answer, question)
                total_questions += 1
                passed_questions += int(score["passed"])
                total_score += score["score"]
                category_scores.setdefault(scenario["category"], []).append(score["score"])
                scenario_results.append(
                    {
                        "question_id": question["id"],
                        "question": question["question"],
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

    average_score = round(total_score / total_questions, 4) if total_questions else 0.0
    category_average_scores = {
        category: round(sum(scores) / len(scores), 4)
        for category, scores in sorted(category_scores.items())
    }
    summary = {
        "total_scenarios": len(results),
        "passed_scenarios": sum(int(item["passed"]) for item in results),
        "total_questions": total_questions,
        "passed_questions": passed_questions,
        "average_score": average_score,
        "category_average_scores": category_average_scores,
        "perfect_score": average_score == 1.0 and passed_questions == total_questions,
        "ready_for_feature_testing": passed_questions == total_questions and average_score >= 0.85,
    }
    report = {"summary": summary, "results": results}

    (report_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_dir / "summary.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# Memory Benchmark Report",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Scenarios")
    lines.append("")
    for scenario in report["results"]:
        status = "PASS" if scenario["passed"] else "FAIL"
        lines.append(f"### {status} {scenario['scenario_id']}")
        lines.append("")
        lines.append(scenario["description"])
        lines.append("")
        for question in scenario["questions"]:
            q_status = "PASS" if question["passed"] else "FAIL"
            lines.append(f"- {q_status} `{question['question_id']}` score={question['score']}: {question['question']}")
            if question["missing_terms"]:
                lines.append(f"  - missing_terms: {', '.join(question['missing_terms'])}")
            if question["missing_sources"]:
                lines.append(f"  - missing_sources: {', '.join(question['missing_sources'])}")
            if question["missing_any"]:
                lines.append(f"  - missing_any: {question['missing_any']}")
            if question["forbidden_hits"]:
                lines.append(f"  - forbidden_hits: {', '.join(question['forbidden_hits'])}")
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
