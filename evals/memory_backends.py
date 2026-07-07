import contextlib
import io
import json
import math
import re
import shutil
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent import answer_memory_question
from memory import EvidenceMemory
from wiki_memory import WikiMemory


@dataclass
class AnswerWithMetrics:
    answer: str
    metrics: dict[str, Any]


class MemoryBackend(ABC):
    """Minimal contract required by the offline memory benchmark.

    The benchmark is intentionally fact-oriented. Backends can store facts in
    SQL, files, vectors, summaries, graphs, or any hybrid structure as long as
    they expose deterministic ingest/query behavior and comparable metrics.
    """

    @abstractmethod
    def initialize(self) -> None:
        """Create a fresh empty memory store."""

    @abstractmethod
    def ingest(self, facts: list[dict]) -> None:
        """Ingest facts shaped as {"id": str, "content": str, "metadata": dict}."""

    @abstractmethod
    def query(self, question: str) -> AnswerWithMetrics:
        """Return an answer plus retrieval/cost metrics."""

    @abstractmethod
    def teardown(self) -> None:
        """Clean up any temporary state."""


def blank_metrics() -> dict[str, Any]:
    return {
        "evidence_rows_fetched": 0,
        "wiki_pages_read": 0,
        "prompt_tokens_estimate": 0,
        "latency_proxy": 0.0,
        "answer_length": 0,
        "fetched_evidence_ids": [],
        "retrieved_fact_ids": [],
        "displayed_evidence_ids": [],
        "displayed_fact_ids": [],
        "wiki_page_slugs_read": [],
        "memory_fact_count": 0,
    }


def estimate_tokens(question: str, answer: str, metrics: dict[str, Any]) -> int:
    retrieval_overhead = 18 * metrics.get("evidence_rows_fetched", 0)
    retrieval_overhead += 35 * metrics.get("wiki_pages_read", 0)
    return max(1, math.ceil((len(question) + len(answer)) / 4) + retrieval_overhead)


def slugify(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value)
    parts = [part for part in cleaned.split("-") if part]
    return "-".join(parts) or "memory"


class InstrumentedEvidenceMemory:
    """Wraps the current SQLite evidence memory and records benchmark metrics."""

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

    def get_evidence_by_ids(self, *args: Any, **kwargs: Any) -> list[dict]:
        rows = self._memory.get_evidence_by_ids(*args, **kwargs)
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
    """Wraps the current Markdown wiki memory and records benchmark metrics."""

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


class SQLiteWikiMemoryBackend(MemoryBackend):
    """Adapter for the project's current SQLite evidence + Markdown wiki memory.

    Facts are stored as evidence rows. Non-noise facts are also summarized into
    wiki pages so the benchmark exercises both durable memory surfaces without
    coupling the runner to either implementation.
    """

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir else None
        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self.work_dir: Path | None = None
        self.metrics = blank_metrics()
        self.memory: InstrumentedEvidenceMemory | None = None
        self.wiki: InstrumentedWikiMemory | None = None
        self.row_id_to_fact_id: dict[int, str] = {}
        self.fact_id_to_row_id: dict[str, int] = {}
        self.fact_count = 0
        self._wiki_groups: dict[str, list[str]] = {}
        self._wiki_titles: dict[str, str] = {}
        self._wiki_evidence_ids: dict[str, list[int]] = {}

    def initialize(self) -> None:
        self.teardown()
        if self.root_dir is None:
            self._tempdir = tempfile.TemporaryDirectory()
            self.work_dir = Path(self._tempdir.name)
        else:
            self.work_dir = self.root_dir
            if self.work_dir.exists():
                shutil.rmtree(self.work_dir)
            self.work_dir.mkdir(parents=True)

        self.metrics = blank_metrics()
        self.memory = InstrumentedEvidenceMemory(str(self.work_dir / "memory.db"), self.metrics)
        self.wiki = InstrumentedWikiMemory(str(self.work_dir / "wiki"), self.metrics)
        self.row_id_to_fact_id.clear()
        self.fact_id_to_row_id.clear()
        self.fact_count = 0
        self._wiki_groups.clear()
        self._wiki_titles.clear()
        self._wiki_evidence_ids.clear()

    def ingest(self, facts: list[dict]) -> None:
        if self.memory is None or self.wiki is None:
            raise RuntimeError("backend must be initialized before ingest")
        if not facts:
            return

        conn = self.memory._memory.conn
        run_id_default = f"benchmark-ingest-{self.fact_count}"
        now = int(time.time())
        wiki_updates: dict[str, list[int]] = {}

        with conn:
            for fact in facts:
                fact_id = str(fact["id"])
                content = str(fact.get("content", ""))
                metadata = dict(fact.get("metadata", {}))
                title = str(metadata.get("title") or metadata.get("topic") or fact_id)
                source_url = str(metadata.get("source_url") or metadata.get("source") or "")
                locator = str(metadata.get("locator") or metadata.get("timestamp") or fact_id)
                source_type = str(metadata.get("source_type") or "benchmark")
                stance = str(metadata.get("stance") or "supports")
                confidence = str(metadata.get("confidence") or "medium")
                run_id = str(metadata.get("run_id") or run_id_default)
                created_at = int(metadata.get("created_at_epoch") or now)
                claim = f"[fact:{fact_id}] {metadata.get('claim') or title}"
                evidence = f"Fact ID: {fact_id}\n{content}"

                cursor = conn.execute(
                    """
                    INSERT INTO evidence (
                        run_id, claim, evidence, source_type, source_url, title,
                        locator, stance, confidence, metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        claim,
                        evidence,
                        source_type,
                        source_url,
                        title,
                        locator,
                        stance,
                        confidence,
                        json.dumps(metadata, ensure_ascii=False),
                        created_at,
                    ),
                )
                row_id = int(cursor.lastrowid)
                self.row_id_to_fact_id[row_id] = fact_id
                self.fact_id_to_row_id[fact_id] = row_id
                self.fact_count += 1

                if metadata.get("wiki", True) and not metadata.get("noise", False):
                    slug = slugify(str(metadata.get("wiki_slug") or metadata.get("topic") or title))
                    self._wiki_titles[slug] = title
                    self._wiki_groups.setdefault(slug, []).append(
                        "\n".join(
                            [
                                f"## Fact {fact_id}",
                                "",
                                f"Fact ID: {fact_id}",
                                f"Source: {source_url}",
                                f"Timestamp: {metadata.get('timestamp', '')}",
                                f"Confidence: {confidence}",
                                "",
                                content,
                            ]
                        ).strip()
                    )
                    self._wiki_evidence_ids.setdefault(slug, []).append(row_id)
                    wiki_updates.setdefault(slug, []).append(row_id)

        for slug in wiki_updates:
            self.wiki.update_page(
                slug=slug,
                title=self._wiki_titles.get(slug, slug),
                content="\n\n".join(self._wiki_groups[slug]),
                update_note="benchmark fact ingest",
                evidence_ids=self._wiki_evidence_ids.get(slug, []),
            )

    def query(self, question: str) -> AnswerWithMetrics:
        if self.memory is None or self.wiki is None:
            raise RuntimeError("backend must be initialized before query")

        self.metrics = blank_metrics()
        self.metrics["memory_fact_count"] = self.fact_count
        self.memory.metrics = self.metrics
        self.wiki.metrics = self.metrics

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            answer_memory_question(self.memory, self.wiki, question)
        answer = output.getvalue()

        retrieved_fact_ids = []
        for row_id in self.metrics.get("fetched_evidence_ids", []):
            fact_id = self.row_id_to_fact_id.get(int(row_id))
            if fact_id and fact_id not in retrieved_fact_ids:
                retrieved_fact_ids.append(fact_id)

        displayed_evidence_ids = []
        for raw_id in re.findall(r"#\s*(\d+)\b", answer):
            row_id = int(raw_id)
            if row_id not in displayed_evidence_ids:
                displayed_evidence_ids.append(row_id)

        displayed_fact_ids = []
        for row_id in displayed_evidence_ids:
            fact_id = self.row_id_to_fact_id.get(row_id)
            if fact_id and fact_id not in displayed_fact_ids:
                displayed_fact_ids.append(fact_id)

        self.metrics["retrieved_fact_ids"] = retrieved_fact_ids
        self.metrics["displayed_evidence_ids"] = displayed_evidence_ids
        self.metrics["displayed_fact_ids"] = displayed_fact_ids
        self.metrics["prompt_tokens_estimate"] = estimate_tokens(question, answer, self.metrics)
        self.metrics["answer_length"] = len(answer)
        self.metrics["latency_proxy"] = round(
            (
                self.metrics["evidence_rows_fetched"] * 1.0
                + self.metrics["wiki_pages_read"] * 2.0
                + self.fact_count * 0.0005
            ),
            4,
        )
        self.metrics["memory_fact_count"] = self.fact_count
        return AnswerWithMetrics(answer=answer, metrics=dict(self.metrics))

    def teardown(self) -> None:
        if self._tempdir is not None:
            self._tempdir.cleanup()
            self._tempdir = None
        elif self.root_dir is not None and self.root_dir.exists():
            shutil.rmtree(self.root_dir)
        self.work_dir = None
        self.memory = None
        self.wiki = None


def backend_factory(name: str, root_dir: Path | None = None) -> MemoryBackend:
    if name == "sqlite_wiki":
        return SQLiteWikiMemoryBackend(root_dir=root_dir)
    raise ValueError(f"unknown memory backend: {name}")
