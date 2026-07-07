import json
import sqlite3
import time
import uuid
from pathlib import Path


class EvidenceMemory:
    def __init__(self, db_path: str = "research_memory.db") -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                claim TEXT NOT NULL,
                evidence TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_url TEXT,
                title TEXT,
                locator TEXT,
                stance TEXT NOT NULL,
                confidence TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at INTEGER NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_evidence_run_id
            ON evidence(run_id)
            """
        )
        self.conn.commit()

    def start_run(self) -> str:
        return str(uuid.uuid4())

    def save_evidence(
        self,
        *,
        run_id: str,
        claim: str,
        evidence: str,
        source_type: str,
        source_url: str = "",
        title: str = "",
        locator: str = "",
        stance: str = "supports",
        confidence: str = "medium",
        metadata: dict | None = None,
    ) -> dict:
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        cursor = self.conn.execute(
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
                metadata_json,
                int(time.time()),
            ),
        )
        self.conn.commit()
        return {"id": cursor.lastrowid, "run_id": run_id}

    def list_evidence(
        self,
        *,
        run_id: str | None = None,
        claim_query: str = "",
        limit: int = 20,
    ) -> list[dict]:
        clauses = []
        params: list[str | int] = []
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if claim_query:
            clauses.append("claim LIKE ?")
            params.append(f"%{claim_query}%")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 100)))
        rows = self.conn.execute(
            f"""
            SELECT id, run_id, claim, evidence, source_type, source_url,
                   title, locator, stance, confidence, created_at
            FROM evidence
            {where}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(row) for row in rows]

    def search_evidence(self, *, query: str, limit: int = 20) -> list[dict]:
        terms = [term.strip() for term in query.split() if len(term.strip()) >= 3]
        if not terms:
            return []

        clauses = []
        params: list[str | int] = []
        for term in terms:
            pattern = f"%{term}%"
            clauses.append(
                """
                (
                    claim LIKE ?
                    OR evidence LIKE ?
                    OR source_url LIKE ?
                    OR title LIKE ?
                    OR locator LIKE ?
                )
                """
            )
            params.extend([pattern, pattern, pattern, pattern, pattern])

        params.append(max(1, min(limit, 100)))
        rows = self.conn.execute(
            f"""
            SELECT id, run_id, claim, evidence, source_type, source_url,
                   title, locator, stance, confidence, created_at
            FROM evidence
            WHERE {' OR '.join(clauses)}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(row) for row in rows]

    def get_evidence_by_ids(self, ids: list[int], *, limit: int = 20) -> list[dict]:
        unique_ids = []
        for item in ids:
            try:
                row_id = int(item)
            except (TypeError, ValueError):
                continue
            if row_id not in unique_ids:
                unique_ids.append(row_id)

        if not unique_ids:
            return []

        unique_ids = unique_ids[: max(1, min(limit, 100))]
        placeholders = ", ".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"""
            SELECT id, run_id, claim, evidence, source_type, source_url,
                   title, locator, stance, confidence, created_at
            FROM evidence
            WHERE id IN ({placeholders})
            """,
            unique_ids,
        ).fetchall()
        by_id = {int(row["id"]): dict(row) for row in rows}
        return [by_id[row_id] for row_id in unique_ids if row_id in by_id]

    def summarize_claims(self, *, run_id: str | None = None) -> list[dict]:
        params: list[str] = []
        where = ""
        if run_id:
            where = "WHERE run_id = ?"
            params.append(run_id)

        rows = self.conn.execute(
            f"""
            SELECT claim,
                   SUM(CASE WHEN stance = 'supports' THEN 1 ELSE 0 END) AS supports,
                   SUM(CASE WHEN stance = 'contradicts' THEN 1 ELSE 0 END) AS contradicts,
                   SUM(CASE WHEN stance = 'unclear' THEN 1 ELSE 0 END) AS unclear,
                   COUNT(*) AS total
            FROM evidence
            {where}
            GROUP BY claim
            ORDER BY total DESC, claim ASC
            """,
            params,
        ).fetchall()
        return [dict(row) for row in rows]

    def clear(self) -> int:
        cursor = self.conn.execute("DELETE FROM evidence")
        self.conn.commit()
        return cursor.rowcount
