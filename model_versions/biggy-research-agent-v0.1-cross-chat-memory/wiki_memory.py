import re
import time
from pathlib import Path


class WikiMemory:
    def __init__(self, root_dir: str = "project_memory/wiki") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _slug(self, slug: str) -> str:
        cleaned = slug.strip().lower().replace(" ", "-")
        cleaned = re.sub(r"[^a-z0-9._-]+", "-", cleaned)
        cleaned = re.sub(r"-+", "-", cleaned).strip("-._")
        if not cleaned:
            raise ValueError("wiki page slug cannot be empty")
        return cleaned

    def _path(self, slug: str) -> Path:
        return self.root_dir / f"{self._slug(slug)}.md"

    def list_pages(self) -> list[dict]:
        pages = []
        for path in sorted(self.root_dir.glob("*.md")):
            stat = path.stat()
            pages.append(
                {
                    "slug": path.stem,
                    "path": str(path),
                    "updated_at": int(stat.st_mtime),
                    "size": stat.st_size,
                }
            )
        return pages

    def read_page(self, slug: str) -> dict:
        path = self._path(slug)
        if not path.exists():
            return {"slug": self._slug(slug), "exists": False, "content": ""}
        return {
            "slug": path.stem,
            "exists": True,
            "path": str(path),
            "content": path.read_text(encoding="utf-8"),
        }

    def search(self, query: str, limit: int = 5) -> list[dict]:
        terms = [term.lower() for term in re.findall(r"[a-zA-Z0-9_+-]{3,}", query)]
        if not terms:
            return []

        scored = []
        for path in self.root_dir.glob("*.md"):
            content = path.read_text(encoding="utf-8", errors="replace")
            haystack = f"{path.stem}\n{content}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score <= 0:
                continue
            excerpt = content[:1200]
            scored.append(
                {
                    "slug": path.stem,
                    "path": str(path),
                    "score": score,
                    "excerpt": excerpt,
                }
            )

        scored.sort(key=lambda item: (-item["score"], item["slug"]))
        return scored[: max(1, min(limit, 20))]

    def update_page(
        self,
        *,
        slug: str,
        title: str,
        content: str,
        update_note: str = "",
        evidence_ids: list[int] | None = None,
    ) -> dict:
        page_slug = self._slug(slug)
        path = self._path(page_slug)
        evidence_ids = evidence_ids or []
        header = [
            "---",
            f"title: {title.strip() or page_slug}",
            f"updated_at: {int(time.time())}",
            f"evidence_ids: {', '.join(str(item) for item in evidence_ids)}",
            "---",
            "",
        ]
        note = []
        if update_note.strip():
            note = ["<!-- update_note:", update_note.strip(), "-->", ""]
        path.write_text("\n".join(header + note) + content.strip() + "\n", encoding="utf-8")
        return {
            "slug": page_slug,
            "path": str(path),
            "updated": True,
            "evidence_ids": evidence_ids,
        }

    def clear(self) -> int:
        count = 0
        for path in self.root_dir.glob("*.md"):
            path.unlink()
            count += 1
        return count
