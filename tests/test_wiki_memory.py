import pytest

from wiki_memory import WikiMemory


def test_update_read_search_list_and_clear_wiki_pages(tmp_path):
    wiki = WikiMemory(str(tmp_path / "wiki"))

    result = wiki.update_page(
        slug="KV Cache!",
        title="KV Cache",
        content="# KV Cache\n\nPagedAttention uses block-style KV cache memory.",
        update_note="initial test",
        evidence_ids=[1, 2],
    )

    assert result["slug"] == "kv-cache"
    assert result["evidence_ids"] == [1, 2]

    page = wiki.read_page("kv-cache")
    assert page["exists"] is True
    assert "title: KV Cache" in page["content"]
    assert "evidence_ids: 1, 2" in page["content"]
    assert "PagedAttention" in page["content"]

    search = wiki.search("PagedAttention cache", limit=5)
    assert len(search) == 1
    assert search[0]["slug"] == "kv-cache"
    assert search[0]["score"] > 0

    pages = wiki.list_pages()
    assert [page["slug"] for page in pages] == ["kv-cache"]

    assert wiki.clear() == 1
    assert wiki.list_pages() == []


def test_empty_wiki_slug_is_rejected(tmp_path):
    wiki = WikiMemory(str(tmp_path / "wiki"))

    with pytest.raises(ValueError):
        wiki.update_page(slug="!!!", title="", content="content")


def test_read_missing_page_returns_normalized_slug_without_creating_file(tmp_path):
    wiki = WikiMemory(str(tmp_path / "wiki"))

    result = wiki.read_page("Missing Page!")

    assert result == {"slug": "missing-page", "exists": False, "content": ""}
    assert wiki.list_pages() == []


def test_update_page_overwrites_existing_page_and_sanitizes_slug_path(tmp_path):
    root = tmp_path / "wiki"
    wiki = WikiMemory(str(root))

    first = wiki.update_page(slug="../Secrets!!", title="", content="old content")
    second = wiki.update_page(slug="secrets", title="Clean Title", content="new content")

    assert first["slug"] == "secrets"
    assert second["slug"] == "secrets"
    assert (root / "secrets.md").exists()
    assert not (tmp_path / "secrets.md").exists()

    page = wiki.read_page("../Secrets!!")
    assert page["exists"] is True
    assert "title: Clean Title" in page["content"]
    assert "new content" in page["content"]
    assert "old content" not in page["content"]
    assert [page["slug"] for page in wiki.list_pages()] == ["secrets"]


def test_search_returns_ranked_limited_matches_and_ignores_short_queries(tmp_path):
    wiki = WikiMemory(str(tmp_path / "wiki"))
    wiki.update_page(
        slug="alpha",
        title="Alpha",
        content="needle needle needle durable memory",
    )
    wiki.update_page(
        slug="beta",
        title="Beta",
        content="needle durable memory",
    )

    assert wiki.search("no") == []

    results = wiki.search("needle", limit=1)
    assert [result["slug"] for result in results] == ["alpha"]
    assert results[0]["score"] > wiki.search("needle", limit=2)[1]["score"]


def test_clear_only_deletes_wiki_markdown_files(tmp_path):
    root = tmp_path / "wiki"
    wiki = WikiMemory(str(root))
    wiki.update_page(slug="alpha", title="Alpha", content="content")
    non_wiki_file = root / "notes.txt"
    non_wiki_file.write_text("keep me", encoding="utf-8")

    assert wiki.clear() == 1
    assert non_wiki_file.read_text(encoding="utf-8") == "keep me"
    assert wiki.list_pages() == []
