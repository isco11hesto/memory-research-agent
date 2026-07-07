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
