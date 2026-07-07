from research_tools import CURATOR_TOOLS, RESEARCH_TOOLS


def tool_names(tools):
    return {tool["function"]["name"] for tool in tools}


def test_research_tools_can_read_but_not_write_wiki_memory():
    names = tool_names(RESEARCH_TOOLS)

    assert "wiki_search_memory" in names
    assert "wiki_read_page" in names
    assert "wiki_list_pages" in names
    assert "wiki_update_page" not in names


def test_curator_tools_can_write_wiki_but_cannot_research_externally():
    names = tool_names(CURATOR_TOOLS)

    assert "wiki_update_page" in names
    assert "list_evidence" in names
    assert "scholar_search_papers" not in names
    assert all(not name.startswith("github_") for name in names)


def test_expected_research_tools_are_present():
    names = tool_names(RESEARCH_TOOLS)

    assert {
        "github_search_repositories",
        "github_search_code",
        "github_fetch_file",
        "github_search_issues",
        "scholar_search_papers",
        "save_evidence",
        "list_evidence",
    }.issubset(names)
