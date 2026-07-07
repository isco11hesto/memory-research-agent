import json
from types import SimpleNamespace

import agent
from agent import curate_session_memory, new_conversation
from memory import EvidenceMemory
from wiki_memory import WikiMemory


def save_evidence(memory, run_id, claim, evidence, **overrides):
    defaults = {
        "run_id": run_id,
        "claim": claim,
        "evidence": evidence,
        "source_type": "paper",
        "source_url": "https://example.com/source",
        "title": "Memory Source",
        "locator": "section 1",
        "stance": "supports",
        "confidence": "high",
    }
    defaults.update(overrides)
    return memory.save_evidence(**defaults)


def tool_call(name, args, call_id="call-1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def model_message(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or None)


def response(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeCompletions:
    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = []

    def create(self, **kwargs):
        call_snapshot = dict(kwargs)
        call_snapshot["messages"] = list(kwargs.get("messages", []))
        self.calls.append(call_snapshot)
        if not self.messages:
            raise AssertionError("fake client received more calls than expected")
        return response(self.messages.pop(0))


class FakeClient:
    def __init__(self, messages):
        self.chat = SimpleNamespace(completions=FakeCompletions(messages))

    @property
    def calls(self):
        return self.chat.completions.calls


def curator_input_from_first_call(client):
    content = client.calls[0]["messages"][1]["content"]
    return json.loads(content.split("\n\n", 1)[1])


def test_curator_skips_empty_session_without_calling_model(tmp_path, capsys):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    client = FakeClient([])

    curate_session_memory(
        client=client,
        memory=memory,
        wiki=wiki,
        messages=new_conversation(),
        session_run_ids=[],
    )

    assert client.calls == []
    assert wiki.list_pages() == []
    assert "No research session content to curate" in capsys.readouterr().out


def test_curator_prompt_contains_only_current_session_evidence(tmp_path):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    current_run = memory.start_run()
    old_run = memory.start_run()
    save_evidence(memory, current_run, "Current MCP adapter", "The current session found MCP adapter evidence.")
    save_evidence(memory, old_run, "Old unrelated result", "This older run should not be sent to the curator.")
    wiki.update_page(slug="existing-topic", title="Existing Topic", content="Existing durable memory.")
    client = FakeClient([model_message("No durable update needed.")])

    curate_session_memory(
        client=client,
        memory=memory,
        wiki=wiki,
        messages=new_conversation(),
        session_run_ids=[current_run],
    )

    curator_input = curator_input_from_first_call(client)
    evidence_claims = [row["claim"] for row in curator_input["session_evidence"]]

    assert curator_input["session_run_ids"] == [current_run]
    assert evidence_claims == ["Current MCP adapter"]
    assert "Old unrelated result" not in json.dumps(curator_input)
    assert [page["slug"] for page in curator_input["existing_wiki_pages"]] == ["existing-topic"]
    assert all(
        not tool["function"]["name"].startswith("github_")
        for tool in client.calls[0]["tools"]
    )


def test_curator_tool_call_creates_wiki_page_with_evidence_ids(tmp_path):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    run_id = memory.start_run()
    saved = save_evidence(
        memory,
        run_id,
        "AgentScope MCP adapter",
        "AgentScope should prefer the MCP adapter over the older direct REST adapter.",
        source_url="https://example.com/agentscope-mcp",
    )
    client = FakeClient(
        [
            model_message(
                tool_calls=[
                    tool_call(
                        "wiki_update_page",
                        {
                            "slug": "agentscope-mcp",
                            "title": "AgentScope MCP Adapter",
                            "content": "# AgentScope MCP Adapter\n\nPrefer the MCP adapter for durable project memory.",
                            "update_note": "curated from test session",
                            "evidence_ids": [saved["id"]],
                        },
                    )
                ]
            ),
            model_message("Session memory curation complete."),
        ]
    )

    curate_session_memory(
        client=client,
        memory=memory,
        wiki=wiki,
        messages=new_conversation(),
        session_run_ids=[run_id],
    )

    page = wiki.read_page("agentscope-mcp")
    assert page["exists"] is True
    assert "title: AgentScope MCP Adapter" in page["content"]
    assert f"evidence_ids: {saved['id']}" in page["content"]
    assert "Prefer the MCP adapter" in page["content"]
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["role"] == "tool"


def test_curator_can_read_then_replace_existing_wiki_page(tmp_path):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    run_id = memory.start_run()
    saved = save_evidence(
        memory,
        run_id,
        "LangGraph checkpoint update",
        "The current session found that Postgres checkpointer supersedes the old in-memory saver.",
    )
    wiki.update_page(
        slug="langgraph-checkpoint",
        title="LangGraph Checkpoint Policy",
        content="# LangGraph Checkpoint Policy\n\nOld only content.",
        evidence_ids=[],
    )
    client = FakeClient(
        [
            model_message(
                tool_calls=[
                    tool_call("wiki_read_page", {"slug": "langgraph-checkpoint"})
                ]
            ),
            model_message(
                tool_calls=[
                    tool_call(
                        "wiki_update_page",
                        {
                            "slug": "langgraph-checkpoint",
                            "title": "LangGraph Checkpoint Policy",
                            "content": (
                                "# LangGraph Checkpoint Policy\n\n"
                                "Current memory prefers the Postgres checkpointer and marks the old in-memory saver as stale."
                            ),
                            "update_note": "replace stale checkpoint memory",
                            "evidence_ids": [saved["id"]],
                        },
                    )
                ]
            ),
            model_message("Done."),
        ]
    )

    curate_session_memory(
        client=client,
        memory=memory,
        wiki=wiki,
        messages=new_conversation(),
        session_run_ids=[run_id],
    )

    page = wiki.read_page("langgraph-checkpoint")
    assert "Postgres checkpointer" in page["content"]
    assert "old in-memory saver as stale" in page["content"]
    assert "Old only content" not in page["content"]
    assert f"evidence_ids: {saved['id']}" in page["content"]


def test_curator_stops_at_tool_budget(tmp_path, monkeypatch, capsys):
    memory = EvidenceMemory(str(tmp_path / "memory.db"))
    wiki = WikiMemory(str(tmp_path / "wiki"))
    run_id = memory.start_run()
    save_evidence(memory, run_id, "Durable claim", "Durable evidence.")
    monkeypatch.setattr(agent, "MAX_CURATOR_STEPS", 2)
    client = FakeClient(
        [
            model_message(tool_calls=[tool_call("wiki_list_pages", {"limit": 5}, "call-1")]),
            model_message(tool_calls=[tool_call("wiki_list_pages", {"limit": 5}, "call-2")]),
            model_message("Budget exhausted summary."),
        ]
    )

    curate_session_memory(
        client=client,
        memory=memory,
        wiki=wiki,
        messages=new_conversation(),
        session_run_ids=[run_id],
    )

    assert len(client.calls) == 3
    assert client.calls[-1]["tool_choice"] == "none"
    assert "Session memory curation stopped at tool budget" in capsys.readouterr().out
