from types import SimpleNamespace

from agent import compact_session_messages, message_to_record, new_conversation, should_curate_session


def test_message_to_record_handles_dict_messages_and_truncates_content():
    record = message_to_record({"role": "user", "content": "x" * 5000})

    assert record["role"] == "user"
    assert record["content"].endswith("... truncated ...")
    assert len(record["content"]) < 4100


def test_message_to_record_handles_sdk_like_tool_calls():
    message = SimpleNamespace(
        role="assistant",
        content="",
        name="",
        tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="save_evidence")),
            SimpleNamespace(function=SimpleNamespace(name="list_evidence")),
        ],
    )

    record = message_to_record(message)
    assert record["role"] == "assistant"
    assert record["tool_calls"] == ["save_evidence", "list_evidence"]


def test_compact_session_messages_excludes_system_messages():
    messages = new_conversation()
    messages.append({"role": "user", "content": "hello"})

    compacted = compact_session_messages(messages)
    assert [message["role"] for message in compacted] == ["user"]


def test_should_curate_session_uses_run_ids_or_substantive_chat():
    assert not should_curate_session(new_conversation(), [])
    assert should_curate_session(new_conversation(), ["run-1"])

    messages = new_conversation()
    messages.extend(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "research this"},
        ]
    )
    assert should_curate_session(messages, [])
