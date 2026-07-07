from agent import extract_memory_query, is_memory_question


def test_memory_lookup_prompts_are_detected():
    assert is_memory_question("what have i researched so far")
    assert is_memory_question("do you have any previous research about kvcache ai")
    assert is_memory_question("show memory about PagedAttention")
    assert is_memory_question("what do you remember")


def test_research_commands_that_mention_memory_are_not_memory_lookups():
    assert not is_memory_question("Research one paper about PagedAttention and update memory")
    assert not is_memory_question("Find GitHub repos about KV cache and save evidence")


def test_extract_memory_query_removes_control_words():
    assert extract_memory_query("do you have any previous research about kvcache ai") == "kvcache ai"
    assert extract_memory_query("show memory about PagedAttention") == "show pagedattention"
