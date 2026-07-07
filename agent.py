import json
import os
import re
import sys

from openai import OpenAI

from memory import EvidenceMemory
from research_tools import CURATOR_TOOLS, RESEARCH_TOOLS, call_research_tool
from wiki_memory import WikiMemory


QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")
MAX_TOOL_STEPS = int(os.environ.get("MAX_TOOL_STEPS", "20"))
MAX_CURATOR_STEPS = int(os.environ.get("MAX_CURATOR_STEPS", "6"))

SYSTEM_PROMPT = """You are Biggy, a coding research agent.

Your job is to answer deep software engineering and coding research questions
using source-backed evidence from academic papers and GitHub.

Research policy:
- Prefer evidence over memory.
- Search papers for algorithms, methods, and evaluation claims.
- Search GitHub for actual implementations, issues, pull requests, and tradeoffs.
- Save important evidence with save_evidence before final synthesis.
- Search wiki memory for relevant prior project knowledge before deep research.
- Do not update wiki memory directly. A separate memory curator consolidates the session when the user starts a new chat.
- Track conflicts explicitly with stance=contradicts or stance=unclear.
- Distinguish conceptual claims from implementation claims.
- Cite source URLs, repositories, file paths, line ranges, papers, issues, or PRs.
- If evidence is thin, say so directly.
- Do not invent citations.

Recommended workflow:
1. Break the user's question into subquestions.
2. Search papers and GitHub.
3. Inspect the most relevant sources.
4. Save evidence notes.
5. Review saved evidence with list_evidence.
6. Write a concise final answer with confidence and citations.
"""

CURATOR_PROMPT = """You are Biggy's memory curator.

You do not perform new research. You only consolidate a completed research
session into durable project wiki memory.

Inputs include:
- the completed session transcript
- run IDs from this session
- source-backed evidence rows saved during the session
- existing wiki page names

Curator policy:
- Use wiki_update_page to create or replace durable wiki pages.
- Preserve source-backed findings, user focus, contradictions, and open questions.
- Keep raw citations/evidence IDs connected to wiki pages.
- Do not invent citations or facts.
- Ignore transient greetings, dead ends, and low-value chat.
- If there is no durable research content, do not write a wiki page.
- You may read existing wiki pages before updating them.
- Never ask to search GitHub, papers, or the web. Those tools are not available to you.

Preferred wiki page shape:
# Topic

## Current Understanding

## Source-Backed Evidence

## Contradictions / Uncertainty

## Open Questions

## User Focus
"""


def load_local_env(path: str = ".env") -> None:
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def get_api_key() -> str:
    load_local_env()
    api_key = os.environ.get("QWEN_API_KEY") or input("Enter your QwenCloud API key: ").strip()
    if not api_key:
        print("API key is required. Set QWEN_API_KEY env var or enter it.")
        sys.exit(1)
    return api_key


def parse_tool_args(raw: str) -> dict:
    if not raw:
        return {}
    return json.loads(raw)


def new_conversation() -> list:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def is_memory_question(user_input: str) -> bool:
    text = user_input.lower()
    memory_patterns = (
        r"\bwhat do you remember\b",
        r"\bwhat have (i|we|you) researched\b",
        r"\bwhat (have|has) .* researched so far\b",
        r"\bresearched so far\b",
        r"\bresearch so far\b",
        r"\bprevious research\b",
        r"\bprior research\b",
        r"\bhave (i|we|you) researched\b",
        r"\bdo you have .* research\b",
        r"\bdo we have .* research\b",
        r"\bshow .*memor",
        r"\blist .*memor",
        r"\bsearch .*memor",
    )
    return any(re.search(pattern, text) for pattern in memory_patterns)


def extract_memory_query(user_input: str) -> str:
    text = user_input.lower()
    noise = (
        "do you have any",
        "do we have any",
        "have i",
        "have we",
        "previous",
        "prior",
        "research",
        "researched",
        "about",
        "memory",
        "memories",
        "remember",
        "so far",
        "what",
    )
    query = text
    for phrase in noise:
        query = query.replace(phrase, " ")
    query = re.sub(r"[^a-z0-9_./+-]+", " ", query)
    return " ".join(part for part in query.split() if len(part) >= 2)


def parse_wiki_evidence_ids(content: str) -> list[int]:
    ids = []
    for match in re.finditer(r"^evidence_ids:\s*(.+)$", content, re.MULTILINE):
        for raw_id in re.findall(r"\d+", match.group(1)):
            row_id = int(raw_id)
            if row_id not in ids:
                ids.append(row_id)
    return ids


def memory_query_terms(query: str) -> list[str]:
    return [
        term
        for term in re.findall(r"[a-z0-9_./+-]{3,}", query.lower())
        if term not in {"what", "does", "saved", "memory", "about", "with", "source", "summarize"}
    ]


def evidence_row_text(row: dict) -> str:
    return " ".join(
        str(row.get(field, ""))
        for field in ("claim", "evidence", "title", "source_url", "locator", "stance", "confidence")
    ).lower()


def rank_evidence_rows(rows: list[dict], query: str, linked_ids: set[int], limit: int = 8) -> list[dict]:
    terms = memory_query_terms(query)

    def row_score(row: dict) -> tuple[int, int, int]:
        row_id = int(row.get("id", 0))
        text = evidence_row_text(row)
        linked_bonus = 100 if row_id in linked_ids else 0
        term_score = sum(text.count(term) for term in terms)
        recency = row_id
        return (linked_bonus + term_score, linked_bonus, recency)

    unique_rows = {}
    for row in rows:
        row_id = row.get("id")
        if row_id is not None:
            unique_rows[int(row_id)] = row

    ranked = sorted(unique_rows.values(), key=row_score, reverse=True)
    return ranked[:limit]


def evidence_excerpt(row: dict, max_length: int = 220) -> str:
    text = str(row.get("evidence", "")).strip().replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_length:
        return text[: max_length - 3].rstrip() + "..."
    return text


def answer_memory_question(memory: EvidenceMemory, wiki: WikiMemory, user_input: str) -> None:
    query = extract_memory_query(user_input)
    general_summary = not query or "so far" in user_input.lower()
    if general_summary:
        pages = wiki.list_pages()
        evidence_results = memory.list_evidence(limit=10)
        if not pages and not evidence_results:
            print("\nBiggy:\nI do not have any saved research memory yet.\n")
            return

        print("\nBiggy:\nHere is the saved research memory so far. I did not search GitHub or papers for this.\n")
        if pages:
            print("Wiki pages:")
            for page in pages[:10]:
                page_data = wiki.read_page(page["slug"])
                title_match = re.search(r"^title:\s*(.+)$", page_data.get("content", ""), re.MULTILINE)
                title = title_match.group(1) if title_match else page["slug"]
                print(f"- {title} [{page['slug']}]")

        if evidence_results:
            print("\nRecent evidence:")
            for row in evidence_results[:10]:
                print(
                    f"- #{row['id']} {row['claim']} "
                    f"({row['stance']}, {row['confidence']})"
                )
                if row.get("source_url"):
                    print(f"  {row['source_url']}")
        print()
        return

    lookup_query = query or user_input
    wiki_results = wiki.search(lookup_query, limit=5)
    if wiki_results:
        max_score = max(item["score"] for item in wiki_results)
        wiki_results = [item for item in wiki_results if item["score"] >= max(1, max_score * 0.5)]

    wiki_pages = []
    linked_evidence_ids = []
    if wiki_results:
        for item in wiki_results:
            page = wiki.read_page(item["slug"])
            wiki_pages.append({"result": item, "page": page})
            for row_id in parse_wiki_evidence_ids(page.get("content", "")):
                if row_id not in linked_evidence_ids:
                    linked_evidence_ids.append(row_id)

    linked_rows = memory.get_evidence_by_ids(linked_evidence_ids, limit=20) if linked_evidence_ids else []
    search_rows = [] if linked_rows else memory.search_evidence(query=lookup_query, limit=8)
    evidence_results = rank_evidence_rows(
        [*linked_rows, *search_rows],
        lookup_query,
        set(linked_evidence_ids),
        limit=8,
    )

    if not wiki_results and not evidence_results:
        pages = wiki.list_pages()
        if not pages:
            print("\nBiggy:\nI do not have any saved research memory yet.\n")
            return
        print("\nBiggy:\nI have saved project memory, but nothing matched that query. Existing wiki pages:\n")
        for page in pages[:10]:
            print(f"- {page['slug']} ({page['path']})")
        print()
        return

    print("\nBiggy:\nHere is what I found in saved memory. I did not search GitHub or papers for this.\n")

    if wiki_results:
        print("Wiki memory:")
        for item_with_page in wiki_pages:
            item = item_with_page["result"]
            page = item_with_page["page"]
            title_match = re.search(r"^title:\s*(.+)$", page.get("content", ""), re.MULTILINE)
            title = title_match.group(1) if title_match else item["slug"]
            print(f"- {title} [{item['slug']}]")
            excerpt = item.get("excerpt", "").strip().splitlines()
            useful_lines = [
                line.strip()
                for line in excerpt
                if line.strip() and not line.startswith("---") and not line.startswith("updated_at:")
            ]
            for line in useful_lines[:6]:
                print(f"  {line[:180]}")

    if evidence_results:
        print("\nEvidence rows:")
        for row in evidence_results:
            print(
                f"- #{row['id']} {row['claim']} "
                f"({row['stance']}, {row['confidence']})"
            )
            if row.get("source_url"):
                print(f"  {row['source_url']}")
            excerpt = evidence_excerpt(row)
            if excerpt:
                print(f"  {excerpt}")

    print()


def message_to_record(message) -> dict:
    if isinstance(message, dict):
        role = message.get("role", "unknown")
        content = message.get("content", "")
        name = message.get("name", "")
    else:
        role = getattr(message, "role", "assistant")
        content = getattr(message, "content", "") or ""
        name = getattr(message, "name", "")

    tool_calls = []
    raw_tool_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
    if raw_tool_calls:
        for tool_call in raw_tool_calls:
            fn = tool_call.get("function") if isinstance(tool_call, dict) else getattr(tool_call, "function", None)
            if not fn:
                continue
            fn_name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
            tool_calls.append(fn_name)

    if content and len(content) > 4000:
        content = content[:4000] + "\n... truncated ..."

    return {
        "role": role,
        "name": name,
        "content": content,
        "tool_calls": tool_calls,
    }


def compact_session_messages(messages: list) -> list[dict]:
    records = [message_to_record(message) for message in messages if message_to_record(message)["role"] != "system"]
    return records[-80:]


def should_curate_session(messages: list, session_run_ids: list[str]) -> bool:
    non_system = [record for record in compact_session_messages(messages) if record["role"] != "system"]
    return bool(session_run_ids or len(non_system) > 2)


def curate_session_memory(
    *,
    client: OpenAI,
    memory: EvidenceMemory,
    wiki: WikiMemory,
    messages: list,
    session_run_ids: list[str],
) -> None:
    if not should_curate_session(messages, session_run_ids):
        print("\nNo research session content to curate.\n")
        return

    evidence_rows = []
    for run_id in session_run_ids:
        evidence_rows.extend(memory.list_evidence(run_id=run_id, limit=50))

    curator_input = {
        "session_run_ids": session_run_ids,
        "session_transcript": compact_session_messages(messages),
        "session_evidence": evidence_rows,
        "existing_wiki_pages": wiki.list_pages(),
    }
    curator_messages = [
        {"role": "system", "content": CURATOR_PROMPT},
        {
            "role": "user",
            "content": (
                "Curate the completed session into durable project wiki memory if useful.\n\n"
                f"{json.dumps(curator_input, ensure_ascii=False, indent=2)}"
            ),
        },
    ]

    print("\nCurating session memory...")
    for step in range(1, MAX_CURATOR_STEPS + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=curator_messages,
            tools=CURATOR_TOOLS,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            curator_messages.append(msg)
            print("Session memory curation complete.\n")
            return

        curator_messages.append(msg)
        for tool_call in msg.tool_calls:
            fn = tool_call.function
            args = parse_tool_args(fn.arguments)
            result = call_research_tool(memory, wiki, "", fn.name, args)
            print(f"  >> curator[{step}]: {fn.name}")
            curator_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    curator_messages.append(
        {
            "role": "user",
            "content": "Curator tool budget exhausted. Stop now and summarize any memory updates already made.",
        }
    )
    client.chat.completions.create(model=MODEL, messages=curator_messages, tool_choice="none")
    print("Session memory curation stopped at tool budget.\n")


def run_research_turn(
    *,
    client: OpenAI,
    memory: EvidenceMemory,
    wiki: WikiMemory,
    messages: list,
    user_input: str,
) -> str:
    run_id = memory.start_run()
    prior_memory = wiki.search(user_input, limit=3)
    messages.append(
        {
            "role": "user",
            "content": (
                f"Research run id: {run_id}\n\n"
                f"Question: {user_input}\n\n"
                "Relevant distilled project memory from previous chats:\n"
                f"{json.dumps(prior_memory, ensure_ascii=False, indent=2)}\n\n"
                "Use the research tools when evidence is needed. Save source-backed evidence before final synthesis. "
                "Do not update wiki memory directly; a curator will consolidate this session when /new is used."
            ),
        }
    )

    tool_steps = 0
    evidence_gate_used = False
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=RESEARCH_TOOLS,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            saved_evidence = memory.list_evidence(run_id=run_id, limit=3)
            if tool_steps > 0 and not saved_evidence and not evidence_gate_used:
                evidence_gate_used = True
                messages.append(msg)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You used research tools but saved no evidence. "
                            "If the tool results contain useful source-backed claims, call save_evidence now. "
                            "If they do not, answer that there is insufficient collected evidence."
                        ),
                    }
                )
                continue
            print(f"\nBiggy:\n{msg.content}\n")
            messages.append(msg)
            return run_id

        messages.append(msg)
        for tool_call in msg.tool_calls:
            tool_steps += 1
            fn = tool_call.function
            args = parse_tool_args(fn.arguments)

            if tool_steps > MAX_TOOL_STEPS:
                result = json.dumps(
                    {
                        "error": "tool budget exhausted",
                        "max_tool_steps": MAX_TOOL_STEPS,
                        "instruction": "Synthesize the answer from evidence already collected. State gaps clearly.",
                    }
                )
            else:
                result = call_research_tool(memory, wiki, run_id, fn.name, args)

            print(f"  >> tool[{tool_steps}]: {fn.name}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

        if tool_steps > MAX_TOOL_STEPS:
            saved_evidence = memory.list_evidence(run_id=run_id, limit=20)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool budget is exhausted. Produce the final answer now using only saved evidence below. "
                        "If the evidence is empty or weak, say that directly and do not invent citations.\n\n"
                        f"Saved evidence JSON:\n{json.dumps(saved_evidence, ensure_ascii=False, indent=2)}"
                    ),
                }
            )
            final_response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tool_choice="none",
            )
            final_msg = final_response.choices[0].message
            print(f"\nBiggy:\n{final_msg.content}\n")
            messages.append(final_msg)
            return run_id


def main() -> None:
    client = OpenAI(api_key=get_api_key(), base_url=QWEN_BASE_URL)
    memory = EvidenceMemory(os.environ.get("RESEARCH_MEMORY_DB", "research_memory.db"))
    wiki = WikiMemory(os.environ.get("PROJECT_WIKI_DIR", "project_memory/wiki"))
    messages = new_conversation()
    session_run_ids: list[str] = []

    print("\nCoding research agent ready. Type 'exit' to quit.\n")
    print(f"Model: {MODEL}")
    print(f"Tool budget per question: {MAX_TOOL_STEPS}")
    print(f"Curator tool budget: {MAX_CURATOR_STEPS}")
    print(f"Evidence DB: {memory.db_path}\n")
    print(f"Project wiki: {wiki.root_dir}\n")
    print("Commands: /new curates then starts a fresh chat, /new fast skips curation, /curate saves memory, /forget clears saved memory, /help shows commands.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() in ("/help", "help"):
            print(
                "\nCommands:\n"
                "  /new       Curate this session into wiki memory, then start a fresh chat.\n"
                "  /new fast  Start a fresh chat without curating this session.\n"
                "  /curate    Curate this session into wiki memory without clearing chat.\n"
                "  /forget    Delete saved SQLite evidence and wiki memory.\n"
                "  exit       Quit the agent.\n"
            )
            continue
        if user_input.lower() in ("/curate", "curate"):
            curate_session_memory(
                client=client,
                memory=memory,
                wiki=wiki,
                messages=messages,
                session_run_ids=session_run_ids,
            )
            continue
        if user_input.lower() in ("/new fast", "/new --no-curate", "new chat fast"):
            messages = new_conversation()
            session_run_ids = []
            print("\nStarted a new chat without curation. Previous messages will not be sent to Qwen.\n")
            continue
        if user_input.lower() in ("/new", "new chat", "start new chat"):
            curate_session_memory(
                client=client,
                memory=memory,
                wiki=wiki,
                messages=messages,
                session_run_ids=session_run_ids,
            )
            messages = new_conversation()
            session_run_ids = []
            print("Started a new chat. Previous messages will not be sent to Qwen.\n")
            continue
        if user_input.lower() in ("/forget", "/clear-memory", "clear memory"):
            deleted_evidence = memory.clear()
            deleted_pages = wiki.clear()
            messages = new_conversation()
            session_run_ids = []
            print(
                f"\nCleared {deleted_evidence} saved evidence notes, "
                f"{deleted_pages} wiki pages, and started a new chat.\n"
            )
            continue
        if is_memory_question(user_input):
            answer_memory_question(memory, wiki, user_input)
            continue
        if not user_input:
            continue
        run_id = run_research_turn(
            client=client,
            memory=memory,
            wiki=wiki,
            messages=messages,
            user_input=user_input,
        )
        session_run_ids.append(run_id)


if __name__ == "__main__":
    main()
