import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from memory import EvidenceMemory
from wiki_memory import WikiMemory


MAX_TOOL_CHARS = 12000


def _json(data: Any) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if len(text) > MAX_TOOL_CHARS:
        return text[:MAX_TOOL_CHARS] + "\n... truncated ..."
    return text


def _request_json(url: str, headers: dict[str, str] | None = None) -> Any:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _request_text(url: str, headers: dict[str, str] | None = None) -> str:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", errors="replace")


def _github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "qwen-coding-research-agent",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _github_search_url(kind: str, query: str, limit: int) -> str:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "per_page": max(1, min(limit, 20)),
        }
    )
    return f"https://api.github.com/search/{kind}?{params}"


def github_search_repositories(query: str, limit: int = 5) -> str:
    data = _request_json(_github_search_url("repositories", query, limit), _github_headers())
    results = []
    for item in data.get("items", [])[:limit]:
        results.append(
            {
                "full_name": item.get("full_name"),
                "description": item.get("description"),
                "url": item.get("html_url"),
                "stars": item.get("stargazers_count"),
                "language": item.get("language"),
                "updated_at": item.get("updated_at"),
            }
        )
    return _json({"results": results})


def github_search_code(query: str, repo: str = "", limit: int = 5) -> str:
    search_query = query
    if repo:
        search_query = f"{query} repo:{repo}"
    data = _request_json(_github_search_url("code", search_query, limit), _github_headers())
    results = []
    for item in data.get("items", [])[:limit]:
        repository = item.get("repository") or {}
        results.append(
            {
                "name": item.get("name"),
                "path": item.get("path"),
                "repo": repository.get("full_name"),
                "url": item.get("html_url"),
                "score": item.get("score"),
            }
        )
    return _json({"results": results})


def github_search_issues(query: str, repo: str = "", state: str = "all", limit: int = 5) -> str:
    search_query = query
    if repo:
        search_query = f"{query} repo:{repo}"
    if state in {"open", "closed"}:
        search_query = f"{search_query} state:{state}"
    data = _request_json(_github_search_url("issues", search_query, limit), _github_headers())
    results = []
    for item in data.get("items", [])[:limit]:
        results.append(
            {
                "title": item.get("title"),
                "url": item.get("html_url"),
                "state": item.get("state"),
                "created_at": item.get("created_at"),
                "updated_at": item.get("updated_at"),
                "is_pr": "pull_request" in item,
            }
        )
    return _json({"results": results})


def github_fetch_file(
    repo: str,
    path: str,
    ref: str = "main",
    start_line: int = 1,
    end_line: int = 220,
) -> str:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return _json({"error": "repo must look like owner/name"})
    path = path.lstrip("/")
    encoded_path = "/".join(urllib.parse.quote(part) for part in path.split("/"))
    encoded_ref = urllib.parse.quote(ref or "main")
    url = f"https://raw.githubusercontent.com/{repo}/{encoded_ref}/{encoded_path}"
    text = _request_text(url, {"User-Agent": "qwen-coding-research-agent"})
    lines = text.splitlines()
    start = max(1, start_line)
    end = max(start, min(end_line, len(lines)))
    selected = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[start - 1:end], start))
    return _json(
        {
            "repo": repo,
            "path": path,
            "ref": ref,
            "url": f"https://github.com/{repo}/blob/{ref}/{path}",
            "line_range": [start, end],
            "content": selected,
        }
    )


def scholar_search_papers(query: str, limit: int = 5) -> str:
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, min(limit, 10)),
            "sortBy": "relevance",
        }
    )
    xml_text = _request_text(f"https://export.arxiv.org/api/query?{params}")
    root = ET.fromstring(xml_text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results = []
    for entry in root.findall("atom:entry", ns):
        links = [
            {"href": link.attrib.get("href"), "type": link.attrib.get("type")}
            for link in entry.findall("atom:link", ns)
        ]
        pdf_url = next((link["href"] for link in links if link.get("type") == "application/pdf"), "")
        results.append(
            {
                "title": " ".join((entry.findtext("atom:title", default="", namespaces=ns)).split()),
                "authors": [
                    author.findtext("atom:name", default="", namespaces=ns)
                    for author in entry.findall("atom:author", ns)
                ],
                "published": entry.findtext("atom:published", default="", namespaces=ns),
                "updated": entry.findtext("atom:updated", default="", namespaces=ns),
                "url": entry.findtext("atom:id", default="", namespaces=ns),
                "pdf_url": pdf_url,
                "summary": " ".join((entry.findtext("atom:summary", default="", namespaces=ns)).split()),
            }
        )
    return _json({"provider": "arxiv", "results": results})


def save_evidence(memory: EvidenceMemory, run_id: str, args: dict[str, Any]) -> str:
    required = ["claim", "evidence", "source_type"]
    missing = [name for name in required if not args.get(name)]
    if missing:
        return _json({"error": f"missing required fields: {', '.join(missing)}"})
    result = memory.save_evidence(
        run_id=run_id,
        claim=args["claim"],
        evidence=args["evidence"],
        source_type=args["source_type"],
        source_url=args.get("source_url", ""),
        title=args.get("title", ""),
        locator=args.get("locator", ""),
        stance=args.get("stance", "supports"),
        confidence=args.get("confidence", "medium"),
        metadata=args.get("metadata", {}),
    )
    return _json({"saved": result})


def list_evidence(memory: EvidenceMemory, run_id: str, args: dict[str, Any]) -> str:
    rows = memory.list_evidence(
        run_id=run_id if args.get("current_run_only", True) else None,
        claim_query=args.get("claim_query", ""),
        limit=args.get("limit", 20),
    )
    claims = memory.summarize_claims(run_id=run_id if args.get("current_run_only", True) else None)
    return _json({"claims": claims, "evidence": rows})


def wiki_search_memory(wiki: WikiMemory, args: dict[str, Any]) -> str:
    return _json({"pages": wiki.search(args["query"], args.get("limit", 5))})


def wiki_read_page(wiki: WikiMemory, args: dict[str, Any]) -> str:
    return _json(wiki.read_page(args["slug"]))


def wiki_update_page(wiki: WikiMemory, args: dict[str, Any]) -> str:
    return _json(
        wiki.update_page(
            slug=args["slug"],
            title=args["title"],
            content=args["content"],
            update_note=args.get("update_note", ""),
            evidence_ids=args.get("evidence_ids", []),
        )
    )


def wiki_list_pages(wiki: WikiMemory, args: dict[str, Any]) -> str:
    return _json({"pages": wiki.list_pages()[: args.get("limit", 50)]})


RESEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "github_search_repositories",
            "description": "Search GitHub repositories by name, topic, README, or description. Use to identify likely implementation repos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_search_code",
            "description": "Search GitHub code. Prefer scoped searches with repo when investigating a known implementation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "repo": {"type": "string", "description": "Optional owner/name repository scope."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query", "repo", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_fetch_file",
            "description": "Fetch a line range from a GitHub file. Use after code search to inspect implementation evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/name"},
                    "path": {"type": "string"},
                    "ref": {"type": "string", "description": "branch, tag, or commit SHA"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["repo", "path", "ref", "start_line", "end_line"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_search_issues",
            "description": "Search GitHub issues and pull requests for implementation discussion, bugs, benchmarks, and design tradeoffs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "repo": {"type": "string", "description": "Optional owner/name repository scope."},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query", "repo", "state", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scholar_search_papers",
            "description": "Search academic papers. Current implementation uses arXiv; replace this adapter with Scholar MCP when available.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_evidence",
            "description": "Save a source-backed claim, including support or contradiction, before final synthesis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence": {"type": "string"},
                    "source_type": {"type": "string", "enum": ["paper", "github_file", "github_issue", "github_pr", "github_repo", "other"]},
                    "source_url": {"type": "string"},
                    "title": {"type": "string"},
                    "locator": {"type": "string", "description": "File path, line range, section, issue number, or other locator."},
                    "stance": {"type": "string", "enum": ["supports", "contradicts", "unclear"]},
                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "metadata": {"type": "object"},
                },
                "required": ["claim", "evidence", "source_type", "source_url", "title", "locator", "stance", "confidence", "metadata"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_evidence",
            "description": "List saved evidence and claim conflict counts for the current research run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claim_query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "current_run_only": {"type": "boolean"},
                },
                "required": ["claim_query", "limit", "current_run_only"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_search_memory",
            "description": "Search distilled cross-chat project memory pages. Use this before new research when prior project context may exist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query", "limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_read_page",
            "description": "Read a distilled project memory wiki page by slug.",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                },
                "required": ["slug"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_update_page",
            "description": "Create or replace a distilled cross-chat project memory page after evidence-backed research. Include current beliefs, sources, contradictions, and open questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "description": "Short topic slug, e.g. kv-cache or repo-vllm."},
                    "title": {"type": "string"},
                    "content": {"type": "string", "description": "Full Markdown page body."},
                    "update_note": {"type": "string"},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                },
                "required": ["slug", "title", "content", "update_note", "evidence_ids"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_list_pages",
            "description": "List existing project memory wiki pages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["limit"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
]

RESEARCH_TOOL_NAMES = {
    "github_search_repositories",
    "github_search_code",
    "github_fetch_file",
    "github_search_issues",
    "scholar_search_papers",
    "save_evidence",
    "list_evidence",
    "wiki_search_memory",
    "wiki_read_page",
    "wiki_list_pages",
}

CURATOR_TOOL_NAMES = {
    "list_evidence",
    "wiki_search_memory",
    "wiki_read_page",
    "wiki_update_page",
    "wiki_list_pages",
}


def _tool_name(tool: dict[str, Any]) -> str:
    return tool["function"]["name"]


ALL_TOOLS = RESEARCH_TOOLS
RESEARCH_TOOLS = [tool for tool in ALL_TOOLS if _tool_name(tool) in RESEARCH_TOOL_NAMES]
CURATOR_TOOLS = [tool for tool in ALL_TOOLS if _tool_name(tool) in CURATOR_TOOL_NAMES]


def call_research_tool(
    memory: EvidenceMemory,
    wiki: WikiMemory,
    run_id: str,
    name: str,
    args: dict[str, Any],
) -> str:
    try:
        if name == "github_search_repositories":
            return github_search_repositories(args["query"], args.get("limit", 5))
        if name == "github_search_code":
            return github_search_code(args["query"], args.get("repo", ""), args.get("limit", 5))
        if name == "github_fetch_file":
            return github_fetch_file(
                args["repo"],
                args["path"],
                args.get("ref", "main"),
                args.get("start_line", 1),
                args.get("end_line", 220),
            )
        if name == "github_search_issues":
            return github_search_issues(
                args["query"],
                args.get("repo", ""),
                args.get("state", "all"),
                args.get("limit", 5),
            )
        if name == "scholar_search_papers":
            return scholar_search_papers(args["query"], args.get("limit", 5))
        if name == "save_evidence":
            return save_evidence(memory, run_id, args)
        if name == "list_evidence":
            return list_evidence(memory, run_id, args)
        if name == "wiki_search_memory":
            return wiki_search_memory(wiki, args)
        if name == "wiki_read_page":
            return wiki_read_page(wiki, args)
        if name == "wiki_update_page":
            return wiki_update_page(wiki, args)
        if name == "wiki_list_pages":
            return wiki_list_pages(wiki, args)
        return _json({"error": f"unknown tool: {name}"})
    except Exception as exc:
        return _json({"error": str(exc), "tool": name})
