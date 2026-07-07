import argparse
import shutil
import subprocess
import time
from pathlib import Path


SOURCE_FILES = [
    "agent.py",
    "memory.py",
    "research_tools.py",
    "wiki_memory.py",
    "requirements.txt",
    "requirements-dev.txt",
    "pytest.ini",
    "README.md",
    ".gitignore",
    "save_model_version.py",
]


def slugify(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value)
    parts = [part for part in cleaned.split("-") if part]
    return "-".join(parts)


def git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "unknown"
    return result.stdout.strip()


def ignore_generated(_directory: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name == "__pycache__"
        or name.endswith(".pyc")
        or name == "reports"
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Save a named research-agent model version.")
    parser.add_argument("name", help="Short version name, e.g. cross-chat-memory")
    parser.add_argument("--version", required=True, help="Version number, e.g. 0.2")
    parser.add_argument("--notes", default="", help="One-line description of the improvement")
    args = parser.parse_args()

    version_name = f"biggy-research-agent-v{args.version}-{slugify(args.name)}"
    target = Path("model_versions") / version_name
    target.mkdir(parents=True, exist_ok=False)

    copied = []
    for source_name in SOURCE_FILES:
        source = Path(source_name)
        if source.exists():
            shutil.copy2(source, target / source.name)
            copied.append(source_name)

    tests_source = Path("tests")
    if tests_source.exists():
        shutil.copytree(tests_source, target / "tests", ignore=ignore_generated)
        copied.append("tests/")

    evals_source = Path("evals")
    if evals_source.exists():
        shutil.copytree(evals_source, target / "evals", ignore=ignore_generated)
        copied.append("evals/")

    version_doc = target / "VERSION.md"
    version_doc.write_text(
        "\n".join(
            [
                f"# {version_name}",
                "",
                "## Notes",
                "",
                args.notes or "No notes provided.",
                "",
                "## Metadata",
                "",
                f"- saved_at: {int(time.time())}",
                f"- git_commit: {git_commit()}",
                "- base_model: qwen-plus",
                "",
                "## Source Snapshot",
                "",
                *[f"- `{name}`" for name in copied],
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(target)


if __name__ == "__main__":
    main()
