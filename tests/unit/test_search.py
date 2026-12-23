from pathlib import Path

from latch.sandbox.local import LocalSandbox
from latch.tools.base import SessionToolState, ToolContext
from latch.tools.search import GrepInput, GrepTool, ListFilesInput, ListFilesTool


def _context(tmp_path: Path) -> ToolContext:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "src" / "a.py").write_text("needle = 1\n", encoding="utf-8")
    (workspace / "src" / "b.txt").write_text("nothing\n", encoding="utf-8")
    (workspace / "tests" / "test_a.py").write_text(
        "from src.a import needle\n\ndef test_x():\n    assert needle == 1\n",
        encoding="utf-8",
    )
    (workspace / ".git").mkdir()
    (workspace / ".git" / "hidden.py").write_text("needle\n", encoding="utf-8")
    (workspace / ".venv").mkdir()
    (workspace / ".venv" / "dep.py").write_text("needle\n", encoding="utf-8")
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__" / "x.pyc").write_bytes(b"needle\x00")
    return ToolContext(
        session_id="s",
        sandbox=LocalSandbox(workspace),
        state=SessionToolState(),
    )


async def test_list_files_glob_and_ignored_directories(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    tool = ListFilesTool()
    result = await tool.run(ListFilesInput(pattern="**/*.py"), ctx)
    assert result.is_error is False
    assert result.content.splitlines() == ["src/a.py", "tests/test_a.py"]

    tests = await tool.run(ListFilesInput(pattern="tests/**"), ctx)
    assert tests.content.splitlines() == ["tests/test_a.py"]

    none = await tool.run(ListFilesInput(pattern="*.md"), ctx)
    assert none.content == "No files found."


async def test_grep_matches_ignores_caches_and_caps_results(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    tool = GrepTool()
    result = await tool.run(GrepInput(pattern="needle"), ctx)
    assert result.is_error is False
    assert "src/a.py:1: needle = 1" in result.content
    assert "tests/test_a.py:1: from src.a import needle" in result.content
    assert ".git/hidden.py" not in result.content
    assert ".venv/dep.py" not in result.content
    assert "__pycache__" not in result.content

    capped = await tool.run(GrepInput(pattern="needle", max_results=1), ctx)
    assert "stopped after 1 matches" in capped.content

    no_match = await tool.run(GrepInput(pattern="missing"), ctx)
    assert "No matches" in no_match.content


async def test_grep_invalid_regex_and_path_escape(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    tool = GrepTool()
    invalid = await tool.run(GrepInput(pattern="["), ctx)
    assert invalid.is_error is True
    assert "Invalid regular expression" in invalid.content

    escaped = await tool.run(GrepInput(pattern="x", path="../outside"), ctx)
    assert escaped.is_error is True
    assert "escapes the workspace" in escaped.content
