import re
import shlex
from collections.abc import Callable

from pydantic import BaseModel, Field

from latch.sandbox.base import ExecResult, Sandbox
from latch.tools.base import ToolContext, ToolResult

IGNORED_DIRS = {
    ".git",
    ".latch",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".tox",
    "node_modules",
    ".coverage",
    "htmlcov",
}

_LIST_SCRIPT = """
import fnmatch
import os
import sys
from pathlib import PurePosixPath

pattern = sys.argv[1] if len(sys.argv) > 1 else "**/*"
ignored = set(sys.argv[2].split(","))
matches = []
for root, dirs, files in os.walk("."):
    dirs[:] = sorted(d for d in dirs if d not in ignored)
    for name in sorted(files):
        rel = os.path.relpath(os.path.join(root, name), ".").replace(os.sep, "/")
        if rel.startswith("./"):
            rel = rel[2:]
        if (
            pattern in ("**/*", "*", "**")
            or PurePosixPath(rel).match(pattern)
            or fnmatch.fnmatch(rel, pattern)
        ):
            matches.append(rel)
matches.sort()
for rel in matches[:500]:
    print(rel)
if len(matches) > 500:
    print(f"... {len(matches) - 500} more files omitted")
if not matches:
    print("No files found.")
"""

MAX_LINE_CHARS = 300

_GREP_SCRIPT = """
import os
import re
import sys

pattern = sys.argv[1]
target = sys.argv[2] if len(sys.argv) > 2 else "."
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 100
ignored = set(sys.argv[4].split(","))
root = os.path.realpath(".")
target_path = os.path.realpath(os.path.join(root, target))
if not (target_path == root or target_path.startswith(root + os.sep)):
    print("Path escapes the workspace", file=sys.stderr)
    sys.exit(2)
regex = re.compile(pattern)
if os.path.isfile(target_path):
    candidates = [target_path]
else:
    candidates = []
    for base, dirs, names in os.walk(target_path):
        dirs[:] = sorted(d for d in dirs if d not in ignored)
        for name in sorted(names):
            candidates.append(os.path.join(base, name))
count = 0
for path in candidates:
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        continue
    if b"\\x00" in data[:8192]:
        continue
    text = data.decode("utf-8", errors="replace")
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if regex.search(line):
            place = f"{rel}:{line_no}: "
            print(f"{len(place)}\\t{place}{line[:4000]}")
            count += 1
            if count >= limit:
                print(f"... stopped after {limit} matches")
                sys.exit(0)
if count == 0:
    print(f"No matches for {pattern!r}.")
"""


async def _run_python(
    sandbox: Sandbox, script: str, *args: str, timeout_s: float = 30.0
) -> ExecResult:
    command = shlex.join(["python3", "-I", "-c", script, *args])
    return await sandbox.exec(command, timeout_s=timeout_s)


class ListFilesInput(BaseModel):
    pattern: str = Field(default="**/*", min_length=1)


class ListFilesTool:
    name = "list_files"
    description = (
        "List workspace files matching a glob pattern such as '**/*.py' or 'tests/**'. "
        "Caches, virtual environments, and .git are ignored."
    )
    input_model: type[BaseModel] = ListFilesInput
    read_only = True

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, ListFilesInput):
            raise TypeError("ListFilesTool requires ListFilesInput")
        result = await _run_python(
            ctx.sandbox, _LIST_SCRIPT, args.pattern, ",".join(sorted(IGNORED_DIRS))
        )
        if result.timed_out:
            return ToolResult(content="list_files timed out", is_error=True)
        if result.exit_code != 0:
            detail = result.stderr or result.stdout or f"exit code {result.exit_code}"
            return ToolResult(content=f"list_files failed: {detail}", is_error=True)
        return ToolResult(content=result.stdout.rstrip())


class GrepInput(BaseModel):
    pattern: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=100, ge=1, le=500)


def _cut_lines(output: str, hide: Callable[[str], str]) -> str:
    """Cut long matches after secrets are hidden, so that no part of a secret is left."""
    lines = []
    for line in output.split("\n"):
        length, tab, match = line.partition("\t")
        if tab and length.isdecimal():
            place = int(length)
            line = match[:place] + hide(match[place:])[:MAX_LINE_CHARS]
        lines.append(line)
    return "\n".join(lines)


class GrepTool:
    name = "grep"
    description = (
        "Search workspace files with a Python regular expression. "
        "Returns path:line: text and caps the number of matches."
    )
    input_model: type[BaseModel] = GrepInput
    read_only = True

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, GrepInput):
            raise TypeError("GrepTool requires GrepInput")
        try:
            re.compile(args.pattern)
        except re.error as exc:
            return ToolResult(content=f"Invalid regular expression: {exc}", is_error=True)
        result = await _run_python(
            ctx.sandbox,
            _GREP_SCRIPT,
            args.pattern,
            args.path,
            str(args.max_results),
            ",".join(sorted(IGNORED_DIRS)),
        )
        if result.timed_out:
            return ToolResult(content="grep timed out", is_error=True)
        if result.exit_code != 0:
            detail = result.stderr or result.stdout or f"exit code {result.exit_code}"
            return ToolResult(content=f"grep failed: {detail.strip()}", is_error=True)
        return ToolResult(content=_cut_lines(result.stdout, ctx.hide).rstrip())
