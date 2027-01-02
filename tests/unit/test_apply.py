import ast
import shlex
import subprocess
from pathlib import Path
from typing import get_args

import pytest

from latch.apply import Verification, apply_command, decide_apply, patch_digest
from latch.core.events import StopReason

SRC = Path(__file__).resolve().parents[2] / "src"
PATCH = "the patch"
STOP_REASONS = get_args(StopReason.__value__)
PASSED = Verification(verdict="passed", patch_sha256=patch_digest(PATCH))


def test_verified_completed_change_is_allowed() -> None:
    decision = decide_apply("completed", ["tests/test_a.py"], PATCH, PASSED, [])
    assert decision.allowed


@pytest.mark.parametrize(
    "stop_reason", [*(r for r in STOP_REASONS if r != "completed"), "something_new", ""]
)
def test_unfinished_or_unknown_runs_are_blocked_even_when_verified(stop_reason: str) -> None:
    decision = decide_apply(stop_reason, ["tests/test_a.py"], PATCH, PASSED, [])
    assert not decision.allowed
    assert "did not finish" in decision.reason


@pytest.mark.parametrize(
    ("changed", "verification", "reason"),
    [
        ([], PASSED, "no changes"),
        (["a.py"], None, "not been verified"),
        (["a.py"], Verification("rejected", patch_digest(PATCH)), "rejected"),
        (["a.py"], Verification("inconclusive", patch_digest(PATCH)), "inconclusive"),
        (["a.py"], Verification("passed", patch_digest("another patch")), "different changes"),
    ],
)
def test_completed_runs_need_a_matching_pass(
    changed: list[str], verification: Verification | None, reason: str
) -> None:
    decision = decide_apply("completed", changed, PATCH, verification, [])
    assert not decision.allowed
    assert reason in decision.reason


def test_only_one_place_uses_the_writer() -> None:
    uses = [
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if getattr(node, "id", getattr(node, "attr", "")) == "apply_workspace"
    ]
    assert uses == ["latch/cli.py"]


@pytest.mark.parametrize("folder", [".", "packages/my shop"])
def test_apply_command_works_from_a_repository_and_its_subfolders(
    tmp_path: Path, folder: str
) -> None:
    repo = tmp_path / "repo"
    source = repo / folder
    source.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    patch = tmp_path / "patch.diff"
    patch.write_text(
        "diff --git a/__init__.py b/__init__.py\nnew file mode 100644\n", encoding="utf-8"
    )
    subprocess.run(shlex.split(apply_command(source, patch)), check=True)
    assert (source / "__init__.py").read_bytes() == b""


def test_apply_command_works_in_a_linked_worktree(tmp_path: Path) -> None:
    (tmp_path / "tree" / "pkg").mkdir(parents=True)
    (tmp_path / "tree" / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    assert "--directory=pkg" in apply_command(tmp_path / "tree" / "pkg", tmp_path / "p.diff")


def test_apply_command_ignores_git_whitespace_settings(tmp_path: Path) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "config", "apply.whitespace", "fix"], check=True)
    patch = tmp_path / "patch.diff"
    patch.write_text(
        "diff --git a/a.py b/a.py\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/a.py\n@@ -0,0 +1 @@\n+x = 1  \n",
        encoding="utf-8",
    )
    subprocess.run(shlex.split(apply_command(source, patch)), check=True)
    assert (source / "a.py").read_text(encoding="utf-8") == "x = 1  \n"


def test_files_to_merge_by_hand_block_a_verified_change() -> None:
    decision = decide_apply("completed", ["a.py", "b.py"], PATCH, PASSED, ["a.py"])
    assert not decision.allowed
    assert "merging by hand" in decision.reason


def test_apply_command_ignores_git_line_ending_settings(tmp_path: Path) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "config", "core.autocrlf", "true"], check=True)
    patch = tmp_path / "patch.diff"
    patch.write_text(
        "diff --git a/a.py b/a.py\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/a.py\n@@ -0,0 +1 @@\n+x = 1\n",
        encoding="utf-8",
    )
    subprocess.run(shlex.split(apply_command(source, patch)), check=True)
    assert (source / "a.py").read_bytes() == b"x = 1\n"
