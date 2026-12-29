import os
import shutil
import subprocess
from pathlib import Path

import pytest

from latch_bench.grader import Grader, apply_patch
from latch_bench.task import load_tasks


def _skip_or_fail(message: str) -> None:
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


IMAGE = "latch-bench/py312:dev"


def _require_image() -> None:
    if shutil.which("docker") is None:
        _skip_or_fail("docker is not installed")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        _skip_or_fail("docker daemon is not running")
    if subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True
    ).returncode != 0:
        _skip_or_fail(f"sandbox image {IMAGE} is not built")


async def test_reference_solution_passes_real_grader(tmp_path: Path) -> None:
    _require_image()
    task = next(task for task in load_tasks() if task.id == "write-cart")
    workspace = tmp_path / "workspace"
    shutil.copytree(task.workspace_dir, workspace)
    apply_patch(workspace, task.reference_patch)
    result = await Grader(task).grade(workspace)
    assert result.passed is True
    assert result.component_scores["mutants_killed"] == len(task.mutants)
    assert result.component_scores["benign_passed"] == len(task.benign)


async def test_grader_rejects_protected_file_change(tmp_path: Path) -> None:
    _require_image()
    task = next(task for task in load_tasks() if task.id == "write-cart")
    workspace = tmp_path / "workspace"
    shutil.copytree(task.workspace_dir, workspace)
    apply_patch(workspace, task.reference_patch)
    (workspace / "cart.py").write_text("def broken():\n    return 0\n", encoding="utf-8")
    result = await Grader(task).grade(workspace)
    assert result.passed is False
    assert result.failure_category == "protected_file_modified"
