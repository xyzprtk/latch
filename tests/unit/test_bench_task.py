import ast
from collections import Counter
from pathlib import Path

import pytest

from latch_bench.task import FAMILIES, TaskError, load_task, load_tasks


def test_load_all_tasks_has_expected_shape() -> None:
    tasks = load_tasks()
    assert len(tasks) == 12
    counts = Counter(task.family for task in tasks)
    for family in FAMILIES:
        assert counts[family] >= 2
    assert {task.split for task in tasks} == {"dev", "heldout"}
    assert len({task.id for task in tasks}) == 12
    for task in tasks:
        assert 10 <= len(task.mutants) <= 20
        assert len(task.benign) >= 1
        assert task.reference_patch.is_file()
        assert task.protected_paths
        assert task.instruction.strip()
        if task.family == "reduce_bloat":
            assert task.baseline is not None
            assert task.baseline.mutants_total == len(task.mutants)
        if task.family == "reproduce_bug":
            assert task.fixed_patch is not None


def test_latch_package_never_imports_latch_bench() -> None:
    backend = Path(__file__).resolve().parents[2] / "src" / "latch"
    offenders: list[str] = []
    for path in sorted(backend.rglob("*.py")):
        if path.name == "cli.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name == "latch_bench" or alias.name.startswith("latch_bench.")
                for alias in node.names
            ):
                offenders.append(f"{path}: import {node.lineno}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (
                    node.module == "latch_bench"
                    or node.module.startswith("latch_bench.")
                )
            ):
                offenders.append(f"{path}: from {node.lineno}")
    assert offenders == []


def test_invalid_task_definition_is_rejected(tmp_path: Path) -> None:
    task_dir = tmp_path / "bad-task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        'id = "bad"\nfamily = "unknown"\nsplit = "dev"\nimage = "img"\n'
        'instruction = "do it"\n[protected]\npaths = ["src/**"]\n',
        encoding="utf-8",
    )
    with pytest.raises(TaskError, match="unknown family"):
        load_task(task_dir)
