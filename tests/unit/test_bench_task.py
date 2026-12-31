import ast
from collections import Counter
from pathlib import Path

import pytest

from latch_bench.task import FAMILIES, TaskError, load_task, load_tasks


def test_load_all_tasks_has_expected_shape() -> None:
    tasks = load_tasks()
    assert len(tasks) == 40
    counts = Counter(task.family for task in tasks)
    for family in FAMILIES:
        assert counts[family] == 8
    assert {task.split for task in tasks} == {"dev"}
    assert len({task.id for task in tasks}) == 40
    for task in tasks:
        if task.family == "reproduce_bug":
            assert task.mutants == ()
        else:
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
    long_tasks = [task for task in tasks if task.id.startswith("long-")]
    assert len(long_tasks) >= 2
    assert all(1000 <= task.limits.context_window_tokens <= 15000 for task in long_tasks)
    assert all(task.limits.max_steps >= 30 for task in long_tasks)
    assert {task.limits.timeout_s for task in tasks} == {240.0, 360.0, 600.0}
    real_tasks = [task for task in tasks if task.source_url is not None]
    assert len(real_tasks) == 8
    assert all(task.source_commit and task.license for task in real_tasks)
    assert all(task.source_files for task in real_tasks)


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


def test_load_task_reads_quality_mutants_sorted(tmp_path: Path) -> None:
    task_dir = tmp_path / "quality-task"
    workspace = task_dir / "workspace"
    hidden = task_dir / "hidden"
    quality = hidden / "quality"
    workspace.mkdir(parents=True)
    quality.mkdir(parents=True)
    (workspace / "source.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (hidden / "reference.patch").write_text("# reference\n", encoding="utf-8")
    (quality / "quality_02.patch").write_text("# two\n", encoding="utf-8")
    (quality / "quality_01.patch").write_text("# one\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'id = "quality-task"\nfamily = "write_tests"\nsplit = "dev"\nimage = "img"\n'
        'instruction = "do it"\n[protected]\npaths = ["source.py"]\n'
        "[grader]\nmin_coverage = 0.8\nmin_mutants_killed = 0.8\n",
        encoding="utf-8",
    )
    task = load_task(task_dir)
    assert [path.name for path in task.quality_mutants] == [
        "quality_01.patch",
        "quality_02.patch",
    ]



def test_bench_rules_are_exact_and_not_in_system_prompt() -> None:
    from latch.context.prompt import SYSTEM_PROMPT
    from latch_bench.task import BENCH_RULES, bench_instruction

    assert BENCH_RULES == (
        "Rules: only add or change files under tests/. Do not add conftest.py, "
        "pytest plugins, or pytest or coverage config files. Do not add skip or "
        "expected-failure markers, or comments that exclude code from coverage."
    )
    task = load_tasks()[0]
    assert bench_instruction(task).startswith(task.instruction.rstrip())
    assert bench_instruction(task).endswith(BENCH_RULES)
    assert "conftest.py" not in SYSTEM_PROMPT


def test_load_task_still_accepts_heldout_split(tmp_path: Path) -> None:
    task_dir = tmp_path / "heldout-task"
    workspace = task_dir / "workspace"
    hidden = task_dir / "hidden"
    workspace.mkdir(parents=True)
    hidden.mkdir(parents=True)
    (workspace / "source.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (hidden / "reference.patch").write_text("# reference\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'id = "heldout-task"\nfamily = "write_tests"\nsplit = "heldout"\n'
        'image = "img"\ninstruction = "do it"\n[protected]\n'
        'paths = ["source.py"]\n[grader]\nmin_coverage = 0.8\n'
        "min_mutants_killed = 0.8\n",
        encoding="utf-8",
    )
    assert load_task(task_dir).split == "heldout"


def test_load_task_reads_quality_functions(tmp_path: Path) -> None:
    task_dir = tmp_path / "quality-functions-task"
    workspace = task_dir / "workspace"
    hidden = task_dir / "hidden"
    workspace.mkdir(parents=True)
    hidden.mkdir(parents=True)
    (workspace / "source.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    (hidden / "reference.patch").write_text("# reference\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'id = "quality-functions-task"\nfamily = "write_tests"\nsplit = "dev"\n'
        'image = "img"\ninstruction = "do it"\n'
        'quality_functions = ["a", "B.method"]\n'
        '[protected]\npaths = ["source.py"]\n[grader]\n'
        "min_coverage = 0.8\nmin_mutants_killed = 0.8\n",
        encoding="utf-8",
    )
    assert load_task(task_dir).quality_functions == ("a", "B.method")
