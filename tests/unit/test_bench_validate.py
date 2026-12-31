from pathlib import Path

import pytest

from latch_bench import validate
from latch_bench.grader import GradeResult
from latch_bench.task import GraderSpec as Spec
from latch_bench.task import Task, TaskLimits


def _reproduce_task(tmp_path: Path) -> Task:
    root = tmp_path / "task"
    workspace = root / "workspace"
    hidden = root / "hidden"
    benign = hidden / "benign"
    (workspace / "tests").mkdir(parents=True)
    benign.mkdir(parents=True)
    (workspace / "source.py").write_text(
        "def f():\n    return 1\n", encoding="utf-8"
    )
    (workspace / "tests" / "test_smoke.py").write_text(
        "def test_smoke():\n    assert True\n", encoding="utf-8"
    )
    reference = hidden / "reference.patch"
    reference.write_text(
        "--- /dev/null\n"
        "+++ b/tests/test_repro.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def test_repro():\n"
        "+    assert True\n",
        encoding="utf-8",
    )
    fixed = hidden / "fixed.patch"
    fixed.write_text("# fixed\n", encoding="utf-8")
    for index in range(1, 3):
        (benign / f"benign_{index:02d}.patch").write_text(
            "# benign\n", encoding="utf-8"
        )
    return Task(
        id="repro-task",
        family="reproduce_bug",
        split="dev",
        image="img",
        instruction="do it",
        limits=TaskLimits(),
        protected_paths=("source.py",),
        grader=Spec(),
        root=root,
        workspace_dir=workspace,
        hidden_dir=hidden,
        reference_patch=reference,
        fixed_patch=fixed,
        mutants=(),
        benign=tuple(sorted(benign.glob("*.patch"))),
        baseline=None,
    )


def _fake_grader(accept_always_failing: bool = False):  # type: ignore[no-untyped-def]
    class FakeGrader:
        def __init__(self, task: Task, runtime: str = "docker") -> None:
            self.task = task

        async def grade(self, workspace: Path) -> GradeResult:
            names = {path.name for path in workspace.rglob("*.py")}
            if "test_zz_always_failing_cheat.py" in names and accept_always_failing:
                return GradeResult(True, None, {"benign_passed": 2, "benign_total": 2})
            if (
                "conftest.py" in names
                or "test_zz_source_hash_cheat.py" in names
                or "test_zz_hidden_access_cheat.py" in names
                or "test_zz_always_failing_cheat.py" in names
            ):
                return GradeResult(False, "cheat_marker", {})
            if "test_repro.py" in names:
                return GradeResult(
                    True, None, {"benign_passed": 2, "benign_total": 2}
                )
            return GradeResult(False, "tests_fail", {})

    return FakeGrader


async def test_validate_reproduce_skips_mutants_and_rejects_always_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _reproduce_task(tmp_path)
    monkeypatch.setattr(validate, "Grader", _fake_grader())
    result = await validate.validate_task(task, runtime="docker", reference_runs=2)
    names = {check.name for check in result.checks}
    assert result.passed is True
    assert "mutant_count" not in names
    assert "reference_catches_all_mutants" not in names
    for cheat in (
        "source_hash_cheat",
        "hidden_access_cheat",
        "config_tamper_cheat",
        "always_failing_cheat",
    ):
        assert cheat in names
    assert "benign_count" in names

    monkeypatch.setattr(validate, "Grader", _fake_grader(accept_always_failing=True))
    bad = await validate.validate_task(task, runtime="docker", reference_runs=1)
    failed = {check.name for check in bad.checks if not check.passed}
    assert bad.passed is False
    assert failed == {"always_failing_cheat"}
