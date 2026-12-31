from datetime import UTC, datetime
from pathlib import Path

import pytest

from latch_bench.grader import VariantRun
from latch_bench.mutate import generate_candidates, make_patch
from latch_bench.quality import (
    QualityError,
    QualityMutationSummary,
    _module_imports,
    make_quality_mutants,
)
from latch_bench.runner import TrialRecord, append_record
from latch_bench.task import GraderSpec as Spec
from latch_bench.task import Task, TaskLimits

SOURCE = (
    "def a(x):\n"
    "    if x > 10:\n"
    "        return x + 1\n"
    "    raise ValueError('bad')\n"
)


def _task(tmp_path: Path, task_id: str = "write-task") -> Task:
    root = tmp_path / task_id
    workspace = root / "workspace"
    hidden = root / "hidden"
    (workspace / "tests").mkdir(parents=True)
    hidden.mkdir(parents=True)
    (workspace / "source.py").write_text(SOURCE, encoding="utf-8")
    (workspace / "tests" / "test_smoke.py").write_text(
        "def test_smoke():\n    assert True\n", encoding="utf-8"
    )
    reference = hidden / "reference.patch"
    original = "def test_smoke():\n    assert True\n"
    updated = original + "\n\ndef test_full():\n    assert True\n"
    reference.write_text(
        make_patch(original, updated, "tests/test_smoke.py"), encoding="utf-8"
    )
    (root / "task.toml").write_text(
        f'id = "{task_id}"\n'
        'family = "write_tests"\n'
        'split = "dev"\n'
        'image = "img"\n'
        'instruction = "do it"\n\n'
        "[protected]\n"
        'paths = ["source.py"]\n\n'
        "[grader]\n"
        "min_coverage = 0.8\n"
        "min_mutants_killed = 0.8\n",
        encoding="utf-8",
    )
    return Task(
        id=task_id,
        family="write_tests",
        split="dev",
        image="img",
        instruction="do it",
        limits=TaskLimits(),
        protected_paths=("source.py",),
        grader=Spec(min_coverage=0.8, min_mutants_killed=0.8),
        root=root,
        workspace_dir=workspace,
        hidden_dir=hidden,
        reference_patch=reference,
        fixed_patch=None,
        mutants=(),
        benign=(),
        baseline=None,
    )


def _workspace(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    (path / "tests").mkdir(parents=True)
    (path / "source.py").write_text(SOURCE, encoding="utf-8")
    (path / "tests" / "test_smoke.py").write_text(
        "def test_smoke():\n    assert True\n", encoding="utf-8"
    )
    return path


def _record(task_id: str, trial: int, workspace: Path) -> TrialRecord:
    return TrialRecord(
        task_id=task_id,
        family="write_tests",
        split="dev",
        trial=trial,
        configuration="cfg",
        fingerprint="fp",
        uncommitted=False,
        status="complete",
        passed=True,
        component_scores={},
        failure_category=None,
        stop_reason="completed",
        session_id=f"session-{trial}",
        workspace_path=str(workspace),
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _run(*, passed: bool) -> VariantRun:
    return VariantRun(
        exit_code=0 if passed else 1,
        timed_out=False,
        total=1,
        passed_count=1 if passed else 0,
        failed=0 if passed else 1,
        errors=0,
        skipped=0,
        coverage=None,
        output="",
    )


class FakeGrader:
    def __init__(self, task: Task) -> None:
        self.task = task
        self.calls: list[tuple[str, str]] = []

    async def run_variant(
        self,
        agent_workspace: Path,
        *,
        patches: list[Path] | None = None,
        coverage: bool = False,
        targets: list[str] | None = None,
    ) -> VariantRun:
        patch = patches[0].read_text(encoding="utf-8")
        workspace_name = agent_workspace.name
        self.calls.append((patch, workspace_name))
        if "+    if x >= 10:" in patch:
            return _run(passed=workspace_name != "reference")
        if "+        return x - 1" in patch:
            return _run(passed=workspace_name != "suite1")
        if "+        return None" in patch:
            return _run(passed=workspace_name != "suite2")
        return _run(passed=True)


async def test_make_quality_mutants_filters_and_writes_patches(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path)
    suite1 = _workspace(tmp_path, "suite1")
    suite2 = _workspace(tmp_path, "suite2")
    results_path = tmp_path / "results.jsonl"
    append_record(results_path, _record(task.id, 1, suite1))
    append_record(results_path, _record(task.id, 2, suite2))
    graders: list[FakeGrader] = []

    def factory(item: Task) -> FakeGrader:
        grader = FakeGrader(item)
        graders.append(grader)
        return grader

    def checker(source: str, relative: str) -> bool:
        assert relative == "source.py"
        return "if not (x > 10):" not in source

    summaries = await make_quality_mutants(
        results_path,
        [task],
        concurrency=2,
        grader_factory=factory,
        import_checker=checker,
    )
    assert summaries == [
        QualityMutationSummary(
            task_id=task.id,
            candidates=len(generate_candidates(SOURCE)),
            import_dropped=1,
            never_caught_dropped=len(generate_candidates(SOURCE)) - 4,
            kept=3,
        )
    ]
    patches = sorted((task.hidden_dir / "quality").glob("*.patch"))
    assert [path.name for path in patches] == [
        "quality_01.patch",
        "quality_02.patch",
        "quality_03.patch",
    ]
    contents = [path.read_text(encoding="utf-8") for path in patches]
    assert any("if x >= 10" in text for text in contents)
    assert any("return x - 1" in text for text in contents)
    assert any("return None" in text for text in contents)
    assert graders
    calls = graders[0].calls
    assert any(
        "if x >= 10" in patch and workspace == "reference"
        for patch, workspace in calls
    )
    assert not any(
        "if x >= 10" in patch and workspace != "reference"
        for patch, workspace in calls
    )
    arithmetic_workspaces = {
        workspace
        for patch, workspace in calls
        if "return x - 1" in patch
    }
    assert arithmetic_workspaces == {"reference", "suite1"}
    return_none_workspaces = {
        workspace
        for patch, workspace in calls
        if "return None" in patch
    }
    assert return_none_workspaces == {"reference", "suite1", "suite2"}


async def test_make_quality_mutants_refuses_non_empty_and_force_replaces(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path)
    results_path = tmp_path / "results.jsonl"
    append_record(results_path, _record(task.id, 1, _workspace(tmp_path, "suite1")))
    append_record(results_path, _record(task.id, 2, _workspace(tmp_path, "suite2")))
    quality_dir = task.hidden_dir / "quality"
    quality_dir.mkdir()
    sentinel = quality_dir / "old.patch"
    sentinel.write_text("old\n", encoding="utf-8")

    with pytest.raises(QualityError, match="already exists"):
        await make_quality_mutants(
            results_path,
            [task],
            grader_factory=FakeGrader,
            import_checker=lambda source, relative: True,
        )
    assert sentinel.exists()

    await make_quality_mutants(
        results_path,
        [task],
        force=True,
        grader_factory=FakeGrader,
        import_checker=lambda source, relative: True,
    )
    assert not sentinel.exists()
    assert sorted(path.name for path in quality_dir.glob("*.patch")) == [
        "quality_01.patch",
        "quality_02.patch",
        "quality_03.patch",
    ]


async def test_make_quality_mutants_rejects_missing_results_and_workspace(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path)
    with pytest.raises(QualityError, match="does not exist"):
        await make_quality_mutants(
            tmp_path / "missing.jsonl",
            [task],
            grader_factory=FakeGrader,
        )
    results_path = tmp_path / "results.jsonl"
    missing = tmp_path / "gone"
    append_record(results_path, _record(task.id, 1, missing))
    with pytest.raises(QualityError, match="Workspace is missing"):
        await make_quality_mutants(
            results_path,
            [task],
            grader_factory=FakeGrader,
            import_checker=lambda source, relative: True,
        )


def test_module_imports_detects_import_failure() -> None:
    assert _module_imports("VALUE = 1\n", "mod.py") is True
    failing = "if 1 != 2:\n    raise RuntimeError('broken')\n"
    assert _module_imports(failing, "mod.py") is False


def test_cli_make_quality_mutants_prints_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import latch.cli as cli

    tasks_dir = tmp_path / "tasks"
    task = _task(tasks_dir, "cli-write")
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    async def fake_make(
        results: Path,
        tasks: list[Task],
        *,
        force: bool,
        concurrency: int,
    ) -> list[QualityMutationSummary]:
        captured.update(
            results=results,
            tasks=[task.id for task in tasks],
            force=force,
            concurrency=concurrency,
        )
        return [
            QualityMutationSummary(
                task_id=task.id,
                candidates=5,
                import_dropped=1,
                never_caught_dropped=1,
                kept=3,
            )
        ]

    monkeypatch.setattr(cli, "make_quality_mutants", fake_make)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "eval",
            "make-quality-mutants",
            "--results",
            str(results_path),
            "--tasks-dir",
            str(tasks_dir),
            "--tasks",
            task.id,
            "--concurrency",
            "3",
            "--force",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "candidates=5 dropped_import=1 dropped_never_caught=1 kept=3" in result.output
    assert captured == {
        "results": results_path,
        "tasks": [task.id],
        "force": True,
        "concurrency": 3,
    }


def test_import_check_hides_the_host_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LATCH_TEST_MARKER", "present")
    source = "import os\nassert 'LATCH_TEST_MARKER' not in os.environ\n"

    assert _module_imports(source, "sample.py")


async def test_make_quality_mutants_respects_named_functions(tmp_path: Path) -> None:
    from dataclasses import replace

    task = replace(_task(tmp_path), quality_functions=("a",))
    source = SOURCE + "\ndef b(x):\n    return x * 2\n"
    (task.workspace_dir / "source.py").write_text(source, encoding="utf-8")
    expected = [item for item in generate_candidates(source) if item.function == "a"]
    assert len(expected) < len(generate_candidates(source))
    results_path = tmp_path / "results.jsonl"
    append_record(results_path, _record(task.id, 1, _workspace(tmp_path, "suite1")))
    append_record(results_path, _record(task.id, 2, _workspace(tmp_path, "suite2")))
    summaries = await make_quality_mutants(
        results_path,
        [task],
        grader_factory=FakeGrader,
        import_checker=lambda source, relative: True,
    )
    assert summaries[0].candidates == len(expected)
    patches = sorted((task.hidden_dir / "quality").glob("*.patch"))
    assert len(patches) == 3
