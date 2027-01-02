from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import latch.cli as cli
from latch_bench import regrade
from latch_bench.grader import GradeResult
from latch_bench.regrade import RegradeError, regrade_file
from latch_bench.runner import TrialRecord, append_record, load_records
from latch_bench.task import GraderSpec as Spec
from latch_bench.task import Task, TaskLimits


def _task(tmp_path: Path, task_id: str, family: str) -> Task:
    root = tmp_path / f"task-{task_id}"
    workspace = root / "workspace"
    hidden = root / "hidden"
    workspace.mkdir(parents=True)
    hidden.mkdir(parents=True)
    (workspace / "source.py").write_text(
        "def f():\n    return 1\n", encoding="utf-8"
    )
    reference = hidden / "reference.patch"
    reference.write_text("# reference\n", encoding="utf-8")
    fixed = hidden / "fixed.patch" if family == "reproduce_bug" else None
    if fixed is not None:
        fixed.write_text("# fixed\n", encoding="utf-8")
    return Task(
        id=task_id,
        family=family,  # type: ignore[arg-type]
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
        benign=(),
        baseline=None,
    )


def _workspace(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.mkdir()
    (path / "source.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return path


def _record(
    task_id: str,
    family: str,
    trial: int,
    *,
    workspace_path: Path,
    passed: bool | None = True,
    status: str = "complete",
    stop_reason: str = "completed",
    failure_category: str | None = None,
    cost_usd: float = 0.01,
    steps: int = 3,
    input_tokens: int = 100,
    output_tokens: int = 20,
    cached_tokens: int = 5,
    wall_time_s: float = 2.5,
) -> TrialRecord:
    return TrialRecord(
        task_id=task_id,
        family=family,
        split="dev",
        trial=trial,
        configuration="cfg",
        model="model-x",
        reasoning_effort="max",
        fingerprint="fp-original",
        uncommitted=False,
        status=status,  # type: ignore[arg-type]
        passed=passed if status == "complete" else None,
        component_scores={"old": True} if status == "complete" else {},
        failure_category=failure_category if status == "complete" else None,
        stop_reason=stop_reason,
        steps=steps,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        cost_usd=cost_usd,
        wall_time_s=wall_time_s,
        tool_error_count=1,
        session_id="session-1",
        database_path=None,
        workspace_path=str(workspace_path),
        error="infra failed" if status == "infra_error" else None,
        recorded_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC),
    )


class _FakeGrader:
    def __init__(self, task: Task, results: dict[str, GradeResult]) -> None:
        self.task = task
        self.results = results

    async def grade(self, agent_workspace: Path) -> GradeResult:
        return self.results[agent_workspace.name]


async def test_regrade_updates_grade_fields_and_preserves_everything_else(
    tmp_path: Path,
) -> None:
    reproduce = _task(tmp_path, "repro", "reproduce_bug")
    write = _task(tmp_path, "write", "write_tests")
    ws0 = _workspace(tmp_path, "ws0")
    ws1 = _workspace(tmp_path, "ws1")
    ws2 = _workspace(tmp_path, "ws2")
    ws3 = _workspace(tmp_path, "ws3")
    missing = tmp_path / "untouched-missing"
    records = [
        _record(
            "repro",
            "reproduce_bug",
            1,
            workspace_path=ws0,
            passed=False,
            stop_reason="max_time",
            failure_category="tests_fail",
            cost_usd=0.5,
            steps=7,
            input_tokens=111,
            output_tokens=22,
            cached_tokens=33,
            wall_time_s=9.5,
        ),
        _record(
            "write",
            "write_tests",
            1,
            workspace_path=missing,
            passed=False,
            failure_category="tests_fail",
        ),
        _record(
            "repro",
            "reproduce_bug",
            2,
            workspace_path=missing,
            status="infra_error",
            stop_reason="infra_error",
        ),
        _record(
            "repro",
            "reproduce_bug",
            3,
            workspace_path=ws1,
            passed=True,
            failure_category="tests_fail",
        ),
        _record(
            "repro",
            "reproduce_bug",
            4,
            workspace_path=ws2,
            passed=False,
            stop_reason="max_steps",
        ),
        _record(
            "repro",
            "reproduce_bug",
            5,
            workspace_path=ws3,
            passed=False,
            stop_reason="max_steps",
        ),
    ]
    results_path = tmp_path / "results.jsonl"
    for record in records:
        append_record(results_path, record)
    original_lines = results_path.read_text(encoding="utf-8").splitlines()

    grade_results = {
        "ws0": GradeResult(False, None, {"base_failed_on_buggy": True}),
        "ws1": GradeResult(True, None, {"base_failed_on_buggy": True}),
        "ws2": GradeResult(False, "benign_change_failed", {"benign_ok": False}),
        "ws3": GradeResult(False, None, {"tests_fail": True}),
    }
    out_path = tmp_path / "out.jsonl"
    fixed_now = datetime(2026, 2, 3, 4, 5, tzinfo=UTC)
    output = await regrade_file(
        results_path,
        out_path,
        tasks=[reproduce, write],
        family="reproduce_bug",
        concurrency=2,
        grader_factory=lambda task: _FakeGrader(task, grade_results),
        commit="deadbeef",
        now=fixed_now,
    )
    assert len(output) == len(records)
    output_lines = out_path.read_text(encoding="utf-8").splitlines()
    assert output_lines[1] == original_lines[1]
    assert output_lines[2] == original_lines[2]

    loaded = load_records(out_path)
    assert [(record.task_id, record.trial) for record in loaded] == [
        ("repro", 1),
        ("write", 1),
        ("repro", 2),
        ("repro", 3),
        ("repro", 4),
        ("repro", 5),
    ]
    changed_fields = {
        "passed",
        "component_scores",
        "failure_category",
        "regraded_at",
        "regrade_commit",
    }
    for old, new in zip(records, loaded, strict=True):
        old_data = old.model_dump()
        new_data = new.model_dump()
        for key, value in old_data.items():
            if key in changed_fields:
                continue
            assert new_data[key] == value
    assert loaded[0].passed is False
    assert loaded[0].component_scores == {"base_failed_on_buggy": True}
    assert loaded[0].failure_category == "timeout"
    assert loaded[0].cost_usd == 0.5
    assert loaded[0].input_tokens == 111
    assert loaded[0].output_tokens == 22
    assert loaded[0].cached_tokens == 33
    assert loaded[0].wall_time_s == 9.5
    assert loaded[0].steps == 7
    assert loaded[3].passed is True
    assert loaded[3].failure_category is None
    assert loaded[4].failure_category == "benign_change_failed"
    assert loaded[5].failure_category == "budget_exhausted"
    for index in (0, 3, 4, 5):
        assert loaded[index].regraded_at == fixed_now
        assert loaded[index].regrade_commit == "deadbeef"
    for index in (1, 2):
        assert loaded[index].regraded_at is None
        assert loaded[index].regrade_commit is None


async def test_regrade_refuses_bad_inputs_and_leaves_no_output(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path, "repro", "reproduce_bug")
    workspace = _workspace(tmp_path, "ws")

    def make_case(name: str, records: list[TrialRecord]):  # type: ignore[no-untyped-def]
        case_dir = tmp_path / name
        case_dir.mkdir()
        results_path = case_dir / "results.jsonl"
        for record in records:
            append_record(results_path, record)
        return case_dir, results_path

    _, results_path = make_case(
        "same", [_record("repro", "reproduce_bug", 1, workspace_path=workspace)]
    )
    original = results_path.read_bytes()
    with pytest.raises(RegradeError, match="same file"):
        await regrade_file(
            results_path,
            results_path,
            tasks=[task],
            family="reproduce_bug",
            grader_factory=lambda item: _FakeGrader(item, {}),
        )
    assert results_path.read_bytes() == original

    exists_dir, results_path = make_case(
        "exists", [_record("repro", "reproduce_bug", 1, workspace_path=workspace)]
    )
    out_path = exists_dir / "out.jsonl"
    out_path.write_text("sentinel\n", encoding="utf-8")
    with pytest.raises(RegradeError, match="already exists"):
        await regrade_file(
            results_path,
            out_path,
            tasks=[task],
            family="reproduce_bug",
            grader_factory=lambda item: _FakeGrader(item, {}),
        )
    assert out_path.read_text(encoding="utf-8") == "sentinel\n"

    missing_dir, results_path = make_case(
        "missing",
        [
            _record(
                "repro",
                "reproduce_bug",
                1,
                workspace_path=tmp_path / "gone",
            )
        ],
    )
    out_path = missing_dir / "out.jsonl"
    with pytest.raises(RegradeError, match="Workspace is missing"):
        await regrade_file(
            results_path,
            out_path,
            tasks=[task],
            family="reproduce_bug",
            grader_factory=lambda item: _FakeGrader(item, {}),
        )
    assert not out_path.exists()

    unknown_dir, results_path = make_case(
        "unknown",
        [_record("nope", "reproduce_bug", 1, workspace_path=workspace)],
    )
    out_path = unknown_dir / "out.jsonl"
    with pytest.raises(RegradeError, match="Unknown task"):
        await regrade_file(
            results_path,
            out_path,
            tasks=[task],
            family="reproduce_bug",
            grader_factory=lambda item: _FakeGrader(item, {}),
        )
    assert not out_path.exists()

    case_dir, results_path = make_case(
        "grader-fails",
        [_record("repro", "reproduce_bug", 1, workspace_path=workspace)],
    )
    out_path = case_dir / "out.jsonl"

    class BrokenGrader:
        def __init__(self, task: Task) -> None:
            self.task = task

        async def grade(self, agent_workspace: Path) -> GradeResult:
            raise RuntimeError("grader failed")

    with pytest.raises(RuntimeError, match="grader failed"):
        await regrade_file(
            results_path,
            out_path,
            tasks=[task],
            family="reproduce_bug",
            grader_factory=BrokenGrader,
        )
    assert not out_path.exists()
    assert sorted(path.name for path in case_dir.iterdir()) == ["results.jsonl"]


def test_cli_regrade_does_not_need_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "cli-repro"
    workspace = task_dir / "workspace"
    hidden = task_dir / "hidden"
    workspace.mkdir(parents=True)
    hidden.mkdir(parents=True)
    (workspace / "source.py").write_text(
        "def f():\n    return 1\n", encoding="utf-8"
    )
    (hidden / "reference.patch").write_text("# reference\n", encoding="utf-8")
    (hidden / "fixed.patch").write_text("# fixed\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'id = "cli-repro"\n'
        'family = "reproduce_bug"\n'
        'split = "dev"\n'
        'image = "img"\n'
        'instruction = "do it"\n\n'
        "[protected]\n"
        'paths = ["source.py"]\n',
        encoding="utf-8",
    )
    results_path = tmp_path / "results.jsonl"
    append_record(
        results_path,
        _record("cli-repro", "reproduce_bug", 1, workspace_path=workspace),
    )
    out_path = tmp_path / "out.jsonl"

    class PassingGrader:
        def __init__(self, task: Task, runtime: str = "docker") -> None:
            self.task = task

        async def grade(self, agent_workspace: Path) -> GradeResult:
            return GradeResult(True, None, {"ok": True})

    monkeypatch.setattr(regrade, "Grader", PassingGrader)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "eval",
            "regrade",
            "--results",
            str(results_path),
            "--out",
            str(out_path),
            "--family",
            "reproduce_bug",
            "--tasks-dir",
            str(tasks_dir),
            "--concurrency",
            "1",
        ],
        env={"OPENCODE_API_KEY": ""},
    )
    assert result.exit_code == 0, result.output
    loaded = load_records(out_path)
    assert loaded[0].passed is True
    assert loaded[0].regrade_commit == regrade.current_git_commit()
