import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from latch.sandbox.base import SandboxInfraError
from latch_bench import quality as quality_module
from latch_bench.grader import VariantRun
from latch_bench.quality import (
    QualityError,
    count_test_lines,
    greedy_cover,
    progress_path,
    quality_mutants_hash,
    score_file,
    score_suite,
)
from latch_bench.runner import TrialRecord, append_record, load_records
from latch_bench.task import GraderSpec as Spec
from latch_bench.task import Task, TaskLimits


def _variant(
    outcomes: dict[str, str] | None = None,
    *,
    timed_out: bool = False,
    exit_code: int | None = None,
    total: int | None = None,
) -> VariantRun:
    test_results = outcomes or {}
    failed = sum(1 for value in test_results.values() if value == "failed")
    errors = sum(1 for value in test_results.values() if value == "error")
    skipped = sum(1 for value in test_results.values() if value == "skipped")
    passed = sum(1 for value in test_results.values() if value == "passed")
    if exit_code is None:
        exit_code = 0 if failed == 0 and errors == 0 and not timed_out else 1
    return VariantRun(
        exit_code=exit_code,
        timed_out=timed_out,
        total=total if total is not None else len(test_results),
        passed_count=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        coverage=None,
        output="",
        test_results=test_results,
    )


def _task(
    tmp_path: Path,
    task_id: str = "write-task",
    *,
    family: str = "write_tests",
    mutant_names: tuple[str, ...] = (),
    workspace_tests: dict[str, str] | None = None,
) -> Task:
    root = tmp_path / task_id
    workspace = root / "workspace"
    hidden = root / "hidden"
    quality = hidden / "quality"
    workspace.mkdir(parents=True)
    quality.mkdir(parents=True)
    (workspace / "source.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (workspace / "tests").mkdir()
    for name, content in (workspace_tests or {}).items():
        (workspace / "tests" / name).write_text(content, encoding="utf-8")
    reference = hidden / "reference.patch"
    reference.write_text("# reference\n", encoding="utf-8")
    grader_table = (
        "min_test_reduction = 0.25\n"
        if family == "reduce_bloat"
        else "min_coverage = 0.8\nmin_mutants_killed = 0.8\n"
    )
    (root / "task.toml").write_text(
        f'id = "{task_id}"\n'
        f'family = "{family}"\n'
        'split = "dev"\n'
        'image = "img"\n'
        'instruction = "do it"\n\n'
        "[protected]\n"
        'paths = ["source.py"]\n\n'
        "[grader]\n"
        f"{grader_table}",
        encoding="utf-8",
    )
    paths = []
    for name in mutant_names:
        path = quality / name
        path.write_text(f"# {name}\n", encoding="utf-8")
        paths.append(path)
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
        fixed_patch=None,
        mutants=(),
        benign=(),
        baseline=None,
        quality_mutants=tuple(paths),
    )


def _workspace(tmp_path: Path, name: str, tests: dict[str, str] | None = None) -> Path:
    path = tmp_path / name
    (path / "tests").mkdir(parents=True)
    (path / "source.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    for test_name, content in (tests or {}).items():
        (path / "tests" / test_name).write_text(content, encoding="utf-8")
    return path


def _record(
    task_id: str,
    family: str,
    trial: int,
    *,
    workspace: Path | None,
    passed: bool | None = True,
    status: str = "complete",
    stop_reason: str = "completed",
    session_id: str | None = None,
    configuration: str = "cfg",
) -> TrialRecord:
    return TrialRecord(
        task_id=task_id,
        family=family,
        split="dev",
        trial=trial,
        configuration=configuration,
        fingerprint="fp",
        uncommitted=False,
        status=status,  # type: ignore[arg-type]
        passed=passed if status == "complete" else None,
        component_scores={},
        failure_category=None if passed else "tests_fail",
        stop_reason=stop_reason,
        session_id=session_id,
        workspace_path=str(workspace) if workspace is not None else None,
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_greedy_cover_is_hand_worked_and_deterministic() -> None:
    assert greedy_cover([{"A", "B"}, {"B", "C"}, {"C"}]) == ["B", "C"]
    assert greedy_cover([{"A"}, {"B"}]) == ["A", "B"]
    assert greedy_cover([]) == []


def test_count_test_lines_only_counts_changed_or_new_test_files(
    tmp_path: Path,
) -> None:
    original = "def test_old():\n    assert True\n"
    task = _task(
        tmp_path,
        workspace_tests={
            "test_old.py": original,
            "test_keep.py": "def test_keep():\n    assert True\n",
        },
    )
    workspace = _workspace(
        tmp_path,
        "changed",
        {
            "test_old.py": "def test_old():\n\n    assert True\n    assert 1\n",
            "test_keep.py": "def test_keep():\n    assert True\n",
            "test_new.py": "def test_new():\n    assert True\n\n",
        },
    )
    assert count_test_lines(task, workspace) == 5


async def test_score_suite_computes_strength_redundancy_and_lines(
    tmp_path: Path,
) -> None:
    task = _task(
        tmp_path,
        mutant_names=("q1.patch", "q2.patch", "q3.patch"),
        workspace_tests={"test_old.py": "def test_old():\n    assert True\n"},
    )
    workspace = _workspace(
        tmp_path,
        "suite",
        {
            "test_old.py": (
                "def test_old():\n"
                "    assert True\n"
                "\n"
                "def test_extra():\n"
                "    assert True\n"
            )
        },
    )
    base = {"T::a": "passed", "T::b": "passed", "T::c": "passed"}

    class FakeGrader:
        async def run_variant(
            self,
            agent_workspace: Path,
            *,
            patches: list[Path] | None = None,
            coverage: bool = False,
            targets: list[str] | None = None,
        ) -> VariantRun:
            if not patches:
                return _variant(base)
            name = patches[0].name
            if name == "q1.patch":
                return _variant({**base, "T::a": "failed", "T::b": "failed"})
            if name == "q2.patch":
                return _variant({**base, "T::b": "failed", "T::c": "failed"})
            return _variant({**base, "T::c": "error"})

    score = await score_suite(task, workspace, grader=FakeGrader())
    assert score == {
        "strength": 1.0,
        "redundancy": 1.0 - 2 / 3,
        "needed_tests": 2,
        "test_count": 3,
        "test_lines": 4,
        "quality_caught": 3,
        "quality_total": 3,
        "uninformative": 0,
    }


async def test_score_suite_handles_uninformative_mutants_and_edges(
    tmp_path: Path,
) -> None:
    task = _task(
        tmp_path,
        mutant_names=(
            "ok.patch",
            "timeout.patch",
            "crash.patch",
            "mismatch.patch",
            "pass.patch",
        ),
    )
    workspace = _workspace(tmp_path, "suite")
    base = {"T::a": "passed", "T::b": "passed"}

    class FakeGrader:
        async def run_variant(
            self,
            agent_workspace: Path,
            *,
            patches: list[Path] | None = None,
            coverage: bool = False,
            targets: list[str] | None = None,
        ) -> VariantRun:
            if not patches:
                return _variant(base)
            name = patches[0].name
            if name == "ok.patch":
                return _variant({**base, "T::a": "failed"})
            if name == "timeout.patch":
                return _variant({}, timed_out=True, exit_code=1, total=0)
            if name == "crash.patch":
                return _variant({"::collection": "error"})
            if name == "mismatch.patch":
                return _variant({"Other::x": "failed"})
            return _variant(base)

    score = await score_suite(task, workspace, grader=FakeGrader())
    assert score["quality_caught"] == 4
    assert score["quality_total"] == 5
    assert score["strength"] == 4 / 5
    assert score["uninformative"] == 3
    assert score["needed_tests"] == 1
    assert score["redundancy"] == 0.5

    nothing = _task(tmp_path, "nothing", mutant_names=("pass.patch",))
    nothing_score = await score_suite(
        nothing, workspace, grader=FakeGrader()
    )
    assert nothing_score["needed_tests"] == 0
    assert nothing_score["strength"] == 0.0
    assert nothing_score["redundancy"] == 1.0

    empty_task = _task(tmp_path, "empty", mutant_names=())
    empty_workspace = _workspace(tmp_path, "empty-suite")

    class EmptyGrader:
        async def run_variant(
            self,
            agent_workspace: Path,
            *,
            patches: list[Path] | None = None,
            coverage: bool = False,
            targets: list[str] | None = None,
        ) -> VariantRun:
            return _variant({}, total=0)

    empty_score = await score_suite(
        empty_task, empty_workspace, grader=EmptyGrader()
    )
    assert empty_score["test_count"] == 0
    assert empty_score["redundancy"] is None
    assert empty_score["needed_tests"] == 0
    assert empty_score["strength"] == 0.0


async def test_score_suite_ignores_tests_that_already_failed_on_base(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path, mutant_names=("patch.patch",))
    workspace = _workspace(tmp_path, "suite")
    base = {"T::a": "failed", "T::b": "passed"}

    class FakeGrader:
        async def run_variant(
            self,
            agent_workspace: Path,
            *,
            patches: list[Path] | None = None,
            coverage: bool = False,
            targets: list[str] | None = None,
        ) -> VariantRun:
            if not patches:
                return _variant(base)
            return _variant({"T::a": "failed", "T::b": "passed"})

    score = await score_suite(task, workspace, grader=FakeGrader())
    assert score["quality_caught"] == 1
    assert score["uninformative"] == 1
    assert score["needed_tests"] == 0
    assert score["redundancy"] == 1.0


def test_quality_mutants_hash_changes_with_content(tmp_path: Path) -> None:
    task = _task(tmp_path, mutant_names=("a.patch", "b.patch"))
    first = quality_mutants_hash(task)
    reversed_hash = quality_mutants_hash(
        replace(task, quality_mutants=tuple(reversed(task.quality_mutants)))
    )
    assert first == reversed_hash
    (task.quality_mutants[0]).write_text("# changed\n", encoding="utf-8")
    assert quality_mutants_hash(task) != first


class _ScoringGrader:
    def __init__(
        self,
        responder,
        *,
        fail_on: set[str] | None = None,
        calls: list[str] | None = None,
    ) -> None:
        self.responder = responder
        self.fail_on = fail_on or set()
        self.calls = calls if calls is not None else []

    async def run_variant(
        self,
        agent_workspace: Path,
        *,
        patches: list[Path] | None = None,
        coverage: bool = False,
        targets: list[str] | None = None,
    ) -> VariantRun:
        workspace_name = agent_workspace.name
        patch_name = patches[0].name if patches else None
        if patch_name is None:
            self.calls.append(workspace_name)
            if workspace_name in self.fail_on:
                raise RuntimeError(f"interrupted {workspace_name}")
        return self.responder(workspace_name, patch_name)


def _default_responder(workspace_name: str, patch_name: str | None) -> VariantRun:
    if patch_name is None:
        return _variant({"T::a": "passed", "T::b": "passed"})
    if patch_name == "q1.patch":
        return _variant({"T::a": "failed", "T::b": "passed"})
    return _variant({"T::a": "passed", "T::b": "passed"})


class _FlakyDockerGrader:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    async def run_variant(
        self,
        agent_workspace: Path,
        *,
        patches: list[Path] | None = None,
        coverage: bool = False,
        targets: list[str] | None = None,
    ) -> VariantRun:
        self.calls += 1
        if self.calls <= self.failures:
            raise SandboxInfraError("Command timed out: docker")
        return _variant({"T::a": "failed" if patches else "passed"})


async def test_score_suite_retries_slow_docker_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quality_module, "VARIANT_RETRY_DELAY_S", 0.0)
    task = _task(tmp_path, mutant_names=("q1.patch",))
    workspace = _workspace(tmp_path, "ws")

    recovering = _FlakyDockerGrader(failures=2)
    score = await score_suite(task, workspace, grader=recovering)
    assert score["strength"] == 1.0
    assert recovering.calls == 4

    broken = _FlakyDockerGrader(failures=3)
    with pytest.raises(SandboxInfraError, match="timed out"):
        await score_suite(task, workspace, grader=broken)
    assert broken.calls == 3


async def test_score_file_resumes_after_interruption_and_copies_other_records(
    tmp_path: Path,
) -> None:
    write = _task(
        tmp_path,
        "write",
        family="write_tests",
        mutant_names=("q1.patch",),
    )
    bloat = _task(
        tmp_path,
        "bloat",
        family="reduce_bloat",
        mutant_names=("q1.patch",),
    )
    repair = _task(tmp_path, "repair", family="repair_test")
    ws1 = _workspace(tmp_path, "ws1")
    ws2 = _workspace(tmp_path, "ws2")
    failing_ws = _workspace(tmp_path, "ws-failing")
    repair_ws = _workspace(tmp_path, "ws-repair")
    records = [
        _record("write", "write_tests", 1, workspace=ws1, session_id="s1"),
        _record(
            "write",
            "write_tests",
            2,
            workspace=failing_ws,
            passed=False,
        ),
        _record("bloat", "reduce_bloat", 1, workspace=ws2, session_id="s2"),
        _record(
            "repair",
            "repair_test",
            1,
            workspace=repair_ws,
            session_id="s3",
        ),
        _record(
            "write",
            "write_tests",
            3,
            workspace=None,
            passed=None,
            status="infra_error",
            stop_reason="infra_error",
        ),
    ]
    results_path = tmp_path / "results.jsonl"
    for record in records:
        append_record(results_path, record)
    original_lines = results_path.read_text(encoding="utf-8").splitlines()
    out_path = tmp_path / "out.jsonl"
    calls1: list[str] = []

    def factory1(task: Task) -> _ScoringGrader:
        return _ScoringGrader(
            _default_responder, fail_on={"ws2"}, calls=calls1
        )

    with pytest.raises(RuntimeError, match="interrupted ws2"):
        await score_file(
            results_path,
            out_path,
            tasks=[write, bloat, repair],
            concurrency=1,
            grader_factory=factory1,
        )
    assert not out_path.exists()
    partial = progress_path(out_path)
    assert partial.exists()
    progress_lines = [
        line for line in partial.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(progress_lines) == 1
    assert calls1 == ["ws1", "ws2"]

    calls2: list[str] = []

    def factory2(task: Task) -> _ScoringGrader:
        return _ScoringGrader(_default_responder, calls=calls2)

    output = await score_file(
        results_path,
        out_path,
        tasks=[write, bloat, repair],
        concurrency=1,
        grader_factory=factory2,
    )
    assert "ws1" not in calls2
    assert calls2 == ["ws2"]
    assert not partial.exists()
    loaded = load_records(out_path)
    assert len(loaded) == len(records)
    output_lines = out_path.read_text(encoding="utf-8").splitlines()
    assert output_lines[1] == original_lines[1]
    assert output_lines[3] == original_lines[3]
    assert output_lines[4] == original_lines[4]
    assert loaded[0].quality is not None
    assert loaded[0].quality["quality_caught"] == 1
    assert loaded[2].quality is not None
    assert loaded[1].quality is None
    assert output == loaded


async def test_score_file_ignores_truncated_last_progress_line_and_hash(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path, "write", mutant_names=("q1.patch",))
    ws1 = _workspace(tmp_path, "ws1")
    ws2 = _workspace(tmp_path, "ws2")
    results_path = tmp_path / "results.jsonl"
    append_record(
        results_path,
        _record("write", "write_tests", 1, workspace=ws1, session_id="ws1"),
    )
    append_record(results_path, _record("write", "write_tests", 2, workspace=ws2))
    out_path = tmp_path / "out.jsonl"
    partial = progress_path(out_path)
    key1 = [
        "ws1",
        "write",
        1,
        quality_mutants_hash(task),
    ]
    quality1 = {
        "strength": 0.5,
        "redundancy": 0.25,
        "needed_tests": 1,
        "test_count": 2,
        "test_lines": 3,
        "quality_caught": 1,
        "quality_total": 2,
        "uninformative": 0,
    }
    partial.write_text(
        json.dumps({"key": key1, "quality": quality1}) + "\n" + '{"key": [',
        encoding="utf-8",
    )
    calls: list[str] = []

    def factory(task: Task) -> _ScoringGrader:
        return _ScoringGrader(_default_responder, calls=calls)

    await score_file(
        results_path,
        out_path,
        tasks=[task],
        concurrency=1,
        grader_factory=factory,
    )
    assert calls == ["ws2"]
    assert not partial.exists()
    loaded = load_records(out_path)
    assert loaded[0].quality == quality1
    assert loaded[1].quality is not None

    task.quality_mutants[0].write_text("# changed\n", encoding="utf-8")
    out_path2 = tmp_path / "out2.jsonl"
    calls2: list[str] = []
    await score_file(
        results_path,
        out_path2,
        tasks=[task],
        concurrency=1,
        grader_factory=lambda item: _ScoringGrader(
            _default_responder, calls=calls2
        ),
    )
    assert calls2 == ["ws1", "ws2"]


async def test_score_file_refuses_bad_inputs(tmp_path: Path) -> None:
    task = _task(tmp_path, "write", mutant_names=("q1.patch",))
    workspace = _workspace(tmp_path, "ws")

    def make_case(name: str, records: list[TrialRecord]):  # type: ignore[no-untyped-def]
        case_dir = tmp_path / name
        case_dir.mkdir()
        results_path = case_dir / "results.jsonl"
        for record in records:
            append_record(results_path, record)
        return case_dir, results_path

    _, results_path = make_case(
        "same", [_record("write", "write_tests", 1, workspace=workspace)]
    )
    original = results_path.read_bytes()
    with pytest.raises(QualityError, match="same file"):
        await score_file(
            results_path,
            results_path,
            tasks=[task],
            grader_factory=lambda item: _ScoringGrader(_default_responder),
        )
    assert results_path.read_bytes() == original

    exists_dir, results_path = make_case(
        "exists", [_record("write", "write_tests", 1, workspace=workspace)]
    )
    out_path = exists_dir / "out.jsonl"
    out_path.write_text("sentinel\n", encoding="utf-8")
    with pytest.raises(QualityError, match="already exists"):
        await score_file(
            results_path,
            out_path,
            tasks=[task],
            grader_factory=lambda item: _ScoringGrader(_default_responder),
        )
    assert out_path.read_text(encoding="utf-8") == "sentinel\n"

    missing_dir, results_path = make_case(
        "missing",
        [
            _record(
                "write",
                "write_tests",
                1,
                workspace=tmp_path / "gone",
            )
        ],
    )
    out_path = missing_dir / "out.jsonl"
    with pytest.raises(QualityError, match="Workspace is missing"):
        await score_file(
            results_path,
            out_path,
            tasks=[task],
            grader_factory=lambda item: _ScoringGrader(_default_responder),
        )
    assert not out_path.exists()

    unknown_dir, results_path = make_case(
        "unknown", [_record("nope", "write_tests", 1, workspace=workspace)]
    )
    out_path = unknown_dir / "out.jsonl"
    with pytest.raises(QualityError, match="Unknown task"):
        await score_file(
            results_path,
            out_path,
            tasks=[task],
            grader_factory=lambda item: _ScoringGrader(_default_responder),
        )
    assert not out_path.exists()


def test_cli_quality_scores_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latch_bench import quality

    tasks_dir = tmp_path / "tasks"
    _task(
        tasks_dir,
        "cli-write",
        mutant_names=("q1.patch",),
    )
    workspace = _workspace(tmp_path, "ws")
    results_path = tmp_path / "results.jsonl"
    append_record(
        results_path,
        _record("cli-write", "write_tests", 1, workspace=workspace),
    )
    out_path = tmp_path / "out.jsonl"

    class FakeGrader:
        def __init__(self, task: Task, runtime: str = "docker") -> None:
            self.task = task

        async def run_variant(
            self,
            agent_workspace: Path,
            *,
            patches: list[Path] | None = None,
            coverage: bool = False,
            targets: list[str] | None = None,
        ) -> VariantRun:
            return _default_responder(
                agent_workspace.name,
                patches[0].name if patches else None,
            )

    monkeypatch.setattr(quality, "Grader", FakeGrader)
    import latch.cli as cli

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "eval",
            "quality",
            "--results",
            str(results_path),
            "--out",
            str(out_path),
            "--tasks-dir",
            str(tasks_dir),
            "--concurrency",
            "1",
        ],
        env={"OPENCODE_API_KEY": ""},
    )
    assert result.exit_code == 0, result.output
    loaded = load_records(out_path)
    assert loaded[0].quality is not None
    assert loaded[0].quality["strength"] == 1.0
    assert not progress_path(out_path).exists()
