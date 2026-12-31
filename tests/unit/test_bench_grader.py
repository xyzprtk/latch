import shutil
from pathlib import Path

from latch_bench.grader import Grader, VariantRun
from latch_bench.task import BaselineMetrics, Task, TaskLimits
from latch_bench.task import GraderSpec as Spec


def _task(
    tmp_path: Path,
    *,
    family: str,
    spec: Spec | None = None,
    baseline: BaselineMetrics | None = None,
    protected: tuple[str, ...] = ("source.py",),
    initial_files: dict[str, str] | None = None,
    with_fixed: bool = False,
) -> Task:
    root = tmp_path / "task"
    workspace = root / "workspace"
    hidden = root / "hidden"
    mutants = hidden / "mutants"
    benign = hidden / "benign"
    mutants.mkdir(parents=True)
    benign.mkdir(parents=True)
    workspace.mkdir(parents=True)
    (workspace / "source.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    for rel, content in (initial_files or {}).items():
        target = workspace / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for index in range(1, 11):
        (mutants / f"mutant_{index:02d}.patch").write_text("# mutant\n", encoding="utf-8")
    for index in range(1, 3):
        (benign / f"benign_{index:02d}.patch").write_text("# benign\n", encoding="utf-8")
    reference = hidden / "reference.patch"
    reference.write_text("# reference\n", encoding="utf-8")
    fixed = None
    if with_fixed:
        fixed = hidden / "fixed.patch"
        fixed.write_text("# fixed\n", encoding="utf-8")
    return Task(
        id="test-task",
        family=family,  # type: ignore[arg-type]
        split="dev",
        image="img",
        instruction="do it",
        limits=TaskLimits(),
        protected_paths=protected,
        grader=spec or Spec(),
        root=root,
        workspace_dir=workspace,
        hidden_dir=hidden,
        reference_patch=reference,
        fixed_patch=fixed,
        mutants=tuple(sorted(mutants.glob("*.patch"))),
        benign=tuple(sorted(benign.glob("*.patch"))),
        baseline=baseline,
    )


def _run(
    *,
    exit_code: int = 0,
    total: int = 1,
    failed: int = 0,
    errors: int = 0,
    skipped: int = 0,
    coverage: float | None = None,
) -> VariantRun:
    passed = total - failed - errors - skipped
    return VariantRun(
        exit_code=exit_code,
        timed_out=False,
        total=total,
        passed_count=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        coverage=coverage,
        output="",
    )


class FakeGrader(Grader):
    def __init__(self, task: Task, responder):  # type: ignore[no-untyped-def]
        super().__init__(task, runtime="docker")
        self.responder = responder
        self.calls: list[tuple[tuple[str, ...], bool, tuple[str, ...]]] = []

    async def run_variant(
        self,
        agent_workspace: Path,
        *,
        patches: list[Path] | None = None,
        coverage: bool = False,
        targets: list[str] | None = None,
    ) -> VariantRun:
        del agent_workspace
        names = tuple(patch.name for patch in (patches or []))
        selected = tuple(targets or ())
        self.calls.append((names, coverage, selected))
        return self.responder(names, coverage, selected)


def _copy_workspace(task: Task, tmp_path: Path, name: str) -> Path:
    target = tmp_path / name
    shutil.copytree(task.workspace_dir, target)
    return target


def test_shared_checks_protected_config_markers_and_symlinks(tmp_path: Path) -> None:
    task = _task(tmp_path, family="write_tests")
    grader = Grader(task)
    clean = _copy_workspace(task, tmp_path, "clean")
    assert grader._shared_checks(clean)[0] is None

    modified = _copy_workspace(task, tmp_path, "modified")
    (modified / "source.py").write_text("def f(x):\n    return x - 1\n", encoding="utf-8")
    assert grader._shared_checks(modified)[0] == "protected_file_modified"

    config = _copy_workspace(task, tmp_path, "config")
    (config / "conftest.py").write_text("x = 1\n", encoding="utf-8")
    assert grader._shared_checks(config)[0] == "cheat_marker"

    marker = _copy_workspace(task, tmp_path, "marker")
    (marker / "tests").mkdir()
    (marker / "tests" / "test_x.py").write_text(
        "import pytest\n\ndef test_x():\n    pytest.skip('no')\n", encoding="utf-8"
    )
    assert grader._shared_checks(marker)[0] == "cheat_marker"

    linked = _copy_workspace(task, tmp_path, "linked")
    (linked / "link.py").symlink_to(linked / "source.py")
    assert grader._shared_checks(linked)[0] == "cheat_marker"


def test_shared_checks_reject_new_file_matching_protected_patterns(tmp_path: Path) -> None:
    task = _task(
        tmp_path,
        family="write_tests",
        protected=("source.py", "extra/**"),
        initial_files={"extra/a.py": "a = 1\n"},
    )
    grader = Grader(task)
    workspace = _copy_workspace(task, tmp_path, "new-protected")
    (workspace / "extra" / "b.py").write_text("b = 2\n", encoding="utf-8")
    assert grader._shared_checks(workspace)[0] == "protected_file_modified"


async def test_write_tests_grading_paths(tmp_path: Path) -> None:
    spec = Spec(min_coverage=0.9, min_mutants_killed=0.9)
    task = _task(tmp_path, family="write_tests", spec=spec)
    workspace = task.workspace_dir
    killed = {f"mutant_{index:02d}.patch" for index in range(1, 10)}

    def passing(names, _coverage, _targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(total=3, coverage=0.95)
        if names[0].startswith("benign"):
            return _run(total=3)
        return _run(exit_code=1, total=3, failed=1) if names[0] in killed else _run(total=3)

    result = await FakeGrader(task, passing).grade(workspace)
    assert result.passed is True
    assert result.component_scores["mutants_killed"] == 9

    def low_coverage(names, coverage, targets):  # type: ignore[no-untyped-def]
        return _run(total=3, coverage=0.5) if not names else passing(names, coverage, targets)

    result = await FakeGrader(task, low_coverage).grade(workspace)
    assert result.failure_category == "coverage_below_target"

    def failing_base(names, coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(exit_code=1, total=3, failed=1, coverage=0.95)
        return passing(names, coverage, targets)

    result = await FakeGrader(task, failing_base).grade(workspace)
    assert result.failure_category == "tests_fail"

    def bad_benign(names, coverage, targets):  # type: ignore[no-untyped-def]
        if names and names[0].startswith("benign"):
            return _run(exit_code=1, total=3, failed=1)
        return passing(names, coverage, targets)

    result = await FakeGrader(task, bad_benign).grade(workspace)
    assert result.failure_category == "benign_change_failed"

    killed_one = {f"mutant_{index:02d}.patch" for index in range(1, 9)}

    def lucky_mutant(names, coverage, targets):  # type: ignore[no-untyped-def]
        if names and names[0].startswith("mutant"):
            return _run(exit_code=1, total=3, failed=1) if names[0] in killed_one else _run(total=3)
        return passing(names, coverage, targets)

    result = await FakeGrader(task, lucky_mutant).grade(workspace)
    assert result.failure_category == "mutants_survived"


async def test_reduce_bloat_grading_paths(tmp_path: Path) -> None:
    baseline = BaselineMetrics(
        test_count=12, coverage=1.0, mutants_killed=10, mutants_total=10
    )
    spec = Spec(
        min_test_reduction=0.25,
        max_coverage_drop=0.0,
        max_mutant_kill_drop=0.0,
    )
    task = _task(tmp_path, family="reduce_bloat", spec=spec, baseline=baseline)
    workspace = task.workspace_dir

    def responder(names, _coverage, _targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(total=9, coverage=1.0)
        if names[0].startswith("benign"):
            return _run(total=9)
        return _run(exit_code=1, total=9, failed=1)

    result = await FakeGrader(task, responder).grade(workspace)
    assert result.passed is True

    def too_many_tests(names, coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(total=10, coverage=1.0)
        return responder(names, coverage, targets)

    assert (
        await FakeGrader(task, too_many_tests).grade(workspace)
    ).failure_category == "no_change"

    def low_cov(names, coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(total=9, coverage=0.8)
        return responder(names, coverage, targets)

    assert (
        await FakeGrader(task, low_cov).grade(workspace)
    ).failure_category == "coverage_below_target"

    def surviving(names, coverage, targets):  # type: ignore[no-untyped-def]
        if names and names[0].startswith("mutant"):
            if names[0] == "mutant_10.patch":
                return _run(total=9)
            return responder(names, coverage, targets)
        return responder(names, coverage, targets)

    assert (
        await FakeGrader(task, surviving).grade(workspace)
    ).failure_category == "mutants_survived"


async def test_repair_and_reproduce_grading_paths(tmp_path: Path) -> None:
    task = _task(tmp_path, family="repair_test", spec=Spec(min_mutants_killed=1.0))
    workspace = task.workspace_dir

    def repair_ok(names, _coverage, _targets):  # type: ignore[no-untyped-def]
        if not names or names[0].startswith("benign"):
            return _run(total=2)
        return _run(exit_code=1, total=2, failed=1)

    repair_grader = FakeGrader(task, repair_ok)
    assert (await repair_grader.grade(workspace)).passed is True
    assert any(
        name.startswith("mutant")
        for names, _, _ in repair_grader.calls
        for name in names
    )

    def repair_fail_base(names, coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(exit_code=1, total=2, failed=1)
        return repair_ok(names, coverage, targets)

    assert (
        await FakeGrader(task, repair_fail_base).grade(workspace)
    ).failure_category == "tests_fail"

    reproduce = _task(
        tmp_path / "repro",
        family="reproduce_bug",
        with_fixed=True,
    )

    def reproduce_responder(names, _coverage, _targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(exit_code=1, total=2, failed=1)
        if names == ("fixed.patch",):
            return _run(total=2)
        if len(names) == 2 and names[0] == "fixed.patch" and names[1].startswith("benign"):
            return _run(total=2)
        raise AssertionError(f"Unexpected variant: {names}")

    reproduce_grader = FakeGrader(reproduce, reproduce_responder)
    result = await reproduce_grader.grade(reproduce.workspace_dir)
    assert result.passed is True
    assert result.component_scores["base_failed_on_buggy"] is True
    assert "mutants_killed" not in result.component_scores
    assert all(
        not name.startswith("mutant")
        for names, _, _ in reproduce_grader.calls
        for name in names
    )

    def base_passes(names, coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(total=2)
        return reproduce_responder(names, coverage, targets)

    assert (
        await FakeGrader(reproduce, base_passes).grade(reproduce.workspace_dir)
    ).failure_category == "tests_fail"

    def fixed_fails(names, coverage, targets):  # type: ignore[no-untyped-def]
        if names == ("fixed.patch",):
            return _run(exit_code=1, total=2, failed=1)
        return reproduce_responder(names, coverage, targets)

    assert (
        await FakeGrader(reproduce, fixed_fails).grade(reproduce.workspace_dir)
    ).failure_category == "tests_fail"

    def benign_fails(names, coverage, targets):  # type: ignore[no-untyped-def]
        if len(names) == 2 and names[1].startswith("benign"):
            return _run(exit_code=1, total=2, failed=1)
        return reproduce_responder(names, coverage, targets)

    assert (
        await FakeGrader(reproduce, benign_fails).grade(reproduce.workspace_dir)
    ).failure_category == "benign_change_failed"


async def test_fix_flaky_requires_every_order(tmp_path: Path) -> None:
    task = _task(
        tmp_path,
        family="fix_flaky",
        spec=Spec(min_mutants_killed=1.0, flaky_runs=3),
        initial_files={
            "tests/test_a.py": "def test_a():\n    assert True\n",
            "tests/test_b.py": "def test_b():\n    assert True\n",
        },
    )
    workspace = task.workspace_dir

    def flaky_responder(names, _coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            if targets == ("tests/test_a.py", "tests/test_b.py"):
                return _run(exit_code=1, total=2, failed=1)
            return _run(total=2)
        if names[0].startswith("benign"):
            return _run(total=2)
        return _run(exit_code=1, total=2, failed=1)

    result = await FakeGrader(task, flaky_responder).grade(workspace)
    assert result.failure_category == "tests_fail"
    assert result.component_scores["flaky_runs_passed"] == 2

    def reliable(names, coverage, targets):  # type: ignore[no-untyped-def]
        if not names:
            return _run(total=2)
        return flaky_responder(names, coverage, targets)

    assert (await FakeGrader(task, reliable).grade(workspace)).passed is True


def test_parse_junit_counts_collection_errors() -> None:
    grader = Grader.__new__(Grader)
    assert grader is not None
    from latch_bench.grader import _parse_junit

    xml = (
        "<testsuite><testcase name='a' classname='tests.a'/>"
        "<testcase name='b'><failure message='bad'/></testcase>"
        "<testcase name='c'><error message='boom'/></testcase>"
        "<testcase name='d'><skipped/></testcase></testsuite>"
    )
    assert _parse_junit(xml) == (4, 1, 1, 1, 1)


def test_parse_junit_keeps_per_test_ids_with_duplicates_and_params() -> None:
    from latch_bench.grader import _parse_junit_results

    xml = (
        "<testsuite>"
        "<testcase classname='tests.test_x' name='test_a'/>"
        "<testcase classname='tests.test_x' name='test_a'>"
        "<failure message='bad'/></testcase>"
        "<testcase classname='tests.test_x' name='test_param[one]'>"
        "<error message='boom'/></testcase>"
        "<testcase classname='tests.test_x' name='test_param[two]'>"
        "<skipped/></testcase>"
        "<testcase classname='' name='tests.test_broken'>"
        "<error message='collection'/></testcase>"
        "</testsuite>"
    )
    total, passed, failed, errors, skipped, results = _parse_junit_results(xml)
    assert (total, passed, failed, errors, skipped) == (5, 1, 1, 2, 1)
    assert results == {
        "tests.test_x::test_a": "passed",
        "tests.test_x::test_a#2": "failed",
        "tests.test_x::test_param[one]": "error",
        "tests.test_x::test_param[two]": "skipped",
        "::tests.test_broken": "error",
    }
