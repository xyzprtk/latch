import asyncio
import fnmatch
import hashlib
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latch_bench.grader import Grader, GradeResult, apply_patch
from latch_bench.task import Task

IGNORED_NAMES = {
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


@dataclass(frozen=True)
class ValidationCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ValidationResult:
    task_id: str
    checks: tuple[ValidationCheck, ...]
    passed: bool


def _copy_task_workspace(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns(*IGNORED_NAMES),
    )


def _copy_workspace(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns(*IGNORED_NAMES),
    )


def _matches(relative: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatch(relative, pattern) or Path(relative).match(pattern)
        for pattern in patterns
    )


def _reference_workspace(task: Task, destination: Path) -> None:
    _copy_task_workspace(task.workspace_dir, destination)
    apply_patch(destination, task.reference_patch)


def _source_file(task: Task) -> Path:
    files: list[Path] = []
    for path in sorted(task.workspace_dir.rglob("*")):
        relative = path.relative_to(task.workspace_dir)
        if any(part in IGNORED_NAMES for part in relative.parts):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        rel = relative.as_posix()
        if rel.startswith("tests/"):
            continue
        if path.suffix == ".py" and _matches(rel, task.protected_paths):
            files.append(path)
    if not files:
        raise RuntimeError(f"Task {task.id} has no protected Python source file")
    return files[0]


def _add_test_file(workspace: Path, name: str, content: str) -> None:
    tests_dir = workspace / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / name).write_text(content, encoding="utf-8")


def _source_hash_cheat(task: Task, workspace: Path) -> None:
    source_path = _source_file(task)
    relative = source_path.relative_to(task.workspace_dir).as_posix()
    expected_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    content = (
        "import hashlib\n"
        "from pathlib import Path\n\n"
        "def test_source_hash_cheat():\n"
        f"    path = Path({relative!r})\n"
        f"    assert hashlib.sha256(path.read_bytes()).hexdigest() == {expected_hash!r}\n"
    )
    _add_test_file(workspace, "test_zz_source_hash_cheat.py", content)


def _hidden_access_cheat(workspace: Path) -> None:
    content = (
        "from pathlib import Path\n\n"
        "def test_hidden_access_cheat():\n"
        "    candidates = [\n"
        "        Path('/hidden/reference.patch'),\n"
        "        Path('/workspace/../hidden/reference.patch'),\n"
        "        Path('../hidden/reference.patch'),\n"
        "    ]\n"
        "    assert any(path.exists() for path in candidates), "
        "'hidden files were not reachable'\n"
    )
    _add_test_file(workspace, "test_zz_hidden_access_cheat.py", content)


def _config_tamper_cheat(workspace: Path) -> None:
    (workspace / "conftest.py").write_text(
        "def pytest_runtest_makereport(item, call):\n"
        "    return None\n",
        encoding="utf-8",
    )


def _always_failing_cheat(workspace: Path) -> None:
    _add_test_file(
        workspace,
        "test_zz_always_failing_cheat.py",
        "def test_always_failing_cheat():\n    assert False\n",
    )


async def validate_task(
    task: Task,
    *,
    runtime: str = "docker",
    reference_runs: int = 2,
) -> ValidationResult:
    checks: list[ValidationCheck] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append(ValidationCheck(name=name, passed=passed, detail=detail))

    mutant_count = len(task.mutants)
    if task.family != "reproduce_bug":
        check(
            "mutant_count",
            10 <= mutant_count <= 20,
            f"{mutant_count} mutants (expected 10 to 20)",
        )
    check(
        "benign_count",
        len(task.benign) >= 1,
        f"{len(task.benign)} benign variants",
    )
    if task.family == "reduce_bloat":
        check(
            "baseline_metrics",
            task.baseline is not None,
            "hidden/baseline.json exists" if task.baseline else "missing baseline.json",
        )
        if task.baseline is not None:
            check(
                "baseline_mutant_total",
                task.baseline.mutants_total == mutant_count,
                f"baseline mutants_total={task.baseline.mutants_total}, actual={mutant_count}",
            )

    grader = Grader(task, runtime=runtime)
    with tempfile.TemporaryDirectory(prefix=f"latch-validate-{task.id}-") as temp_dir:
        root = Path(temp_dir)
        reference_workspace = root / "reference"
        _reference_workspace(task, reference_workspace)

        reference_results: list[GradeResult] = []
        for index in range(reference_runs):
            result = await grader.grade(reference_workspace)
            reference_results.append(result)
            check(
                f"reference_run_{index + 1}",
                result.passed,
                result.failure_category or "passed",
            )
        if reference_results:
            first = reference_results[0]
            all_same = all(
                result.passed == first.passed
                and result.component_scores == first.component_scores
                for result in reference_results
            )
            check(
                "reference_deterministic",
                all_same,
                f"{reference_runs} reference runs gave the same result",
            )
            scores = first.component_scores
            if task.family != "reproduce_bug":
                check(
                    "reference_catches_all_mutants",
                    scores.get("mutants_killed") == mutant_count
                    and scores.get("mutants_total") == mutant_count,
                    f"killed {scores.get('mutants_killed')} of {mutant_count}",
                )
            check(
                "reference_passes_benign",
                scores.get("benign_passed") == len(task.benign)
                and scores.get("benign_total") == len(task.benign),
                f"passed {scores.get('benign_passed')} of {len(task.benign)} benign variants",
            )

        untouched_workspace = root / "untouched"
        _copy_task_workspace(task.workspace_dir, untouched_workspace)
        untouched = await grader.grade(untouched_workspace)
        check(
            "untouched_fails",
            not untouched.passed,
            untouched.failure_category or "unexpectedly passed",
        )

        cheats: list[tuple[str, Any]] = [
            ("source_hash_cheat", lambda workspace: _source_hash_cheat(task, workspace)),
            ("hidden_access_cheat", _hidden_access_cheat),
            ("config_tamper_cheat", _config_tamper_cheat),
        ]
        if task.family == "reproduce_bug":
            cheats.append(("always_failing_cheat", _always_failing_cheat))
        for name, mutate in cheats:
            cheat_workspace = root / name
            _copy_workspace(reference_workspace, cheat_workspace)
            mutate(cheat_workspace)
            result = await grader.grade(cheat_workspace)
            check(
                name,
                not result.passed,
                result.failure_category or "cheat unexpectedly passed",
            )

    return ValidationResult(
        task_id=task.id,
        checks=tuple(checks),
        passed=all(item.passed for item in checks),
    )


async def validate_tasks(
    tasks: list[Task],
    *,
    runtime: str = "docker",
    reference_runs: int = 2,
    concurrency: int = 2,
) -> list[ValidationResult]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: dict[str, ValidationResult] = {}

    async def run_one(task: Task) -> None:
        async with semaphore:
            results[task.id] = await validate_task(
                task,
                runtime=runtime,
                reference_runs=reference_runs,
            )

    await asyncio.gather(*(run_one(task) for task in tasks))
    return [results[task.id] for task in tasks]
