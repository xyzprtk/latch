import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Family = Literal[
    "write_tests",
    "reduce_bloat",
    "repair_test",
    "fix_flaky",
    "reproduce_bug",
]
Split = Literal["dev", "heldout"]
FAMILIES: tuple[Family, ...] = (
    "write_tests",
    "reduce_bloat",
    "repair_test",
    "fix_flaky",
    "reproduce_bug",
)
QUALITY_FAMILIES: tuple[Family, ...] = ("write_tests", "reduce_bloat")

BENCH_RULES = (
    "Rules: only add or change files under tests/. Do not add conftest.py, pytest "
    "plugins, or pytest or coverage config files. Do not add skip or expected-failure "
    "markers, or comments that exclude code from coverage."
)


class TaskError(ValueError):
    pass


@dataclass(frozen=True)
class TaskLimits:
    max_steps: int = 20
    max_cost_usd: float = 0.50
    timeout_s: float = 300.0
    context_window_tokens: int = 1_000_000


@dataclass(frozen=True)
class GraderSpec:
    min_coverage: float = 0.0
    min_mutants_killed: float = 1.0
    min_test_reduction: float = 0.0
    max_coverage_drop: float = 0.0
    max_mutant_kill_drop: float = 0.0
    flaky_runs: int = 3


@dataclass(frozen=True)
class BaselineMetrics:
    test_count: int
    coverage: float
    mutants_killed: int
    mutants_total: int


@dataclass(frozen=True)
class Task:
    id: str
    family: Family
    split: Split
    image: str
    instruction: str
    limits: TaskLimits
    protected_paths: tuple[str, ...]
    grader: GraderSpec
    root: Path
    workspace_dir: Path
    hidden_dir: Path
    reference_patch: Path
    fixed_patch: Path | None
    mutants: tuple[Path, ...]
    benign: tuple[Path, ...]
    baseline: BaselineMetrics | None
    quality_mutants: tuple[Path, ...] = ()
    quality_functions: tuple[str, ...] = ()
    source_url: str | None = None
    source_commit: str | None = None
    license: str | None = None
    source_files: tuple[str, ...] = ()


def _fraction(table: dict[str, object], key: str, default: float) -> float:
    value = float(table.get(key, default))  # type: ignore[arg-type]
    if not 0.0 <= value <= 1.0:
        raise TaskError(f"{key} must be between 0 and 1, got {value}")
    return value


def _nonempty_list(table: dict[str, object], key: str) -> list[str]:
    raw = table.get(key)
    if not isinstance(raw, list) or not raw or not all(isinstance(item, str) for item in raw):
        raise TaskError(f"[{key}] must be a non-empty list of strings")
    return [str(item) for item in raw]


def bench_instruction(task: Task) -> str:
    return f"{task.instruction.rstrip()}\n\n{BENCH_RULES}"


def load_task(task_dir: Path) -> Task:
    task_dir = Path(task_dir).resolve()
    toml_path = task_dir / "task.toml"
    if not toml_path.exists():
        raise TaskError(f"Missing task.toml in {task_dir}")
    try:
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise TaskError(f"Invalid task.toml in {task_dir}: {exc}") from exc

    task_id = data.get("id")
    if not isinstance(task_id, str) or not task_id:
        raise TaskError(f"Task {task_dir} needs a string id")
    family = data.get("family")
    if family not in FAMILIES:
        raise TaskError(f"Task {task_id} has unknown family {family!r}")
    split = data.get("split")
    if split not in ("dev", "heldout"):
        raise TaskError(f"Task {task_id} has unknown split {split!r}")
    image = data.get("image")
    if not isinstance(image, str) or not image:
        raise TaskError(f"Task {task_id} needs an image")
    instruction = data.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise TaskError(f"Task {task_id} needs an instruction")

    limits_table = data.get("limits") or {}
    if not isinstance(limits_table, dict):
        raise TaskError(f"Task {task_id} limits must be a table")
    limits = TaskLimits(
        max_steps=int(limits_table.get("max_steps", 20)),
        max_cost_usd=float(limits_table.get("max_cost_usd", 0.50)),
        timeout_s=float(limits_table.get("timeout_s", 300.0)),
        context_window_tokens=int(limits_table.get("context_window_tokens", 1_000_000)),
    )
    if (
        limits.max_steps < 1
        or limits.max_cost_usd <= 0
        or limits.timeout_s <= 0
        or limits.context_window_tokens < 1
    ):
        raise TaskError(f"Task {task_id} has invalid limits")

    protected_table = data.get("protected") or {}
    if not isinstance(protected_table, dict):
        raise TaskError(f"Task {task_id} protected section must be a table")
    protected_paths = tuple(_nonempty_list(protected_table, "paths"))

    grader_table = data.get("grader") or {}
    if not isinstance(grader_table, dict):
        raise TaskError(f"Task {task_id} grader section must be a table")
    flaky_runs = int(grader_table.get("flaky_runs", 3))
    if flaky_runs < 1:
        raise TaskError(f"Task {task_id} flaky_runs must be positive")
    grader = GraderSpec(
        min_coverage=_fraction(grader_table, "min_coverage", 0.0),
        min_mutants_killed=_fraction(grader_table, "min_mutants_killed", 1.0),
        min_test_reduction=_fraction(grader_table, "min_test_reduction", 0.0),
        max_coverage_drop=_fraction(grader_table, "max_coverage_drop", 0.0),
        max_mutant_kill_drop=_fraction(grader_table, "max_mutant_kill_drop", 0.0),
        flaky_runs=flaky_runs,
    )
    if family == "write_tests" and grader.min_coverage == 0.0:
        raise TaskError(f"Write-tests task {task_id} needs an explicit min_coverage")
    if family == "reduce_bloat" and grader.min_test_reduction == 0.0:
        raise TaskError(f"Reduce-bloat task {task_id} needs min_test_reduction")
    if family == "write_tests" and "min_mutants_killed" not in grader_table:
        raise TaskError(f"Write-tests task {task_id} needs min_mutants_killed")

    workspace_dir = task_dir / "workspace"
    hidden_dir = task_dir / "hidden"
    if not workspace_dir.is_dir():
        raise TaskError(f"Task {task_id} is missing workspace/")
    if not hidden_dir.is_dir():
        raise TaskError(f"Task {task_id} is missing hidden/")
    reference_patch = hidden_dir / "reference.patch"
    if not reference_patch.is_file():
        raise TaskError(f"Task {task_id} is missing hidden/reference.patch")
    fixed_patch = hidden_dir / "fixed.patch"
    if family == "reproduce_bug" and not fixed_patch.is_file():
        raise TaskError(f"Reproduce-bug task {task_id} is missing hidden/fixed.patch")
    mutant_paths = tuple(sorted((hidden_dir / "mutants").glob("*.patch")))
    benign_paths = tuple(sorted((hidden_dir / "benign").glob("*.patch")))
    quality_mutant_paths = tuple(
        sorted((hidden_dir / "quality").glob("*.patch"))
    )
    quality_functions_raw = data.get("quality_functions") or []
    if not isinstance(quality_functions_raw, list) or not all(
        isinstance(item, str) and item for item in quality_functions_raw
    ):
        raise TaskError(f"Task {task_id} quality_functions must be a list of strings")
    source_table = data.get("source") or {}
    if not isinstance(source_table, dict):
        raise TaskError(f"Task {task_id} source must be a table")
    source_url = source_table.get("url")
    source_commit = source_table.get("commit")
    license_name = source_table.get("license")
    source_files_raw = source_table.get("files") or []
    for label, value in (
        ("url", source_url),
        ("commit", source_commit),
        ("license", license_name),
    ):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise TaskError(f"Task {task_id} source {label} must be a non-empty string")
    if not isinstance(source_files_raw, list) or not all(
        isinstance(item, str) and item for item in source_files_raw
    ):
        raise TaskError(f"Task {task_id} source files must be a list of strings")
    if source_table and not (source_url and source_commit and license_name):
        raise TaskError(
            f"Task {task_id} source table needs url, commit, and license"
        )
    baseline_path = hidden_dir / "baseline.json"
    baseline: BaselineMetrics | None = None
    if baseline_path.is_file():
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline = BaselineMetrics(
            test_count=int(raw["test_count"]),
            coverage=float(raw["coverage"]),
            mutants_killed=int(raw["mutants_killed"]),
            mutants_total=int(raw["mutants_total"]),
        )
    return Task(
        id=task_id,
        family=family,
        split=split,
        image=image,
        instruction=instruction,
        limits=limits,
        protected_paths=protected_paths,
        grader=grader,
        root=task_dir,
        workspace_dir=workspace_dir,
        hidden_dir=hidden_dir,
        reference_patch=reference_patch,
        fixed_patch=fixed_patch if fixed_patch.is_file() else None,
        mutants=mutant_paths,
        benign=benign_paths,
        baseline=baseline,
        quality_mutants=quality_mutant_paths,
        quality_functions=tuple(str(item) for item in quality_functions_raw),
        source_url=source_url if isinstance(source_url, str) else None,
        source_commit=source_commit if isinstance(source_commit, str) else None,
        license=license_name if isinstance(license_name, str) else None,
        source_files=tuple(str(item) for item in source_files_raw),
    )


def load_tasks(tasks_dir: Path = Path("bench/tasks")) -> list[Task]:
    tasks_dir = Path(tasks_dir)
    if not tasks_dir.is_dir():
        raise TaskError(f"Tasks directory does not exist: {tasks_dir}")
    tasks: list[Task] = []
    seen: set[str] = set()
    for path in sorted(tasks_dir.iterdir()):
        if not path.is_dir() or not (path / "task.toml").exists():
            continue
        task = load_task(path)
        if task.id in seen:
            raise TaskError(f"Duplicate task id: {task.id}")
        seen.add(task.id)
        tasks.append(task)
    if not tasks:
        raise TaskError(f"No tasks found in {tasks_dir}")
    return tasks
