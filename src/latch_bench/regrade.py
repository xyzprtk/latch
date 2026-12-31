import asyncio
import contextlib
import os
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from latch_bench.grader import Grader, GradeResult
from latch_bench.runner import TrialRecord, load_records, map_stop_reason
from latch_bench.task import Task


class RegradeError(RuntimeError):
    pass


class _GraderLike(Protocol):
    async def grade(self, agent_workspace: Path) -> GradeResult: ...


def current_git_commit() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RegradeError(
            f"Could not determine current git commit: {result.stderr.strip()}"
        )
    return result.stdout.strip()


async def regrade_file(
    results_path: Path,
    out_path: Path,
    *,
    tasks: list[Task],
    family: str | None = None,
    concurrency: int = 2,
    runtime: str = "docker",
    grader_factory: Callable[[Task], _GraderLike] | None = None,
    commit: str | None = None,
    now: datetime | None = None,
) -> list[TrialRecord]:
    results_path = Path(results_path)
    out_path = Path(out_path)
    if not results_path.exists():
        raise RegradeError(f"Results file does not exist: {results_path}")
    if out_path.resolve() == results_path.resolve():
        raise RegradeError("--out must not be the same file as --results")
    if out_path.exists():
        raise RegradeError(f"Output file already exists: {out_path}")

    records = load_records(results_path)
    raw_lines = [
        line
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(raw_lines) != len(records):
        raise RegradeError(f"Could not parse all records in {results_path}")

    task_by_id = {task.id: task for task in tasks}
    for record in records:
        if record.task_id not in task_by_id:
            raise RegradeError(f"Unknown task in results: {record.task_id}")

    selected = [
        index
        for index, record in enumerate(records)
        if record.status == "complete"
        and (family is None or record.family == family)
    ]
    for index in selected:
        record = records[index]
        if not record.workspace_path:
            raise RegradeError(
                f"Record for task {record.task_id} trial {record.trial} "
                "has no workspace_path"
            )
        if not Path(record.workspace_path).is_dir():
            raise RegradeError(
                f"Workspace is missing for task {record.task_id} trial "
                f"{record.trial}: {record.workspace_path}"
            )

    make_grader = grader_factory or (lambda task: Grader(task, runtime=runtime))
    needed_tasks = sorted({records[index].task_id for index in selected})
    graders = {task_id: make_grader(task_by_id[task_id]) for task_id in needed_tasks}
    regrade_commit = commit if commit is not None else current_git_commit()
    regraded_at = now or datetime.now(UTC)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def grade_one(index: int) -> tuple[int, TrialRecord]:
        record = records[index]
        async with semaphore:
            assert record.workspace_path is not None
            result = await graders[record.task_id].grade(Path(record.workspace_path))
        failure = (
            None
            if result.passed
            else (
                result.failure_category
                if result.failure_category is not None
                else map_stop_reason(record.stop_reason)
            )
        )
        updated = record.model_copy(
            update={
                "passed": result.passed,
                "component_scores": result.component_scores,
                "failure_category": failure,
                "regraded_at": regraded_at,
                "regrade_commit": regrade_commit,
            }
        )
        return index, updated

    graded = await asyncio.gather(*(grade_one(index) for index in selected))
    replacements = dict(graded)
    output = [
        replacements.get(index, record) for index, record in enumerate(records)
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temp_name = tempfile.mkstemp(
        dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            for index, record in enumerate(output):
                if index in replacements:
                    handle.write(record.model_dump_json() + "\n")
                else:
                    handle.write(raw_lines[index] + "\n")
        os.replace(temp_name, out_path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise
    return output
