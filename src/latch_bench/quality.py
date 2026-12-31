import asyncio
import fnmatch
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from latch_bench.grader import IGNORED_NAMES, Grader, VariantRun, apply_patch
from latch_bench.mutate import generate_candidates, make_patch
from latch_bench.runner import load_records
from latch_bench.task import QUALITY_FAMILIES, Task


class QualityError(RuntimeError):
    pass


@dataclass(frozen=True)
class QualityMutationSummary:
    task_id: str
    candidates: int
    import_dropped: int
    never_caught_dropped: int
    kept: int


class _VariantGrader(Protocol):
    async def run_variant(
        self,
        agent_workspace: Path,
        *,
        patches: list[Path] | None = None,
        coverage: bool = False,
        targets: list[str] | None = None,
    ) -> VariantRun: ...


def _matches(relative: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatch(relative, pattern) or Path(relative).match(pattern)
        for pattern in patterns
    )


def _source_module(task: Task) -> tuple[Path, str]:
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
        raise QualityError(f"Task {task.id} has no protected Python source file")
    source = files[0]
    return source, source.relative_to(task.workspace_dir).as_posix()


def _module_imports(source: str, relative_path: str) -> bool:
    path = Path(relative_path)
    if path.name == "__init__.py":
        module_name = ".".join(path.parent.parts)
    else:
        module_name = ".".join(path.with_suffix("").parts)
    with tempfile.TemporaryDirectory(prefix="latch-quality-import-") as temp_dir:
        target = Path(temp_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = temp_dir
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import importlib\n"
                    f"importlib.import_module({module_name!r})\n",
                ],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            return False
    return result.returncode == 0


def _copy_task_workspace(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns(*IGNORED_NAMES),
    )


async def _check_caught(
    grader: _VariantGrader,
    workspace: Path,
    patch: Path,
    semaphore: asyncio.Semaphore,
) -> bool:
    async with semaphore:
        run = await grader.run_variant(
            workspace, patches=[patch], coverage=False
        )
    return not run.all_passed


async def make_quality_mutants(
    results_path: Path,
    tasks: list[Task],
    *,
    force: bool = False,
    concurrency: int = 4,
    runtime: str = "docker",
    grader_factory: Callable[[Task], _VariantGrader] | None = None,
    import_checker: Callable[[str, str], bool] | None = None,
    limit: int = 40,
) -> list[QualityMutationSummary]:
    results_path = Path(results_path)
    if not results_path.exists():
        raise QualityError(f"Results file does not exist: {results_path}")
    selected = [task for task in tasks if task.family in QUALITY_FAMILIES]
    if not selected:
        raise QualityError("No write-tests or reduce-bloat tasks selected")
    directories = {
        task.id: task.hidden_dir / "quality" for task in selected
    }
    if not force:
        for task_id, directory in directories.items():
            if directory.is_dir() and any(directory.iterdir()):
                raise QualityError(
                    f"Quality mutant directory already exists for {task_id}: "
                    f"{directory}; use --force to replace it"
                )

    records = load_records(results_path)
    suite_orders: dict[str, dict[Path, tuple[int, str]]] = {}
    for record in records:
        if (
            record.task_id not in directories
            or record.status != "complete"
            or record.passed is not True
        ):
            continue
        if not record.workspace_path:
            raise QualityError(
                f"Passing record for task {record.task_id} trial {record.trial} "
                "has no workspace_path"
            )
        workspace = Path(record.workspace_path)
        if not workspace.is_dir():
            raise QualityError(
                f"Workspace is missing for task {record.task_id} trial "
                f"{record.trial}: {workspace}"
            )
        order = (
            record.trial,
            record.session_id or record.workspace_path or "",
        )
        task_orders = suite_orders.setdefault(record.task_id, {})
        if workspace not in task_orders or order < task_orders[workspace]:
            task_orders[workspace] = order
    suites: dict[str, list[Path]] = {
        task_id: sorted(order_map, key=lambda path: (order_map[path], str(path)))
        for task_id, order_map in suite_orders.items()
    }

    make_grader = grader_factory or (lambda task: Grader(task, runtime=runtime))
    check_import = import_checker or _module_imports
    semaphore = asyncio.Semaphore(max(1, concurrency))
    kept_patches: dict[str, list[str]] = {}

    async def process_task(task: Task) -> QualityMutationSummary:
        source_path, relative_path = _source_module(task)
        original = source_path.read_text(encoding="utf-8")
        candidates = generate_candidates(original)
        grader = make_grader(task)
        import_dropped = 0
        never_caught = 0
        kept_texts: list[str] = []
        with tempfile.TemporaryDirectory(
            prefix=f"latch-quality-{task.id}-"
        ) as temp_dir:
            root = Path(temp_dir)
            reference = root / "reference"
            _copy_task_workspace(task.workspace_dir, reference)
            apply_patch(reference, task.reference_patch)
            patches_dir = root / "patches"
            patches_dir.mkdir()
            task_suites = suites.get(task.id, [])
            for index, candidate in enumerate(candidates):
                if len(kept_texts) >= limit:
                    break
                if not await asyncio.to_thread(
                    check_import, candidate.source, relative_path
                ):
                    import_dropped += 1
                    continue
                patch_text = make_patch(original, candidate.source, relative_path)
                patch_path = patches_dir / f"candidate_{index:04d}.patch"
                patch_path.write_text(patch_text, encoding="utf-8")
                caught = await _check_caught(
                    grader, reference, patch_path, semaphore
                )
                if not caught:
                    for workspace in task_suites:
                        if await _check_caught(
                            grader, workspace, patch_path, semaphore
                        ):
                            caught = True
                            break
                if not caught:
                    never_caught += 1
                    continue
                kept_texts.append(patch_text)
        kept_patches[task.id] = kept_texts
        return QualityMutationSummary(
            task_id=task.id,
            candidates=len(candidates),
            import_dropped=import_dropped,
            never_caught_dropped=never_caught,
            kept=len(kept_texts),
        )

    summaries = await asyncio.gather(*(process_task(task) for task in selected))
    for task in selected:
        directory = directories[task.id]
        if directory.exists() and force:
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for index, patch_text in enumerate(kept_patches[task.id], 1):
            (directory / f"quality_{index:02d}.patch").write_text(
                patch_text, encoding="utf-8"
            )
    return list(summaries)
