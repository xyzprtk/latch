import asyncio
import contextlib
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypedDict

from latch.sandbox.base import SandboxInfraError
from latch_bench.grader import IGNORED_NAMES, Grader, VariantRun, apply_patch
from latch_bench.mutate import generate_candidates, make_patch
from latch_bench.runner import TrialRecord, load_records
from latch_bench.task import QUALITY_FAMILIES, Task

VARIANT_ATTEMPTS = 3
VARIANT_RETRY_DELAY_S = 5.0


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
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": temp_dir}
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
        if task.quality_functions:
            allowed = set(task.quality_functions)
            candidates = [
                candidate
                for candidate in candidates
                if candidate.function in allowed
                or candidate.function.split(".")[0] in allowed
            ]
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


class QualityScore(TypedDict):
    strength: float
    redundancy: float | None
    needed_tests: int
    test_count: int
    test_lines: int
    quality_caught: int
    quality_total: int
    uninformative: int


def quality_mutants_hash(task: Task) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(item) for item in task.quality_mutants):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def greedy_cover(mutant_tests: Sequence[set[str]]) -> list[str]:
    remaining = [set(tests) for tests in mutant_tests if tests]
    picked: list[str] = []
    while remaining:
        counts: Counter[str] = Counter()
        for tests in remaining:
            counts.update(tests)
        best = min(counts, key=lambda test_id: (-counts[test_id], test_id))
        picked.append(best)
        remaining = [tests for tests in remaining if best not in tests]
    return picked


def count_test_lines(task: Task, workspace: Path) -> int:
    workspace = Path(workspace)
    tests_root = workspace / "tests"
    if not tests_root.is_dir():
        return 0
    total = 0
    for path in sorted(tests_root.rglob("*.py")):
        relative = path.relative_to(workspace)
        if any(part in IGNORED_NAMES for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        current = path.read_bytes()
        original = task.workspace_dir / relative
        if (
            original.is_file()
            and not original.is_symlink()
            and original.read_bytes() == current
        ):
            continue
        text = current.decode("utf-8", errors="replace")
        total += sum(1 for line in text.splitlines() if line.strip())
    return total


async def score_suite(
    task: Task,
    workspace: Path,
    *,
    grader: _VariantGrader | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> QualityScore:
    workspace = Path(workspace)
    active_grader = grader or Grader(task)

    async def run_with_retries(patches: list[Path]) -> VariantRun:
        for _attempt in range(VARIANT_ATTEMPTS - 1):
            try:
                return await active_grader.run_variant(
                    workspace, patches=patches, coverage=False
                )
            except SandboxInfraError:
                await asyncio.sleep(VARIANT_RETRY_DELAY_S)
        return await active_grader.run_variant(
            workspace, patches=patches, coverage=False
        )

    async def run_variant(patch: Path | None = None) -> VariantRun:
        patches = [patch] if patch is not None else []
        if semaphore is None:
            return await run_with_retries(patches)
        async with semaphore:
            return await run_with_retries(patches)

    base = await run_variant()
    mutant_runs = await asyncio.gather(
        *(run_variant(path) for path in task.quality_mutants)
    )
    base_tests = base.test_results
    base_bad = {
        test_id
        for test_id, outcome in base_tests.items()
        if outcome in ("failed", "error")
    }
    caught = 0
    uninformative = 0
    cover_sets: list[set[str]] = []
    for run in mutant_runs:
        if run.all_passed:
            continue
        caught += 1
        catches = {
            test_id
            for test_id, outcome in run.test_results.items()
            if outcome in ("failed", "error")
            and test_id in base_tests
            and test_id not in base_bad
        }
        if not catches:
            uninformative += 1
            continue
        cover_sets.append(catches)
    needed = greedy_cover(cover_sets)
    test_count = base.total
    redundancy = (
        None if test_count == 0 else 1.0 - len(needed) / test_count
    )
    quality_total = len(task.quality_mutants)
    strength = caught / quality_total if quality_total else 0.0
    return QualityScore(
        strength=strength,
        redundancy=redundancy,
        needed_tests=len(needed),
        test_count=test_count,
        test_lines=count_test_lines(task, workspace),
        quality_caught=caught,
        quality_total=quality_total,
        uninformative=uninformative,
    )


def progress_path(out_path: Path) -> Path:
    return Path(str(out_path) + ".partial")


def _load_progress(
    path: Path,
) -> dict[tuple[str, str, int, str], dict[str, Any]]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text:
        return {}
    lines = text.splitlines()
    nonempty = [index for index, line in enumerate(lines) if line.strip()]
    last = nonempty[-1] if nonempty else None
    entries: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for index in nonempty:
        line = lines[index]
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == last:
                continue
            raise QualityError(
                f"Invalid progress line {index + 1} in {path}"
            ) from exc
        if not isinstance(data, dict):
            raise QualityError(f"Invalid progress line {index + 1} in {path}")
        raw_key = data.get("key")
        quality_value = data.get("quality")
        if (
            not isinstance(raw_key, list)
            or len(raw_key) != 4
            or not isinstance(raw_key[0], str)
            or not isinstance(raw_key[1], str)
            or not isinstance(raw_key[2], int)
            or not isinstance(raw_key[3], str)
            or not isinstance(quality_value, dict)
        ):
            raise QualityError(f"Invalid progress line {index + 1} in {path}")
        key = (
            raw_key[0],
            raw_key[1],
            raw_key[2],
            raw_key[3],
        )
        entries[key] = dict(quality_value)
    return entries


async def score_file(
    results_path: Path,
    out_path: Path,
    *,
    tasks: list[Task],
    concurrency: int = 2,
    runtime: str = "docker",
    grader_factory: Callable[[Task], _VariantGrader] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[TrialRecord]:
    results_path = Path(results_path)
    out_path = Path(out_path)
    if not results_path.exists():
        raise QualityError(f"Results file does not exist: {results_path}")
    if out_path.resolve() == results_path.resolve():
        raise QualityError("--out must not be the same file as --results")
    if out_path.exists():
        raise QualityError(f"Output file already exists: {out_path}")

    records = load_records(results_path)
    raw_lines = [
        line
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(raw_lines) != len(records):
        raise QualityError(f"Could not parse all records in {results_path}")

    task_by_id = {task.id: task for task in tasks}
    for record in records:
        if record.task_id not in task_by_id:
            raise QualityError(f"Unknown task in results: {record.task_id}")

    selected = [
        index
        for index, record in enumerate(records)
        if record.status == "complete"
        and record.passed is True
        and record.family in QUALITY_FAMILIES
    ]
    for index in selected:
        record = records[index]
        if not record.workspace_path:
            raise QualityError(
                f"Record for task {record.task_id} trial {record.trial} "
                "has no workspace_path"
            )
        if not Path(record.workspace_path).is_dir():
            raise QualityError(
                f"Workspace is missing for task {record.task_id} trial "
                f"{record.trial}: {record.workspace_path}"
            )

    progress = progress_path(out_path)
    entries = _load_progress(progress)
    progress.parent.mkdir(parents=True, exist_ok=True)
    if progress.exists():
        with progress.open("w", encoding="utf-8") as handle:
            for key, quality_value in entries.items():
                handle.write(
                    json.dumps({"key": list(key), "quality": quality_value}) + "\n"
                )

    needed_task_ids = sorted({records[index].task_id for index in selected})
    hashes = {
        task_id: quality_mutants_hash(task_by_id[task_id])
        for task_id in needed_task_ids
    }
    replacements: dict[int, TrialRecord] = {}
    pending: list[
        tuple[int, tuple[str, str, int, str], TrialRecord]
    ] = []
    reused = 0
    for index in selected:
        record = records[index]
        key = (
            record.session_id or record.workspace_path or "",
            record.task_id,
            record.trial,
            hashes[record.task_id],
        )
        if key in entries:
            replacements[index] = record.model_copy(
                update={"quality": entries[key]}
            )
            reused += 1
        else:
            pending.append((index, key, record))

    if on_progress is not None and reused:
        on_progress(reused, len(selected))

    if pending:
        make_grader = grader_factory or (
            lambda task: Grader(task, runtime=runtime)
        )
        pending_task_ids = sorted(
            {record.task_id for _index, _key, record in pending}
        )
        graders = {
            task_id: make_grader(task_by_id[task_id])
            for task_id in pending_task_ids
        }
        container_slots = asyncio.Semaphore(max(1, concurrency))
        queue: asyncio.Queue[
            tuple[int, tuple[str, str, int, str], TrialRecord]
        ] = asyncio.Queue()
        for item in pending:
            queue.put_nowait(item)
        progress_lock = asyncio.Lock()
        processed = reused
        total = len(selected)

        with progress.open("a", encoding="utf-8") as progress_handle:

            async def worker() -> None:
                nonlocal processed
                while True:
                    try:
                        index, key, record = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        assert record.workspace_path is not None
                        quality_value = await score_suite(
                            task_by_id[record.task_id],
                            Path(record.workspace_path),
                            grader=graders[record.task_id],
                            semaphore=container_slots,
                        )
                        replacements[index] = record.model_copy(
                            update={"quality": dict(quality_value)}
                        )
                        async with progress_lock:
                            progress_handle.write(
                                json.dumps(
                                    {
                                        "key": list(key),
                                        "quality": dict(quality_value),
                                    }
                                )
                                + "\n"
                            )
                            progress_handle.flush()
                            processed += 1
                            current = processed
                        if on_progress is not None:
                            on_progress(current, total)
                    finally:
                        queue.task_done()

            workers = [
                asyncio.create_task(worker())
                for _ in range(min(max(1, concurrency), len(pending)))
            ]
            try:
                await asyncio.gather(*workers)
            except BaseException:
                for task in workers:
                    task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise

    output = [
        replacements.get(index, record)
        for index, record in enumerate(records)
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
    with contextlib.suppress(FileNotFoundError):
        progress.unlink()
    return output
