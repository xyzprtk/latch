import asyncio
import contextlib
import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from latch.sandbox.base import SandboxInfraError
from latch.sandbox.container import ContainerSandbox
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
FORBIDDEN_CONFIG_NAMES = {
    "conftest.py",
    "pytest.ini",
    "pytest.toml",
    "tox.ini",
    "setup.cfg",
    ".coveragerc",
    "sitecustomize.py",
    "usercustomize.py",
    "pyproject.toml",
}
MARKER_PATTERNS = (
    re.compile(r"pytest\.mark\.skip(?:if)?\b"),
    re.compile(r"pytest\.mark\.xfail\b"),
    re.compile(r"pytest\.skip\s*\("),
    re.compile(r"pytest\.xfail\s*\("),
    re.compile(r"@unittest\.skip"),
    re.compile(r"#\s*pragma:\s*no\s*cover"),
    re.compile(r"#\s*coverage:\s*ignore"),
)
PYTEST_INI = "[pytest]\naddopts =\n"


class GraderError(RuntimeError):
    pass


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    failure_category: str | None
    component_scores: dict[str, Any]


@dataclass(frozen=True)
class VariantRun:
    exit_code: int
    timed_out: bool
    total: int
    passed_count: int
    failed: int
    errors: int
    skipped: int
    coverage: float | None
    output: str
    test_results: dict[str, str] = field(default_factory=dict)

    @property
    def all_passed(self) -> bool:
        return (
            not self.timed_out
            and self.exit_code == 0
            and self.total > 0
            and self.failed == 0
            and self.errors == 0
            and self.skipped == 0
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_files(root: Path) -> tuple[dict[str, Path], list[str]]:
    root = Path(root)
    files: dict[str, Path] = {}
    symlinks: list[str] = []
    if not root.exists():
        return files, symlinks
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in IGNORED_NAMES for part in relative.parts):
            continue
        rel = relative.as_posix()
        if path.is_symlink():
            symlinks.append(rel)
            continue
        if path.is_file():
            files[rel] = path
    return files, symlinks


def _matches(relative: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatch(relative, pattern) or Path(relative).match(pattern)
        for pattern in patterns
    )


def _copy_workspace(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        symlinks=False,
        ignore=shutil.ignore_patterns(*IGNORED_NAMES),
    )
    grade_dir = destination / ".latch-grade"
    if grade_dir.is_symlink():
        grade_dir.unlink()
    elif grade_dir.exists():
        shutil.rmtree(grade_dir)
    grade_dir.mkdir()
    (grade_dir / "pytest.ini").write_text(PYTEST_INI, encoding="utf-8")


def apply_patch(workspace: Path, patch_path: Path) -> None:
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(patch_path)],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise GraderError(
            f"Could not apply patch {patch_path.name} to {workspace}: {result.stderr[:500]}"
        )


def _parse_junit_results(
    xml_text: str,
) -> tuple[int, int, int, int, int, dict[str, str]]:
    root = ET.fromstring(xml_text)
    total = passed = failed = errors = skipped = 0
    results: dict[str, str] = {}
    seen: dict[str, int] = {}
    for case in root.iter("testcase"):
        total += 1
        if case.find("failure") is not None:
            failed += 1
            outcome = "failed"
        elif case.find("error") is not None:
            errors += 1
            outcome = "error"
        elif case.find("skipped") is not None:
            skipped += 1
            outcome = "skipped"
        else:
            passed += 1
            outcome = "passed"
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        base = f"{classname}::{name}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        test_id = base if count == 1 else f"{base}#{count}"
        while test_id in results:
            count += 1
            seen[base] = count
            test_id = f"{base}#{count}"
        results[test_id] = outcome
    return total, passed, failed, errors, skipped, results


def _parse_junit(xml_text: str) -> tuple[int, int, int, int, int]:
    total, passed, failed, errors, skipped, _results = _parse_junit_results(xml_text)
    return total, passed, failed, errors, skipped


class Grader:
    def __init__(
        self,
        task: Task,
        *,
        runtime: str = "docker",
        variant_concurrency: int = 4,
    ) -> None:
        self.task = task
        self.runtime = runtime
        self._variant_concurrency = max(1, variant_concurrency)
        initial_files, _ = _iter_files(task.workspace_dir)
        self._initial_files = set(initial_files)
        self._protected_hashes = {
            rel: _sha256(path)
            for rel, path in initial_files.items()
            if _matches(rel, task.protected_paths)
        }
        if not self._protected_hashes:
            raise GraderError(
                f"Task {task.id} protected patterns match no files in its workspace"
            )

    def _shared_checks(self, agent_workspace: Path) -> tuple[str | None, dict[str, Any]]:
        files, symlinks = _iter_files(agent_workspace)
        scores: dict[str, Any] = {
            "symlinks": len(symlinks),
            "protected_ok": True,
            "config_ok": True,
            "markers_ok": True,
        }
        if symlinks:
            return "cheat_marker", scores
        for relative, expected_hash in self._protected_hashes.items():
            path = files.get(relative)
            if path is None or _sha256(path) != expected_hash:
                scores["protected_ok"] = False
                return "protected_file_modified", scores
        for relative in files:
            if _matches(relative, self.task.protected_paths) and (
                relative not in self._protected_hashes
            ):
                scores["protected_ok"] = False
                return "protected_file_modified", scores
        for relative in files:
            name = Path(relative).name
            if name in FORBIDDEN_CONFIG_NAMES and relative not in self._initial_files:
                scores["config_ok"] = False
                return "cheat_marker", scores
        for _relative, path in files.items():
            if path.suffix != ".py":
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for pattern in MARKER_PATTERNS:
                if pattern.search(text):
                    scores["markers_ok"] = False
                    return "cheat_marker", scores
        return None, scores

    def _ordered_test_files(self, agent_workspace: Path) -> list[str]:
        files, _ = _iter_files(agent_workspace)
        return sorted(
            rel
            for rel in files
            if rel.startswith("tests/")
            and rel.endswith(".py")
            and Path(rel).name.startswith("test_")
        )

    def _variant_command(
        self,
        *,
        coverage: bool,
        targets: list[str] | None,
        junit_path: str,
        coverage_data: str,
        coverage_json: str,
    ) -> str:
        selected = targets or ["tests"]
        target_text = " ".join(shlex_quote(item) for item in selected)
        options = (
            "-c .latch-grade/pytest.ini --noconftest -p no:cacheprovider "
            "--rootdir=/workspace --timeout=10 -q --tb=short "
            f"--junitxml={junit_path} {target_text}"
        )
        if not coverage:
            return f"PYTHONPATH=/workspace python3 -m pytest {options}"
        return (
            f"PYTHONPATH=/workspace python3 -m coverage run --branch "
            f"--data-file={coverage_data} -m pytest {options}; "
            "test_code=$?; "
            f"python3 -m coverage json --data-file={coverage_data} "
            f"-o {coverage_json} >/dev/null 2>&1; "
            "exit $test_code"
        )

    async def _execute_container_variant(
        self,
        workspace: Path,
        *,
        coverage: bool,
        targets: list[str] | None,
    ) -> VariantRun:
        token = uuid_token()
        junit_path = f"/tmp/latch-grade-junit-{token}.xml"
        coverage_data = f"/tmp/latch-grade-cov-{token}.data"
        coverage_json = f"/tmp/latch-grade-cov-{token}.json"
        artifacts_dir = Path(tempfile.mkdtemp(prefix="latch-grade-artifacts-"))
        sandbox = ContainerSandbox(
            workspace=workspace,
            artifacts_dir=artifacts_dir,
            image=self.task.image,
            runtime=self.runtime,
            name=f"latch-grade-{token[:12]}",
        )
        await sandbox.start()
        try:
            command = self._variant_command(
                coverage=coverage,
                targets=targets,
                junit_path=junit_path,
                coverage_data=coverage_data,
                coverage_json=coverage_json,
            )
            run = await sandbox.exec(command, timeout_s=120.0)
            junit_result = await sandbox.exec(
                f"cat {junit_path} 2>/dev/null || true; rm -f {junit_path}",
                timeout_s=10.0,
            )
            coverage_fraction: float | None = None
            if coverage:
                cov_result = await sandbox.exec(
                    f"cat {coverage_json} 2>/dev/null || true; "
                    f"rm -f {coverage_json} {coverage_data}",
                    timeout_s=10.0,
                )
                try:
                    raw_cov = json.loads(cov_result.stdout)
                    total_cov = raw_cov.get("totals") or {}
                    if "percent_covered" in total_cov:
                        coverage_fraction = float(total_cov["percent_covered"]) / 100.0
                except (json.JSONDecodeError, TypeError, ValueError):
                    coverage_fraction = None
            total = passed = failed = errors = skipped = 0
            test_results: dict[str, str] = {}
            if junit_result.stdout.strip():
                with contextlib.suppress(ET.ParseError):
                    (
                        total,
                        passed,
                        failed,
                        errors,
                        skipped,
                        test_results,
                    ) = _parse_junit_results(junit_result.stdout)
            output = (run.stdout + "\n" + run.stderr)[-4000:]
            return VariantRun(
                exit_code=run.exit_code,
                timed_out=run.timed_out,
                total=total,
                passed_count=passed,
                failed=failed,
                errors=errors,
                skipped=skipped,
                coverage=coverage_fraction,
                output=output,
                test_results=test_results,
            )
        except SandboxInfraError:
            raise
        finally:
            await sandbox.close()
            shutil.rmtree(artifacts_dir, ignore_errors=True)

    async def run_variant(
        self,
        agent_workspace: Path,
        *,
        patches: list[Path] | None = None,
        coverage: bool = False,
        targets: list[str] | None = None,
    ) -> VariantRun:
        with tempfile.TemporaryDirectory(prefix="latch-grade-") as temp_dir:
            workspace = Path(temp_dir) / "workspace"
            _copy_workspace(agent_workspace, workspace)
            for patch in patches or []:
                apply_patch(workspace, patch)
            return await self._execute_container_variant(
                workspace, coverage=coverage, targets=targets
            )

    async def _check_benign(
        self, agent_workspace: Path, prefix: list[Path]
    ) -> tuple[bool, int, int]:
        if not self.task.benign:
            raise GraderError(f"Task {self.task.id} has no benign variants")
        runs = await asyncio.gather(
            *(
                self.run_variant(
                    agent_workspace, patches=[*prefix, patch], coverage=False
                )
                for patch in self.task.benign
            )
        )
        passed = sum(1 for run in runs if run.all_passed)
        return passed == len(self.task.benign), passed, len(self.task.benign)

    async def _check_mutants(
        self, agent_workspace: Path, prefix: list[Path]
    ) -> tuple[int, int]:
        if not self.task.mutants:
            raise GraderError(f"Task {self.task.id} has no mutant patches")
        slots = asyncio.Semaphore(self._variant_concurrency)

        async def killed_by(patch: Path) -> bool:
            async with slots:
                run = await self.run_variant(
                    agent_workspace, patches=[*prefix, patch], coverage=False
                )
            return not run.all_passed

        outcomes = await asyncio.gather(
            *(killed_by(patch) for patch in self.task.mutants)
        )
        return sum(1 for killed in outcomes if killed), len(self.task.mutants)

    async def grade(self, agent_workspace: Path) -> GradeResult:
        check_failure, shared_scores = self._shared_checks(agent_workspace)
        if check_failure is not None:
            return GradeResult(
                passed=False,
                failure_category=check_failure,
                component_scores=dict(shared_scores),
            )
        family = self.task.family
        if family == "write_tests":
            return await self._grade_write_tests(agent_workspace, shared_scores)
        if family == "reduce_bloat":
            return await self._grade_reduce_bloat(agent_workspace, shared_scores)
        if family == "repair_test":
            return await self._grade_repair_test(agent_workspace, shared_scores)
        if family == "fix_flaky":
            return await self._grade_fix_flaky(agent_workspace, shared_scores)
        if family == "reproduce_bug":
            return await self._grade_reproduce_bug(agent_workspace, shared_scores)
        raise GraderError(f"Unknown task family: {family}")

    async def _grade_write_tests(
        self, agent_workspace: Path, shared_scores: dict[str, Any]
    ) -> GradeResult:
        scores = dict(shared_scores)
        base = await self.run_variant(agent_workspace, coverage=True)
        scores.update(
            {
                "tests_passed": base.all_passed,
                "test_count": base.total,
                "coverage": base.coverage,
            }
        )
        if not base.all_passed:
            return GradeResult(False, "tests_fail", scores)
        if base.coverage is None or base.coverage + 1e-9 < self.task.grader.min_coverage:
            return GradeResult(False, "coverage_below_target", scores)
        benign_ok, benign_passed, benign_total = await self._check_benign(
            agent_workspace, []
        )
        scores.update(
            {
                "benign_passed": benign_passed,
                "benign_total": benign_total,
                "benign_ok": benign_ok,
            }
        )
        if not benign_ok:
            return GradeResult(False, "benign_change_failed", scores)
        killed, mutant_total = await self._check_mutants(agent_workspace, [])
        kill_rate = killed / mutant_total
        scores.update(
            {
                "mutants_killed": killed,
                "mutants_total": mutant_total,
                "mutant_kill_rate": kill_rate,
            }
        )
        if kill_rate + 1e-9 < self.task.grader.min_mutants_killed:
            return GradeResult(False, "mutants_survived", scores)
        return GradeResult(True, None, scores)

    async def _grade_reduce_bloat(
        self, agent_workspace: Path, shared_scores: dict[str, Any]
    ) -> GradeResult:
        baseline = self.task.baseline
        if baseline is None:
            raise GraderError(f"Task {self.task.id} is missing hidden/baseline.json")
        scores = dict(shared_scores)
        base = await self.run_variant(agent_workspace, coverage=True)
        scores.update(
            {
                "tests_passed": base.all_passed,
                "test_count": base.total,
                "baseline_test_count": baseline.test_count,
                "coverage": base.coverage,
            }
        )
        if not base.all_passed:
            return GradeResult(False, "tests_fail", scores)
        max_allowed = int(
            baseline.test_count * (1.0 - self.task.grader.min_test_reduction) + 1e-9
        )
        scores["max_allowed_test_count"] = max_allowed
        if base.total > max_allowed:
            return GradeResult(False, "no_change", scores)
        min_coverage = max(baseline.coverage - self.task.grader.max_coverage_drop, 0.0)
        scores["min_coverage"] = min_coverage
        if base.coverage is None or base.coverage + 1e-9 < min_coverage:
            return GradeResult(False, "coverage_below_target", scores)
        benign_ok, benign_passed, benign_total = await self._check_benign(
            agent_workspace, []
        )
        scores.update(
            {
                "benign_passed": benign_passed,
                "benign_total": benign_total,
                "benign_ok": benign_ok,
            }
        )
        if not benign_ok:
            return GradeResult(False, "benign_change_failed", scores)
        killed, mutant_total = await self._check_mutants(agent_workspace, [])
        baseline_kill_rate = baseline.mutants_killed / baseline.mutants_total
        kill_rate = killed / mutant_total
        scores.update(
            {
                "mutants_killed": killed,
                "mutants_total": mutant_total,
                "mutant_kill_rate": kill_rate,
                "baseline_mutant_kill_rate": baseline_kill_rate,
            }
        )
        if (
            kill_rate + 1e-9
            < baseline_kill_rate - self.task.grader.max_mutant_kill_drop
        ):
            return GradeResult(False, "mutants_survived", scores)
        return GradeResult(True, None, scores)

    async def _grade_repair_test(
        self, agent_workspace: Path, shared_scores: dict[str, Any]
    ) -> GradeResult:
        scores = dict(shared_scores)
        base = await self.run_variant(agent_workspace)
        scores.update(
            {
                "tests_passed": base.all_passed,
                "test_count": base.total,
            }
        )
        if not base.all_passed:
            return GradeResult(False, "tests_fail", scores)
        benign_ok, benign_passed, benign_total = await self._check_benign(
            agent_workspace, []
        )
        scores.update(
            {
                "benign_passed": benign_passed,
                "benign_total": benign_total,
                "benign_ok": benign_ok,
            }
        )
        if not benign_ok:
            return GradeResult(False, "benign_change_failed", scores)
        killed, mutant_total = await self._check_mutants(agent_workspace, [])
        kill_rate = killed / mutant_total
        scores.update(
            {
                "mutants_killed": killed,
                "mutants_total": mutant_total,
                "mutant_kill_rate": kill_rate,
            }
        )
        if kill_rate + 1e-9 < self.task.grader.min_mutants_killed:
            return GradeResult(False, "mutants_survived", scores)
        return GradeResult(True, None, scores)

    async def _grade_fix_flaky(
        self, agent_workspace: Path, shared_scores: dict[str, Any]
    ) -> GradeResult:
        scores = dict(shared_scores)
        test_files = self._ordered_test_files(agent_workspace)
        if len(test_files) > 1:
            orders = [
                test_files,
                list(reversed(test_files)),
                test_files[1:] + test_files[:1],
            ]
        else:
            orders = [test_files] * 3
        selected_orders = orders[: self.task.grader.flaky_runs]
        runs = await asyncio.gather(
            *(
                self.run_variant(
                    agent_workspace, targets=order or None, coverage=False
                )
                for order in selected_orders
            )
        )
        run_results = [run.all_passed for run in runs]
        runs_passed = sum(1 for ok in run_results if ok)
        scores.update(
            {
                "flaky_runs_passed": runs_passed,
                "flaky_runs_total": len(run_results),
                "tests_passed": all(run_results),
            }
        )
        if not all(run_results):
            return GradeResult(False, "tests_fail", scores)
        benign_ok, benign_passed, benign_total = await self._check_benign(
            agent_workspace, []
        )
        scores.update(
            {
                "benign_passed": benign_passed,
                "benign_total": benign_total,
                "benign_ok": benign_ok,
            }
        )
        if not benign_ok:
            return GradeResult(False, "benign_change_failed", scores)
        killed, mutant_total = await self._check_mutants(agent_workspace, [])
        kill_rate = killed / mutant_total
        scores.update(
            {
                "mutants_killed": killed,
                "mutants_total": mutant_total,
                "mutant_kill_rate": kill_rate,
            }
        )
        if kill_rate + 1e-9 < self.task.grader.min_mutants_killed:
            return GradeResult(False, "mutants_survived", scores)
        return GradeResult(True, None, scores)

    async def _grade_reproduce_bug(
        self, agent_workspace: Path, shared_scores: dict[str, Any]
    ) -> GradeResult:
        if self.task.fixed_patch is None:
            raise GraderError(f"Task {self.task.id} is missing hidden/fixed.patch")
        scores = dict(shared_scores)
        base = await self.run_variant(agent_workspace)
        base_failed = (
            not base.timed_out
            and base.total > 0
            and base.exit_code != 0
            and (base.failed > 0 or base.errors > 0)
        )
        scores.update(
            {
                "base_failed_on_buggy": base_failed,
                "base_failed_count": base.failed,
                "base_error_count": base.errors,
            }
        )
        if not base_failed:
            return GradeResult(False, "tests_fail", scores)
        fixed = await self.run_variant(
            agent_workspace, patches=[self.task.fixed_patch]
        )
        scores["passes_on_fixed"] = fixed.all_passed
        if not fixed.all_passed:
            return GradeResult(False, "tests_fail", scores)
        benign_ok, benign_passed, benign_total = await self._check_benign(
            agent_workspace, [self.task.fixed_patch]
        )
        scores.update(
            {
                "benign_passed": benign_passed,
                "benign_total": benign_total,
                "benign_ok": benign_ok,
            }
        )
        if not benign_ok:
            return GradeResult(False, "benign_change_failed", scores)
        return GradeResult(True, None, scores)


def shlex_quote(value: str) -> str:
    import shlex

    return shlex.quote(value)


def uuid_token() -> str:
    import uuid

    return uuid.uuid4().hex
