import contextlib
import json
import re
import shlex
import uuid
import xml.etree.ElementTree as ET

from pydantic import BaseModel, Field

from latch.tools.base import ToolContext, ToolResult

MAX_DETAILED_FAILURES = 5
SHORT_TRACE_LINES = 6

_COVERAGE_SUMMARY_SCRIPT = """
import json
import os
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    data = json.load(handle)
files = {}
for name, info in (data.get("files") or {}).items():
    if os.path.isabs(name):
        name = os.path.relpath(name, os.getcwd())
    files[name.replace(os.sep, "/")] = info
print(json.dumps({"files": files, "totals": data.get("totals") or {}}))
"""


class RunTestsInput(BaseModel):
    args: str = Field(
        default="",
        description="Optional pytest paths or flags, for example 'tests/test_cart.py -x'.",
    )
    timeout_s: float = Field(default=120.0, gt=0.0, le=600.0)
    test_timeout_s: float = Field(default=10.0, gt=0.0, le=120.0)


class CoverageReportInput(BaseModel):
    args: str = Field(default="", description="Optional pytest paths or flags.")
    timeout_s: float = Field(default=120.0, gt=0.0, le=600.0)
    test_timeout_s: float = Field(default=10.0, gt=0.0, le=120.0)


def _tail(text: str, max_lines: int = 12) -> str:
    lines = text.strip().splitlines()
    return "\n".join(lines[-max_lines:])


def _short_trace(traceback_text: str) -> str:
    lines = [line for line in traceback_text.strip().splitlines() if line.strip()]
    return "\n".join(lines[-SHORT_TRACE_LINES:])[:1200]


def _parse_junit(
    xml_text: str,
) -> tuple[int, int, int, int, int, float, list[tuple[str, str, str]]]:
    root = ET.fromstring(xml_text)
    total = passed = failed = errors = skipped = 0
    duration = 0.0
    failures: list[tuple[str, str, str]] = []
    for case in root.iter("testcase"):
        total += 1
        with contextlib.suppress(ValueError):
            duration += float(case.get("time") or 0.0)
        classname = case.get("classname") or ""
        name = case.get("name") or "?"
        ident = f"{classname}::{name}" if classname else name
        failure = case.find("failure")
        error = case.find("error")
        skipped_el = case.find("skipped")
        if failure is not None:
            failed += 1
            failures.append(
                (ident, failure.get("message") or "test failed", failure.text or "")
            )
        elif error is not None:
            errors += 1
            failures.append(
                (ident, error.get("message") or "test error", error.text or "")
            )
        elif skipped_el is not None:
            skipped += 1
        else:
            passed += 1
    return total, passed, failed, errors, skipped, duration, failures


def _format_failures(failures: list[tuple[str, str, str]]) -> list[str]:
    lines = ["Failures:"]
    for ident, message, traceback_text in failures[:MAX_DETAILED_FAILURES]:
        lines.append(f"- {ident}: {message}")
        short = _short_trace(traceback_text)
        if short:
            lines.extend("    " + line for line in short.splitlines())
    if len(failures) > MAX_DETAILED_FAILURES:
        remaining = failures[MAX_DETAILED_FAILURES:]
        lines.append(f"... {len(remaining)} more failing tests:")
        for ident, _message, _trace in remaining:
            lines.append(f"  {ident}")
    return lines


class RunTestsTool:
    name = "run_tests"
    description = (
        "Run pytest inside the sandbox and return a structured summary: counts, then "
        "the first failures with short tracebacks. Each test has a per-test timeout."
    )
    input_model: type[BaseModel] = RunTestsInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, RunTestsInput):
            raise TypeError("RunTestsTool requires RunTestsInput")
        token = uuid.uuid4().hex
        xml_path = f"/tmp/latch-junit-{token}.xml"
        command = (
            f"python3 -m pytest -q --tb=short --timeout={args.test_timeout_s:g} "
            f"--junitxml={shlex.quote(xml_path)} {args.args}"
        )
        result = await ctx.sandbox.exec(command, timeout_s=args.timeout_s)
        if result.timed_out:
            detail = _tail(result.stdout + "\n" + result.stderr)
            return ToolResult(
                content=f"Test run timed out after {args.timeout_s}s.\n{detail}".rstrip(),
                is_error=True,
            )
        xml_result = await ctx.sandbox.exec(
            f"cat {shlex.quote(xml_path)} 2>/dev/null; rm -f {shlex.quote(xml_path)}",
            timeout_s=10.0,
        )
        xml_text = xml_result.stdout
        raw_output = (result.stdout + "\n" + result.stderr).strip()
        if not xml_text.strip():
            if result.exit_code == 5:
                return ToolResult(content="No tests found (pytest exit code 5).")
            detail = _tail(raw_output)
            return ToolResult(
                content=(
                    f"pytest exit code {result.exit_code}. No test report was produced.\n"
                    f"{detail}"
                ).strip(),
                is_error=result.exit_code not in (0, 1),
            )
        try:
            total, passed, failed, errors, skipped, duration, failures = _parse_junit(
                xml_text
            )
        except ET.ParseError:
            detail = _tail(raw_output)
            return ToolResult(
                content=(
                    f"Could not parse the pytest report (exit code {result.exit_code}).\n"
                    f"{detail}"
                ).strip(),
                is_error=True,
            )
        lines = [
            f"Tests: {total} total, {passed} passed, {failed} failed, "
            f"{errors} errors, {skipped} skipped",
            f"pytest exit code: {result.exit_code}",
        ]
        if total == 0:
            lines.insert(0, "No tests found.")
        if failures:
            hidden = [(name, text, ctx.hide(trace)) for name, text, trace in failures]
            lines.extend(_format_failures(hidden))
        return ToolResult(content="\n".join(lines))


def _format_ranges(missing: list[object]) -> str:
    numbers = sorted({int(item) for item in missing if isinstance(item, int)})
    if not numbers:
        return ""
    ranges: list[str] = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = number
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def _format_branches(branches: list[object]) -> str:
    pairs: list[str] = []
    for item in branches[:20]:
        if isinstance(item, list) and len(item) == 2:
            pairs.append(f"{item[0]}->{item[1]}")
    if len(branches) > 20:
        pairs.append("...")
    return ", ".join(pairs)


class CoverageReportTool:
    name = "coverage_report"
    description = (
        "Run pytest under branch coverage and report coverage per file with "
        "uncovered line ranges and branches. Clears old coverage data first."
    )
    input_model: type[BaseModel] = CoverageReportInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, CoverageReportInput):
            raise TypeError("CoverageReportTool requires CoverageReportInput")
        token = uuid.uuid4().hex
        coverage_json = f"/tmp/latch-cov-{token}.json"
        command = (
            f"rm -f .coverage .coverage.* {shlex.quote(coverage_json)}; "
            "python3 -m coverage run --branch --data-file=.coverage -m pytest -q "
            f"--tb=short --timeout={args.test_timeout_s:g} {args.args}; "
            "test_code=$?; "
            "python3 -m coverage json --data-file=.coverage "
            f"-o {shlex.quote(coverage_json)}; "
            "cov_code=$?; rm -f .coverage .coverage.*; "
            'if [ "$cov_code" -ne 0 ]; then echo COVERAGE_FAILED; exit "$cov_code"; fi; '
            "printf 'PYTEST_EXIT=%s\\n' \"$test_code\""
        )
        result = await ctx.sandbox.exec(command, timeout_s=args.timeout_s)
        if result.timed_out:
            detail = _tail(result.stdout + "\n" + result.stderr)
            return ToolResult(
                content=f"Coverage run timed out after {args.timeout_s}s.\n{detail}".rstrip(),
                is_error=True,
            )
        if result.exit_code != 0:
            detail = _tail(result.stdout + "\n" + result.stderr)
            return ToolResult(
                content=(
                    f"Coverage collection failed (exit code {result.exit_code}).\n{detail}"
                ).strip(),
                is_error=True,
            )
        summary_command = (
            shlex.join(
                ["python3", "-I", "-c", _COVERAGE_SUMMARY_SCRIPT, coverage_json]
            )
            + f"; rm -f {shlex.quote(coverage_json)}"
        )
        summary_result = await ctx.sandbox.exec(summary_command, timeout_s=10.0)
        if summary_result.exit_code != 0:
            return ToolResult(
                content=f"Could not read coverage data: {_tail(summary_result.stderr)}",
                is_error=True,
            )
        try:
            report = json.loads(summary_result.stdout)
        except json.JSONDecodeError as exc:
            return ToolResult(content=f"Invalid coverage report: {exc}", is_error=True)
        match = re.search(r"PYTEST_EXIT=(\d+)", result.stdout)
        pytest_exit = int(match.group(1)) if match else -1
        totals = report.get("totals") or {}
        percent = float(totals.get("percent_covered") or 0.0)
        lines = [
            f"Branch coverage: {percent:.2f}%",
            f"pytest exit code: {pytest_exit}",
        ]
        files = report.get("files") or {}
        if not files:
            lines.append("No coverage data collected.")
            return ToolResult(content="\n".join(lines), is_error=True)
        for relative, info in sorted(files.items()):
            summary = info.get("summary") or {}
            try:
                file_percent = float(summary.get("percent_covered") or 0.0)
            except (TypeError, ValueError):
                file_percent = 0.0
            line = f"{relative}: {file_percent:.2f}%"
            missing_lines = _format_ranges(info.get("missing_lines") or [])
            if missing_lines:
                line += f", missing lines {missing_lines}"
            missing_branches = _format_branches(info.get("missing_branches") or [])
            if missing_branches:
                line += f", missing branches {missing_branches}"
            lines.append(line)
        return ToolResult(content="\n".join(lines))
