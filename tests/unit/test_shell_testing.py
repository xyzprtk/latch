from pathlib import Path

from latch.sandbox.local import LocalSandbox
from latch.tools.base import SessionToolState, ToolContext
from latch.tools.shell import BashInput, BashTool
from latch.tools.testing import (
    CoverageReportInput,
    CoverageReportTool,
    RunTestsInput,
    RunTestsTool,
)


def _context(tmp_path: Path, files: dict[str, str] | None = None) -> ToolContext:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    for relative, content in (files or {}).items():
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return ToolContext(
        session_id="s",
        sandbox=LocalSandbox(workspace),
        state=SessionToolState(),
    )


async def test_bash_reports_exit_code_output_and_timeout(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    tool = BashTool()
    ok = await tool.run(BashInput(command="printf out; printf err >&2"), ctx)
    assert ok.is_error is False
    assert "exit_code: 0" in ok.content
    assert "stdout:\nout" in ok.content
    assert "stderr:\nerr" in ok.content

    failed = await tool.run(BashInput(command="echo bad >&2; exit 7"), ctx)
    assert failed.is_error is False
    assert "exit_code: 7" in failed.content
    assert "bad" in failed.content

    killed = await tool.run(BashInput(command="exit 137"), ctx)
    assert "exit_code: 137" in killed.content
    assert "memory or resource limit" in killed.content

    timed = await tool.run(BashInput(command="sleep 5", timeout_s=0.2), ctx)
    assert timed.is_error is True
    assert "timed_out: true" in timed.content

    no_input = await tool.run(BashInput(command="cat; echo done; printf '\\377'"), ctx)
    assert no_input.is_error is False
    assert "done" in no_input.content
    assert "\ufffd" in no_input.content


async def test_run_tests_passing_and_failing_summary(tmp_path: Path) -> None:
    ctx = _context(
        tmp_path,
        {
            "calc.py": "def add(a, b):\n    return a + b\n",
            "tests/test_calc.py": (
                "from calc import add\n\n"
                "def test_add():\n    assert add(2, 3) == 5\n\n"
                "def test_bad():\n    assert add(2, 3) == 6\n"
            ),
        },
    )
    tool = RunTestsTool()
    result = await tool.run(RunTestsInput(args="tests/test_calc.py -q"), ctx)
    assert "2 total, 1 passed, 1 failed" in result.content
    assert "pytest exit code: 1" in result.content
    assert "test_bad" in result.content
    assert "assert 5 == 6" in result.content

    passing = await tool.run(RunTestsInput(args="-k test_add"), ctx)
    assert "1 total, 1 passed, 0 failed" in passing.content
    assert "pytest exit code: 0" in passing.content


async def test_run_tests_collection_error_split_and_no_tests(tmp_path: Path) -> None:
    ctx = _context(
        tmp_path,
        {
            "tests/test_broken.py": "def broken(:\n    pass\n",
        },
    )
    tool = RunTestsTool()
    broken = await tool.run(RunTestsInput(), ctx)
    assert "0 passed" not in broken.content or "errors" in broken.content
    assert "errors" in broken.content
    assert "test_broken" in broken.content or "broken" in broken.content

    empty_ctx = _context(tmp_path / "empty")
    none = await tool.run(RunTestsInput(), empty_ctx)
    assert "No tests found" in none.content


async def test_run_tests_limits_failures_and_times_out_hanging_test(tmp_path: Path) -> None:
    failing_tests = "\n".join(
        f"def test_fail_{number}():\n    assert {number} == {number + 1}\n"
        for number in range(8)
    )
    ctx = _context(tmp_path, {"tests/test_many.py": failing_tests})
    tool = RunTestsTool()
    result = await tool.run(RunTestsInput(), ctx)
    assert "8 total, 0 passed, 8 failed" in result.content
    assert "3 more failing tests" in result.content
    assert "test_fail_7" in result.content

    hang_ctx = _context(
        tmp_path / "hang",
        {"tests/test_hang.py": "import time\n\ndef test_hang():\n    time.sleep(5)\n"},
    )
    hung = await tool.run(RunTestsInput(test_timeout_s=0.3), hang_ctx)
    assert "1 failed" in hung.content or "1 error" in hung.content
    assert "test_hang" in hung.content


async def test_coverage_report_clears_old_data_and_reports_branches(tmp_path: Path) -> None:
    ctx = _context(
        tmp_path,
        {
            "mod.py": (
                "def classify(x):\n"
                "    if x > 0:\n"
                '        return "pos"\n'
                '    return "nonpos"\n'
            ),
            "tests/test_mod.py": (
                "from mod import classify\n\n"
                "def test_pos():\n"
                '    assert classify(1) == "pos"\n'
            ),
        },
    )
    (ctx.sandbox.workspace / ".coverage").write_bytes(b"stale coverage data")
    tool = CoverageReportTool()
    result = await tool.run(CoverageReportInput(), ctx)
    assert result.is_error is False
    assert "Branch coverage:" in result.content
    assert "pytest exit code: 0" in result.content
    assert "mod.py:" in result.content
    assert "missing" in result.content
    assert not (ctx.sandbox.workspace / ".coverage").exists()
