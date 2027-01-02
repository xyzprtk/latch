import asyncio
import hashlib
import re
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel

from latch.core.events import (
    PermissionDecisionEvent,
    StopReason,
    ToolFinishedEvent,
    ToolStartedEvent,
)
from latch.core.messages import ToolCall, ToolResultMessage
from latch.core.run_state import RunState
from latch.permissions.policy import PermissionDecision
from latch.sandbox.base import SandboxInfraError
from latch.tools.base import Tool, ToolResult
from latch.tools.registry import ToolCallError
from latch.tools.truncate import cap_output

DOOM_LOOP_STOP_COUNT = 3
DOOM_LOOP_NOTICE = (
    "\n\n[Notice: this same failing tool call repeated with no workspace change. "
    "Try a different approach or the run will stop as a doom loop.]"
)
DOOM_LOOP_STOP_NOTE = (
    "\n\n[Doom loop: this failing tool call repeated with no workspace change. "
    "Stopping the run.]"
)
# These stop the batch at once, and say why the remaining calls did not run.
INTERRUPTIONS: dict[StopReason, str] = {
    "cancelled": "Interrupted: the run was cancelled before this tool ran.",
    "max_time": "Interrupted: the time limit was reached before this tool ran.",
    "infra_error": "Interrupted: sandbox stopped before this tool ran.",
}


def _tool_result_failed(result: ToolResult) -> bool:
    if result.is_error:
        return True
    first_line = result.content.splitlines()[0] if result.content.splitlines() else ""
    exit_match = re.match(r"^exit_code:\s*(-?\d+)", first_line)
    if exit_match:
        return int(exit_match.group(1)) != 0
    pytest_match = re.search(r"^pytest exit code:\s*(-?\d+)", result.content, re.M)
    if pytest_match:
        return int(pytest_match.group(1)) != 0
    if "timed_out: true" in result.content:
        return True
    return result.content.startswith("No tests found")


def _cap_tool_result(
    tool_result: ToolResult, call_id: str, artifacts_dir: Path
) -> ToolResult:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", call_id).strip("._") or "tool"
    artifact_name = f"tool-{safe_id}.txt"
    capped = cap_output(tool_result.content, f"/artifacts/{artifact_name}")
    if not capped.truncated:
        return tool_result
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / artifact_name).write_text(tool_result.content, encoding="utf-8")
    return ToolResult(
        content=capped.content,
        is_error=tool_result.is_error,
        truncated=True,
    )


def _error(text: str) -> ToolResult:
    return ToolResult(content=text, is_error=True)


async def run_tool_batch(run: RunState, calls: list[ToolCall]) -> StopReason | None:
    """Run the calls of one reply in order. Every call gets a result, also when the run stops."""
    stop: StopReason | None = None
    for index, call in enumerate(calls):
        call_stop = await _run_call(run, call)
        if call_stop is None:
            continue
        stop = call_stop
        if call_stop in INTERRUPTIONS:
            for skipped in calls[index + 1 :]:
                _finish(run, skipped, _error(INTERRUPTIONS[call_stop]), duration_ms=0)
            break
    return stop


def _finish(run: RunState, call: ToolCall, result: ToolResult, *, duration_ms: int) -> None:
    run.log.emit(
        ToolFinishedEvent,
        tool_call_id=call.id,
        name=call.name,
        result=result.content,
        duration_ms=duration_ms,
        is_error=result.is_error,
        truncated=result.truncated,
    )
    run.messages.append(
        ToolResultMessage(
            tool_call_id=call.id,
            content=result.content,
            is_error=result.is_error,
            truncated=result.truncated,
        )
    )


async def _run_call(run: RunState, call: ToolCall) -> StopReason | None:
    run.log.emit(
        ToolStartedEvent,
        tool_call_id=call.id,
        name=call.name,
        raw_arguments=call.raw_arguments,
        arguments=call.arguments,
    )
    started_at = run.clock()
    waited_before = run.human_wait_s
    stop: StopReason | None = None
    try:
        tool, args = run.tools.validate(call.name, call.raw_arguments)
    except ToolCallError as exc:
        result = _error(str(exc))
    else:
        decision = await _authorize(run, call, args)
        if decision is None:
            stop = "cancelled"
        blocked = _why_blocked(run, call, decision)
        if blocked is not None:
            result = _error(blocked)
        else:
            result, stop = await _run_tool(run, call, tool, args)

    result = replace(result, content=run.log.hide(result.content))
    result = _cap_tool_result(result, call.id, run.artifacts_dir)
    run.note_changed_file(call.name, call.arguments)
    run.note_test_run(call.name, result.content)
    if run.doom_loop_enabled and stop is None:
        result, stop = await _check_progress(run, call, result)
    waited_s = run.human_wait_s - waited_before
    duration_ms = int(max(0.0, (run.clock() - started_at - waited_s) * 1000))
    _finish(run, call, result, duration_ms=duration_ms)
    return stop


async def _authorize(
    run: RunState, call: ToolCall, args: BaseModel
) -> PermissionDecision | None:
    """Ask the permission policy. Returns None when the user cancels at the prompt."""
    decision: PermissionDecision | None = None
    asked_at = run.clock()
    try:
        decision = await run.policy.authorize(call.name, args.model_dump())
    except asyncio.CancelledError:
        run.log_error("cancelled", "Cancelled while waiting for permission")
    if run.policy.interactive:
        waited_s = run.clock() - asked_at
        run.human_wait_s += waited_s
        run.budget.started_at += waited_s
    if decision is not None:
        run.log.emit(
            PermissionDecisionEvent,
            tool_call_id=call.id,
            tool_name=call.name,
            rule=decision.rule,
            outcome=decision.outcome,
        )
    return decision


def _why_blocked(
    run: RunState, call: ToolCall, decision: PermissionDecision | None
) -> str | None:
    if decision is None:
        return "Interrupted: the user cancelled before this tool ran."
    if decision.outcome == "deny":
        return f"Permission denied for tool {call.name!r} by rule {decision.rule}."
    if decision.outcome == "ask":
        missing = "prompt" if run.policy.interactive else "human"
        return f"Permission required for tool {call.name!r}, but no {missing} is available."
    return None


async def _run_tool(
    run: RunState, call: ToolCall, tool: Tool, args: BaseModel
) -> tuple[ToolResult, StopReason | None]:
    if run.remaining_time() <= 0:
        run.log_error("max_time", "Deadline reached before tool call; tool not started")
        return _error(INTERRUPTIONS["max_time"]), "max_time"
    try:
        async with asyncio.timeout(run.remaining_time()):
            return await tool.run(args, run.tool_context), None
    except TimeoutError:
        run.log_error("max_time", "Deadline reached during tool call; tool stopped")
        text = "Interrupted: the time limit was reached before this tool finished."
        return _error(text), "max_time"
    except asyncio.CancelledError:
        run.log_error("cancelled", "Tool execution was cancelled")
        text = "Interrupted: the user cancelled before this tool finished."
        return _error(text), "cancelled"
    except SandboxInfraError as exc:
        run.log_error("sandbox_error", str(exc))
        return _error(f"Sandbox infrastructure error: {exc}"), "infra_error"
    except Exception as exc:
        return _error(f"Tool {call.name!r} failed: {type(exc).__name__}: {exc}"), None


async def _check_progress(
    run: RunState, call: ToolCall, result: ToolResult
) -> tuple[ToolResult, StopReason | None]:
    """Warn, then stop, when the same call keeps failing and no file changes."""
    try:
        workspace_hash = await run.tool_context.sandbox.state_hash()
    except asyncio.CancelledError:
        run.log_error("cancelled", "Cancelled after tool execution")
        return result, "cancelled"
    if workspace_hash != run.workspace_hash:
        run.workspace_hash = workspace_hash
        run.failures.clear()
    if not _tool_result_failed(result):
        return result, None
    digest = hashlib.sha256(result.content.encode("utf-8")).hexdigest()
    failure = (call.name, call.raw_arguments, digest)
    run.failures.append(failure)
    count = run.failures.count(failure)
    if count == 2:
        return replace(result, content=result.content + DOOM_LOOP_NOTICE), None
    if count >= DOOM_LOOP_STOP_COUNT:
        run.log_error(
            "doom_loop",
            f"Tool {call.name!r} repeated the same failing call without a workspace change",
        )
        return replace(result, content=result.content + DOOM_LOOP_STOP_NOTE), "doom_loop"
    return result, None
