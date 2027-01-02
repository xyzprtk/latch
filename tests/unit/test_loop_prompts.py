import asyncio
import time
from pathlib import Path
from typing import Any

from latch.core.events import (
    ErrorEvent,
    PermissionDecisionEvent,
    SessionFinishedEvent,
    ToolFinishedEvent,
)
from latch.core.limits import Limits
from latch.core.loop import RunResult, run_loop
from latch.core.session import SessionStore
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.permissions.policy import PermissionPolicy, PermissionPrompt, PromptAnswer
from latch.sandbox.local import LocalSandbox
from latch.tools.echo import EchoTool
from latch.tools.registry import ToolRegistry


def _two_calls() -> ScriptedReply:
    return ScriptedReply(
        tool_calls=[
            tool_call("echo", {"message": "one"}, call_id="c1"),
            tool_call("echo", {"message": "two"}, call_id="c2"),
        ],
        finish_reason="tool_calls",
    )


async def _run(
    tmp_path: Path,
    replies: list[ScriptedReply],
    *,
    prompt: PermissionPrompt | None = None,
    sandbox: LocalSandbox | None = None,
    max_time_s: float = 100.0,
    **extra: Any,
) -> tuple[RunResult, SessionStore]:
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    permissions = (
        PermissionPolicy(default="ask", interactive=True, prompt=prompt)
        if prompt is not None
        else None
    )
    result = await run_loop(
        log=log,
        user_task="do the thing",
        model="deepseek-v4.1-flash",
        client=ScriptedModel(list(replies)),
        tools=ToolRegistry([EchoTool()]),
        sandbox=sandbox or LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        permissions=permissions,
        system_prompt="You are a test agent.",
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=max_time_s),
        **extra,
    )
    return result, log


async def _assert_next_turn_works(tmp_path: Path) -> None:
    result, _log = await _run(
        tmp_path,
        [ScriptedReply(text="still here")],
        resume=True,
        new_user_message=True,
        fresh_budget=True,
    )
    assert result.stop_reason == "completed"
    assert result.final_text == "still here"


async def test_slow_permission_answer_does_not_use_up_the_time_limit(
    tmp_path: Path,
) -> None:
    waited_s = 0.0

    def slow_prompt(tool: str, arguments: dict[str, Any]) -> PromptAnswer:
        nonlocal waited_s
        del tool, arguments
        waited_s += 1000.0
        return "always"

    result, log = await _run(
        tmp_path,
        [_two_calls(), ScriptedReply(text="done")],
        prompt=slow_prompt,
        max_time_s=100.0,
        clock=lambda: time.monotonic() + waited_s,
    )
    assert result.stop_reason == "completed"
    assert result.final_text == "done"
    assert result.provider_wait_s < 100.0
    first = next(event for event in log.events() if isinstance(event, ToolFinishedEvent))
    assert not first.is_error
    assert first.duration_ms < 100_000


async def test_cancel_at_permission_prompt_leaves_complete_log(tmp_path: Path) -> None:
    asked = asyncio.Event()

    async def hanging_prompt(tool: str, arguments: dict[str, Any]) -> PromptAnswer:
        del tool, arguments
        asked.set()
        await asyncio.Event().wait()
        return "allow"

    task = asyncio.create_task(_run(tmp_path, [_two_calls()], prompt=hanging_prompt))
    await asyncio.wait_for(asked.wait(), timeout=10.0)
    task.cancel()
    result, log = await asyncio.wait_for(task, timeout=10.0)

    assert result.stop_reason == "cancelled"
    events = log.events()
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert [event.tool_call_id for event in finished] == ["c1", "c2"]
    assert all("cancelled before this tool ran" in event.result for event in finished)
    assert not any(isinstance(event, PermissionDecisionEvent) for event in events)
    assert any(isinstance(event, ErrorEvent) and event.kind == "cancelled" for event in events)
    assert isinstance(events[-1], SessionFinishedEvent)
    await _assert_next_turn_works(tmp_path)


async def test_cancel_while_checking_workspace_keeps_the_tool_result(
    tmp_path: Path,
) -> None:
    hashing = asyncio.Event()

    class SlowHashSandbox(LocalSandbox):
        calls = 0

        async def state_hash(self) -> str:
            self.calls += 1
            if self.calls == 2:
                hashing.set()
                await asyncio.Event().wait()
            return await super().state_hash()

    task = asyncio.create_task(
        _run(tmp_path, [_two_calls()], sandbox=SlowHashSandbox(tmp_path / "workspace"))
    )
    await asyncio.wait_for(hashing.wait(), timeout=10.0)
    task.cancel()
    result, log = await asyncio.wait_for(task, timeout=10.0)

    assert result.stop_reason == "cancelled"
    finished = [event for event in log.events() if isinstance(event, ToolFinishedEvent)]
    assert [event.is_error for event in finished] == [False, True]
    assert "one" in finished[0].result
    assert isinstance(log.events()[-1], SessionFinishedEvent)
    await _assert_next_turn_works(tmp_path)
