import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import (
    ErrorEvent,
    ModelResponseEvent,
    SessionFinishedEvent,
    ToolFinishedEvent,
    UserMessageEvent,
)
from latch.core.limits import Limits
from latch.core.loop import RunResult, run_loop
from latch.core.session import SessionStore, read_events
from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    Finished,
    ModelClient,
    ModelRequest,
    StreamEvent,
    TextDelta,
)
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.local import LocalSandbox
from latch.tools.base import ToolContext, ToolResult
from latch.tools.echo import EchoInput, EchoTool
from latch.tools.registry import ToolRegistry


class HangingModelClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        del request
        yield AttemptStarted(attempt=1)
        yield TextDelta(text="partial")
        self.started.set()
        await asyncio.Event().wait()
        yield Finished(finish_reason="stop")


class HangingTool:
    name = "hang"
    description = "Wait forever."
    input_model = EchoInput
    read_only = False

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, args: Any, ctx: ToolContext) -> ToolResult:
        del args, ctx
        self.started.set()
        await asyncio.Event().wait()
        return ToolResult(content="never")


async def _start_loop(
    tmp_path: Path,
    *,
    client: ModelClient,
    tools: ToolRegistry,
    permissions: PermissionPolicy | None = None,
) -> tuple[asyncio.Task[RunResult], SessionStore]:
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    task = asyncio.create_task(
        run_loop(
            log=log,
            user_task="do the thing",
            model="deepseek-v4.1-flash",
            client=client,
            tools=tools,
            sandbox=LocalSandbox(tmp_path / "workspace"),
            artifacts_dir=tmp_path / "artifacts",
            permissions=permissions,
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
            config_snapshot={},
            max_output_tokens=256,
        )
    )
    return task, log


@pytest.mark.asyncio
async def test_interactive_permission_prompt_can_always_allow_pattern(tmp_path: Path) -> None:
    prompt_calls: list[tuple[str, dict[str, Any]]] = []

    def prompt(tool_name: str, arguments: dict[str, Any]) -> str:
        prompt_calls.append((tool_name, arguments))
        return "always"

    policy = PermissionPolicy(
        [],
        default="ask",
        interactive=True,
        prompt=prompt,  # type: ignore[arg-type]
    )
    scripted = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[
                    tool_call("echo", {"message": "x"}, call_id="c1"),
                    tool_call("echo", {"message": "x"}, call_id="c2"),
                ],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="done"),
        ]
    )
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    result = await run_loop(
        log=log,
        user_task="do the thing",
        model="deepseek-v4.1-flash",
        client=scripted,
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        permissions=policy,
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={},
        max_output_tokens=256,
    )
    assert result.stop_reason == "completed"
    assert len(prompt_calls) == 1
    assert prompt_calls[0][0] == "echo"
    events = read_events(log.db_path, log.session_id)
    decisions = [
        event
        for event in events
        if event.event_type == "permission_decision"
        and getattr(event, "outcome", None) == "allow"
    ]
    assert len(decisions) == 2
    assert decisions[0].rule is not None and decisions[0].rule.startswith("allow:echo:")  # type: ignore[union-attr]
    assert decisions[1].rule == decisions[0].rule  # type: ignore[union-attr]
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert all(not event.is_error for event in finished)


@pytest.mark.asyncio
async def test_follow_up_user_message_and_fresh_budget(tmp_path: Path) -> None:
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    tools = ToolRegistry([EchoTool()])
    common: dict[str, Any] = {
        "log": log,
        "model": "deepseek-v4.1-flash",
        "tools": tools,
        "sandbox": LocalSandbox(tmp_path / "workspace"),
        "artifacts_dir": tmp_path / "artifacts",
        "system_prompt": SYSTEM_PROMPT,
        "limits": Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        "config_snapshot": {},
        "max_output_tokens": 256,
    }
    first = await run_loop(
        user_task="first request",
        client=ScriptedModel([ScriptedReply(text="first reply")]),
        **common,
    )
    assert first.steps == 1
    second_client = ScriptedModel([ScriptedReply(text="second reply")])
    second = await run_loop(
        user_task="second request",
        client=second_client,
        resume=True,
        new_user_message=True,
        fresh_budget=True,
        **common,
    )
    assert second.stop_reason == "completed"
    assert second.final_text == "second reply"
    assert second.steps == 1
    events = read_events(log.db_path, log.session_id)
    users = [event for event in events if isinstance(event, UserMessageEvent)]
    assert [event.text for event in users] == ["first request", "second request"]
    sent = second_client.requests[0].messages
    assert sent[-1].role == "user"
    assert sent[-1].content == "second request"
    assert any(message.role == "assistant" for message in sent)


@pytest.mark.asyncio
async def test_cancel_during_model_request_drops_partial_reply_and_resumes(
    tmp_path: Path,
) -> None:
    hanging = HangingModelClient()
    task, log = await _start_loop(
        tmp_path,
        client=hanging,
        tools=ToolRegistry([EchoTool()]),
    )
    await asyncio.wait_for(hanging.started.wait(), timeout=10.0)
    task.cancel()
    result = await task
    assert result.stop_reason == "cancelled"
    events = read_events(log.db_path, log.session_id)
    assert not any(isinstance(event, ModelResponseEvent) for event in events)
    assert any(isinstance(event, ErrorEvent) and event.kind == "cancelled" for event in events)
    assert isinstance(events[-1], SessionFinishedEvent)
    assert events[-1].stop_reason == "cancelled"

    resumed_client = ScriptedModel([ScriptedReply(text="finished")])
    resumed = await run_loop(
        log=SessionStore(log.db_path, session_id="s1"),
        user_task="",
        model="deepseek-v4.1-flash",
        client=resumed_client,
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={},
        max_output_tokens=256,
        resume=True,
    )
    assert resumed.stop_reason == "completed"
    assert all(
        not (
            message.role == "assistant"
            and message.content == "partial"
        )
        for message in resumed_client.requests[0].messages
    )


@pytest.mark.asyncio
async def test_cancel_during_tool_writes_interrupted_results(tmp_path: Path) -> None:
    hanging_tool = HangingTool()
    scripted = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[
                    tool_call("hang", {"message": "one"}, call_id="c1"),
                    tool_call("echo", {"message": "two"}, call_id="c2"),
                ],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="unused"),
        ]
    )
    task, log = await _start_loop(
        tmp_path,
        client=scripted,
        tools=ToolRegistry([hanging_tool, EchoTool()]),
    )
    await asyncio.wait_for(hanging_tool.started.wait(), timeout=10.0)
    task.cancel()
    result = await task
    assert result.stop_reason == "cancelled"
    events = read_events(log.db_path, log.session_id)
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert [event.tool_call_id for event in finished] == ["c1", "c2"]
    assert all(event.is_error for event in finished)
    assert "cancelled before this tool finished" in finished[0].result
    assert "cancelled before this tool ran" in finished[1].result
    assert isinstance(events[-1], SessionFinishedEvent)
    assert events[-1].stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_deadline_during_model_reply_stops_max_time_and_resumes(
    tmp_path: Path,
) -> None:
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    hanging = HangingModelClient()
    result = await asyncio.wait_for(
        run_loop(
            log=log,
            user_task="do the thing",
            model="deepseek-v4.1-flash",
            client=hanging,
            tools=ToolRegistry([EchoTool()]),
            sandbox=LocalSandbox(tmp_path / "workspace"),
            artifacts_dir=tmp_path / "artifacts",
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=1.0),
            config_snapshot={},
            max_output_tokens=256,
        ),
        timeout=10.0,
    )
    assert result.stop_reason == "max_time"
    assert result.cost_incomplete is True
    events = read_events(log.db_path, log.session_id)
    assert not any(isinstance(event, ModelResponseEvent) for event in events)
    assert any(
        isinstance(event, ErrorEvent) and event.kind == "max_time" for event in events
    )
    assert isinstance(events[-1], SessionFinishedEvent)
    assert events[-1].stop_reason == "max_time"
    assert events[-1].cost_incomplete is True

    resumed_client = ScriptedModel([ScriptedReply(text="finished")])
    resumed = await run_loop(
        log=SessionStore(log.db_path, session_id="s1"),
        user_task="",
        model="deepseek-v4.1-flash",
        client=resumed_client,
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=5.0),
        config_snapshot={},
        max_output_tokens=256,
        resume=True,
    )
    assert resumed.stop_reason == "completed"
    assert resumed.final_text == "finished"
    assert all(
        not (message.role == "assistant" and message.content == "partial")
        for message in resumed_client.requests[0].messages
    )


@pytest.mark.asyncio
async def test_deadline_during_tool_call_writes_results_and_resumes(
    tmp_path: Path,
) -> None:
    hanging_tool = HangingTool()
    scripted = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[
                    tool_call("hang", {"message": "one"}, call_id="c1"),
                    tool_call("echo", {"message": "two"}, call_id="c2"),
                ],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="unused"),
        ]
    )
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    result = await asyncio.wait_for(
        run_loop(
            log=log,
            user_task="do the thing",
            model="deepseek-v4.1-flash",
            client=scripted,
            tools=ToolRegistry([hanging_tool, EchoTool()]),
            sandbox=LocalSandbox(tmp_path / "workspace"),
            artifacts_dir=tmp_path / "artifacts",
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=1.0),
            config_snapshot={},
            max_output_tokens=256,
        ),
        timeout=10.0,
    )
    assert result.stop_reason == "max_time"
    events = read_events(log.db_path, log.session_id)
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert [event.tool_call_id for event in finished] == ["c1", "c2"]
    assert all(event.is_error for event in finished)
    assert "time limit was reached before this tool finished" in finished[0].result
    assert "time limit was reached before this tool ran" in finished[1].result
    assert isinstance(events[-1], SessionFinishedEvent)
    assert events[-1].stop_reason == "max_time"
    assert result.cost_incomplete is False
    assert events[-1].cost_incomplete is False

    resumed_client = ScriptedModel([ScriptedReply(text="finished")])
    resumed = await run_loop(
        log=SessionStore(log.db_path, session_id="s1"),
        user_task="",
        model="deepseek-v4.1-flash",
        client=resumed_client,
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=5.0),
        config_snapshot={},
        max_output_tokens=256,
        resume=True,
    )
    assert resumed.stop_reason == "completed"
    sent = resumed_client.requests[0].messages
    from latch.core.messages import AssistantMessage, ToolResultMessage

    assistants = [message for message in sent if isinstance(message, AssistantMessage)]
    results = [message for message in sent if isinstance(message, ToolResultMessage)]
    assert [call.id for call in assistants[-1].tool_calls] == ["c1", "c2"]
    assert [message.tool_call_id for message in results] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_deadline_during_shell_tool_kills_running_command(tmp_path: Path) -> None:
    from latch.tools.shell import BashTool

    workspace = tmp_path / "workspace"
    marker = workspace / "finished.txt"
    scripted = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[
                    tool_call(
                        "bash",
                        {"command": "sleep 1.5; echo done > finished.txt"},
                        call_id="c1",
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    result = await asyncio.wait_for(
        run_loop(
            log=SessionStore(tmp_path / "latch.db", session_id="s1"),
            user_task="do the thing",
            model="deepseek-v4.1-flash",
            client=scripted,
            tools=ToolRegistry([BashTool()]),
            sandbox=LocalSandbox(workspace),
            artifacts_dir=tmp_path / "artifacts",
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=1.0),
            config_snapshot={},
            max_output_tokens=256,
        ),
        timeout=10.0,
    )
    assert result.stop_reason == "max_time"
    await asyncio.sleep(1.5)
    assert not marker.exists()


@pytest.mark.asyncio
async def test_provider_retry_wait_does_not_use_up_the_time_limit(
    tmp_path: Path,
) -> None:
    class BusyThenReadyClient:
        async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            del request
            yield AttemptStarted(attempt=1)
            yield AttemptFailed(kind="busy", message="try later", delay_s=1.5)
            await asyncio.sleep(1.5)
            yield AttemptStarted(attempt=2)
            yield TextDelta(text="done")
            yield Finished(finish_reason="stop")

    async def run(session_id: str, client: ModelClient) -> RunResult:
        return await run_loop(
            log=SessionStore(tmp_path / "latch.db", session_id=session_id),
            user_task="do the thing",
            model="deepseek-v4.1-flash",
            client=client,
            tools=ToolRegistry([EchoTool()]),
            sandbox=LocalSandbox(tmp_path / "workspace"),
            artifacts_dir=tmp_path / "artifacts",
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=1.0),
            config_snapshot={},
            max_output_tokens=256,
        )

    waited = await run("waited", BusyThenReadyClient())
    assert waited.stop_reason == "completed"
    assert waited.final_text == "done"
    assert waited.provider_wait_s == pytest.approx(1.5)

    hung = await asyncio.wait_for(run("hung", HangingModelClient()), timeout=10.0)
    assert hung.stop_reason == "max_time"
    assert hung.provider_wait_s == 0.0
