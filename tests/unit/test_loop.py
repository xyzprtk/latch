import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import (
    ErrorEvent,
    Event,
    ModelRequestEvent,
    ModelResponseEvent,
    PermissionDecisionEvent,
    SessionFinishedEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
    UserMessageEvent,
)
from latch.core.limits import Limits
from latch.core.loop import (
    EMPTY_REPLY_NOTE,
    TRUNCATED_REPLY_NOTE,
    RunResult,
    run_loop,
)
from latch.core.messages import AssistantMessage, ToolCall, ToolResultMessage
from latch.core.session import SessionStore, read_events, rebuild_conversation
from latch.models.base import (
    AttemptStarted,
    Finished,
    ModelClient,
    ModelRequest,
    ProviderError,
    RetryableModelError,
    StreamEvent,
    TextDelta,
    TokenUsage,
    ToolCallDelta,
    UsageLimitError,
)
from latch.models.openai_chat import OpenAIChatClient
from latch.models.retry import RetryingModelClient, RetryPolicy
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.permissions.policy import PermissionPolicy, PermissionRule
from latch.sandbox.base import ExecResult, Sandbox, SandboxInfraError
from latch.sandbox.local import LocalSandbox
from latch.tools.base import ToolContext, ToolResult
from latch.tools.echo import EchoInput, EchoTool
from latch.tools.registry import ToolRegistry
from latch.tools.shell import BashTool


async def _no_sleep(delay: float) -> None:
    del delay


class ExplodingTool:
    name = "explode"
    description = "Raise an error."
    input_model = EchoInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        del args, ctx
        raise RuntimeError("boom")


class LargeTool:
    name = "big"
    description = "Return a large result."
    input_model = EchoInput
    read_only = True

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        del args, ctx
        return ToolResult(content="\n".join(f"row {n}" for n in range(1, 50001)))


class BrokenSandbox:
    async def exec(self, command: str, timeout_s: float) -> ExecResult:
        del command, timeout_s
        raise SandboxInfraError("container is gone")

    async def read_file(self, path: str) -> bytes:
        del path
        raise SandboxInfraError("container is gone")

    async def write_file(self, path: str, data: bytes) -> None:
        del path, data
        raise SandboxInfraError("container is gone")

    async def close(self) -> None:
        return None


async def _run(
    tmp_path: Path,
    items: list[ScriptedReply | BaseException],
    *,
    registry: ToolRegistry | None = None,
    limits: Limits | None = None,
    wrap: bool = False,
    on_text: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sandbox: Sandbox | None = None,
    permissions: PermissionPolicy | None = None,
) -> tuple[RunResult, list[Event], ScriptedModel]:
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    active_sandbox = sandbox or LocalSandbox(tmp_path / "workspace")
    scripted = ScriptedModel(items)
    client: ModelClient = scripted
    if wrap:
        client = RetryingModelClient(
            scripted,
            RetryPolicy(max_attempts=3, base_delay_s=0.01, max_delay_s=0.1),
            sleep=_no_sleep,
            random_value=lambda: 0.5,
        )
    result = await run_loop(
        log=log,
        user_task="do the thing",
        model="deepseek-v4.1-flash",
        client=client,
        tools=registry or ToolRegistry([EchoTool()]),
        sandbox=active_sandbox,
        artifacts_dir=tmp_path / "artifacts",
        permissions=permissions,
        system_prompt=SYSTEM_PROMPT,
        limits=limits or Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={"model": "deepseek-v4.1-flash"},
        max_output_tokens=256,
        on_text=on_text,
        clock=clock,
    )
    return result, read_events(log.db_path, log.session_id), scripted


def _types(events: list[Event]) -> list[str]:
    return [event.event_type for event in events]


@pytest.mark.asyncio
async def test_plain_reply_logs_everything_and_streams_text(tmp_path: Path) -> None:
    streamed: list[str] = []
    result, events, scripted = await _run(
        tmp_path,
        [
            ScriptedReply(
                text="Hello there",
                reasoning_text="think first",
                usage=TokenUsage(input_tokens=10, output_tokens=3),
                cost_usd=0.001,
            )
        ],
        on_text=streamed.append,
    )
    assert result.stop_reason == "completed"
    assert result.final_text == "Hello there"
    assert result.steps == 1
    assert result.input_tokens == 10
    assert result.output_tokens == 3
    assert result.cost_usd == pytest.approx(0.001)
    assert "".join(streamed) == "Hello there"
    assert _types(events) == [
        "session_started",
        "user_message",
        "model_request",
        "model_response",
        "session_finished",
    ]
    started = events[0]
    assert isinstance(started, SessionStartedEvent)
    assert started.system_prompt == SYSTEM_PROMPT
    assert started.tool_definitions[0].name == "echo"
    assert len(started.fingerprint) == 64
    response = events[3]
    assert isinstance(response, ModelResponseEvent)
    assert response.text == "Hello there"
    assert response.reasoning_text == "think first"
    assert response.finish_reason == "stop"
    finished = events[-1]
    assert isinstance(finished, SessionFinishedEvent)
    assert finished.stop_reason == "completed"

    messages = rebuild_conversation(events)
    assert [message.role for message in messages] == ["system", "user", "assistant"]
    assistant = messages[2]
    assert isinstance(assistant, AssistantMessage)
    assert assistant.reasoning_text == "think first"
    assert len(scripted.requests) == 1
    assert scripted.requests[0].messages[0].content == SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_tool_call_result_is_fed_back_to_model(tmp_path: Path) -> None:
    result, events, scripted = await _run(
        tmp_path,
        [
            ScriptedReply(
                tool_calls=[tool_call("echo", {"message": "hi"}, call_id="c1")],
                finish_reason="tool_calls",
                usage=TokenUsage(input_tokens=20, output_tokens=5),
            ),
            ScriptedReply(text="done", usage=TokenUsage(input_tokens=30, output_tokens=2)),
        ],
    )
    assert result.stop_reason == "completed"
    assert result.final_text == "done"
    assert result.steps == 2
    finished_tools = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert len(finished_tools) == 1
    assert finished_tools[0].result == "hi"
    assert finished_tools[0].is_error is False
    second_messages = scripted.requests[1].messages
    tool_message = second_messages[-1]
    assert isinstance(tool_message, ToolResultMessage)
    assert tool_message.tool_call_id == "c1"
    assert tool_message.content == "hi"


@pytest.mark.asyncio
async def test_invalid_json_arguments_return_error_result(tmp_path: Path) -> None:
    bad_call = ToolCall(id="c1", name="echo", arguments=None, raw_arguments="{bad")
    result, events, scripted = await _run(
        tmp_path,
        [
            ScriptedReply(tool_calls=[bad_call], finish_reason="tool_calls"),
            ScriptedReply(text="fixed"),
        ],
    )
    assert result.stop_reason == "completed"
    tool_event = [event for event in events if isinstance(event, ToolFinishedEvent)][0]
    assert tool_event.is_error is True
    assert "Invalid JSON" in tool_event.result
    assistant = scripted.requests[1].messages[2]
    assert isinstance(assistant, AssistantMessage)
    assert assistant.tool_calls[0].raw_arguments == "{bad"
    result_message = scripted.requests[1].messages[3]
    assert isinstance(result_message, ToolResultMessage)
    assert result_message.is_error is True


@pytest.mark.asyncio
async def test_unknown_tool_lists_available_tools(tmp_path: Path) -> None:
    unknown = ToolCall(id="c1", name="nope", arguments={}, raw_arguments="{}")
    _, events, _ = await _run(
        tmp_path,
        [
            ScriptedReply(tool_calls=[unknown], finish_reason="tool_calls"),
            ScriptedReply(text="ok"),
        ],
    )
    tool_event = [event for event in events if isinstance(event, ToolFinishedEvent)][0]
    assert tool_event.is_error is True
    assert "Available tools: echo" in tool_event.result


@pytest.mark.asyncio
async def test_multiple_calls_each_get_result_when_one_fails(tmp_path: Path) -> None:
    calls = [
        tool_call("echo", {"message": "good"}, call_id="c1"),
        ToolCall(id="c2", name="echo", arguments=None, raw_arguments="{}"),
    ]
    _, events, scripted = await _run(
        tmp_path,
        [
            ScriptedReply(tool_calls=calls, finish_reason="tool_calls"),
            ScriptedReply(text="ok"),
        ],
    )
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert [event.tool_call_id for event in finished] == ["c1", "c2"]
    assert [event.is_error for event in finished] == [False, True]
    results = [
        message
        for message in scripted.requests[1].messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in results] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_tool_exception_is_returned_as_error_result(tmp_path: Path) -> None:
    registry = ToolRegistry([EchoTool(), ExplodingTool()])
    _, events, _ = await _run(
        tmp_path,
        [
            ScriptedReply(
                tool_calls=[tool_call("explode", {"message": "x"}, call_id="c1")],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="ok"),
        ],
        registry=registry,
    )
    tool_event = [event for event in events if isinstance(event, ToolFinishedEvent)][0]
    assert tool_event.is_error is True
    assert "RuntimeError: boom" in tool_event.result


@pytest.mark.asyncio
async def test_truncated_reply_discards_partial_tool_call_and_prompts_again(tmp_path: Path) -> None:
    result, events, scripted = await _run(
        tmp_path,
        [
            ScriptedReply(
                text="partial answer",
                tool_calls=[tool_call("echo", {"message": "x"}, call_id="c1")],
                finish_reason="length",
            ),
            ScriptedReply(text="complete"),
        ],
    )
    assert result.stop_reason == "completed"
    assert result.final_text == "complete"
    responses = [event for event in events if isinstance(event, ModelResponseEvent)]
    assert responses[0].finish_reason == "length"
    assert responses[0].tool_calls == []
    assert not any(isinstance(event, ToolStartedEvent) for event in events)
    notes = [
        event
        for event in events
        if isinstance(event, UserMessageEvent) and event.origin == "harness"
    ]
    assert notes and notes[0].text == TRUNCATED_REPLY_NOTE
    second_messages = scripted.requests[1].messages
    assert isinstance(second_messages[-2], AssistantMessage)
    assert second_messages[-2].tool_calls == []
    assert second_messages[-1].content == TRUNCATED_REPLY_NOTE


@pytest.mark.asyncio
async def test_empty_reply_prompts_once_then_stops_on_second_empty(tmp_path: Path) -> None:
    result, events, scripted = await _run(
        tmp_path,
        [ScriptedReply(text=""), ScriptedReply(text="recovered")],
    )
    assert result.stop_reason == "completed"
    assert result.final_text == "recovered"
    notes = [
        event
        for event in events
        if isinstance(event, UserMessageEvent) and event.origin == "harness"
    ]
    assert notes[0].text == EMPTY_REPLY_NOTE
    assert scripted.requests[1].messages[-1].content == EMPTY_REPLY_NOTE

    result2, events2, _ = await _run(
        tmp_path / "second",
        [ScriptedReply(text=""), ScriptedReply(text="")],
    )
    assert result2.stop_reason == "model_error"
    assert any(
        isinstance(event, ErrorEvent) and event.kind == "empty_reply" for event in events2
    )


@pytest.mark.asyncio
async def test_missing_usage_is_estimated_and_marked(tmp_path: Path) -> None:
    result, events, _ = await _run(tmp_path, [ScriptedReply(text="hello")])
    response = [event for event in events if isinstance(event, ModelResponseEvent)][0]
    assert response.usage_estimated is True
    assert response.input_tokens > 0
    assert response.output_tokens > 0
    assert response.cost_usd > 0
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_max_steps_stops_after_tool_call(tmp_path: Path) -> None:
    result, events, _ = await _run(
        tmp_path,
        [
            ScriptedReply(
                tool_calls=[tool_call("echo", {"message": "x"})],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="unused"),
        ],
        limits=Limits(max_steps=1, max_cost_usd=10.0, max_time_s=100.0),
    )
    assert result.stop_reason == "max_steps"
    assert result.steps == 1
    finished = events[-1]
    assert isinstance(finished, SessionFinishedEvent)
    assert finished.stop_reason == "max_steps"


@pytest.mark.asyncio
async def test_max_cost_stops_after_tool_call(tmp_path: Path) -> None:
    result, events, _ = await _run(
        tmp_path,
        [
            ScriptedReply(
                tool_calls=[tool_call("echo", {"message": "x"})],
                finish_reason="tool_calls",
                usage=TokenUsage(input_tokens=1000, output_tokens=10),
                cost_usd=0.05,
            ),
            ScriptedReply(text="unused"),
        ],
        limits=Limits(max_steps=5, max_cost_usd=0.001, max_time_s=100.0),
    )
    assert result.stop_reason == "max_cost"
    assert result.cost_usd == pytest.approx(0.05)
    assert any(isinstance(event, ToolFinishedEvent) for event in events)


@pytest.mark.asyncio
async def test_max_time_stops_before_model_call(tmp_path: Path) -> None:
    result, events, scripted = await _run(
        tmp_path,
        [],
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=0.0),
        clock=lambda: 10.0,
    )
    assert result.stop_reason == "max_time"
    assert result.steps == 0
    assert scripted.requests == []
    assert _types(events)[-1] == "session_finished"


class PartialFailingClient:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        del request
        self.calls += 1
        yield AttemptStarted(attempt=1)
        if self.calls == 1:
            yield TextDelta(text="partial")
            raise RetryableModelError("stream broke")
        yield TextDelta(text="whole")
        yield Finished(finish_reason="stop")


@pytest.mark.asyncio
async def test_resume_repairs_and_continues_from_existing_events(tmp_path: Path) -> None:
    log = SessionStore(tmp_path / "resume.db", session_id="s1")
    log.emit(
        SessionStartedEvent,
        system_prompt=SYSTEM_PROMPT,
        tool_definitions=[],
        config={},
        fingerprint="fp",
    )
    log.emit(UserMessageEvent, text="do the thing", origin="human")
    call = ToolCall(
        id="c1",
        name="echo",
        arguments={"message": "x"},
        raw_arguments='{"message": "x"}',
    )
    log.emit(
        ModelResponseEvent,
        text=None,
        reasoning_text=None,
        tool_calls=[call],
        finish_reason="tool_calls",
        input_tokens=10,
        output_tokens=5,
        cached_tokens=0,
        cost_usd=0.01,
        latency_ms=1,
    )
    scripted = ScriptedModel([ScriptedReply(text="done")])
    result = await run_loop(
        log=log,
        user_task="do the thing",
        model="deepseek-v4.1-flash",
        client=scripted,
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={},
        resume=True,
    )
    events = read_events(log.db_path, log.session_id)
    assert result.stop_reason == "completed"
    assert result.final_text == "done"
    assert result.steps == 2
    assert result.input_tokens > 10
    assert sum(1 for event in events if isinstance(event, SessionStartedEvent)) == 1
    assert sum(1 for event in events if isinstance(event, UserMessageEvent)) == 1
    repaired = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert len(repaired) == 1
    assert repaired[0].tool_call_id == "c1"
    assert repaired[0].is_error is True
    sent_messages = scripted.requests[0].messages
    assert any(
        isinstance(message, ToolResultMessage) and message.tool_call_id == "c1"
        for message in sent_messages
    )


@pytest.mark.asyncio
async def test_retry_discards_partial_stream_and_logs_attempts(tmp_path: Path) -> None:
    log = SessionStore(tmp_path / "retry.db", session_id="r1")
    inner = PartialFailingClient()
    client = RetryingModelClient(
        inner,
        RetryPolicy(max_attempts=2, base_delay_s=0.01, max_delay_s=0.1),
        sleep=_no_sleep,
        random_value=lambda: 0.5,
    )
    result = await run_loop(
        log=log,
        user_task="task",
        model="deepseek-v4.1-flash",
        client=client,
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt="sys",
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={},
    )
    events = read_events(log.db_path, log.session_id)
    assert result.final_text == "whole"
    requests = [event for event in events if isinstance(event, ModelRequestEvent)]
    assert [event.attempt for event in requests] == [1, 2]
    errors = [event for event in events if isinstance(event, ErrorEvent)]
    assert errors[0].retried is True
    response = [event for event in events if isinstance(event, ModelResponseEvent)][0]
    assert response.text == "whole"


@pytest.mark.asyncio
async def test_provider_error_stops_with_model_error(tmp_path: Path) -> None:
    result, events, _ = await _run(
        tmp_path, [ProviderError("bad request", status_code=400)]
    )
    assert result.stop_reason == "model_error"
    error = [event for event in events if isinstance(event, ErrorEvent)][0]
    assert error.kind == "ProviderError"
    assert error.retried is False
    assert _types(events)[-1] == "session_finished"


@pytest.mark.asyncio
async def test_retryable_error_without_retry_client_stops_infra_error(tmp_path: Path) -> None:
    result, events, _ = await _run(tmp_path, [RetryableModelError("down")])
    assert result.stop_reason == "infra_error"
    assert isinstance(events[-1], SessionFinishedEvent)
    assert events[-1].stop_reason == "infra_error"


@pytest.mark.asyncio
async def test_usage_limit_error_is_logged_and_raised(tmp_path: Path) -> None:
    log = SessionStore(tmp_path / "limit.db", session_id="l1")
    client = ScriptedModel([UsageLimitError("limit reached")])
    with pytest.raises(UsageLimitError):
        await run_loop(
            log=log,
            user_task="task",
            model="deepseek-v4.1-flash",
            client=client,
            tools=ToolRegistry([EchoTool()]),
            sandbox=LocalSandbox(tmp_path / "workspace"),
            artifacts_dir=tmp_path / "artifacts",
            system_prompt="sys",
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
            config_snapshot={},
        )
    events = read_events(log.db_path, log.session_id)
    assert any(isinstance(event, ErrorEvent) and event.kind == "usage_limit" for event in events)
    assert isinstance(events[-1], SessionFinishedEvent)
    assert events[-1].stop_reason == "infra_error"


@pytest.mark.asyncio
async def test_interleaved_tool_call_fragments_are_assembled_by_index(tmp_path: Path) -> None:
    fragments: list[StreamEvent] = [
        ToolCallDelta(index=1, id="c1", name="echo", arguments='{"message":'),
        ToolCallDelta(index=0, id="c0", name="echo", arguments='{"message":'),
        ToolCallDelta(index=0, arguments='"one"}'),
        ToolCallDelta(index=1, arguments='"two"}'),
        Finished(finish_reason="tool_calls"),
    ]
    _, events, scripted = await _run(
        tmp_path,
        [
            ScriptedReply(fragments=fragments),
            ScriptedReply(text="done"),
        ],
    )
    response = [event for event in events if isinstance(event, ModelResponseEvent)][0]
    assert [call.id for call in response.tool_calls] == ["c0", "c1"]
    assert [call.arguments for call in response.tool_calls] == [
        {"message": "one"},
        {"message": "two"},
    ]
    results = [
        message
        for message in scripted.requests[1].messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.content for message in results] == ["one", "two"]


@pytest.mark.asyncio
async def test_api_key_never_appears_in_session_log(tmp_path: Path) -> None:
    secret = "super-secret-api-key"

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = OpenAIChatClient(
        api_key=secret,
        base_url="https://provider.test/inference/go/openai/v1",
        http_client=http,
    )
    log = SessionStore(tmp_path / "key.db", session_id="k1")
    try:
        await run_loop(
            log=log,
            user_task="task",
            model="deepseek-v4.1-flash",
            client=client,
            tools=ToolRegistry([EchoTool()]),
            sandbox=LocalSandbox(tmp_path / "workspace"),
            artifacts_dir=tmp_path / "artifacts",
            system_prompt="sys",
            limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
            config_snapshot={},
        )
    finally:
        await http.aclose()
    assert secret not in log.db_path.read_text(encoding="utf-8", errors="ignore")


@pytest.mark.asyncio
async def test_permission_deny_and_ask_rules_block_tools(tmp_path: Path) -> None:
    denied_policy = PermissionPolicy(
        [PermissionRule(tool="echo", outcome="deny", name="no-echo")],
        default="allow",
    )
    result, events, scripted = await _run(
        tmp_path / "deny",
        [
            ScriptedReply(
                tool_calls=[tool_call("echo", {"message": "x"})],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="ok"),
        ],
        permissions=denied_policy,
    )
    assert result.stop_reason == "completed"
    decision = [event for event in events if isinstance(event, PermissionDecisionEvent)][0]
    assert decision.outcome == "deny"
    assert decision.rule == "no-echo"
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)][0]
    assert finished.is_error is True
    assert "Permission denied" in finished.result
    tool_message = scripted.requests[1].messages[-1]
    assert isinstance(tool_message, ToolResultMessage)
    assert "Permission denied" in tool_message.content

    ask_policy = PermissionPolicy(
        [PermissionRule(tool="echo", outcome="ask")],
        default="allow",
    )
    _, ask_events, _ = await _run(
        tmp_path / "ask",
        [
            ScriptedReply(
                tool_calls=[tool_call("echo", {"message": "x"})],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="ok"),
        ],
        permissions=ask_policy,
    )
    ask_decision = [
        event for event in ask_events if isinstance(event, PermissionDecisionEvent)
    ][0]
    assert ask_decision.outcome == "ask"
    ask_finished = [event for event in ask_events if isinstance(event, ToolFinishedEvent)][0]
    assert ask_finished.is_error is True
    assert "no human is available" in ask_finished.result


@pytest.mark.asyncio
async def test_long_tool_output_is_capped_and_saved_outside_workspace(tmp_path: Path) -> None:
    _, events, _ = await _run(
        tmp_path,
        [
            ScriptedReply(
                tool_calls=[tool_call("big", {"message": "x"}, call_id="c1")],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="done"),
        ],
        registry=ToolRegistry([LargeTool()]),
    )
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)][0]
    assert finished.truncated is True
    assert "49800 lines omitted" in finished.result
    assert "row 1" in finished.result
    assert "row 50000" in finished.result
    assert "/artifacts/tool-c1.txt" in finished.result
    artifacts = tmp_path / "artifacts"
    full_output = (artifacts / "tool-c1.txt").read_text(encoding="utf-8")
    assert full_output.startswith("row 1\n")
    assert full_output.endswith("row 50000")
    assert not (tmp_path / "workspace" / "tool-c1.txt").exists()


@pytest.mark.asyncio
async def test_sandbox_failure_stops_run_as_infra_error(tmp_path: Path) -> None:
    result, events, _ = await _run(
        tmp_path,
        [
            ScriptedReply(
                tool_calls=[
                    tool_call("bash", {"command": "echo hi"}, call_id="c1"),
                    tool_call("bash", {"command": "echo again"}, call_id="c2"),
                ],
                finish_reason="tool_calls",
            )
        ],
        registry=ToolRegistry([BashTool()]),
        sandbox=BrokenSandbox(),
    )
    assert result.stop_reason == "infra_error"
    error = [event for event in events if isinstance(event, ErrorEvent)]
    assert any(event.kind == "sandbox_error" for event in error)
    finished = [event for event in events if isinstance(event, ToolFinishedEvent)]
    assert [event.tool_call_id for event in finished] == ["c1", "c2"]
    assert all(event.is_error for event in finished)
    final = events[-1]
    assert isinstance(final, SessionFinishedEvent)
    assert final.stop_reason == "infra_error"
