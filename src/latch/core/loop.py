import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from latch.core.events import (
    ErrorEvent,
    ModelRequestEvent,
    ModelResponseEvent,
    PermissionDecisionEvent,
    SessionFinishedEvent,
    SessionStartedEvent,
    StopReason,
    ToolFinishedEvent,
    ToolStartedEvent,
    UserMessageEvent,
)
from latch.core.limits import BudgetState, Limits
from latch.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from latch.core.session import SessionStore, rebuild_conversation, repair_session
from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    Finished,
    ModelClient,
    ModelError,
    ModelRequest,
    ProviderError,
    ReasoningDelta,
    RetryableModelError,
    TextDelta,
    TokenUsage,
    ToolCallDelta,
    UsageLimitError,
    UsageReported,
)
from latch.models.pricing import calculate_cost_usd
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.base import Sandbox, SandboxInfraError
from latch.tools.base import SessionToolState, ToolContext, ToolResult
from latch.tools.registry import ToolCallError, ToolRegistry
from latch.tools.truncate import cap_output

EMPTY_REPLY_NOTE = "Your previous reply was empty. Please continue the task."
TRUNCATED_REPLY_NOTE = (
    "Your previous reply was cut off at the output limit. "
    "Please reissue the complete reply, using shorter tool arguments if needed."
)


@dataclass(frozen=True)
class RunResult:
    session_id: str
    database_path: Path
    stop_reason: StopReason
    final_text: str
    steps: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    duration_ms: int


@dataclass
class _ToolFragments:
    id: str | None = None
    name: str = ""
    arguments: str = ""


@dataclass
class _AttemptState:
    text: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    tools: dict[int, _ToolFragments] = field(default_factory=dict)
    usage: TokenUsage | None = None
    reported_cost: float | None = None
    finish_reason: str | None = None


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_request_tokens(
    messages: list[Message],
    tools: list[ToolDefinition],
) -> int:
    total = 0
    for message in messages:
        total += 4
        if isinstance(message, AssistantMessage):
            total += estimate_tokens(message.content or "")
            total += estimate_tokens(message.reasoning_text or "")
            for call in message.tool_calls:
                total += estimate_tokens(call.name) + estimate_tokens(call.raw_arguments)
        elif isinstance(message, ToolResultMessage):
            total += estimate_tokens(message.content)
        else:
            total += estimate_tokens(message.content)
    for tool in tools:
        total += estimate_tokens(tool.name)
        total += estimate_tokens(tool.description)
        total += estimate_tokens(json.dumps(tool.parameters, sort_keys=True))
    return total


def _parse_arguments(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _fingerprint(
    system_prompt: str,
    tool_definitions: list[ToolDefinition],
    config_snapshot: dict[str, Any],
) -> str:
    payload = {
        "system_prompt": system_prompt,
        "tool_definitions": [tool.model_dump(mode="json") for tool in tool_definitions],
        "config": config_snapshot,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tool_calls_from_state(state: _AttemptState) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for index in sorted(state.tools):
        fragment = state.tools[index]
        raw = fragment.arguments
        calls.append(
            ToolCall(
                id=fragment.id or f"call_{index}",
                name=fragment.name,
                arguments=_parse_arguments(raw),
                raw_arguments=raw,
            )
        )
    return calls


def _resolve_usage(
    model: str,
    state: _AttemptState,
    request_token_estimate: int,
    text: str,
    reasoning: str,
) -> tuple[TokenUsage, float]:
    if state.usage is not None:
        usage = state.usage
        cost = (
            state.reported_cost
            if state.reported_cost is not None
            else calculate_cost_usd(model, usage)
        )
        return usage, cost
    usage = TokenUsage(
        input_tokens=request_token_estimate,
        output_tokens=estimate_tokens(text) + estimate_tokens(reasoning),
        cached_tokens=0,
        estimated=True,
    )
    return usage, calculate_cost_usd(model, usage)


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


async def run_loop(
    *,
    log: SessionStore,
    user_task: str,
    model: str,
    client: ModelClient,
    tools: ToolRegistry,
    sandbox: Sandbox,
    artifacts_dir: Path,
    permissions: PermissionPolicy | None = None,
    system_prompt: str,
    limits: Limits,
    config_snapshot: dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    on_text: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    resume: bool = False,
) -> RunResult:
    snapshot = dict(config_snapshot or {})
    policy = permissions or PermissionPolicy.headless()
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tool_context = ToolContext(
        session_id=log.session_id,
        sandbox=sandbox,
        state=SessionToolState(),
    )
    tool_definitions = tools.definitions()
    started_at = clock()
    budget = BudgetState(started_at=started_at)
    stop_reason: StopReason = "completed"
    final_text = ""
    pending_error: UsageLimitError | None = None
    empty_replies = 0

    existing_events = log.events() if resume else []
    if existing_events:
        repaired = repair_session(log.db_path, log.session_id)
        messages = rebuild_conversation(repaired)
        for existing_event in repaired:
            if isinstance(existing_event, ModelResponseEvent):
                budget.steps += 1
                budget.input_tokens += existing_event.input_tokens
                budget.output_tokens += existing_event.output_tokens
                budget.cached_tokens += existing_event.cached_tokens
                budget.cost_usd += existing_event.cost_usd
    else:
        log.emit(
            SessionStartedEvent,
            system_prompt=system_prompt,
            tool_definitions=tool_definitions,
            config=snapshot,
            fingerprint=_fingerprint(system_prompt, tool_definitions, snapshot),
        )
        log.emit(UserMessageEvent, text=user_task, origin="human")
        messages = [
            SystemMessage(content=system_prompt),
            UserMessage(content=user_task),
        ]

    while True:
        exhausted = budget.exhausted_reason(limits, clock())
        if exhausted is not None:
            stop_reason = exhausted
            break

        request = ModelRequest(
            model=model,
            messages=list(messages),
            tools=tool_definitions,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            session_id=log.session_id,
        )
        request_token_estimate = estimate_request_tokens(messages, tool_definitions)
        state = _AttemptState()
        attempt = 0
        attempt_started_at = clock()

        try:
            async for event in client.complete(request):
                if isinstance(event, AttemptStarted):
                    attempt = event.attempt
                    state = _AttemptState()
                    attempt_started_at = clock()
                    log.emit(
                        ModelRequestEvent,
                        model=model,
                        message_count=len(messages),
                        estimated_input_tokens=request_token_estimate,
                        attempt=attempt,
                    )
                    continue
                if attempt == 0:
                    attempt = 1
                    attempt_started_at = clock()
                    log.emit(
                        ModelRequestEvent,
                        model=model,
                        message_count=len(messages),
                        estimated_input_tokens=request_token_estimate,
                        attempt=1,
                    )
                if isinstance(event, AttemptFailed):
                    log.emit(
                        ErrorEvent,
                        kind=event.kind,
                        message=event.message,
                        retried=event.retried,
                    )
                elif isinstance(event, TextDelta):
                    state.text.append(event.text)
                    if on_text is not None:
                        on_text(event.text)
                elif isinstance(event, ReasoningDelta):
                    state.reasoning.append(event.text)
                elif isinstance(event, ToolCallDelta):
                    fragment = state.tools.setdefault(event.index, _ToolFragments())
                    if event.id:
                        fragment.id = event.id
                    if event.name:
                        fragment.name += event.name
                    if event.arguments:
                        fragment.arguments += event.arguments
                elif isinstance(event, UsageReported):
                    state.usage = event.usage
                    state.reported_cost = event.cost_usd
                elif isinstance(event, Finished):
                    state.finish_reason = event.finish_reason
        except UsageLimitError as exc:
            log.emit(ErrorEvent, kind="usage_limit", message=str(exc), retried=False)
            stop_reason = "infra_error"
            pending_error = exc
            break
        except ProviderError as exc:
            log.emit(ErrorEvent, kind=type(exc).__name__, message=str(exc), retried=False)
            stop_reason = "model_error"
            break
        except RetryableModelError as exc:
            log.emit(ErrorEvent, kind=type(exc).__name__, message=str(exc), retried=False)
            stop_reason = "infra_error"
            break
        except ModelError as exc:
            log.emit(ErrorEvent, kind=type(exc).__name__, message=str(exc), retried=False)
            stop_reason = "model_error"
            break

        if state.finish_reason is None:
            log.emit(
                ErrorEvent,
                kind="missing_finish_reason",
                message="Model stream ended without a finish reason",
                retried=False,
            )
            stop_reason = "model_error"
            break

        text = "".join(state.text)
        reasoning = "".join(state.reasoning)
        assistant_content = text if text else None
        reasoning_content = reasoning if reasoning else None
        tool_calls = _tool_calls_from_state(state)
        usage, cost = _resolve_usage(
            model, state, request_token_estimate, text, reasoning
        )
        latency_ms = int(max(0.0, (clock() - attempt_started_at) * 1000))
        budget.steps += 1
        budget.input_tokens += usage.input_tokens
        budget.output_tokens += usage.output_tokens
        budget.cached_tokens += usage.cached_tokens
        budget.cost_usd += cost

        if state.finish_reason == "length":
            log.emit(
                ModelResponseEvent,
                text=assistant_content,
                reasoning_text=reasoning_content,
                tool_calls=[],
                finish_reason="length",
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_tokens=usage.cached_tokens,
                usage_estimated=usage.estimated,
                cost_usd=cost,
                latency_ms=latency_ms,
            )
            messages.append(
                AssistantMessage(
                    content=assistant_content,
                    reasoning_text=reasoning_content,
                    tool_calls=[],
                )
            )
            log.emit(UserMessageEvent, text=TRUNCATED_REPLY_NOTE, origin="harness")
            messages.append(UserMessage(content=TRUNCATED_REPLY_NOTE))
            continue

        log.emit(
            ModelResponseEvent,
            text=assistant_content,
            reasoning_text=reasoning_content,
            tool_calls=tool_calls,
            finish_reason=state.finish_reason,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            usage_estimated=usage.estimated,
            cost_usd=cost,
            latency_ms=latency_ms,
        )
        messages.append(
            AssistantMessage(
                content=assistant_content,
                reasoning_text=reasoning_content,
                tool_calls=tool_calls,
            )
        )

        if not tool_calls:
            if not text.strip():
                empty_replies += 1
                if empty_replies >= 2:
                    log.emit(
                        ErrorEvent,
                        kind="empty_reply",
                        message="Model returned an empty reply twice",
                        retried=False,
                    )
                    stop_reason = "model_error"
                    break
                log.emit(UserMessageEvent, text=EMPTY_REPLY_NOTE, origin="harness")
                messages.append(UserMessage(content=EMPTY_REPLY_NOTE))
                continue
            empty_replies = 0
            final_text = text
            stop_reason = "completed"
            break

        empty_replies = 0
        sandbox_failed = False
        for call_index, call in enumerate(tool_calls):
            log.emit(
                ToolStartedEvent,
                tool_call_id=call.id,
                name=call.name,
                raw_arguments=call.raw_arguments,
                arguments=call.arguments,
            )
            tool_started_at = clock()
            tool_result: ToolResult
            try:
                tool, args = tools.validate(call.name, call.raw_arguments)
            except ToolCallError as exc:
                tool_result = ToolResult(content=str(exc), is_error=True)
            else:
                decision = policy.check(call.name, args.model_dump())
                log.emit(
                    PermissionDecisionEvent,
                    tool_call_id=call.id,
                    tool_name=call.name,
                    rule=decision.rule,
                    outcome=decision.outcome,
                )
                blocked: str | None = None
                if decision.outcome == "deny":
                    blocked = (
                        f"Permission denied for tool {call.name!r} by rule {decision.rule}."
                    )
                elif decision.outcome == "ask" and not policy.interactive:
                    blocked = (
                        f"Permission required for tool {call.name!r}, "
                        "but no human is available."
                    )
                if blocked is not None:
                    tool_result = ToolResult(content=blocked, is_error=True)
                else:
                    try:
                        tool_result = await tool.run(args, tool_context)
                    except SandboxInfraError as exc:
                        log.emit(
                            ErrorEvent,
                            kind="sandbox_error",
                            message=str(exc),
                            retried=False,
                        )
                        stop_reason = "infra_error"
                        sandbox_failed = True
                        tool_result = ToolResult(
                            content=f"Sandbox infrastructure error: {exc}",
                            is_error=True,
                        )
                    except Exception as exc:
                        tool_result = ToolResult(
                            content=f"Tool {call.name!r} failed: {type(exc).__name__}: {exc}",
                            is_error=True,
                        )

            tool_result = _cap_tool_result(tool_result, call.id, artifacts_dir)
            duration_ms = int(max(0.0, (clock() - tool_started_at) * 1000))
            log.emit(
                ToolFinishedEvent,
                tool_call_id=call.id,
                name=call.name,
                result=tool_result.content,
                duration_ms=duration_ms,
                is_error=tool_result.is_error,
                truncated=tool_result.truncated,
            )
            messages.append(
                ToolResultMessage(
                    tool_call_id=call.id,
                    content=tool_result.content,
                    is_error=tool_result.is_error,
                    truncated=tool_result.truncated,
                )
            )
            if sandbox_failed:
                for remaining in tool_calls[call_index + 1 :]:
                    result_text = "Interrupted: sandbox stopped before this tool ran."
                    log.emit(
                        ToolFinishedEvent,
                        tool_call_id=remaining.id,
                        name=remaining.name,
                        result=result_text,
                        duration_ms=0,
                        is_error=True,
                        truncated=False,
                    )
                    messages.append(
                        ToolResultMessage(
                            tool_call_id=remaining.id,
                            content=result_text,
                            is_error=True,
                            truncated=False,
                        )
                    )
                break
        if sandbox_failed:
            break

    duration_ms = int(max(0.0, (clock() - started_at) * 1000))
    log.emit(
        SessionFinishedEvent,
        stop_reason=stop_reason,
        steps=budget.steps,
        input_tokens=budget.input_tokens,
        output_tokens=budget.output_tokens,
        cached_tokens=budget.cached_tokens,
        cost_usd=budget.cost_usd,
        duration_ms=duration_ms,
    )
    run_result = RunResult(
        session_id=log.session_id,
        database_path=log.db_path,
        stop_reason=stop_reason,
        final_text=final_text,
        steps=budget.steps,
        input_tokens=budget.input_tokens,
        output_tokens=budget.output_tokens,
        cached_tokens=budget.cached_tokens,
        cost_usd=budget.cost_usd,
        duration_ms=duration_ms,
    )
    if pending_error is not None:
        raise pending_error
    return run_result
