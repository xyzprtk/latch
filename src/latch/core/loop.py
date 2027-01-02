import asyncio
import hashlib
import json
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

from latch.context.compaction import (
    ContextConfig,
    ContextEdit,
    ContextManager,
    build_summary_request,
)
from latch.context.tokens import estimate_request_base_tokens, estimate_tokens
from latch.core.events import (
    ContextEditedEvent,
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
    ContextLengthError,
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
from latch.permissions.policy import PermissionDecision, PermissionPolicy
from latch.sandbox.base import Sandbox, SandboxInfraError
from latch.tools.base import SessionToolState, ToolContext, ToolResult
from latch.tools.registry import ToolCallError, ToolRegistry
from latch.tools.truncate import cap_output

EMPTY_REPLY_NOTE = "Your previous reply was empty. Please continue the task."
TRUNCATED_REPLY_NOTE = (
    "Your previous reply was cut off at the output limit. "
    "Please reissue the complete reply, using shorter tool arguments if needed."
)
DOOM_LOOP_WINDOW = 8
DOOM_LOOP_STOP_COUNT = 3
DOOM_LOOP_NOTICE = (
    "\n\n[Notice: this same failing tool call repeated with no workspace change. "
    "Try a different approach or the run will stop as a doom loop.]"
)
DOOM_LOOP_STOP_NOTE = (
    "\n\n[Doom loop: this failing tool call repeated with no workspace change. "
    "Stopping the run.]"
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
    cost_incomplete: bool = False
    provider_wait_s: float = 0.0
    usage_limit: str | None = None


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


def _parse_arguments(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass(frozen=True)
class _SummaryOutcome:
    text: str | None
    usage: TokenUsage
    cost_usd: float
    failure: str | None = None


def _log_context_edit(log: SessionStore, edit: ContextEdit) -> None:
    log.emit(
        ContextEditedEvent,
        action=edit.action,
        description=edit.description,
        tokens_before=edit.tokens_before,
        tokens_after=edit.tokens_after,
        summary=edit.summary,
        input_tokens=edit.input_tokens,
        output_tokens=edit.output_tokens,
        cached_tokens=edit.cached_tokens,
        cost_usd=edit.cost_usd,
        usage_estimated=edit.usage_estimated,
        cleared_tool_call_ids=list(edit.cleared_tool_call_ids),
        compacted_start_index=edit.compacted_start_index,
        summary_message=edit.summary_message,
    )


def _harness_notes(changed_files: set[str], tests_run: list[str]) -> str:
    files = ", ".join(sorted(changed_files)) if changed_files else "none recorded"
    tests = "; ".join(tests_run[-5:]) if tests_run else "none recorded"
    return f"Files changed by tools: {files}\nTests run: {tests}"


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


async def _summarize_history(
    *,
    client: ModelClient,
    model: str,
    older_messages: list[Message],
    session_id: str,
    max_output_tokens: int | None,
    reasoning_effort: str | None = None,
    on_provider_wait: Callable[[float], None],
) -> _SummaryOutcome:
    request = build_summary_request(
        model=model,
        older_messages=older_messages,
        session_id=session_id,
        max_output_tokens=min(max_output_tokens or 1024, 1024),
        reasoning_effort=reasoning_effort,
    )
    text_parts: list[str] = []
    usage: TokenUsage | None = None
    reported_cost: float | None = None
    finish_reason: str | None = None
    failure: str | None = None
    try:
        async for event in client.complete(request):
            if isinstance(event, AttemptStarted):
                text_parts = []
                usage = None
                reported_cost = None
                finish_reason = None
            elif isinstance(event, AttemptFailed):
                on_provider_wait(event.delay_s)
            elif isinstance(event, TextDelta):
                text_parts.append(event.text)
            elif isinstance(event, UsageReported):
                usage = event.usage
                reported_cost = event.cost_usd
            elif isinstance(event, Finished):
                finish_reason = event.finish_reason
    except UsageLimitError:
        raise
    except ModelError as exc:
        failure = f"{type(exc).__name__}: {exc}"
    summary = "".join(text_parts).strip()
    if failure is None and (not summary or finish_reason is None):
        failure = "summary reply was empty or incomplete"
    if usage is None:
        if failure is None or summary:
            usage = TokenUsage(
                input_tokens=estimate_request_base_tokens(request.messages, []),
                output_tokens=estimate_tokens(summary),
                estimated=True,
            )
        else:
            usage = TokenUsage(input_tokens=0, output_tokens=0)
    cost = (
        reported_cost
        if reported_cost is not None
        else calculate_cost_usd(model, usage)
    )
    return _SummaryOutcome(
        text=summary if failure is None else None,
        usage=usage,
        cost_usd=cost,
        failure=failure,
    )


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
    reasoning_effort: str | None = None,
    on_text: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    resume: bool = False,
    context_config: ContextConfig | None = None,
    doom_loop_enabled: bool = True,
    new_user_message: bool = False,
    fresh_budget: bool = False,
    raise_usage_limit: bool = True,
) -> RunResult:
    snapshot = dict(config_snapshot or {})
    policy = permissions or PermissionPolicy.headless()
    context = ContextManager(context_config)
    if max_output_tokens is not None:
        max_output_tokens = min(
            max_output_tokens, context.config.window_tokens // 4
        )
    changed_files: set[str] = set()
    tests_run: list[str] = []
    failure_window: deque[tuple[str, str, str]] = deque(maxlen=DOOM_LOOP_WINDOW)
    current_workspace_hash = await sandbox.state_hash() if doom_loop_enabled else ""
    context_overflow_retried = False
    force_context_recovery = False
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tool_context = ToolContext(
        session_id=log.session_id,
        sandbox=sandbox,
        state=SessionToolState(),
        hide=log.hide,
    )
    tool_definitions = tools.definitions()
    started_at = clock()
    budget = BudgetState(started_at=started_at)

    def remaining_time() -> float:
        return limits.max_time_s - (clock() - budget.started_at)

    def pause_deadline(deadline: asyncio.Timeout, delay_s: float) -> None:
        budget.started_at += delay_s
        when = deadline.when()
        if when is not None:
            deadline.reschedule(when + delay_s)

    stop_reason: StopReason = "completed"
    final_text = ""
    pending_error: UsageLimitError | None = None
    cost_incomplete = False
    empty_replies = 0
    human_wait_s = 0.0

    user_task = log.hide(user_task)
    existing_events = log.events() if resume else []
    if existing_events:
        repaired = repair_session(log.db_path, log.session_id)
        messages = rebuild_conversation([log.hide_event(event) for event in repaired])
        for existing_event in repaired:
            if isinstance(existing_event, ModelResponseEvent) and not fresh_budget:
                budget.steps += 1
                budget.input_tokens += existing_event.input_tokens
                budget.output_tokens += existing_event.output_tokens
                budget.cached_tokens += existing_event.cached_tokens
                budget.cost_usd += existing_event.cost_usd
            elif isinstance(existing_event, ContextEditedEvent) and not fresh_budget:
                budget.input_tokens += existing_event.input_tokens
                budget.output_tokens += existing_event.output_tokens
                budget.cached_tokens += existing_event.cached_tokens
                budget.cost_usd += existing_event.cost_usd
            elif (
                isinstance(existing_event, ToolStartedEvent)
                and existing_event.name in ("write_file", "edit_file")
            ):
                arguments = existing_event.arguments
                if arguments is None:
                    arguments = _parse_arguments(existing_event.raw_arguments)
                if isinstance(arguments, dict):
                    path_value = arguments.get("path")
                    if isinstance(path_value, str):
                        changed_files.add(path_value)
            elif (
                isinstance(existing_event, ToolFinishedEvent)
                and existing_event.name == "run_tests"
                and existing_event.result
            ):
                tests_run.append(existing_event.result.splitlines()[0][:120])
        if new_user_message:
            if not user_task.strip():
                raise ValueError("new_user_message requires non-empty user_task")
            log.emit(UserMessageEvent, text=user_task, origin="human")
            messages.append(UserMessage(content=user_task))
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

        force_this_step = force_context_recovery
        force_context_recovery = False
        clear_edit = context.maybe_clear(
            messages,
            tool_definitions,
            max_output_tokens=max_output_tokens,
            force=force_this_step,
        )
        if clear_edit is not None:
            _log_context_edit(log, clear_edit)
        if context.should_compact(
            messages,
            tool_definitions,
            max_output_tokens=max_output_tokens,
            force=force_this_step,
        ):
            split = context.compaction_split(messages)
            if split is not None:
                start_index, older_messages = split
                remaining = remaining_time()
                if remaining <= 0:
                    stop_reason = "max_time"
                    break
                try:
                    async with asyncio.timeout(remaining) as deadline:
                        summary_outcome = await _summarize_history(
                            client=client,
                            model=model,
                            older_messages=older_messages,
                            session_id=log.session_id,
                            max_output_tokens=max_output_tokens,
                            reasoning_effort=reasoning_effort,
                            on_provider_wait=partial(pause_deadline, deadline),
                        )
                except TimeoutError:
                    log.emit(
                        ErrorEvent,
                        kind="max_time",
                        message=(
                            "Deadline reached during context summary; "
                            "partial summary dropped"
                        ),
                        retried=False,
                    )
                    stop_reason = "max_time"
                    cost_incomplete = True
                    break
                except UsageLimitError as exc:
                    log.emit(ErrorEvent, kind="usage_limit", message=str(exc), retried=False)
                    stop_reason = "infra_error"
                    pending_error = exc
                    break
                except asyncio.CancelledError:
                    log.emit(
                        ErrorEvent,
                        kind="cancelled",
                        message="Cancelled during context summary; partial summary dropped",
                        retried=False,
                    )
                    stop_reason = "cancelled"
                    break
                budget.input_tokens += summary_outcome.usage.input_tokens
                budget.output_tokens += summary_outcome.usage.output_tokens
                budget.cached_tokens += summary_outcome.usage.cached_tokens
                budget.cost_usd += summary_outcome.cost_usd
                if summary_outcome.text is not None:
                    compacted_messages, compact_edit = context.apply_compaction(
                        messages,
                        tool_definitions,
                        start_index=start_index,
                        summary=summary_outcome.text,
                        harness_notes=_harness_notes(changed_files, tests_run),
                        max_output_tokens=max_output_tokens,
                        input_tokens=summary_outcome.usage.input_tokens,
                        output_tokens=summary_outcome.usage.output_tokens,
                        cached_tokens=summary_outcome.usage.cached_tokens,
                        cost_usd=summary_outcome.cost_usd,
                        usage_estimated=summary_outcome.usage.estimated,
                    )
                    if compact_edit.tokens_after < compact_edit.tokens_before:
                        messages = compacted_messages
                        _log_context_edit(log, compact_edit)
                    else:
                        log.emit(
                            ErrorEvent,
                            kind="compaction_failed",
                            message=(
                                "Compaction summary did not reduce context; "
                                "keeping cleared context"
                            ),
                            retried=False,
                        )
                else:
                    log.emit(
                        ErrorEvent,
                        kind="compaction_failed",
                        message=(
                            "Compaction summary failed; continuing with cleared context: "
                            f"{summary_outcome.failure}"
                        ),
                        retried=False,
                    )
        if budget.cost_usd >= limits.max_cost_usd:
            stop_reason = "max_cost"
            break
        if remaining_time() <= 0:
            stop_reason = "max_time"
            break
        if (
            context.estimated_request_tokens(messages, tool_definitions, max_output_tokens)
            > context.config.window_tokens
        ):
            log.emit(
                ErrorEvent,
                kind="context_overflow",
                message="Estimated request exceeds the context window after context edits",
                retried=False,
            )
            stop_reason = "context_overflow"
            break

        request = ModelRequest(
            model=model,
            messages=list(messages),
            tools=tool_definitions,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            session_id=log.session_id,
        )
        base_request_tokens = context.base_input_tokens(messages, tool_definitions)
        request_token_estimate = context.estimated_input_tokens(messages, tool_definitions)
        state = _AttemptState()
        attempt = 0
        attempt_started_at = clock()
        context_recovery_continue = False

        try:
            async with asyncio.timeout(remaining_time()) as deadline:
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
                        pause_deadline(deadline, event.delay_s)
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
        except TimeoutError:
            log.emit(
                ErrorEvent,
                kind="max_time",
                message="Deadline reached during model request; partial reply dropped",
                retried=False,
            )
            stop_reason = "max_time"
            cost_incomplete = True
            break
        except asyncio.CancelledError:
            log.emit(
                ErrorEvent,
                kind="cancelled",
                message="Cancelled during model request; partial reply dropped",
                retried=False,
            )
            stop_reason = "cancelled"
            break
        except UsageLimitError as exc:
            log.emit(ErrorEvent, kind="usage_limit", message=str(exc), retried=False)
            stop_reason = "infra_error"
            pending_error = exc
            break
        except ContextLengthError as exc:
            log.emit(
                ErrorEvent,
                kind="context_length",
                message=str(exc),
                retried=not context_overflow_retried,
            )
            if context_overflow_retried:
                stop_reason = "context_overflow"
                break
            context_overflow_retried = True
            force_context_recovery = True
            context_recovery_continue = True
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

        if context_recovery_continue:
            continue
        if state.finish_reason is None:
            log.emit(
                ErrorEvent,
                kind="missing_finish_reason",
                message="Model stream ended without a finish reason",
                retried=False,
            )
            stop_reason = "model_error"
            break
        context_overflow_retried = False
        if state.usage is not None and not state.usage.estimated:
            context.update_calibration(
                estimated_base_input=base_request_tokens,
                actual_input_tokens=state.usage.input_tokens,
            )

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

        cut_off = state.finish_reason == "length" or (
            max_output_tokens is not None
            and usage.output_tokens >= max_output_tokens
            and any(call.arguments is None for call in tool_calls)
        )
        if cut_off:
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
        doom_stop = False
        cancelled_stop = False
        timed_out_stop = False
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
                decision: PermissionDecision | None = None
                asked_at = clock() if policy.interactive else 0.0
                try:
                    decision = await policy.authorize(call.name, args.model_dump())
                except asyncio.CancelledError:
                    log.emit(
                        ErrorEvent,
                        kind="cancelled",
                        message="Cancelled while waiting for permission",
                        retried=False,
                    )
                    stop_reason = "cancelled"
                    cancelled_stop = True
                if policy.interactive:
                    waited_s = clock() - asked_at
                    human_wait_s += waited_s
                    budget.started_at += waited_s
                    tool_started_at += waited_s
                if decision is not None:
                    log.emit(
                        PermissionDecisionEvent,
                        tool_call_id=call.id,
                        tool_name=call.name,
                        rule=decision.rule,
                        outcome=decision.outcome,
                    )
                blocked: str | None = None
                if decision is None:
                    blocked = "Interrupted: the user cancelled before this tool ran."
                elif decision.outcome == "deny":
                    blocked = (
                        f"Permission denied for tool {call.name!r} by rule {decision.rule}."
                    )
                elif decision.outcome == "ask":
                    if policy.interactive:
                        blocked = (
                            f"Permission required for tool {call.name!r}, "
                            "but no prompt is available."
                        )
                    else:
                        blocked = (
                            f"Permission required for tool {call.name!r}, "
                            "but no human is available."
                        )
                if blocked is not None:
                    tool_result = ToolResult(content=blocked, is_error=True)
                elif remaining_time() <= 0:
                    log.emit(
                        ErrorEvent,
                        kind="max_time",
                        message="Deadline reached before tool call; tool not started",
                        retried=False,
                    )
                    stop_reason = "max_time"
                    timed_out_stop = True
                    tool_result = ToolResult(
                        content=(
                            "Interrupted: the time limit was reached before this tool ran."
                        ),
                        is_error=True,
                    )
                else:
                    try:
                        async with asyncio.timeout(remaining_time()):
                            tool_result = await tool.run(args, tool_context)
                    except TimeoutError:
                        log.emit(
                            ErrorEvent,
                            kind="max_time",
                            message="Deadline reached during tool call; tool stopped",
                            retried=False,
                        )
                        stop_reason = "max_time"
                        timed_out_stop = True
                        tool_result = ToolResult(
                            content=(
                                "Interrupted: the time limit was reached "
                                "before this tool finished."
                            ),
                            is_error=True,
                        )
                    except asyncio.CancelledError:
                        log.emit(
                            ErrorEvent,
                            kind="cancelled",
                            message="Tool execution was cancelled",
                            retried=False,
                        )
                        stop_reason = "cancelled"
                        cancelled_stop = True
                        tool_result = ToolResult(
                            content=(
                                "Interrupted: the user cancelled before this tool finished."
                            ),
                            is_error=True,
                        )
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

            tool_result = replace(tool_result, content=log.hide(tool_result.content))
            tool_result = _cap_tool_result(tool_result, call.id, artifacts_dir)
            if call.name in ("write_file", "edit_file") and isinstance(call.arguments, dict):
                path_value = call.arguments.get("path")
                if isinstance(path_value, str):
                    changed_files.add(path_value)
            if call.name == "run_tests" and tool_result.content:
                tests_run.append(tool_result.content.splitlines()[0][:120])
            if (
                doom_loop_enabled
                and not sandbox_failed
                and not cancelled_stop
                and not timed_out_stop
            ):
                try:
                    new_workspace_hash = await sandbox.state_hash()
                except asyncio.CancelledError:
                    log.emit(
                        ErrorEvent,
                        kind="cancelled",
                        message="Cancelled after tool execution",
                        retried=False,
                    )
                    stop_reason = "cancelled"
                    cancelled_stop = True
                    new_workspace_hash = current_workspace_hash
                if new_workspace_hash != current_workspace_hash:
                    current_workspace_hash = new_workspace_hash
                    failure_window.clear()
                if not cancelled_stop and _tool_result_failed(tool_result):
                    result_digest = hashlib.sha256(
                        tool_result.content.encode("utf-8")
                    ).hexdigest()
                    signature = (call.name, call.raw_arguments, result_digest)
                    failure_window.append(signature)
                    count = sum(1 for item in failure_window if item == signature)
                    if count == 2:
                        tool_result = ToolResult(
                            content=tool_result.content + DOOM_LOOP_NOTICE,
                            is_error=tool_result.is_error,
                            truncated=tool_result.truncated,
                        )
                    elif count >= DOOM_LOOP_STOP_COUNT:
                        tool_result = ToolResult(
                            content=tool_result.content + DOOM_LOOP_STOP_NOTE,
                            is_error=tool_result.is_error,
                            truncated=tool_result.truncated,
                        )
                        doom_stop = True
                        stop_reason = "doom_loop"
                        log.emit(
                            ErrorEvent,
                            kind="doom_loop",
                            message=(
                                f"Tool {call.name!r} repeated the same failing call "
                                "without a workspace change"
                            ),
                            retried=False,
                        )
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
            if sandbox_failed or cancelled_stop or timed_out_stop:
                for remaining_call in tool_calls[call_index + 1 :]:
                    if cancelled_stop:
                        result_text = "Interrupted: the run was cancelled before this tool ran."
                    elif timed_out_stop:
                        result_text = (
                            "Interrupted: the time limit was reached before this tool ran."
                        )
                    else:
                        result_text = "Interrupted: sandbox stopped before this tool ran."
                    log.emit(
                        ToolFinishedEvent,
                        tool_call_id=remaining_call.id,
                        name=remaining_call.name,
                        result=result_text,
                        duration_ms=0,
                        is_error=True,
                        truncated=False,
                    )
                    messages.append(
                        ToolResultMessage(
                            tool_call_id=remaining_call.id,
                            content=result_text,
                            is_error=True,
                            truncated=False,
                        )
                    )
                break
        if sandbox_failed or doom_stop or cancelled_stop or timed_out_stop:
            break

    duration_ms = int(max(0.0, (clock() - started_at) * 1000))
    provider_wait_s = max(0.0, budget.started_at - started_at - human_wait_s)
    log.emit(
        SessionFinishedEvent,
        stop_reason=stop_reason,
        steps=budget.steps,
        input_tokens=budget.input_tokens,
        output_tokens=budget.output_tokens,
        cached_tokens=budget.cached_tokens,
        cost_usd=budget.cost_usd,
        duration_ms=duration_ms,
        cost_incomplete=cost_incomplete,
        provider_wait_s=provider_wait_s,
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
        cost_incomplete=cost_incomplete,
        provider_wait_s=provider_wait_s,
        usage_limit=log.hide(str(pending_error)) if pending_error is not None else None,
    )
    if pending_error is not None and raise_usage_limit:
        raise pending_error
    return run_result
