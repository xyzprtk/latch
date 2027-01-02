import asyncio
from dataclasses import dataclass, field

from latch.context.tokens import estimate_tokens
from latch.core.events import ModelRequestEvent, ModelResponseEvent, StopReason, UserMessageEvent
from latch.core.messages import AssistantMessage, ToolCall, UserMessage
from latch.core.run_state import RunState, parse_arguments
from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    ContextLengthError,
    Finished,
    ModelError,
    ModelRequest,
    ReasoningDelta,
    RetryableModelError,
    StreamEvent,
    TextDelta,
    TokenUsage,
    ToolCallDelta,
    UsageLimitError,
    UsageReported,
)
from latch.models.pricing import calculate_cost_usd

EMPTY_REPLY_NOTE = "Your previous reply was empty. Please continue the task."
TRUNCATED_REPLY_NOTE = (
    "Your previous reply was cut off at the output limit. "
    "Please reissue the complete reply, using shorter tool arguments if needed."
)


@dataclass(frozen=True)
class ModelTurn:
    """What follows a model turn. With neither field set, the model is asked again."""

    stop: StopReason | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class _ToolFragments:
    id: str | None = None
    name: str = ""
    arguments: str = ""


@dataclass
class _Attempt:
    """One try at a reply. A retry starts a new one, so a partial reply is never kept."""

    started_at: float
    text: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    tools: dict[int, _ToolFragments] = field(default_factory=dict)
    usage: TokenUsage | None = None
    reported_cost: float | None = None
    finish_reason: str | None = None

    def add(self, event: StreamEvent) -> None:
        if isinstance(event, TextDelta):
            self.text.append(event.text)
        elif isinstance(event, ReasoningDelta):
            self.reasoning.append(event.text)
        elif isinstance(event, ToolCallDelta):
            fragment = self.tools.setdefault(event.index, _ToolFragments())
            if event.id:
                fragment.id = event.id
            if event.name:
                fragment.name += event.name
            if event.arguments:
                fragment.arguments += event.arguments
        elif isinstance(event, UsageReported):
            self.usage = event.usage
            self.reported_cost = event.cost_usd
        elif isinstance(event, Finished):
            self.finish_reason = event.finish_reason


def _tool_calls(attempt: _Attempt) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for index in sorted(attempt.tools):
        fragment = attempt.tools[index]
        raw = fragment.arguments
        calls.append(
            ToolCall(
                id=fragment.id or f"call_{index}",
                name=fragment.name,
                arguments=parse_arguments(raw),
                raw_arguments=raw,
            )
        )
    return calls


def _resolve_usage(
    model: str,
    attempt: _Attempt,
    request_token_estimate: int,
    text: str,
    reasoning: str,
) -> tuple[TokenUsage, float]:
    if attempt.usage is not None:
        usage = attempt.usage
        cost = (
            attempt.reported_cost
            if attempt.reported_cost is not None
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


async def _stream_reply(run: RunState, request: ModelRequest, estimated_tokens: int) -> _Attempt:
    def start_attempt(number: int) -> _Attempt:
        started = _Attempt(started_at=run.clock())
        run.log.emit(
            ModelRequestEvent,
            model=run.model,
            message_count=len(run.messages),
            estimated_input_tokens=estimated_tokens,
            attempt=number,
        )
        return started

    attempt: _Attempt | None = None
    async with asyncio.timeout(run.remaining_time()) as deadline:
        async for event in run.client.complete(request):
            if isinstance(event, AttemptStarted):
                attempt = start_attempt(event.attempt)
                continue
            if attempt is None:
                attempt = start_attempt(1)
            if isinstance(event, AttemptFailed):
                run.pause_deadline(deadline, event.delay_s)
                run.log_error(event.kind, event.message, retried=event.retried)
                continue
            attempt.add(event)
            if isinstance(event, TextDelta) and run.on_text is not None:
                run.on_text(event.text)
    return attempt or _Attempt(started_at=run.clock())


async def take_model_turn(run: RunState) -> ModelTurn:
    """Send the conversation and add the complete reply to it."""
    request = ModelRequest(
        model=run.model,
        messages=list(run.messages),
        tools=run.tool_definitions,
        max_output_tokens=run.max_output_tokens,
        temperature=run.temperature,
        reasoning_effort=run.reasoning_effort,
        session_id=run.log.session_id,
    )
    base_tokens = run.context.base_input_tokens(run.messages, run.tool_definitions)
    estimated_tokens = run.context.estimated_input_tokens(run.messages, run.tool_definitions)
    try:
        attempt = await _stream_reply(run, request, estimated_tokens)
    except TimeoutError:
        run.log_error("max_time", "Deadline reached during model request; partial reply dropped")
        run.cost_incomplete = True
        return ModelTurn(stop="max_time")
    except asyncio.CancelledError:
        run.log_error("cancelled", "Cancelled during model request; partial reply dropped")
        return ModelTurn(stop="cancelled")
    except UsageLimitError as exc:
        run.log_error("usage_limit", str(exc))
        run.usage_limit = exc
        return ModelTurn(stop="infra_error")
    except ContextLengthError as exc:
        run.log_error("context_length", str(exc), retried=not run.context_error_retried)
        if run.context_error_retried:
            return ModelTurn(stop="context_overflow")
        run.context_error_retried = True
        run.force_context_edit = True
        return ModelTurn()
    except ModelError as exc:
        run.log_error(type(exc).__name__, str(exc))
        busy = isinstance(exc, RetryableModelError)
        return ModelTurn(stop="infra_error" if busy else "model_error")

    if attempt.finish_reason is None:
        run.log_error("missing_finish_reason", "Model stream ended without a finish reason")
        return ModelTurn(stop="model_error")
    run.context_error_retried = False
    if attempt.usage is not None and not attempt.usage.estimated:
        run.context.update_calibration(
            estimated_base_input=base_tokens,
            actual_input_tokens=attempt.usage.input_tokens,
        )
    return _accept_reply(run, attempt, estimated_tokens)


def _accept_reply(run: RunState, attempt: _Attempt, estimated_tokens: int) -> ModelTurn:
    text = "".join(attempt.text)
    reasoning = "".join(attempt.reasoning)
    tool_calls = _tool_calls(attempt)
    usage, cost = _resolve_usage(run.model, attempt, estimated_tokens, text, reasoning)
    latency_ms = int(max(0.0, (run.clock() - attempt.started_at) * 1000))
    run.budget.steps += 1
    run.budget.add(usage.input_tokens, usage.output_tokens, usage.cached_tokens, cost)

    cut_off = attempt.finish_reason == "length" or (
        run.max_output_tokens is not None
        and usage.output_tokens >= run.max_output_tokens
        and any(call.arguments is None for call in tool_calls)
    )
    if cut_off:
        tool_calls = []
    run.log.emit(
        ModelResponseEvent,
        text=text or None,
        reasoning_text=reasoning or None,
        tool_calls=tool_calls,
        finish_reason="length" if cut_off else attempt.finish_reason,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.cached_tokens,
        usage_estimated=usage.estimated,
        cost_usd=cost,
        latency_ms=latency_ms,
    )
    run.messages.append(
        AssistantMessage(
            content=text or None, reasoning_text=reasoning or None, tool_calls=tool_calls
        )
    )
    if cut_off:
        return _ask_again(run, TRUNCATED_REPLY_NOTE)
    if tool_calls:
        run.empty_replies = 0
        return ModelTurn(tool_calls=tool_calls)
    if text.strip():
        run.final_text = text
        return ModelTurn(stop="completed")
    run.empty_replies += 1
    if run.empty_replies >= 2:
        run.log_error("empty_reply", "Model returned an empty reply twice")
        return ModelTurn(stop="model_error")
    return _ask_again(run, EMPTY_REPLY_NOTE)


def _ask_again(run: RunState, note: str) -> ModelTurn:
    run.log.emit(UserMessageEvent, text=note, origin="harness")
    run.messages.append(UserMessage(content=note))
    return ModelTurn()
