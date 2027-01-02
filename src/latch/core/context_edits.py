import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from latch.context.compaction import ContextEdit, build_summary_request
from latch.context.tokens import estimate_request_base_tokens, estimate_tokens
from latch.core.events import ContextEditedEvent, StopReason
from latch.core.messages import Message
from latch.core.run_state import RunState
from latch.core.session import SessionStore
from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    Finished,
    ModelError,
    TextDelta,
    TokenUsage,
    UsageLimitError,
    UsageReported,
)
from latch.models.pricing import calculate_cost_usd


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


async def _summarize_history(
    run: RunState, older_messages: list[Message], on_provider_wait: Callable[[float], None]
) -> _SummaryOutcome:
    request = build_summary_request(
        model=run.model,
        older_messages=older_messages,
        session_id=run.log.session_id,
        max_output_tokens=min(run.max_output_tokens or 1024, 1024),
        reasoning_effort=run.reasoning_effort,
    )
    text_parts: list[str] = []
    usage: TokenUsage | None = None
    reported_cost: float | None = None
    finish_reason: str | None = None
    failure: str | None = None
    try:
        async for event in run.client.complete(request):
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
        else calculate_cost_usd(run.model, usage)
    )
    return _SummaryOutcome(
        text=summary if failure is None else None,
        usage=usage,
        cost_usd=cost,
        failure=failure,
    )


async def _compact(
    run: RunState, start_index: int, older_messages: list[Message]
) -> StopReason | None:
    """Replace older messages with a summary from the model."""
    remaining = run.remaining_time()
    if remaining <= 0:
        return "max_time"
    try:
        async with asyncio.timeout(remaining) as deadline:
            summary = await _summarize_history(
                run, older_messages, partial(run.pause_deadline, deadline)
            )
    except TimeoutError:
        run.log_error(
            "max_time", "Deadline reached during context summary; partial summary dropped"
        )
        run.cost_incomplete = True
        return "max_time"
    except UsageLimitError as exc:
        run.log_error("usage_limit", str(exc))
        run.usage_limit = exc
        return "infra_error"
    except asyncio.CancelledError:
        run.log_error("cancelled", "Cancelled during context summary; partial summary dropped")
        return "cancelled"
    usage = summary.usage
    run.budget.add(
        usage.input_tokens, usage.output_tokens, usage.cached_tokens, summary.cost_usd
    )
    if summary.text is None:
        run.log_error(
            "compaction_failed",
            f"Compaction summary failed; continuing with cleared context: {summary.failure}",
        )
        return None
    messages, edit = run.context.apply_compaction(
        run.messages,
        run.tool_definitions,
        start_index=start_index,
        summary=summary.text,
        harness_notes=_harness_notes(run.changed_files, run.tests_run),
        max_output_tokens=run.max_output_tokens,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.cached_tokens,
        cost_usd=summary.cost_usd,
        usage_estimated=usage.estimated,
    )
    if edit.tokens_after < edit.tokens_before:
        run.messages = messages
        _log_context_edit(run.log, edit)
    else:
        run.log_error(
            "compaction_failed",
            "Compaction summary did not reduce context; keeping cleared context",
        )
    return None


async def make_room(run: RunState) -> StopReason | None:
    """Shorten the conversation when it is close to the context window.

    Returns a reason to stop if the next request must not be sent.
    """
    context = run.context
    force = run.force_context_edit
    run.force_context_edit = False
    edit = context.maybe_clear(
        run.messages,
        run.tool_definitions,
        max_output_tokens=run.max_output_tokens,
        force=force,
    )
    if edit is not None:
        _log_context_edit(run.log, edit)
    if context.should_compact(
        run.messages,
        run.tool_definitions,
        max_output_tokens=run.max_output_tokens,
        force=force,
    ):
        split = context.compaction_split(run.messages)
        if split is not None:
            stop = await _compact(run, *split)
            if stop is not None:
                return stop
    if run.budget.cost_usd >= run.limits.max_cost_usd:
        return "max_cost"
    if run.remaining_time() <= 0:
        return "max_time"
    needed = context.estimated_request_tokens(
        run.messages, run.tool_definitions, run.max_output_tokens
    )
    if needed > context.config.window_tokens:
        run.log_error(
            "context_overflow",
            "Estimated request exceeds the context window after context edits",
        )
        return "context_overflow"
    return None
