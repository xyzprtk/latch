import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from latch.core.events import (
    ContextEditedEvent,
    ErrorEvent,
    Event,
    ModelRequestEvent,
    ModelResponseEvent,
    SessionFinishedEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
    UserMessageEvent,
)

TimelineKind = Literal["user", "model", "tool", "context", "error", "session"]


@dataclass(frozen=True)
class TimelineEntry:
    seq: int
    offset_ms: int
    kind: TimelineKind
    label: str
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    detail: str = ""


def _tool_failed(event: ToolFinishedEvent) -> bool:
    if event.is_error:
        return True
    lines = event.result.splitlines()
    first = lines[0] if lines else ""
    match = re.match(r"^exit_code:\s*(-?\d+)", first)
    if match:
        return int(match.group(1)) != 0
    pytest_match = re.search(r"^pytest exit code:\s*(-?\d+)", event.result, re.M)
    if pytest_match:
        return int(pytest_match.group(1)) != 0
    return "timed_out: true" in event.result


def _offset_ms(start: datetime, timestamp: datetime) -> int:
    return max(0, int((timestamp - start).total_seconds() * 1000))


def build_timeline(events: list[Event]) -> list[TimelineEntry]:
    if not events:
        return []
    start_time = events[0].timestamp
    entries: list[TimelineEntry] = []
    pending_request: ModelRequestEvent | None = None
    pending_tool: dict[str, ToolStartedEvent] = {}
    step = 0
    for event in events:
        offset = _offset_ms(start_time, event.timestamp)
        if isinstance(event, UserMessageEvent):
            detail = event.text[:120].replace("\n", " ")
            entries.append(
                TimelineEntry(
                    seq=event.seq,
                    offset_ms=offset,
                    kind="user",
                    label=event.origin,
                    detail=detail,
                )
            )
        elif isinstance(event, ModelRequestEvent):
            pending_request = event
        elif isinstance(event, ModelResponseEvent):
            step += 1
            duration = event.latency_ms
            if duration <= 0 and pending_request is not None:
                duration = _offset_ms(pending_request.timestamp, event.timestamp)
            call_names = ", ".join(call.name for call in event.tool_calls)
            detail = f"finish={event.finish_reason}"
            if call_names:
                detail += f" calls=[{call_names}]"
            if event.usage_estimated:
                detail += " usage=estimated"
            entries.append(
                TimelineEntry(
                    seq=pending_request.seq if pending_request is not None else event.seq,
                    offset_ms=(
                        _offset_ms(start_time, pending_request.timestamp)
                        if pending_request is not None
                        else offset - duration
                    ),
                    kind="model",
                    label=f"step {step}",
                    duration_ms=max(0, duration),
                    input_tokens=event.input_tokens,
                    output_tokens=event.output_tokens,
                    cached_tokens=event.cached_tokens,
                    cost_usd=event.cost_usd,
                    detail=detail,
                )
            )
            pending_request = None
        elif isinstance(event, ToolStartedEvent):
            pending_tool[event.tool_call_id] = event
        elif isinstance(event, ToolFinishedEvent):
            started = pending_tool.pop(event.tool_call_id, None)
            seq = started.seq if started is not None else event.seq
            failed = _tool_failed(event)
            detail = (
                f"error result_chars={len(event.result)}"
                if failed
                else f"ok result_chars={len(event.result)}"
            )
            if event.truncated:
                detail += " truncated"
            if failed and event.result:
                first_line = event.result.splitlines()[0][:120]
                detail += f": {first_line}"
            entries.append(
                TimelineEntry(
                    seq=seq,
                    offset_ms=max(0, offset - event.duration_ms),
                    kind="tool",
                    label=event.name,
                    duration_ms=event.duration_ms,
                    detail=detail,
                )
            )
        elif isinstance(event, ContextEditedEvent):
            detail = (
                f"{event.description}; tokens {event.tokens_before}->{event.tokens_after}"
            )
            if event.cost_usd > 0:
                detail += f"; cost=${event.cost_usd:.6f}"
            entries.append(
                TimelineEntry(
                    seq=event.seq,
                    offset_ms=offset,
                    kind="context",
                    label=event.action,
                    input_tokens=event.input_tokens,
                    output_tokens=event.output_tokens,
                    cached_tokens=event.cached_tokens,
                    cost_usd=event.cost_usd,
                    detail=detail,
                )
            )
        elif isinstance(event, ErrorEvent):
            detail = event.message[:200]
            if event.retried:
                detail += " (retried)"
            entries.append(
                TimelineEntry(
                    seq=event.seq,
                    offset_ms=offset,
                    kind="error",
                    label=event.kind,
                    detail=detail,
                )
            )
        elif isinstance(event, SessionStartedEvent):
            entries.append(
                TimelineEntry(
                    seq=event.seq,
                    offset_ms=offset,
                    kind="session",
                    label="started",
                    detail=f"fingerprint={event.fingerprint[:12]}",
                )
            )
        elif isinstance(event, SessionFinishedEvent):
            entries.append(
                TimelineEntry(
                    seq=event.seq,
                    offset_ms=offset,
                    kind="session",
                    label="finished",
                    duration_ms=event.duration_ms,
                    input_tokens=event.input_tokens,
                    output_tokens=event.output_tokens,
                    cached_tokens=event.cached_tokens,
                    cost_usd=event.cost_usd,
                    detail=f"stop={event.stop_reason} steps={event.steps}",
                )
            )
    entries.sort(key=lambda entry: entry.seq)
    return entries


def _format_duration(duration_ms: int) -> str:
    return f"{duration_ms / 1000:.2f}s"


def render_timeline(events: list[Event]) -> str:
    if not events:
        return "No events for this session."
    session_id = events[0].session_id
    entries = build_timeline(events)
    lines = [f"Session {session_id}", ""]
    for entry in entries:
        offset = f"+{entry.offset_ms / 1000:.2f}s"
        if entry.kind == "model":
            lines.append(
                f"{offset:>8}  {entry.label:<8} {entry.detail:<34} "
                f"duration={_format_duration(entry.duration_ms):>7} "
                f"in={entry.input_tokens} out={entry.output_tokens} "
                f"cached={entry.cached_tokens} cost=${entry.cost_usd:.6f}"
            )
        elif entry.kind == "tool":
            lines.append(
                f"{offset:>8}  tool     {entry.label:<16} "
                f"duration={_format_duration(entry.duration_ms):>7} {entry.detail}"
            )
        elif entry.kind == "context":
            extra = ""
            if entry.cost_usd:
                extra = f" cost=${entry.cost_usd:.6f}"
            lines.append(
                f"{offset:>8}  context  {entry.label:<16}{extra} "
                f"{entry.detail}"
            )
        elif entry.kind == "error":
            lines.append(f"{offset:>8}  error    {entry.label:<16} {entry.detail}")
        elif entry.kind == "session":
            lines.append(f"{offset:>8}  session  {entry.label:<16} {entry.detail}")
        else:
            lines.append(f"{offset:>8}  user     {entry.detail}")
    finished = next(
        (event for event in reversed(events) if isinstance(event, SessionFinishedEvent)),
        None,
    )
    if finished is not None:
        lines.extend(
            [
                "",
                f"Summary: stop={finished.stop_reason} steps={finished.steps} "
                f"input={finished.input_tokens} output={finished.output_tokens} "
                f"cached={finished.cached_tokens} cost=${finished.cost_usd:.6f} "
                f"duration={_format_duration(finished.duration_ms)}",
            ]
        )
        if finished.stop_reason != "completed":
            errors = [entry for entry in entries if entry.kind == "error"]
            if errors:
                lines.append("Errors:")
                for error in errors:
                    lines.append(
                        f"  {error.label} at +{error.offset_ms / 1000:.2f}s: {error.detail}"
                    )
    return "\n".join(lines)
