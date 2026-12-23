import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import TypeAdapter, ValidationError

from latch.core.events import (
    Event,
    EventBase,
    ModelResponseEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    UserMessageEvent,
)
from latch.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
TEvent = TypeVar("TEvent", bound=EventBase)
INTERRUPTED_RESULT = "Interrupted: the process stopped before this tool returned."


class SessionLogError(RuntimeError):
    pass


class SessionLog:
    def __init__(self, path: Path, session_id: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = read_events(self.path) if self.path.exists() else []
        existing_id = existing[0].session_id if existing else None
        if session_id and existing_id and session_id != existing_id:
            raise SessionLogError(
                f"Session log belongs to {existing_id!r}, not {session_id!r}"
            )
        self.session_id = session_id or existing_id or uuid.uuid4().hex
        self._next_seq = existing[-1].seq + 1 if existing else 1

    def emit(self, event_cls: type[TEvent], **fields: Any) -> TEvent:
        event = event_cls(
            session_id=self.session_id,
            seq=self._next_seq,
            timestamp=datetime.now(UTC),
            **fields,
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")
            handle.flush()
        self._next_seq += 1
        return event


def _parse_events(path: Path) -> tuple[list[Event], bool]:
    if not path.exists():
        return [], False
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    events: list[Event] = []
    saw_event_id: str | None = None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            event = EVENT_ADAPTER.validate_json(line)
        except (ValidationError, ValueError) as exc:
            if index == len(lines) - 1 and not raw.endswith("\n"):
                return events, True
            raise SessionLogError(f"Invalid event on line {index + 1} of {path}") from exc
        if saw_event_id is None:
            saw_event_id = event.session_id
        elif event.session_id != saw_event_id:
            raise SessionLogError(f"Mixed session ids in {path}")
        if events and event.seq <= events[-1].seq:
            raise SessionLogError(f"Non-increasing sequence number on line {index + 1} of {path}")
        events.append(event)
    return events, False


def read_events(path: Path) -> list[Event]:
    events, _ = _parse_events(Path(path))
    return events


def rebuild_conversation(events: list[Event]) -> list[Message]:
    messages: list[Message] = []
    for event in events:
        if isinstance(event, SessionStartedEvent):
            messages.append(SystemMessage(content=event.system_prompt))
        elif isinstance(event, UserMessageEvent):
            messages.append(UserMessage(content=event.text))
        elif isinstance(event, ModelResponseEvent):
            messages.append(
                AssistantMessage(
                    content=event.text,
                    reasoning_text=event.reasoning_text,
                    tool_calls=event.tool_calls,
                )
            )
        elif isinstance(event, ToolFinishedEvent):
            messages.append(
                ToolResultMessage(
                    tool_call_id=event.tool_call_id,
                    content=event.result,
                    is_error=event.is_error,
                    truncated=event.truncated,
                )
            )
    return messages


def repair_session(path: Path) -> list[Event]:
    path = Path(path)
    events, had_partial_line = _parse_events(path)
    if not events:
        raise SessionLogError(f"No events in {path}")
    if had_partial_line:
        with path.open("w", encoding="utf-8") as handle:
            for event in events:
                handle.write(event.model_dump_json() + "\n")
            handle.flush()

    tool_calls: dict[str, ToolCall] = {}
    finished_ids: set[str] = set()
    for event in events:
        if isinstance(event, ModelResponseEvent):
            for call in event.tool_calls:
                tool_calls[call.id] = call
        elif isinstance(event, ToolFinishedEvent):
            finished_ids.add(event.tool_call_id)

    missing = [call for call in tool_calls.values() if call.id not in finished_ids]
    if missing:
        log = SessionLog(path, session_id=events[0].session_id)
        for call in missing:
            log.emit(
                ToolFinishedEvent,
                tool_call_id=call.id,
                name=call.name,
                result=INTERRUPTED_RESULT,
                duration_ms=0,
                is_error=True,
                truncated=False,
            )
        events, _ = _parse_events(path)
    return events
