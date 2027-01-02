import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import TypeAdapter, ValidationError

from latch.context.compaction import cleared_placeholder
from latch.core.events import (
    ContextEditedEvent,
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
from latch.core.migrations import apply_migrations
from latch.core.sqlite_connection import connect_sqlite
from latch.secrets import Redactor

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
TEvent = TypeVar("TEvent", bound=EventBase)
TEXT_FIELDS = frozenset(
    {
        "text",
        "reasoning_text",
        "raw_arguments",
        "arguments",
        "result",
        "rule",
        "description",
        "summary",
        "summary_message",
        "message",
    }
)
INTERRUPTED_RESULT = "Interrupted: the process stopped before this tool returned."


class SessionStoreError(RuntimeError):
    pass


SessionLogError = SessionStoreError


class SessionStore:
    def __init__(
        self,
        db_path: Path,
        session_id: str | None = None,
        redactor: Redactor | None = None,
    ) -> None:
        self._redactor = redactor
        self.db_path = Path(db_path)
        apply_migrations(self.db_path)
        self.session_id = session_id or uuid.uuid4().hex
        existing = self.events()
        self._next_seq = existing[-1].seq + 1 if existing else 1

    def hide(self, text: str) -> str:
        """Hide known secrets in text that goes to the model or to the user."""
        return text if self._redactor is None else self._redactor(text)

    def hide_event(self, event: TEvent) -> TEvent:
        return event if self._redactor is None else hide_in_event(event, self._redactor)

    def emit(self, event_cls: type[TEvent], **fields: Any) -> TEvent:
        conn = connect_sqlite(self.db_path)
        try:
            max_seq = int(
                conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) FROM events WHERE session_id = ?",
                    (self.session_id,),
                ).fetchone()[0]
            )
            seq = max(self._next_seq, max_seq + 1)
            event = event_cls(
                session_id=self.session_id,
                seq=seq,
                timestamp=datetime.now(UTC),
                **fields,
            )
            event = self.hide_event(event)
            payload = event.model_dump_json()
            event_type = str(event.model_dump(mode="json")["event_type"])
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO events "
                        "(session_id, seq, timestamp, schema_version, event_type, payload) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            self.session_id,
                            event.seq,
                            event.timestamp.isoformat(),
                            event.schema_version,
                            event_type,
                            payload,
                        ),
                    )
            except sqlite3.IntegrityError as exc:
                raise SessionStoreError(
                    f"Could not append event {event.seq} to session {self.session_id}"
                ) from exc
        finally:
            conn.close()
        self._next_seq = seq + 1
        return event

    def events(self) -> list[Event]:
        return read_events(self.db_path, self.session_id)


def hide_in_event[TEvent: EventBase](event: TEvent, redactor: Redactor) -> TEvent:
    """Return the event without known secrets. Names, ids and numbers stay as they are."""
    update = {
        name: redactor.hide_in(getattr(event, name))
        for name in TEXT_FIELDS & type(event).model_fields.keys()
    }
    if isinstance(event, ModelResponseEvent):
        update["tool_calls"] = [
            call.model_copy(
                update={
                    "arguments": redactor.hide_in(call.arguments),
                    "raw_arguments": redactor.hide_in(call.raw_arguments),
                }
            )
            for call in event.tool_calls
        ]
    return event.model_copy(update=update)


def session_starts(db_path: Path) -> dict[str, tuple[dict[str, Any], datetime | None]]:
    """Map each logged session to its first settings and its last event time, if they are clear."""
    if not db_path.exists():
        return {}
    conn = connect_sqlite(db_path)
    try:
        rows = conn.execute(
            "SELECT last.session_id, last.timestamp, first.payload FROM events AS last "
            "JOIN (SELECT session_id, MAX(seq) AS seq FROM events GROUP BY session_id) "
            "USING (session_id, seq) "
            "LEFT JOIN events AS first ON first.session_id = last.session_id AND first.seq = 1"
        ).fetchall()
    finally:
        conn.close()
    starts: dict[str, tuple[dict[str, Any], datetime | None]] = {}
    for session_id, timestamp, payload in rows:
        try:
            config = json.loads(payload)["config"]
        except (ValueError, TypeError, KeyError):
            config = None
        try:
            used = datetime.fromisoformat(timestamp)
        except (ValueError, TypeError):
            used = None
        starts[session_id] = (
            config if isinstance(config, dict) else {},
            used if used is not None and used.tzinfo is not None else None,
        )
    return starts


def delete_events(db_path: Path, session_id: str) -> None:
    """Delete a session's events and overwrite them on disk."""
    if not db_path.exists():
        return
    conn = connect_sqlite(db_path)
    try:
        conn.execute("PRAGMA secure_delete = ON")
        with conn:
            conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        conn.close()


def read_events(db_path: Path, session_id: str) -> list[Event]:
    db_path = Path(db_path)
    if not db_path.exists():
        return []
    conn = connect_sqlite(db_path)
    try:
        try:
            rows = conn.execute(
                "SELECT seq, payload FROM events WHERE session_id = ? ORDER BY seq",
                (session_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise SessionStoreError(f"Could not read events from {db_path}: {exc}") from exc
    finally:
        conn.close()

    events: list[Event] = []
    for expected_seq, (seq, payload) in enumerate(rows, start=1):
        try:
            event = EVENT_ADAPTER.validate_json(payload)
        except (ValidationError, ValueError) as exc:
            raise SessionStoreError(
                f"Invalid event payload for session {session_id} at seq {seq}"
            ) from exc
        if event.session_id != session_id or event.seq != seq or seq != expected_seq:
            raise SessionStoreError(
                f"Stored event does not match its row for session {session_id} at seq {seq}"
            )
        events.append(event)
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
        elif isinstance(event, ContextEditedEvent):
            messages = _apply_context_edit(messages, event)
    return messages


def _apply_context_edit(messages: list[Message], event: ContextEditedEvent) -> list[Message]:
    if event.action == "cleared":
        cleared_ids = set(event.cleared_tool_call_ids)
        for index, message in enumerate(messages):
            if isinstance(message, ToolResultMessage) and message.tool_call_id in cleared_ids:
                messages[index] = ToolResultMessage(
                    tool_call_id=message.tool_call_id,
                    content=cleared_placeholder(message.tool_call_id, len(message.content)),
                    is_error=message.is_error,
                    truncated=message.truncated,
                )
        return messages
    if (
        event.action == "compacted"
        and event.compacted_start_index is not None
        and event.summary_message is not None
        and 2 <= event.compacted_start_index <= len(messages)
    ):
        return [
            messages[0],
            messages[1],
            UserMessage(content=event.summary_message),
            *messages[event.compacted_start_index :],
        ]
    return messages


def repair_session(db_path: Path, session_id: str) -> list[Event]:
    events = read_events(db_path, session_id)
    if not events:
        raise SessionStoreError(f"No events for session {session_id!r} in {db_path}")

    tool_calls: dict[str, ToolCall] = {}
    finished_ids: set[str] = set()
    for event in events:
        if isinstance(event, ModelResponseEvent):
            for call in event.tool_calls:
                tool_calls[call.id] = call
        elif isinstance(event, ToolFinishedEvent):
            finished_ids.add(event.tool_call_id)

    missing = [call for call in tool_calls.values() if call.id not in finished_ids]
    store = SessionStore(db_path, session_id=session_id)
    for call in missing:
        store.emit(
            ToolFinishedEvent,
            tool_call_id=call.id,
            name=call.name,
            result=INTERRUPTED_RESULT,
            duration_ms=0,
            is_error=True,
            truncated=False,
        )
    return read_events(db_path, session_id)
