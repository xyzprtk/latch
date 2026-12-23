from datetime import UTC, datetime

from pydantic import TypeAdapter, ValidationError

from latch.core.events import Event, SessionFinishedEvent, SessionStartedEvent
from latch.core.messages import ToolDefinition


def _common(seq: int = 1) -> dict[str, object]:
    return {"session_id": "s1", "seq": seq, "timestamp": datetime.now(UTC)}


def test_session_started_event_round_trips() -> None:
    event = SessionStartedEvent(
        **_common(),
        system_prompt="You are Latch.",
        tool_definitions=[
            ToolDefinition(name="echo", description="Repeat.", parameters={"type": "object"})
        ],
        config={"model": "deepseek-v4.1-flash"},
        fingerprint="abc123",
    )
    adapter = TypeAdapter(Event)
    restored = adapter.validate_json(event.model_dump_json())
    assert restored == event
    assert restored.event_type == "session_started"


def test_session_finished_event_round_trips() -> None:
    event = SessionFinishedEvent(
        **_common(2),
        stop_reason="completed",
        steps=1,
        input_tokens=10,
        output_tokens=5,
        cached_tokens=0,
        cost_usd=0.00001,
        duration_ms=25,
    )
    adapter = TypeAdapter(Event)
    restored = adapter.validate_json(event.model_dump_json())
    assert restored == event


def test_unknown_event_type_is_rejected() -> None:
    adapter = TypeAdapter(Event)
    raw = (
        '{"session_id":"s1","seq":1,"timestamp":"2026-01-01T00:00:00Z",'
        '"schema_version":1,"event_type":"unknown"}'
    )
    try:
        adapter.validate_json(raw)
    except ValidationError:
        pass
    else:
        raise AssertionError("unknown event type was accepted")
