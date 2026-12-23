from pathlib import Path

import pytest

from latch.core.events import (
    ModelResponseEvent,
    SessionFinishedEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    UserMessageEvent,
)
from latch.core.messages import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from latch.core.session import (
    SessionLog,
    SessionLogError,
    read_events,
    rebuild_conversation,
    repair_session,
)


def _start(log: SessionLog) -> None:
    log.emit(
        SessionStartedEvent,
        system_prompt="You are Latch.",
        tool_definitions=[],
        config={"model": "test-model"},
        fingerprint="fp",
    )


def test_append_rebuild_and_continue_sequence(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    log = SessionLog(path, session_id="s1")
    _start(log)
    log.emit(UserMessageEvent, text="Say hello.")
    call = ToolCall(
        id="c1",
        name="echo",
        arguments={"message": "hi"},
        raw_arguments='{"message": "hi"}',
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
        cost_usd=0.0,
        latency_ms=1,
    )
    log.emit(
        ToolFinishedEvent,
        tool_call_id="c1",
        name="echo",
        result="hi",
        duration_ms=1,
        is_error=False,
        truncated=False,
    )
    log.emit(
        SessionFinishedEvent,
        stop_reason="completed",
        steps=1,
        input_tokens=10,
        output_tokens=5,
        cached_tokens=0,
        cost_usd=0.0,
        duration_ms=2,
    )

    events = read_events(path)
    assert [event.seq for event in events] == [1, 2, 3, 4, 5]
    assert all(event.session_id == "s1" for event in events)
    assert all(event.timestamp.tzinfo is not None for event in events)

    messages = rebuild_conversation(events)
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "You are Latch."
    assert isinstance(messages[1], UserMessage)
    assert messages[1].content == "Say hello."
    assert isinstance(messages[2], AssistantMessage)
    assert messages[2].tool_calls == [call]
    assert isinstance(messages[3], ToolResultMessage)
    assert messages[3].tool_call_id == "c1"
    assert messages[3].content == "hi"

    reopened = SessionLog(path, session_id="s1")
    event = reopened.emit(UserMessageEvent, text="continue")
    assert event.seq == 6


def test_repair_adds_missing_tool_results_and_removes_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    log = SessionLog(path, session_id="s1")
    _start(log)
    log.emit(UserMessageEvent, text="Run two tools.")
    calls = [
        ToolCall(id="c1", name="echo", arguments={"message": "a"}, raw_arguments='{"message":"a"}'),
        ToolCall(id="c2", name="echo", arguments={"message": "b"}, raw_arguments='{"message":"b"}'),
    ]
    log.emit(
        ModelResponseEvent,
        text=None,
        reasoning_text=None,
        tool_calls=calls,
        finish_reason="tool_calls",
        input_tokens=20,
        output_tokens=10,
        cached_tokens=0,
        cost_usd=0.0,
        latency_ms=1,
    )
    log.emit(
        ToolFinishedEvent,
        tool_call_id="c1",
        name="echo",
        result="a",
        duration_ms=1,
        is_error=False,
        truncated=False,
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"session_id": "s1", "seq": 5')

    repaired = repair_session(path)
    assert len(repaired) == 5
    last = repaired[-1]
    assert isinstance(last, ToolFinishedEvent)
    assert last.tool_call_id == "c2"
    assert last.is_error is True
    assert "Interrupted" in last.result

    messages = rebuild_conversation(read_events(path))
    tool_messages = [message for message in messages if isinstance(message, ToolResultMessage)]
    assert [message.tool_call_id for message in tool_messages] == ["c1", "c2"]
    assert tool_messages[1].is_error is True

    assert len(repair_session(path)) == 5


def test_corrupt_middle_line_raises(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    log = SessionLog(path, session_id="s1")
    _start(log)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("not json\n")
    log.emit(UserMessageEvent, text="after")

    with pytest.raises(SessionLogError):
        read_events(path)
