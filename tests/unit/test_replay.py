import json
from pathlib import Path

import pytest

from latch.core.messages import SystemMessage, ToolDefinition, UserMessage
from latch.models.base import (
    AttemptStarted,
    Finished,
    ModelRequest,
    TextDelta,
    TokenUsage,
    UsageReported,
)
from latch.models.replay import (
    RecordingModelClient,
    ReplayError,
    ReplayModelClient,
)
from latch.models.scripted import ScriptedModel, ScriptedReply


def _request(session_id: str = "s1") -> ModelRequest:
    return ModelRequest(
        model="deepseek-v4.1-flash",
        messages=[SystemMessage(content="sys"), UserMessage(content="hello")],
        tools=[ToolDefinition(name="echo", description="echo", parameters={"type": "object"})],
        max_output_tokens=128,
        temperature=None,
        session_id=session_id,
    )


async def test_recording_and_replaying_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "recording.jsonl"
    inner = ScriptedModel(
        [
            ScriptedReply(
                text="hello",
                usage=TokenUsage(input_tokens=5, output_tokens=2),
                cost_usd=0.001,
            )
        ]
    )
    recorder = RecordingModelClient(inner, path)
    recorded_events = [event async for event in recorder.complete(_request("s1"))]
    assert recorded_events
    assert path.read_text(encoding="utf-8").strip()

    replay = ReplayModelClient(path)
    replayed = [event async for event in replay.complete(_request("different-session"))]
    assert [event.type for event in replayed] == [event.type for event in recorded_events]
    assert (
        "".join(event.text for event in replayed if isinstance(event, TextDelta))
        == "hello"
    )
    assert any(isinstance(event, Finished) for event in replayed)
    assert any(isinstance(event, UsageReported) for event in replayed)
    assert any(isinstance(event, AttemptStarted) for event in replayed)

    with pytest.raises(ReplayError):
        [event async for event in replay.complete(_request())]


async def test_unknown_request_and_missing_recording_raise(tmp_path: Path) -> None:
    with pytest.raises(ReplayError):
        ReplayModelClient(tmp_path / "missing.jsonl")
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    client = ReplayModelClient(path)
    with pytest.raises(ReplayError, match="No recorded reply"):
        [event async for event in client.complete(_request())]


async def test_invalid_recording_line_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"request": {}, "events": []}) + "\n", encoding="utf-8")
    with pytest.raises(ReplayError):
        ReplayModelClient(path)
