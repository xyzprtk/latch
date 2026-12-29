import pytest

from latch.context.compaction import (
    CLEARED_PREFIX,
    ContextConfig,
    ContextManager,
    build_summary_request,
    cleared_placeholder,
)
from latch.context.tokens import estimate_request_base_tokens, estimate_tokens
from latch.core.events import (
    ContextEditedEvent,
    ModelResponseEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    UserMessageEvent,
)
from latch.core.messages import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from latch.core.session import SessionStore, read_events, rebuild_conversation


def _call(call_id: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        name="read_file",
        arguments={"path": f"{call_id}.txt"},
        raw_arguments=f'{{"path": "{call_id}.txt"}}',
    )


def _conversation(rounds: int, chars: int = 400) -> list[object]:
    messages: list[object] = [
        SystemMessage(content="system prompt"),
        UserMessage(content="fix the failing tests"),
    ]
    for number in range(rounds):
        call_id = f"c{number}"
        messages.append(AssistantMessage(content=None, tool_calls=[_call(call_id)]))
        messages.append(
            ToolResultMessage(tool_call_id=call_id, content=f"{call_id}:" + "x" * chars)
        )
    return messages


def test_token_estimate_counts_messages_tools_and_ignores_reasoning() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("x" * 40) == 10

    messages = [
        SystemMessage(content="sys"),
        UserMessage(content="hello world"),
        AssistantMessage(content="reply " * 10, reasoning_text="hidden " * 500),
        ToolResultMessage(tool_call_id="c1", content="result " * 20),
    ]
    tools = [
        ToolDefinition(
            name="read_file",
            description="Read a file.",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        )
    ]
    without_reasoning = list(messages)
    without_reasoning[2] = AssistantMessage(content="reply " * 10)
    assert estimate_request_base_tokens(messages, tools) == estimate_request_base_tokens(
        without_reasoning, tools
    )
    assert estimate_request_base_tokens(messages, tools) > estimate_request_base_tokens(
        messages[:2], tools
    )
    assert estimate_request_base_tokens(messages, tools) > estimate_request_base_tokens(
        messages, []
    )


def test_clearing_replaces_old_tool_results_with_placeholders() -> None:
    messages = _conversation(3, chars=800)
    manager = ContextManager(
        ContextConfig(
            window_tokens=1000,
            clear_threshold=0.01,
            clear_target=0.001,
            keep_recent_tool_results=1,
        )
    )
    tools = [
        ToolDefinition(name="read_file", description="Read", parameters={"type": "object"})
    ]
    before = manager.estimated_request_tokens(messages, tools, max_output_tokens=128)
    edit = manager.maybe_clear(messages, tools, max_output_tokens=128)
    assert edit is not None
    assert edit.action == "cleared"
    assert edit.cleared_tool_call_ids == ("c0", "c1")
    assert edit.tokens_before == before
    assert edit.tokens_after < edit.tokens_before
    assert isinstance(messages[1], UserMessage)
    assert messages[1].content == "fix the failing tests"
    assert isinstance(messages[2], AssistantMessage)
    assert messages[2].tool_calls[0].id == "c0"
    assert isinstance(messages[3], ToolResultMessage)
    assert messages[3].tool_call_id == "c0"
    assert messages[3].content.startswith(CLEARED_PREFIX)
    assert messages[3].content == cleared_placeholder("c0", len("c0:" + "x" * 800))
    assert isinstance(messages[5], ToolResultMessage)
    assert messages[5].content.startswith(CLEARED_PREFIX)
    assert isinstance(messages[7], ToolResultMessage)
    assert messages[7].content == "c2:" + "x" * 800

    forced_messages = _conversation(3, chars=800)
    forced = manager.maybe_clear(forced_messages, tools, max_output_tokens=128, force=True)
    assert forced is not None
    assert forced.cleared_tool_call_ids == ("c0", "c1", "c2")

    again = manager.maybe_clear(messages, tools, max_output_tokens=128, force=True)
    assert again is not None
    assert again.cleared_tool_call_ids == ("c2",)
    assert manager.maybe_clear(messages, tools, max_output_tokens=128, force=True) is None


def test_clearing_falls_back_to_recent_results_when_over_window() -> None:
    messages = _conversation(1, chars=4000)
    manager = ContextManager(
        ContextConfig(
            window_tokens=1000,
            clear_threshold=0.6,
            clear_target=0.45,
            keep_recent_tool_results=2,
        )
    )
    tools = [
        ToolDefinition(name="read_file", description="Read", parameters={"type": "object"})
    ]
    edit = manager.maybe_clear(messages, tools, max_output_tokens=256)
    assert edit is not None
    assert edit.cleared_tool_call_ids == ("c0",)
    assert edit.tokens_after <= 1000


def test_compaction_keeps_task_recent_turns_and_pair_boundaries() -> None:
    messages = _conversation(4, chars=1000)
    manager = ContextManager(
        ContextConfig(
            window_tokens=1000,
            compact_threshold=0.5,
            keep_recent_messages=3,
        )
    )
    tools: list[ToolDefinition] = []
    split = manager.compaction_split(messages)
    assert split is not None
    start_index, older = split
    assert start_index == 6
    assert older[-1].role == "tool"
    assert older[-1].tool_call_id == older[-2].tool_calls[0].id
    before = manager.estimated_request_tokens(messages, tools, max_output_tokens=128)
    compacted, edit = manager.apply_compaction(
        messages,
        tools,
        start_index=start_index,
        summary="Fixed the failing tests in tests/test_app.py.",
        harness_notes="Files changed by tools: app.py\nTests run: Tests: 1 total, 1 passed",
        max_output_tokens=128,
        input_tokens=500,
        output_tokens=20,
        cached_tokens=100,
        cost_usd=0.0015,
        usage_estimated=False,
    )
    assert edit.action == "compacted"
    assert edit.summary == "Fixed the failing tests in tests/test_app.py."
    assert edit.tokens_before == before
    assert edit.tokens_after < edit.tokens_before
    assert edit.input_tokens == 500
    assert edit.output_tokens == 20
    assert edit.cached_tokens == 100
    assert edit.cost_usd == pytest.approx(0.0015)
    assert edit.compacted_start_index == start_index
    assert isinstance(compacted[0], SystemMessage)
    assert isinstance(compacted[1], UserMessage)
    assert compacted[1].content == "fix the failing tests"
    assert isinstance(compacted[2], UserMessage)
    assert "Fixed the failing tests" in compacted[2].content
    assert "Files changed by tools: app.py" in compacted[2].content
    assert "Tests run:" in compacted[2].content
    assert compacted[3:] == messages[start_index:]
    assert edit.summary_message == compacted[2].content


def test_summary_request_includes_tool_calls_and_outcomes() -> None:
    messages = _conversation(2, chars=10)
    request = build_summary_request(
        model="deepseek-v4.1-flash",
        older_messages=messages[2:],
        session_id="s1",
        max_output_tokens=300,
    )
    assert request.tools == []
    assert request.max_output_tokens == 300
    transcript = request.messages[1].content
    assert 'read_file({"path": "c0.txt"})' in transcript
    assert "c0:" in transcript
    assert "files changed" in request.messages[0].content.lower()
    assert "tests run" in request.messages[0].content.lower()


def test_rebuild_conversation_applies_cleared_and_compacted_edits(tmp_path) -> None:  # type: ignore[no-untyped-def]
    log = SessionStore(tmp_path / "session.db", session_id="s1")
    log.emit(
        SessionStartedEvent,
        system_prompt="sys",
        tool_definitions=[],
        config={},
        fingerprint="fp",
    )
    log.emit(UserMessageEvent, text="fix the tests", origin="human")
    log.emit(
        ModelResponseEvent,
        text=None,
        reasoning_text=None,
        tool_calls=[_call("c0")],
        finish_reason="tool_calls",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.001,
    )
    log.emit(
        ToolFinishedEvent,
        tool_call_id="c0",
        name="read_file",
        result="x" * 500,
        duration_ms=1,
    )
    log.emit(
        ContextEditedEvent,
        action="cleared",
        description="cleared",
        tokens_before=200,
        tokens_after=20,
        cleared_tool_call_ids=["c0"],
    )
    cleared = rebuild_conversation(read_events(log.db_path, log.session_id))
    assert isinstance(cleared[3], ToolResultMessage)
    assert cleared[3].content == cleared_placeholder("c0", 500)

    log.emit(
        ContextEditedEvent,
        action="compacted",
        description="compacted",
        tokens_before=120,
        tokens_after=40,
        summary="short summary",
        compacted_start_index=4,
        summary_message="[Conversation summary of earlier work]\nshort summary",
    )
    log.emit(
        ModelResponseEvent,
        text="done",
        reasoning_text=None,
        tool_calls=[],
        finish_reason="stop",
        input_tokens=10,
        output_tokens=2,
        cost_usd=0.001,
    )
    rebuilt = rebuild_conversation(read_events(log.db_path, log.session_id))
    assert [message.role for message in rebuilt] == ["system", "user", "user", "assistant"]
    assert isinstance(rebuilt[1], UserMessage)
    assert rebuilt[1].content == "fix the tests"
    assert isinstance(rebuilt[2], UserMessage)
    assert rebuilt[2].content == "[Conversation summary of earlier work]\nshort summary"
    assert isinstance(rebuilt[3], AssistantMessage)
    assert rebuilt[3].content == "done"


def test_calibration_tracks_real_usage_with_safety_margin() -> None:
    manager = ContextManager(ContextConfig(safety_factor=1.1))
    messages = _conversation(1, chars=200)
    base = manager.base_input_tokens(messages, [])
    assert manager.estimated_input_tokens(messages, []) == int(base * 1.1)
    manager.update_calibration(estimated_base_input=base, actual_input_tokens=base * 2)
    assert manager.calibration == pytest.approx(2.2)
    assert manager.estimated_input_tokens(messages, []) == int(base * 2.2)
    assert manager.estimated_request_tokens(messages, [], 256) == int(base * 2.2) + 256
    manager.update_calibration(estimated_base_input=base, actual_input_tokens=base // 2)
    assert manager.calibration == pytest.approx(1.1)
    manager.update_calibration(estimated_base_input=0, actual_input_tokens=100)
    assert manager.calibration == pytest.approx(1.1)


def test_context_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        ContextConfig(window_tokens=0)
    with pytest.raises(ValueError):
        ContextConfig(clear_threshold=0.0)
    with pytest.raises(ValueError):
        ContextConfig(clear_target=1.5)
    with pytest.raises(ValueError):
        ContextConfig(compact_threshold=0.0)
    with pytest.raises(ValueError):
        ContextConfig(keep_recent_messages=0)
    with pytest.raises(ValueError):
        ContextConfig(keep_recent_tool_results=-1)
    with pytest.raises(ValueError):
        ContextConfig(safety_factor=0.9)


def test_compaction_skips_older_messages_below_minimum_size() -> None:
    messages = _conversation(2, chars=10)
    config = ContextConfig(
        window_tokens=100,
        compact_threshold=0.1,
        keep_recent_messages=2,
        min_compact_older_tokens=500,
    )
    manager = ContextManager(config)
    assert manager.should_compact(messages, [], max_output_tokens=None) is False
    relaxed = ContextManager(
        ContextConfig(
            window_tokens=100,
            compact_threshold=0.1,
            keep_recent_messages=2,
            min_compact_older_tokens=0,
        )
    )
    assert relaxed.should_compact(messages, [], max_output_tokens=None) is True
