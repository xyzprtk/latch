import json
from typing import Any

import httpx
import pytest

from latch.core.messages import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from latch.models.base import (
    AttemptStarted,
    ContextLengthError,
    Finished,
    ModelRequest,
    ProviderError,
    ReasoningDelta,
    RetryableModelError,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    UsageLimitError,
    UsageReported,
)
from latch.models.openai_chat import OpenAIChatClient, build_request_body

SECRET = "test-secret-key"


def _sse(*chunks: dict[str, Any]) -> str:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return body + "data: [DONE]\n\n"


def _request(session_id: str = "sess-1") -> ModelRequest:
    return ModelRequest(
        model="deepseek-v4.1-flash",
        session_id=session_id,
        max_output_tokens=64,
        temperature=0.0,
        messages=[
            SystemMessage(content="sys"),
            UserMessage(content="hi"),
        ],
        tools=[
            ToolDefinition(
                name="echo",
                description="Repeat a message.",
                parameters={"type": "object", "properties": {"message": {"type": "string"}}},
            )
        ],
    )


async def _collect(stream: Any) -> list[StreamEvent]:
    return [event async for event in stream]


def _client(handler: httpx.MockTransport) -> tuple[OpenAIChatClient, httpx.AsyncClient]:
    async_http = httpx.AsyncClient(transport=handler)
    client = OpenAIChatClient(
        api_key=SECRET,
        base_url="https://provider.test/inference/go/openai/v1",
        usage_url="https://provider.test/inference/go/v1/usage",
        http_client=async_http,
    )
    return client, async_http


def test_build_request_body_converts_all_message_and_tool_types() -> None:
    request = ModelRequest(
        model="m",
        session_id="s",
        max_output_tokens=128,
        messages=[
            SystemMessage(content="sys"),
            UserMessage(content="hi"),
            AssistantMessage(
                content=None,
                reasoning_text="kept in the log, not on the wire",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="echo",
                        arguments={"message": "x"},
                        raw_arguments='{"message": "x"}',
                    )
                ],
            ),
            ToolResultMessage(tool_call_id="c1", content="x", is_error=False),
        ],
        tools=[
            ToolDefinition(
                name="echo",
                description="Repeat.",
                parameters={"type": "object", "properties": {"message": {"type": "string"}}},
            )
        ],
    )
    body = build_request_body(request)
    assert body["model"] == "m"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["max_tokens"] == 128
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1] == {"role": "user", "content": "hi"}
    assistant = body["messages"][2]
    assert "reasoning_content" not in assistant
    assert assistant["tool_calls"][0]["function"] == {
        "name": "echo",
        "arguments": '{"message": "x"}',
    }
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "x"}
    assert body["tools"][0]["function"]["name"] == "echo"


@pytest.mark.asyncio
async def test_streaming_text_reasoning_usage_and_headers() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        sse = _sse(
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 5},
                    "opencode": {"list_cost": 0.000123},
                },
            },
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    client, http = _client(httpx.MockTransport(handler))
    try:
        events = await _collect(client.complete(_request()))
    finally:
        await http.aclose()

    assert captured["url"].endswith("/inference/go/openai/v1/chat/completions")
    assert captured["headers"]["authorization"] == f"Bearer {SECRET}"
    assert captured["headers"]["x-opencode-session"] == "sess-1"
    assert captured["headers"]["user-agent"].startswith("latch/")
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert captured["body"]["max_tokens"] == 64

    assert isinstance(events[0], AttemptStarted)
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["Hel", "lo"]
    assert [event.text for event in events if isinstance(event, ReasoningDelta)] == ["think"]
    usage = [event for event in events if isinstance(event, UsageReported)][0]
    assert usage.usage.input_tokens == 20
    assert usage.usage.output_tokens == 10
    assert usage.usage.cached_tokens == 5
    assert usage.usage.estimated is False
    assert usage.cost_usd == pytest.approx(0.000123)
    finished = [event for event in events if isinstance(event, Finished)][0]
    assert finished.finish_reason == "stop"


@pytest.mark.asyncio
async def test_tool_call_fragments_keep_index_and_pieces() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        sse = _sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c0",
                                    "function": {"name": "add", "arguments": '{"a":'},
                                },
                                {
                                    "index": 1,
                                    "id": "c1",
                                    "function": {"name": "echo", "arguments": '{"message":'},
                                },
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 1, "function": {"arguments": '"hi"}'}},
                                {"index": 0, "function": {"arguments": " 2}"}},
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )
        return httpx.Response(200, text=sse)

    client, http = _client(httpx.MockTransport(handler))
    try:
        events = await _collect(client.complete(_request()))
    finally:
        await http.aclose()

    deltas = [event for event in events if isinstance(event, ToolCallDelta)]
    assert [(d.index, d.id, d.name, d.arguments) for d in deltas] == [
        (0, "c0", "add", '{"a":'),
        (1, "c1", "echo", '{"message":'),
        (1, None, None, '"hi"}'),
        (0, None, None, " 2}"),
    ]


@pytest.mark.asyncio
async def test_stream_without_finish_reason_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        sse = "data: " + json.dumps({"choices": [{"delta": {"content": "hi"}}]}) + "\n\n"
        return httpx.Response(200, text=sse)

    client, http = _client(httpx.MockTransport(handler))
    try:
        with pytest.raises(RetryableModelError):
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()


def _error_client(
    status: int,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    usage_response: dict[str, Any] | None = None,
) -> tuple[OpenAIChatClient, httpx.AsyncClient]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/usage"):
            if usage_response is None:
                return httpx.Response(500)
            return httpx.Response(200, json=usage_response)
        return httpx.Response(
            status, json=body or {"error": {"message": "failed"}}, headers=headers
        )

    return _client(httpx.MockTransport(handler))


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 402, 403])
async def test_non_retryable_http_errors_raise_provider_error(status: int) -> None:
    client, http = _error_client(status, body={"error": {"message": "bad"}})
    try:
        with pytest.raises(ProviderError) as exc_info:
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()
    assert exc_info.value.status_code == status
    assert "bad" in str(exc_info.value)
    assert SECRET not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [500, 502, 503])
async def test_5xx_raises_retryable_error(status: int) -> None:
    client, http = _error_client(status)
    try:
        with pytest.raises(RetryableModelError):
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_429_without_usage_limit_is_retryable_and_honours_retry_after() -> None:
    client, http = _error_client(
        429,
        body={"error": {"message": "rate limited"}},
        headers={"retry-after": "2"},
        usage_response={"usage": {"rolling": {"status": "ok", "percent": 1}}},
    )
    try:
        with pytest.raises(RetryableModelError) as exc_info:
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()
    assert exc_info.value.retry_after == 2.0


@pytest.mark.asyncio
async def test_429_usage_limit_from_body_raises_usage_limit() -> None:
    client, http = _error_client(
        429,
        body={"error": {"message": "OpenCode Go usage limit reached"}},
    )
    try:
        with pytest.raises(UsageLimitError) as exc_info:
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()
    assert SECRET not in str(exc_info.value)


@pytest.mark.asyncio
async def test_429_usage_limit_from_usage_endpoint_raises_usage_limit() -> None:
    client, http = _error_client(
        429,
        body={"error": {"message": "rate limited"}},
        usage_response={"usage": {"rolling": {"status": "rate-limited", "percent": 100}}},
    )
    try:
        with pytest.raises(UsageLimitError):
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_stream_error_event_raises_retryable_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        sse = _sse({"error": {"message": "provider failed"}})
        return httpx.Response(200, text=sse)

    client, http = _client(httpx.MockTransport(handler))
    try:
        with pytest.raises(RetryableModelError):
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_400_context_length_is_classified_for_context_recovery() -> None:
    client, http = _error_client(
        400,
        body={
            "error": {
                "message": "This model's maximum context length is 100000 tokens. "
                "Please reduce the length of the messages."
            }
        },
    )
    try:
        with pytest.raises(ContextLengthError):
            await _collect(client.complete(_request()))
    finally:
        await http.aclose()


def test_build_request_body_sends_reasoning_effort_when_set() -> None:
    request = _request().model_copy(update={"reasoning_effort": "max"})
    body = build_request_body(request)
    assert body["reasoning_effort"] == "max"
    assert "reasoning_effort" not in build_request_body(_request())


def test_invalid_tool_arguments_are_sent_as_empty_object_every_time() -> None:
    bad = ToolCall(
        id="c1",
        name="echo",
        arguments=None,
        raw_arguments='{"message": "unterminated',
    )
    valid = ToolCall(
        id="c2",
        name="echo",
        arguments={"message": "x"},
        raw_arguments='{"message": "x"}',
    )
    array = ToolCall(id="c3", name="echo", arguments=None, raw_arguments="[]")
    request = ModelRequest(
        model="m",
        session_id="s",
        messages=[
            SystemMessage(content="sys"),
            UserMessage(content="hi"),
            AssistantMessage(tool_calls=[bad, valid, array]),
        ],
    )
    first = build_request_body(request)
    second = build_request_body(request)
    assert first == second
    calls = first["messages"][2]["tool_calls"]
    assert [call["function"]["arguments"] for call in calls] == [
        "{}",
        '{"message": "x"}',
        "{}",
    ]
    assert bad.raw_arguments == '{"message": "unterminated'
    assert array.raw_arguments == "[]"


def test_conversation_start_is_unchanged_after_broken_tool_call() -> None:
    bad = ToolCall(
        id="c1",
        name="echo",
        arguments=None,
        raw_arguments='{"message": "unterminated',
    )
    assistant = AssistantMessage(tool_calls=[bad])
    first = build_request_body(
        ModelRequest(
            model="m",
            session_id="s",
            messages=[
                SystemMessage(content="sys"),
                UserMessage(content="hi"),
                assistant,
            ],
        )
    )
    second = build_request_body(
        ModelRequest(
            model="m",
            session_id="s",
            messages=[
                SystemMessage(content="sys"),
                UserMessage(content="hi"),
                assistant,
                ToolResultMessage(
                    tool_call_id="c1",
                    content="Invalid JSON arguments",
                    is_error=True,
                ),
            ],
        )
    )
    first_messages = first["messages"]
    assert second["messages"][: len(first_messages)] == first_messages
    assert first_messages[2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert bad.raw_arguments == '{"message": "unterminated'
