import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from latch import __version__
from latch.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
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
    TokenUsage,
    ToolCallDelta,
    UsageLimitError,
    UsageReported,
)
from latch.models.retry import parse_retry_after
from latch.models.sse import iter_sse_events
from latch.secrets import HIDDEN

DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
USER_AGENT = f"latch/{__version__}"


def build_request_body(request: ModelRequest) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": request.model,
        "messages": [_message_to_wire(message) for message in request.messages],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if request.tools:
        body["tools"] = [_tool_to_wire(tool) for tool in request.tools]
    if request.max_output_tokens is not None:
        body["max_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.reasoning_effort is not None:
        body["reasoning_effort"] = request.reasoning_effort
    return body


def _tool_to_wire(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _wire_arguments(raw_arguments: str) -> str:
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return "{}"
    return raw_arguments if isinstance(parsed, dict) else "{}"


def _message_to_wire(message: Message) -> dict[str, Any]:
    if isinstance(message, (SystemMessage, UserMessage)):
        return {"role": message.role, "content": message.content}
    if isinstance(message, AssistantMessage):
        wire: dict[str, Any] = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            wire["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": _wire_arguments(call.raw_arguments),
                    },
                }
                for call in message.tool_calls
            ]
        return wire
    if isinstance(message, ToolResultMessage):
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    raise TypeError(f"Unsupported message type: {type(message).__name__}")


def _extract_error(body: str) -> str:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return body[:1000]
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return message[:1000]
        if isinstance(error, str) and error:
            return error[:1000]
    return body[:1000]


def _parse_usage(raw: dict[str, Any]) -> tuple[TokenUsage, float | None]:
    prompt_details = raw.get("prompt_tokens_details") or {}
    opencode = raw.get("opencode") or {}
    opencode_tokens = opencode.get("tokens") or {}
    input_tokens = int(raw.get("prompt_tokens") or 0)
    output_tokens = int(raw.get("completion_tokens") or 0)
    cached_tokens = int(
        prompt_details.get("cached_tokens") or opencode_tokens.get("cache_read") or 0
    )
    usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )
    list_cost = opencode.get("list_cost")
    if isinstance(list_cost, (int, float)):
        cost_usd: float | None = float(list_cost)
    elif isinstance(raw.get("cost"), (int, float)):
        cost_usd = float(raw["cost"])
    else:
        cost_usd = None
    return usage, cost_usd


class OpenAIChatClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        usage_url: str = DEFAULT_USAGE_URL,
        timeout_s: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._usage_url = usage_url
        self._timeout_s = timeout_s
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        yield AttemptStarted(attempt=1)
        headers = self._auth_headers()
        if request.session_id:
            headers["x-opencode-session"] = request.session_id
        body = build_request_body(request)
        url = f"{self._base_url}/chat/completions"
        finish_reason: str | None = None
        try:
            async with self._http.stream(
                "POST",
                url,
                headers=headers,
                json=body,
                timeout=self._timeout_s,
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    await self._raise_for_response(response)
                async for sse in iter_sse_events(response.aiter_lines()):
                    if sse.data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(sse.data)
                    except json.JSONDecodeError as exc:
                        raise RetryableModelError(
                            "Provider sent invalid JSON in the stream"
                        ) from exc
                    if not isinstance(chunk, dict):
                        raise RetryableModelError("Provider sent a non-object stream chunk")
                    error = chunk.get("error")
                    if error:
                        raise self._stream_error(error)
                    usage_raw = chunk.get("usage")
                    if isinstance(usage_raw, dict):
                        usage, cost_usd = _parse_usage(usage_raw)
                        yield UsageReported(usage=usage, cost_usd=cost_usd)
                    for choice in chunk.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta") or {}
                        if isinstance(delta, dict):
                            content = delta.get("content")
                            if isinstance(content, str) and content:
                                yield TextDelta(text=content)
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            if isinstance(reasoning, str) and reasoning:
                                yield ReasoningDelta(text=reasoning)
                            for tool_delta in delta.get("tool_calls") or []:
                                if not isinstance(tool_delta, dict):
                                    continue
                                function = tool_delta.get("function") or {}
                                yield ToolCallDelta(
                                    index=int(tool_delta.get("index") or 0),
                                    id=tool_delta.get("id"),
                                    name=function.get("name"),
                                    arguments=function.get("arguments"),
                                )
                        reason = choice.get("finish_reason")
                        if isinstance(reason, str):
                            finish_reason = reason
        except httpx.HTTPError as exc:
            raise RetryableModelError(
                f"Provider request failed: {type(exc).__name__}: {exc}"
            ) from exc
        if finish_reason is None:
            raise RetryableModelError("Provider stream ended without a finish reason")
        yield Finished(finish_reason=finish_reason)

    def _hide_key(self, text: str) -> str:
        return text.replace(self._api_key, HIDDEN) if self._api_key else text

    def _stream_error(self, error: object) -> Exception:
        message = str(error.get("message") or error) if isinstance(error, dict) else str(error)
        message = self._hide_key(message)
        if _looks_like_usage_limit(message):
            return UsageLimitError(f"Provider usage limit: {message}")
        return RetryableModelError(f"Provider stream error: {message}")

    async def _raise_for_response(self, response: httpx.Response) -> None:
        status = response.status_code
        message = self._hide_key(_extract_error(response.text))
        if status == 400 and _looks_like_context_length(message):
            raise ContextLengthError(f"Provider context limit: {message}")
        if status == 429:
            if _looks_like_usage_limit(message) or await self._usage_is_rate_limited():
                raise UsageLimitError(f"OpenCode Go usage limit reached: {message}")
            raise RetryableModelError(
                f"Provider rate limit (HTTP 429): {message}",
                retry_after=parse_retry_after(response.headers.get("retry-after")),
            )
        if status >= 500 or status == 408:
            raise RetryableModelError(f"Provider error (HTTP {status}): {message}")
        raise ProviderError(
            f"Provider rejected request (HTTP {status}): {message}",
            status_code=status,
        )

    async def _usage_is_rate_limited(self) -> bool:
        if not self._usage_url:
            return False
        try:
            response = await self._http.get(
                self._usage_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "User-Agent": USER_AGENT,
                },
                timeout=10.0,
            )
            if response.status_code != 200:
                return False
            meters = response.json().get("usage", {})
        except (httpx.HTTPError, ValueError):
            return False
        if not isinstance(meters, dict):
            return False
        return any(
            isinstance(meter, dict) and meter.get("status") == "rate-limited"
            for meter in meters.values()
        )


def _looks_like_usage_limit(message: str) -> bool:
    lowered = message.lower()
    return any(
        phrase in lowered
        for phrase in ("usage limit", "allowance", "subscription", "limit reached")
    )


def _looks_like_context_length(message: str) -> bool:
    lowered = message.lower()
    return any(
        phrase in lowered
        for phrase in (
            "context length",
            "context_length_exceeded",
            "maximum context",
            "too many tokens",
            "reduce the length",
            "prompt is too long",
            "context window",
        )
    )
