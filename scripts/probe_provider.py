"""Probe OpenCode Go to settle the provider questions in architecture.md section 9.

Run with `OPENCODE_API_KEY` in the environment. The key is only sent in request
headers and is never printed.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx

from latch.config import read_api_key
from latch.models.sse import SSEParser

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MODELS_URL = "https://opencode.ai/inference/go/v1/models"
USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
MODELS = ("deepseek-v4.1-flash", "glm-5.3-flash")
USER_AGENT = "latch-probe/0.1"


async def _parse_sse(text: str) -> list[dict[str, Any]]:
    async def lines() -> AsyncIterator[str]:
        for line in text.splitlines():
            yield line

    parser = SSEParser()
    chunks: list[dict[str, Any]] = []
    async for event in _iter_events(lines(), parser):
        if event == "[DONE]":
            break
        chunks.append(json.loads(event))
    return chunks


async def _iter_events(
    lines: AsyncIterator[str], parser: SSEParser
) -> AsyncIterator[str]:
    async for line in lines:
        event = parser.feed_line(line)
        if event is not None:
            yield event.data
    final = parser.flush()
    if final is not None:
        yield final.data


def _read_reply(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    text = ""
    reasoning = ""
    tool_calls: dict[int, dict[str, str | None]] = {}
    usage: dict[str, Any] | None = None
    finish: str | None = None
    for chunk in chunks:
        raw_usage = chunk.get("usage")
        if isinstance(raw_usage, dict):
            usage = raw_usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                text += delta["content"]
            if isinstance(delta.get("reasoning_content"), str):
                reasoning += delta["reasoning_content"]
            for tool_delta in delta.get("tool_calls") or []:
                index = int(tool_delta.get("index") or 0)
                call = tool_calls.setdefault(
                    index, {"id": None, "name": "", "arguments": ""}
                )
                if tool_delta.get("id"):
                    call["id"] = tool_delta["id"]
                function = tool_delta.get("function") or {}
                if isinstance(function.get("name"), str):
                    call["name"] = (call["name"] or "") + function["name"]
                if isinstance(function.get("arguments"), str):
                    call["arguments"] = (call["arguments"] or "") + function["arguments"]
            if isinstance(choice.get("finish_reason"), str):
                finish = choice["finish_reason"]
    return {
        "text": text,
        "reasoning": reasoning,
        "tool_calls": [tool_calls[index] for index in sorted(tool_calls)],
        "usage": usage,
        "finish_reason": finish,
    }


async def _chat(
    http: httpx.AsyncClient,
    headers: dict[str, str],
    body: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    async with http.stream(
        "POST",
        f"{BASE_URL}/chat/completions",
        headers=headers,
        json=body,
    ) as response:
        text = (await response.aread()).decode("utf-8", errors="replace")
        if response.status_code != 200:
            return response.status_code, {"error": text[:1000]}
        chunks = await _parse_sse(text)
        return response.status_code, _read_reply(chunks)


def _headers(api_key: str, session_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "x-opencode-session": session_id,
    }


def _tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    }


async def _probe_model(
    http: httpx.AsyncClient,
    api_key: str,
    model: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    session_id = f"latch-probe-{model}"
    headers = _headers(api_key, session_id)

    status, plain = await _chat(
        http,
        headers,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    usage = plain.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    opencode = usage.get("opencode") or {}

    tools = [_tool_definition()]
    first_status, first = await _chat(
        http,
        headers,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Call the add tool with a=2 and b=3. Do not answer directly.",
                }
            ],
            "tools": tools,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    tool_round_trips: dict[str, Any] = {}
    if first_status == 200 and first["tool_calls"]:
        call = first["tool_calls"][0]
        assistant: dict[str, Any] = {
            "role": "assistant",
            "content": first["text"] or None,
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
            ],
        }
        tool_message = {"role": "tool", "tool_call_id": call["id"], "content": "5"}
        for include_reasoning in (False, True):
            message = dict(assistant)
            if include_reasoning and first["reasoning"]:
                message["reasoning_content"] = first["reasoning"]
            follow_status, follow = await _chat(
                http,
                headers,
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Call the add tool with a=2 and b=3. "
                                "Do not answer directly."
                            ),
                        },
                        message,
                        tool_message,
                    ],
                    "tools": tools,
                    "max_tokens": 64,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            tool_round_trips[f"include_reasoning_{include_reasoning}"] = {
                "status": follow_status,
                "finish_reason": follow.get("finish_reason"),
            }

    return {
        "plain_request_status": status,
        "answer": plain.get("text"),
        "reasoning_present": bool(plain.get("reasoning")),
        "reasoning_chars": len(plain.get("reasoning") or ""),
        "finish_reason": plain.get("finish_reason"),
        "tool_call_status": first_status,
        "tool_call_finish_reason": first.get("finish_reason"),
        "tool_call_shape": first["tool_calls"][:1],
        "tool_round_trips": tool_round_trips,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "reasoning_tokens": (
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            ),
            "cost": usage.get("cost"),
            "list_cost": opencode.get("list_cost"),
            "allowance": opencode.get("allowance"),
        },
        "max_tokens_finish_check_ok": plain.get("finish_reason") is not None,
        "metadata": {
            "context_limit": (metadata.get("limit") or {}).get("context"),
            "output_limit": (metadata.get("limit") or {}).get("output"),
            "prices": (metadata.get("cost") or {}).get("text"),
            "price_multipliers": (metadata.get("cost") or {}).get("multipliers"),
            "go": metadata.get("go"),
            "api": {
                "chat_completions_base_url": (
                    (metadata.get("api") or {}).get("chat-completions") or {}
                ).get("base_url"),
                "reasoning_field": (
                    (
                        (metadata.get("api") or {}).get("chat-completions") or {}
                    ).get("compatibility")
                    or {}
                ).get("reasoning_field"),
            },
        },
    }


async def _probe_concurrency(
    http: httpx.AsyncClient, api_key: str, model: str, count: int
) -> list[int]:
    async def one(index: int) -> int:
        status, _ = await _chat(
            http,
            _headers(api_key, f"latch-probe-concurrency-{index}"),
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with the word ok."}],
                "max_tokens": 8,
                "stream": False,
            },
        )
        return status

    return list(await asyncio.gather(*(one(index) for index in range(count))))


async def main() -> None:
    api_key = read_api_key()
    async with httpx.AsyncClient(timeout=60.0) as http:
        models_response = await http.get(
            MODELS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            },
        )
        models_response.raise_for_status()
        catalog = {
            item["id"]: item
            for item in models_response.json().get("data", [])
            if item.get("id") in MODELS
        }
        report: dict[str, Any] = {
            "checked_at": datetime.now(UTC).isoformat(),
            "base_url": BASE_URL,
            "models_endpoint": MODELS_URL,
            "models": {},
            "usage_endpoint": {},
            "concurrency_4_statuses": [],
        }
        for model in MODELS:
            metadata = catalog.get(model)
            if metadata is None:
                report["models"][model] = {"error": "not found in model list"}
                continue
            report["models"][model] = await _probe_model(
                http, api_key, model, metadata
            )
        usage_response = await http.get(
            USAGE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            },
        )
        report["usage_endpoint"] = {
            "status_code": usage_response.status_code,
            "body": usage_response.json()
            if usage_response.status_code == 200
            else usage_response.text[:500],
            "note": (
                "Meter status 'rate-limited' is the documented limit signal; "
                "inference 429 maps through this endpoint."
            ),
        }
        report["concurrency_4_statuses"] = await _probe_concurrency(
            http, api_key, "deepseek-v4.1-flash", 4
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
