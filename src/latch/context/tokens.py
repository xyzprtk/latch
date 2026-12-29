import json

from latch.core.messages import (
    AssistantMessage,
    Message,
    ToolDefinition,
    ToolResultMessage,
)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_request_base_tokens(
    messages: list[Message],
    tools: list[ToolDefinition] | None = None,
) -> int:
    tool_list = tools or []
    total = 0
    for message in messages:
        total += 4
        if isinstance(message, AssistantMessage):
            total += estimate_tokens(message.content or "")
            for call in message.tool_calls:
                total += estimate_tokens(call.name) + estimate_tokens(call.raw_arguments)
        elif isinstance(message, ToolResultMessage):
            total += estimate_tokens(message.content)
        else:
            total += estimate_tokens(message.content)
    for tool in tool_list:
        total += 4
        total += estimate_tokens(tool.name)
        total += estimate_tokens(tool.description)
        total += estimate_tokens(json.dumps(tool.parameters, sort_keys=True))
    return total
