import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from latch.core.messages import ToolCall
from latch.models.base import (
    AttemptStarted,
    Finished,
    ModelRequest,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    TokenUsage,
    ToolCallDelta,
    UsageReported,
)


@dataclass
class ScriptedReply:
    text: str | None = None
    reasoning_text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    fragments: list[StreamEvent] | None = None


ScriptItem = ScriptedReply | BaseException


class ScriptedModel:
    def __init__(self, items: list[ScriptItem], *, chunk_size: int = 4) -> None:
        self._items = list(items)
        self._index = 0
        self._chunk_size = chunk_size
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if self._index >= len(self._items):
            raise AssertionError("ScriptedModel ran out of replies")
        item = self._items[self._index]
        self._index += 1
        yield AttemptStarted(attempt=1)
        if isinstance(item, BaseException):
            raise item
        if item.fragments is not None:
            for event in item.fragments:
                yield event
            return
        if item.text:
            for start in range(0, len(item.text), self._chunk_size):
                yield TextDelta(text=item.text[start : start + self._chunk_size])
        if item.reasoning_text:
            for start in range(0, len(item.reasoning_text), self._chunk_size):
                yield ReasoningDelta(text=item.reasoning_text[start : start + self._chunk_size])
        for index, call in enumerate(item.tool_calls):
            yield ToolCallDelta(
                index=index,
                id=call.id,
                name=call.name,
                arguments=call.raw_arguments,
            )
        if item.usage is not None:
            yield UsageReported(usage=item.usage, cost_usd=item.cost_usd)
        yield Finished(finish_reason=item.finish_reason)


def tool_call(
    name: str,
    arguments: dict[str, object],
    *,
    call_id: str = "call_1",
) -> ToolCall:
    return ToolCall(
        id=call_id,
        name=name,
        arguments=arguments,
        raw_arguments=json.dumps(arguments),
    )
