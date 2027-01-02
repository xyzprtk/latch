from collections.abc import AsyncIterator
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field

from latch.core.messages import Message, ToolDefinition


class ModelRequest(BaseModel):
    model: str
    messages: list[Message]
    tools: list[ToolDefinition] = Field(default_factory=list)
    max_output_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    session_id: str = ""


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    estimated: bool = False


class AttemptStarted(BaseModel):
    type: Literal["attempt_started"] = "attempt_started"
    attempt: int


class AttemptFailed(BaseModel):
    type: Literal["attempt_failed"] = "attempt_failed"
    kind: str
    message: str
    retried: bool = True
    delay_s: float = 0.0


class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    text: str


class ReasoningDelta(BaseModel):
    type: Literal["reasoning_delta"] = "reasoning_delta"
    text: str


class ToolCallDelta(BaseModel):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


class UsageReported(BaseModel):
    type: Literal["usage_reported"] = "usage_reported"
    usage: TokenUsage
    cost_usd: float | None = None


class Finished(BaseModel):
    type: Literal["finished"] = "finished"
    finish_reason: str


type StreamEvent = Annotated[
    AttemptStarted
    | AttemptFailed
    | TextDelta
    | ReasoningDelta
    | ToolCallDelta
    | UsageReported
    | Finished,
    Field(discriminator="type"),
]


class ModelError(Exception):
    pass


class RetryableModelError(ModelError):
    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ProviderError(ModelError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ContextLengthError(ProviderError):
    pass


class UsageLimitError(ModelError):
    pass


class ModelClient(Protocol):
    def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]: ...


__all__ = [
    "AttemptFailed",
    "AttemptStarted",
    "ContextLengthError",
    "Finished",
    "ModelClient",
    "ModelError",
    "ModelRequest",
    "ProviderError",
    "ReasoningDelta",
    "RetryableModelError",
    "StreamEvent",
    "TextDelta",
    "TokenUsage",
    "ToolCallDelta",
    "UsageLimitError",
    "UsageReported",
]
