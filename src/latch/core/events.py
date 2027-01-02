from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from latch.core.messages import ToolCall, ToolDefinition

type StopReason = Literal[
    "completed",
    "max_steps",
    "max_cost",
    "max_time",
    "cancelled",
    "doom_loop",
    "context_overflow",
    "model_error",
    "infra_error",
]


class EventBase(BaseModel):
    session_id: str
    seq: int = Field(ge=1)
    timestamp: datetime
    schema_version: Literal[1] = 1


class SessionStartedEvent(EventBase):
    event_type: Literal["session_started"] = "session_started"
    system_prompt: str
    tool_definitions: list[ToolDefinition]
    config: dict[str, Any]
    fingerprint: str


class UserMessageEvent(EventBase):
    event_type: Literal["user_message"] = "user_message"
    text: str
    origin: Literal["human", "harness"] = "human"


class ModelRequestEvent(EventBase):
    event_type: Literal["model_request"] = "model_request"
    model: str
    message_count: int
    estimated_input_tokens: int
    attempt: int


class ModelResponseEvent(EventBase):
    event_type: Literal["model_response"] = "model_response"
    text: str | None
    reasoning_text: str | None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    usage_estimated: bool = False
    cost_usd: float = 0.0
    latency_ms: int = 0


class ToolStartedEvent(EventBase):
    event_type: Literal["tool_started"] = "tool_started"
    tool_call_id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any] | None = None


class ToolFinishedEvent(EventBase):
    event_type: Literal["tool_finished"] = "tool_finished"
    tool_call_id: str
    name: str
    result: str
    duration_ms: int
    is_error: bool = False
    truncated: bool = False


class PermissionDecisionEvent(EventBase):
    event_type: Literal["permission_decision"] = "permission_decision"
    tool_call_id: str
    tool_name: str
    rule: str | None
    outcome: Literal["allow", "deny", "ask"]


class ContextEditedEvent(EventBase):
    event_type: Literal["context_edited"] = "context_edited"
    action: Literal["cleared", "compacted"]
    description: str
    tokens_before: int
    tokens_after: int
    summary: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    usage_estimated: bool = False
    cleared_tool_call_ids: list[str] = Field(default_factory=list)
    compacted_start_index: int | None = None
    summary_message: str | None = None


class ErrorEvent(EventBase):
    event_type: Literal["error"] = "error"
    kind: str
    message: str
    retried: bool = False


class SessionFinishedEvent(EventBase):
    event_type: Literal["session_finished"] = "session_finished"
    stop_reason: StopReason
    steps: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    duration_ms: int
    cost_incomplete: bool = False
    provider_wait_s: float = 0.0


type Event = Annotated[
    SessionStartedEvent
    | UserMessageEvent
    | ModelRequestEvent
    | ModelResponseEvent
    | ToolStartedEvent
    | ToolFinishedEvent
    | PermissionDecisionEvent
    | ContextEditedEvent
    | ErrorEvent
    | SessionFinishedEvent,
    Field(discriminator="event_type"),
]
