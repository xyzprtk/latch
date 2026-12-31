import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError

RAW_ARGUMENTS_QUOTE_LIMIT = 80


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] | None = None
    raw_arguments: str = "{}"


class SystemMessage(BaseModel):
    role: Literal["system"] = "system"
    content: str


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    reasoning_text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolResultMessage(BaseModel):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    content: str
    is_error: bool = False
    truncated: bool = False


type Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolResultMessage,
    Field(discriminator="role"),
]


def _quoted_arguments(raw_arguments: str) -> str:
    return repr(raw_arguments[:RAW_ARGUMENTS_QUOTE_LIMIT])


def validate_tool_args[TModel: BaseModel](
    raw_arguments: str, input_model: type[TModel]
) -> TModel:
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON arguments: {exc.msg}. "
            f"Raw arguments: {_quoted_arguments(raw_arguments)}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            "Tool arguments must be a JSON object. "
            f"Raw arguments: {_quoted_arguments(raw_arguments)}"
        )
    try:
        return input_model.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Invalid arguments: {exc}") from exc
