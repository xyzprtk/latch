import json

import pytest
from pydantic import BaseModel, TypeAdapter

from latch.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
    validate_tool_args,
)


def test_validate_tool_args_returns_typed_input() -> None:
    class EchoInput(BaseModel):
        message: str

    args = validate_tool_args('{"message": "hi"}', EchoInput)
    assert isinstance(args, EchoInput)
    assert args.message == "hi"


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ('{"message": ', "Invalid JSON"),
        ("[]", "JSON object"),
        ("{}", "Invalid arguments"),
    ],
)
def test_validate_tool_args_reports_bad_input(raw: str, match: str) -> None:
    class EchoInput(BaseModel):
        message: str

    with pytest.raises(ValueError, match=match):
        validate_tool_args(raw, EchoInput)


def test_messages_serialize_and_restore() -> None:
    messages: list[Message] = [
        SystemMessage(content="system"),
        UserMessage(content="user"),
        AssistantMessage(
            content=None,
            reasoning_text="thinking",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="echo",
                    arguments={"message": "hi"},
                    raw_arguments='{"message": "hi"}',
                )
            ],
        ),
        ToolResultMessage(tool_call_id="c1", content="failed", is_error=True, truncated=True),
    ]
    adapter = TypeAdapter(Message)
    restored = [adapter.validate_json(message.model_dump_json()) for message in messages]
    assert restored == messages
    assert json.loads(messages[2].model_dump_json())["tool_calls"][0]["raw_arguments"] == (
        '{"message": "hi"}'
    )


def test_tool_definition_is_json_serializable() -> None:
    definition = ToolDefinition(
        name="echo",
        description="Repeat a message.",
        parameters={"type": "object", "properties": {"message": {"type": "string"}}},
    )
    dumped = definition.model_dump(mode="json")
    assert dumped["name"] == "echo"
    assert json.loads(json.dumps(dumped)) == dumped


def test_validate_tool_args_shortens_quoted_raw_arguments() -> None:
    class EchoInput(BaseModel):
        message: str

    raw = '{"message": "' + "x" * 5000
    with pytest.raises(ValueError) as exc_info:
        validate_tool_args(raw, EchoInput)
    message = str(exc_info.value)
    assert "Invalid JSON" in message
    assert len(message) < 250
    assert "x" * 100 not in message

    with pytest.raises(ValueError) as not_object:
        validate_tool_args("[" + "1," * 5000 + "1]", EchoInput)
    assert "JSON object" in str(not_object.value)
    assert len(str(not_object.value)) < 250
