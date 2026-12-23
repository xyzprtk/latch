from pathlib import Path

import pytest
from pydantic import BaseModel

from latch.sandbox.local import LocalSandbox
from latch.tools.base import SessionToolState, ToolContext, ToolResult
from latch.tools.echo import EchoInput, EchoTool
from latch.tools.registry import ToolCallError, ToolRegistry


class FailingTool:
    name = "fail"
    description = "Always raise."
    input_model = EchoInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        del args, ctx
        raise RuntimeError("boom")


def test_registry_definitions_and_validation() -> None:
    registry = ToolRegistry([EchoTool()])
    definitions = registry.definitions()
    assert [definition.name for definition in definitions] == ["echo"]
    assert definitions[0].parameters["required"] == ["message"]
    tool, args = registry.validate("echo", '{"message": "hi"}')
    assert tool.name == "echo"
    assert isinstance(args, EchoInput)


def test_unknown_tool_lists_available_tools() -> None:
    registry = ToolRegistry([EchoTool()])
    with pytest.raises(ToolCallError, match="Available tools: echo"):
        registry.validate("missing", "{}")


@pytest.mark.parametrize("raw", ['{"message": ', "{}"])
def test_invalid_arguments_raise_tool_call_error(raw: str) -> None:
    registry = ToolRegistry([EchoTool()])
    with pytest.raises(ToolCallError):
        registry.validate("echo", raw)


async def test_echo_returns_message(tmp_path: Path) -> None:
    ctx = ToolContext(
        session_id="s",
        sandbox=LocalSandbox(tmp_path),
        state=SessionToolState(),
    )
    result = await EchoTool().run(EchoInput(message="hi"), ctx)
    assert result.content == "hi"
    assert result.is_error is False


async def test_failing_tool_can_be_registered(tmp_path: Path) -> None:
    registry = ToolRegistry([FailingTool()])
    tool, args = registry.validate("fail", '{"message": "x"}')
    ctx = ToolContext(
        session_id="s",
        sandbox=LocalSandbox(tmp_path),
        state=SessionToolState(),
    )
    with pytest.raises(RuntimeError, match="boom"):
        await tool.run(args, ctx)
