from collections.abc import Iterable

from pydantic import BaseModel

from latch.core.messages import ToolDefinition, validate_tool_args
from latch.tools.base import Tool


class ToolCallError(Exception):
    pass


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters=tool.input_model.model_json_schema(),
            )
            for tool in self._tools.values()
        ]

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def validate(self, name: str, raw_arguments: str) -> tuple[Tool, BaseModel]:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            raise ToolCallError(f"Unknown tool {name!r}. Available tools: {available}.")
        try:
            args = validate_tool_args(raw_arguments, tool.input_model)
        except ValueError as exc:
            raise ToolCallError(f"Tool {name!r}: {exc}") from exc
        return tool, args
