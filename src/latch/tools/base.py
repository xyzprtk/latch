from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class ToolContext:
    session_id: str


class Tool(Protocol):
    name: str
    description: str
    input_model: type[BaseModel]
    read_only: bool

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult: ...
