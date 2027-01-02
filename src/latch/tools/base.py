from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from latch.sandbox.base import Sandbox


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False
    truncated: bool = False


@dataclass
class SessionToolState:
    read_hashes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolContext:
    session_id: str
    sandbox: Sandbox
    state: SessionToolState
    hide: Callable[[str], str] = str


class Tool(Protocol):
    name: str
    description: str
    input_model: type[BaseModel]
    read_only: bool

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult: ...
