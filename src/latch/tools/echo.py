from pydantic import BaseModel

from latch.tools.base import ToolContext, ToolResult


class EchoInput(BaseModel):
    message: str


class EchoTool:
    name = "echo"
    description = "Echo a message back. Use this to confirm that tool calls work."
    input_model: type[BaseModel] = EchoInput
    read_only = True

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        del ctx
        if not isinstance(args, EchoInput):
            raise TypeError("EchoTool requires EchoInput")
        return ToolResult(content=args.message)
