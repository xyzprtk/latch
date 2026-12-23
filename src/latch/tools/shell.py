from pydantic import BaseModel, Field

from latch.tools.base import ToolContext, ToolResult


class BashInput(BaseModel):
    command: str = Field(min_length=1)
    timeout_s: float = Field(default=30.0, gt=0.0, le=120.0)


class BashTool:
    name = "bash"
    description = (
        "Run a shell command in the sandbox. Stdin is closed and the network is off. "
        "The command runs under a timeout that kills its process group. "
        "Use run_tests and coverage_report for structured test results."
    )
    input_model: type[BaseModel] = BashInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, BashInput):
            raise TypeError("BashTool requires BashInput")
        result = await ctx.sandbox.exec(args.command, timeout_s=args.timeout_s)
        parts = [f"exit_code: {result.exit_code}"]
        if result.timed_out:
            parts.append(f"timed_out: true (limit {args.timeout_s}s)")
        if result.exit_code == 137 and not result.timed_out:
            parts.append(
                "note: process was killed with SIGKILL (exit 137); "
                "it may have hit a memory or resource limit."
            )
        if result.stdout:
            parts.append("stdout:\n" + result.stdout)
        if result.stderr:
            parts.append("stderr:\n" + result.stderr)
        if not result.stdout and not result.stderr:
            parts.append("(no output)")
        return ToolResult(content="\n".join(parts), is_error=result.timed_out)
