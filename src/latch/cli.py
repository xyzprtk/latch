import asyncio
import uuid
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from latch.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_TIME_S,
    DEFAULT_MODEL,
    DEFAULT_USAGE_URL,
    ConfigError,
    Settings,
    read_api_key,
)
from latch.context.prompt import SYSTEM_PROMPT
from latch.core.limits import Limits
from latch.core.loop import RunResult, run_loop
from latch.core.session import SessionStore
from latch.models.base import ModelError, UsageLimitError
from latch.models.openai_chat import OpenAIChatClient
from latch.tools.echo import EchoTool
from latch.tools.registry import ToolRegistry

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Latch command line."""


def _database_path(directory: Path | None = None) -> tuple[str, Path]:
    session_id = uuid.uuid4().hex
    root = directory or Path.cwd()
    return session_id, root / ".latch" / "latch.db"


def _display_result(console: Console, result: RunResult) -> None:
    console.print(
        f"\nSession: {result.session_id}\nDatabase: {result.database_path}",
        soft_wrap=True,
    )
    console.print(
        f"Stop: {result.stop_reason} | Steps: {result.steps} | "
        f"Tokens: {result.input_tokens} in / {result.output_tokens} out | "
        f"Cost: ${result.cost_usd:.6f}",
        soft_wrap=True,
    )


async def _run_task(task: str, settings: Settings, api_key: str) -> RunResult:
    session_id, path = _database_path()
    log = SessionStore(path, session_id=session_id)
    client = OpenAIChatClient(
        api_key=api_key,
        base_url=settings.base_url,
        usage_url=DEFAULT_USAGE_URL,
        timeout_s=60.0,
    )
    console = Console(stderr=False)
    streamed = False

    def on_text(delta: str) -> None:
        nonlocal streamed
        streamed = True
        console.print(delta, end="", markup=False, highlight=False)

    try:
        result = await run_loop(
            log=log,
            user_task=task,
            model=settings.model,
            client=client,
            tools=ToolRegistry([EchoTool()]),
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(
                max_steps=settings.max_steps,
                max_cost_usd=settings.max_cost_usd,
                max_time_s=settings.max_time_s,
            ),
            config_snapshot=settings.snapshot(),
            max_output_tokens=settings.max_output_tokens,
            temperature=settings.temperature,
            on_text=on_text,
        )
    finally:
        await client.aclose()
    if streamed:
        console.print()
    _display_result(console, result)
    return result


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="What you want Latch to do.")],
    model: Annotated[str, typer.Option("--model", "-m", help="Model id.")] = DEFAULT_MODEL,
    max_steps: Annotated[
        int, typer.Option("--max-steps", min=1, help="Maximum model steps.")
    ] = DEFAULT_MAX_STEPS,
    max_cost: Annotated[
        float, typer.Option("--max-cost", min=0.0, help="Maximum cost in USD.")
    ] = DEFAULT_MAX_COST_USD,
    max_time: Annotated[
        float, typer.Option("--max-time", min=0.1, help="Maximum wall time in seconds.")
    ] = DEFAULT_MAX_TIME_S,
    max_output_tokens: Annotated[
        int,
        typer.Option("--max-output-tokens", min=1, help="Maximum output tokens per reply."),
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
) -> None:
    try:
        api_key = read_api_key()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    settings = Settings(
        model=model,
        base_url=DEFAULT_BASE_URL,
        max_steps=max_steps,
        max_cost_usd=max_cost,
        max_time_s=max_time,
        max_output_tokens=max_output_tokens,
    )
    try:
        result = asyncio.run(_run_task(task, settings, api_key))
    except UsageLimitError as exc:
        typer.echo(f"OpenCode Go usage limit reached: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ModelError as exc:
        typer.echo(f"Model error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if result.stop_reason != "completed":
        typer.echo(f"Run stopped: {result.stop_reason}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
