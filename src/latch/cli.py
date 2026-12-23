import asyncio
import uuid
from dataclasses import dataclass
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
    DEFAULT_SANDBOX_IMAGE,
    DEFAULT_SANDBOX_RUNTIME,
    DEFAULT_USAGE_URL,
    ConfigError,
    Settings,
    default_state_dir,
    read_api_key,
)
from latch.context.prompt import SYSTEM_PROMPT
from latch.core.limits import Limits
from latch.core.loop import RunResult, run_loop
from latch.core.session import SessionStore
from latch.models.base import ModelError, UsageLimitError
from latch.models.openai_chat import OpenAIChatClient
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.base import SandboxError
from latch.sandbox.container import ContainerSandbox
from latch.sandbox.workspace import (
    SessionPaths,
    WorkspaceError,
    apply_workspace,
    create_session_workspace,
    diff_workspace,
)
from latch.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from latch.tools.registry import ToolRegistry
from latch.tools.search import GrepTool, ListFilesTool
from latch.tools.shell import BashTool
from latch.tools.testing import CoverageReportTool, RunTestsTool

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Latch command line."""


@dataclass(frozen=True)
class TaskOutcome:
    result: RunResult
    paths: SessionPaths
    patch: str
    changed: list[str]


def _registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ReadFileTool(),
            WriteFileTool(),
            EditFileTool(),
            ListFilesTool(),
            GrepTool(),
            BashTool(),
            RunTestsTool(),
            CoverageReportTool(),
        ]
    )


def _display_outcome(console: Console, outcome: TaskOutcome) -> None:
    result = outcome.result
    console.print(
        f"\nSession: {result.session_id}\nDatabase: {result.database_path}",
        soft_wrap=True,
    )
    console.print(f"Workspace: {outcome.paths.workspace}", soft_wrap=True)
    console.print(f"Patch: {outcome.paths.patch}", soft_wrap=True)
    if outcome.changed:
        console.print(f"Changed files: {', '.join(outcome.changed)}", soft_wrap=True)
        if len(outcome.patch) <= 12000:
            console.print(outcome.patch, markup=False, soft_wrap=True)
        else:
            console.print(
                outcome.patch[:12000]
                + f"\n... [patch shortened; full diff at {outcome.paths.patch}]",
                markup=False,
                soft_wrap=True,
            )
    else:
        console.print("No file changes.")
    console.print(
        f"Stop: {result.stop_reason} | Steps: {result.steps} | "
        f"Tokens: {result.input_tokens} in / {result.output_tokens} out | "
        f"Cost: ${result.cost_usd:.6f}",
        soft_wrap=True,
    )


async def _run_task(
    task: str,
    settings: Settings,
    api_key: str,
    *,
    source_dir: Path,
    state_dir: Path,
    console: Console,
) -> TaskOutcome:
    session_id = uuid.uuid4().hex
    paths = create_session_workspace(source_dir, state_dir, session_id)
    sandbox = ContainerSandbox(
        workspace=paths.workspace,
        artifacts_dir=paths.artifacts,
        image=settings.sandbox_image,
        runtime=settings.sandbox_runtime,
    )
    await sandbox.start()
    store = SessionStore(state_dir / "latch.db", session_id=session_id)
    client = OpenAIChatClient(
        api_key=api_key,
        base_url=settings.base_url,
        usage_url=DEFAULT_USAGE_URL,
        timeout_s=60.0,
    )
    streamed = False

    def on_text(delta: str) -> None:
        nonlocal streamed
        streamed = True
        console.print(delta, end="", markup=False, highlight=False)

    try:
        result = await run_loop(
            log=store,
            user_task=task,
            model=settings.model,
            client=client,
            tools=_registry(),
            sandbox=sandbox,
            artifacts_dir=paths.artifacts,
            permissions=PermissionPolicy.headless(),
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
        await sandbox.close()
    if streamed:
        console.print()
    patch, changed = diff_workspace(paths, source_dir)
    return TaskOutcome(result=result, paths=paths, patch=patch, changed=changed)


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="What you want Latch to do.")],
    path: Annotated[
        Path | None,
        typer.Option("--path", "-C", help="Repository directory to copy into the session."),
    ] = None,
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
    apply_changes: Annotated[
        bool,
        typer.Option("--apply", help="Apply the session's changes back to the path."),
    ] = False,
    model: Annotated[str, typer.Option("--model", "-m", help="Model id.")] = DEFAULT_MODEL,
    image: Annotated[
        str, typer.Option("--image", help="Sandbox container image.")
    ] = DEFAULT_SANDBOX_IMAGE,
    runtime: Annotated[
        str,
        typer.Option("--runtime", help="Container runtime (docker or podman)."),
    ] = DEFAULT_SANDBOX_RUNTIME,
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

    source = (path or Path.cwd()).resolve()
    state = (state_dir or default_state_dir()).resolve()
    settings = Settings(
        model=model,
        base_url=DEFAULT_BASE_URL,
        max_steps=max_steps,
        max_cost_usd=max_cost,
        max_time_s=max_time,
        max_output_tokens=max_output_tokens,
        sandbox_image=image,
        sandbox_runtime=runtime,
    )
    console = Console(stderr=False)
    try:
        outcome = asyncio.run(
            _run_task(
                task,
                settings,
                api_key,
                source_dir=source,
                state_dir=state,
                console=console,
            )
        )
    except UsageLimitError as exc:
        typer.echo(f"OpenCode Go usage limit reached: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except (WorkspaceError, SandboxError, ModelError) as exc:
        typer.echo(f"Latch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _display_outcome(console, outcome)
    if apply_changes:
        try:
            applied = apply_workspace(outcome.paths, source)
        except WorkspaceError as exc:
            typer.echo(f"Could not apply changes: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        console.print(f"Applied {len(applied)} changed paths to {source}")
    if outcome.result.stop_reason != "completed":
        typer.echo(f"Run stopped: {outcome.result.stop_reason}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
