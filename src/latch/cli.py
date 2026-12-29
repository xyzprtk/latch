import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console

from latch.config import (
    DEFAULT_BASE_URL,
    DEFAULT_CONTEXT_WINDOW_TOKENS,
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
from latch.context.compaction import ContextConfig
from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import SessionFinishedEvent, SessionStartedEvent
from latch.core.limits import Limits
from latch.core.loop import RunResult, run_loop
from latch.core.session import SessionStore, SessionStoreError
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
    session_paths,
)
from latch.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from latch.tools.registry import ToolRegistry
from latch.tools.search import GrepTool, ListFilesTool
from latch.tools.shell import BashTool
from latch.tools.testing import CoverageReportTool, RunTestsTool
from latch_bench.fingerprint import FingerprintError
from latch_bench.report import render_markdown
from latch_bench.runner import (
    Configuration,
    EvalPaused,
    EvalRunner,
    RunnerConfig,
    TrialRecord,
    load_records,
)
from latch_bench.task import TaskError, load_tasks
from latch_bench.validate import validate_tasks

app = typer.Typer(add_completion=False, no_args_is_help=True)
eval_app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Latch command line."""


app.add_typer(eval_app, name="eval")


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

    snapshot = settings.snapshot()
    snapshot["source_dir"] = str(source_dir)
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
            config_snapshot=snapshot,
            max_output_tokens=settings.max_output_tokens,
            temperature=settings.temperature,
            on_text=on_text,
            context_config=ContextConfig(
                window_tokens=settings.context_window_tokens,
                clear_enabled=settings.clearing_enabled,
                compact_enabled=settings.compaction_enabled,
            ),
            doom_loop_enabled=settings.doom_loop_enabled,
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
    context_window: Annotated[
        int,
        typer.Option("--context-window", min=1, help="Context window budget in tokens."),
    ] = DEFAULT_CONTEXT_WINDOW_TOKENS,
    clearing: Annotated[
        bool, typer.Option("--clearing/--no-clearing", help="Clear old tool results.")
    ] = True,
    compaction: Annotated[
        bool,
        typer.Option("--compaction/--no-compaction", help="Summarize old history."),
    ] = True,
    doom_loop: Annotated[
        bool,
        typer.Option("--doom-loop/--no-doom-loop", help="Detect repeated failing calls."),
    ] = True,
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
        context_window_tokens=context_window,
        clearing_enabled=clearing,
        compaction_enabled=compaction,
        doom_loop_enabled=doom_loop,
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


async def _resume_task(
    store: SessionStore,
    started: SessionStartedEvent,
    state_dir: Path,
    api_key: str,
    console: Console,
) -> TaskOutcome:
    config = dict(started.config)
    paths = session_paths(state_dir, store.session_id)
    if not paths.workspace.is_dir():
        raise WorkspaceError(f"Session workspace is missing: {paths.workspace}")
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    model = str(config.get("model", DEFAULT_MODEL))
    image = str(config.get("sandbox_image", DEFAULT_SANDBOX_IMAGE))
    runtime = str(config.get("sandbox_runtime", DEFAULT_SANDBOX_RUNTIME))
    max_output_tokens = int(
        config.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS) or DEFAULT_MAX_OUTPUT_TOKENS
    )
    raw_temperature = config.get("temperature")
    temperature = (
        float(raw_temperature)
        if isinstance(raw_temperature, (int, float))
        else None
    )
    sandbox = ContainerSandbox(
        workspace=paths.workspace,
        artifacts_dir=paths.artifacts,
        image=image,
        runtime=runtime,
    )
    await sandbox.start()
    client = OpenAIChatClient(
        api_key=api_key,
        base_url=DEFAULT_BASE_URL,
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
            user_task="",
            model=model,
            client=client,
            tools=_registry(),
            sandbox=sandbox,
            artifacts_dir=paths.artifacts,
            permissions=PermissionPolicy.headless(),
            system_prompt=started.system_prompt,
            limits=Limits(
                max_steps=int(config.get("max_steps", DEFAULT_MAX_STEPS)),
                max_cost_usd=float(config.get("max_cost_usd", DEFAULT_MAX_COST_USD)),
                max_time_s=float(config.get("max_time_s", DEFAULT_MAX_TIME_S)),
            ),
            config_snapshot=config,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            on_text=on_text,
            resume=True,
            context_config=ContextConfig(
                window_tokens=int(
                    config.get("context_window_tokens", DEFAULT_CONTEXT_WINDOW_TOKENS)
                ),
                clear_enabled=bool(config.get("clearing_enabled", True)),
                compact_enabled=bool(config.get("compaction_enabled", True)),
            ),
            doom_loop_enabled=bool(config.get("doom_loop_enabled", True)),
        )
    finally:
        await client.aclose()
        await sandbox.close()
    if streamed:
        console.print()
    source_raw = config.get("source_dir")
    if isinstance(source_raw, str) and Path(source_raw).is_dir():
        patch, changed = diff_workspace(paths, Path(source_raw))
    else:
        patch, changed = "", []
    return TaskOutcome(result=result, paths=paths, patch=patch, changed=changed)


@app.command()
def resume(
    session_id: Annotated[str, typer.Argument(help="Session id to resume.")],
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
    apply_changes: Annotated[
        bool,
        typer.Option("--apply", help="Apply the session's changes back to the source."),
    ] = False,
) -> None:
    state = (state_dir or default_state_dir()).resolve()
    try:
        store = SessionStore(state / "latch.db", session_id=session_id)
        events = store.events()
    except (SessionStoreError, OSError) as exc:
        typer.echo(f"Could not open session: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not events:
        typer.echo(f"No session found with id {session_id!r}", err=True)
        raise typer.Exit(code=1)
    started = next(
        (event for event in events if isinstance(event, SessionStartedEvent)),
        None,
    )
    if started is None:
        typer.echo("Session log has no session_started event.", err=True)
        raise typer.Exit(code=1)
    finished = [event for event in events if isinstance(event, SessionFinishedEvent)]
    if finished and finished[-1].stop_reason == "completed":
        typer.echo("Session already completed.", err=True)
        raise typer.Exit(code=1)
    try:
        api_key = read_api_key()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    console = Console(stderr=False)
    try:
        outcome = asyncio.run(_resume_task(store, started, state, api_key, console))
    except UsageLimitError as exc:
        typer.echo(f"OpenCode Go usage limit reached: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except (WorkspaceError, SandboxError, ModelError) as exc:
        typer.echo(f"Latch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _display_outcome(console, outcome)
    if apply_changes:
        source_raw = started.config.get("source_dir")
        if not isinstance(source_raw, str):
            typer.echo("Session has no recorded source directory to apply to.", err=True)
            raise typer.Exit(code=1)
        try:
            applied = apply_workspace(outcome.paths, Path(source_raw))
        except WorkspaceError as exc:
            typer.echo(f"Could not apply changes: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        console.print(f"Applied {len(applied)} changed paths to {source_raw}")
    if outcome.result.stop_reason != "completed":
        typer.echo(f"Run stopped: {outcome.result.stop_reason}", err=True)
        raise typer.Exit(code=1)


def _print_record(record: TrialRecord) -> None:
    if record.status == "infra_error":
        outcome = "INFRA_ERROR"
    elif record.passed:
        outcome = "PASS"
    else:
        outcome = f"FAIL ({record.failure_category})"
    typer.echo(
        f"[{record.configuration}] {record.task_id} trial {record.trial}: {outcome} "
        f"stop={record.stop_reason} cost=${record.cost_usd:.6f}"
    )


@eval_app.command("run")
def eval_run(
    tasks_filter: Annotated[
        str | None,
        typer.Option("--tasks", help="Comma separated task ids to run."),
    ] = None,
    split: Annotated[
        str,
        typer.Option("--split", help="dev, heldout, or all."),
    ] = "dev",
    trials: Annotated[int, typer.Option("--trials", min=1)] = 5,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 2,
    configuration: Annotated[
        str,
        typer.Option("--config", help="full, minimal, or noop."),
    ] = "full",
    model: Annotated[str, typer.Option("--model", "-m")] = DEFAULT_MODEL,
    results: Annotated[
        Path, typer.Option("--results", help="Trial records JSON Lines file.")
    ] = Path("results/trials.jsonl"),
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where local databases and sessions live."),
    ] = None,
    runtime: Annotated[str, typer.Option("--runtime")] = DEFAULT_SANDBOX_RUNTIME,
    max_output_tokens: Annotated[
        int, typer.Option("--max-output-tokens", min=1)
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
    label: Annotated[
        str | None,
        typer.Option("--label", help="Name for this configuration in reports."),
    ] = None,
    clearing: Annotated[
        bool, typer.Option("--clearing/--no-clearing", help="Clear old tool results.")
    ] = True,
    compaction: Annotated[
        bool,
        typer.Option("--compaction/--no-compaction", help="Summarize old history."),
    ] = True,
    doom_loop: Annotated[
        bool,
        typer.Option("--doom-loop/--no-doom-loop", help="Detect repeated failing calls."),
    ] = True,
    cache_hygiene: Annotated[
        bool,
        typer.Option(
            "--cache-hygiene/--no-cache-hygiene",
            help="Keep a stable session id for prompt caching.",
        ),
    ] = True,
    tasks_dir: Annotated[
        Path, typer.Option("--tasks-dir", help="Directory containing benchmark tasks.")
    ] = Path("bench/tasks"),
) -> None:
    if configuration not in ("full", "minimal", "noop"):
        typer.echo("--config must be full, minimal, or noop", err=True)
        raise typer.Exit(code=2)
    if split not in ("dev", "heldout", "all"):
        typer.echo("--split must be dev, heldout, or all", err=True)
        raise typer.Exit(code=2)
    try:
        tasks = load_tasks(tasks_dir)
    except TaskError as exc:
        typer.echo(f"Task error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if tasks_filter:
        wanted = {item.strip() for item in tasks_filter.split(",") if item.strip()}
        tasks = [task for task in tasks if task.id in wanted]
        if not tasks:
            typer.echo("No matching tasks.", err=True)
            raise typer.Exit(code=1)
    if split != "all":
        tasks = [task for task in tasks if task.split == split]
    if not tasks:
        typer.echo("No tasks selected for this split.", err=True)
        raise typer.Exit(code=1)
    api_key: str | None = None
    if configuration != "noop":
        try:
            api_key = read_api_key()
        except ConfigError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
    runner = EvalRunner(
        tasks,
        RunnerConfig(
            configuration=cast(Configuration, configuration),
            model=model,
            trials=trials,
            concurrency=concurrency,
            runtime=runtime,
            max_output_tokens=max_output_tokens,
            label=label,
            clearing_enabled=clearing,
            compaction_enabled=compaction,
            doom_loop_enabled=doom_loop,
            cache_hygiene=cache_hygiene,
        ),
        results_path=results,
        state_dir=state_dir or default_state_dir(),
        api_key=api_key,
        on_record=_print_record,
    )
    try:
        written = asyncio.run(runner.run())
    except EvalPaused as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=0) from exc
    except (FingerprintError, WorkspaceError, SandboxError, ModelError) as exc:
        typer.echo(f"Eval error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Wrote {len(written)} new trial record(s) to {results}")
    if not written:
        typer.echo("No new trials: all matching trials already have a complete record.")


@eval_app.command("report")
def eval_report(
    results: Annotated[
        Path, typer.Option("--results", help="Trial records JSON Lines file.")
    ] = Path("results/trials.jsonl"),
    configuration: Annotated[
        str | None,
        typer.Option("--config", help="Limit the report to one configuration."),
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write markdown to this path.")
    ] = None,
) -> None:
    try:
        records = load_records(results)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if not records:
        typer.echo(f"No trial records found in {results}", err=True)
        raise typer.Exit(code=1)
    markdown = render_markdown(
        records,
        configurations=[configuration] if configuration else None,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
        typer.echo(f"Report written to {output}")
    typer.echo(markdown)


@eval_app.command("validate")
def eval_validate(
    tasks_dir: Annotated[
        Path, typer.Option("--tasks-dir", help="Directory containing benchmark tasks.")
    ] = Path("bench/tasks"),
    tasks_filter: Annotated[
        str | None,
        typer.Option("--tasks", help="Comma separated task ids to validate."),
    ] = None,
    runtime: Annotated[str, typer.Option("--runtime")] = DEFAULT_SANDBOX_RUNTIME,
    reference_runs: Annotated[int, typer.Option("--reference-runs", min=1)] = 2,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 2,
) -> None:
    try:
        tasks = load_tasks(tasks_dir)
    except TaskError as exc:
        typer.echo(f"Task error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if tasks_filter:
        wanted = {item.strip() for item in tasks_filter.split(",") if item.strip()}
        tasks = [task for task in tasks if task.id in wanted]
    if not tasks:
        typer.echo("No tasks to validate.", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Validating {len(tasks)} task(s)...")
    try:
        results = asyncio.run(
            validate_tasks(
                tasks,
                runtime=runtime,
                reference_runs=reference_runs,
                concurrency=concurrency,
            )
        )
    except (FingerprintError, WorkspaceError, SandboxError) as exc:
        typer.echo(f"Validation error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    failed = 0
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        typer.echo(f"{status} {result.task_id}")
        if not result.passed:
            failed += 1
            for check in result.checks:
                if not check.passed:
                    typer.echo(f"  {check.name}: {check.detail}")
    typer.echo(f"Validated {len(results)} task(s): {len(results) - failed} passed, {failed} failed")
    if failed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
