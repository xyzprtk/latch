import asyncio
import json
import sqlite3
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console

from latch.apply import describe_blocked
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
    ConfigError,
    Settings,
    check_base_url,
    default_state_dir,
    load_settings,
    read_api_key,
    usage_url_for,
)
from latch.consent import consent_for, describe_consent, load_consents, save_consent
from latch.context.compaction import ContextConfig
from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import Event, SessionFinishedEvent, SessionStartedEvent
from latch.core.limits import Limits
from latch.core.loop import run_loop
from latch.core.session import SessionStore, SessionStoreError, hide_in_event, read_events
from latch.interactive import (
    PERMISSIONS_FILE,
    TaskOutcome,
    default_registry,
    interactive_policy,
    run_turn,
)
from latch.models.base import ModelError
from latch.models.openai_chat import OpenAIChatClient
from latch.models.retry import RetryingModelClient
from latch.permissions.policy import (
    PermissionPolicy,
    PromptAnswer,
    always_allow_rule,
)
from latch.permissions.store import (
    PermissionStoreError,
    load_rules,
)
from latch.sandbox.admission import WorkspaceError, check_folders, display_name
from latch.sandbox.base import SandboxError
from latch.sandbox.container import ContainerSandbox
from latch.sandbox.workspace import (
    SessionPaths,
    accept_applied_changes,
    apply_workspace,
    describe_left_out,
    diff_workspace,
    session_paths,
)
from latch.sessions import (
    delete_session,
    describe_removed,
    remove_old_sessions,
    session_redactor,
    start_session,
    user_sessions,
)
from latch.telemetry.timeline import render_timeline
from latch.telemetry.tracing import export_trace_in_background
from latch_bench.fingerprint import FingerprintError
from latch_bench.quality import QualityError, make_quality_mutants, score_file
from latch_bench.regrade import RegradeError, regrade_file
from latch_bench.report import render_html, render_markdown
from latch_bench.runner import (
    Configuration,
    EvalPaused,
    EvalRunner,
    HarnessName,
    RunnerConfig,
    TrialRecord,
    load_records,
)
from latch_bench.task import FAMILIES, TaskError, load_tasks
from latch_bench.validate import validate_tasks


def _agree_to_send(
    subject: Path, state_dir: Path, base_url: str, *, current_url: str | None = None
) -> None:
    """Ask before anything is sent, unless the user agreed to the same thing before."""
    consent = consent_for(subject, base_url)
    changed = current_url is not None and current_url.rstrip("/") != base_url.rstrip("/")
    if not changed and consent in load_consents(state_dir):
        return
    typer.echo(f"Latch needs your agreement for {display_name(str(subject))}")
    typer.echo(describe_consent(consent, state_dir))
    if changed:
        typer.echo(f"Your settings now use {current_url}, but this session keeps its own address.")
    try:
        agreed = typer.confirm("Send this to the provider?", default=False)
    except typer.Abort:
        agreed = False
    if not agreed:
        typer.echo(f"Cancelled: {subject} was not confirmed. Nothing was sent.", err=True)
        raise typer.Exit(code=1)
    save_consent(consent, state_dir)


def _check_folders(source: Path, state_dir: Path) -> None:
    try:
        check_folders(source, state_dir)
    except WorkspaceError as exc:
        typer.echo(f"Latch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _remove_old_sessions(state_dir: Path, *, keep: str | None = None) -> None:
    removed = remove_old_sessions(state_dir, keep=keep)
    if removed:
        typer.echo(describe_removed(removed))


def _settings_from_options(
    base: Settings,
    *,
    model: str | None,
    image: str | None,
    runtime: str | None,
    max_steps: int | None,
    max_cost: float | None,
    max_time: float | None,
    max_output_tokens: int | None,
    context_window: int | None,
    reasoning_effort: str | None,
    clearing: bool | None,
    compaction: bool | None,
    doom_loop: bool | None,
) -> Settings:
    return replace(
        base,
        model=model if model is not None else base.model,
        sandbox_image=image if image is not None else base.sandbox_image,
        sandbox_runtime=runtime if runtime is not None else base.sandbox_runtime,
        max_steps=max_steps if max_steps is not None else base.max_steps,
        max_cost_usd=max_cost if max_cost is not None else base.max_cost_usd,
        max_time_s=max_time if max_time is not None else base.max_time_s,
        max_output_tokens=(
            max_output_tokens
            if max_output_tokens is not None
            else base.max_output_tokens
        ),
        context_window_tokens=(
            context_window
            if context_window is not None
            else base.context_window_tokens
        ),
        reasoning_effort=(
            reasoning_effort
            if reasoning_effort is not None
            else base.reasoning_effort
        ),
        clearing_enabled=clearing if clearing is not None else base.clearing_enabled,
        compaction_enabled=(
            compaction if compaction is not None else base.compaction_enabled
        ),
        doom_loop_enabled=(
            doom_loop if doom_loop is not None else base.doom_loop_enabled
        ),
    )


def _read_hidden_events(state_dir: Path, session_id: str) -> list[Event]:
    """Read a session's events. Older logs may hold secrets, so hide them here as well."""
    events = read_events(state_dir / "latch.db", session_id)
    started = events[0] if events else None
    source = started.config.get("source_dir") if isinstance(started, SessionStartedEvent) else None
    redactor = session_redactor(
        session_paths(state_dir, session_id), Path(source) if isinstance(source, str) else None
    )
    return [hide_in_event(event, redactor) for event in events]


def _export_session_trace(state_dir: Path, session_id: str) -> None:
    try:
        events = _read_hidden_events(state_dir, session_id)
    except SessionStoreError:
        return
    if events:
        export_trace_in_background(events)


app = typer.Typer(add_completion=False)
eval_app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback(invoke_without_command=True)
def _main(ctx: typer.Context) -> None:
    """Latch command line. Run without a command to open the terminal app."""
    if ctx.invoked_subcommand is not None:
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        typer.echo(ctx.get_help(), err=True)
        raise typer.Exit(code=2)
    _open_terminal_app()


def _open_terminal_app() -> None:
    from latch_tui.app import LatchApp

    state = default_state_dir().resolve()
    try:
        settings = load_settings()
        saved_rules = load_rules(state / PERMISSIONS_FILE)
    except (ConfigError, PermissionStoreError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    LatchApp(
        source=Path.cwd().resolve(),
        state_dir=state,
        settings=settings,
        saved_rules=saved_rules,
        make_sandbox=_make_sandbox,
        make_client=_make_client,
    ).run()


def _make_sandbox(paths: SessionPaths, settings: Settings) -> ContainerSandbox:
    return ContainerSandbox(
        workspace=paths.workspace,
        artifacts_dir=paths.artifacts,
        image=settings.sandbox_image,
        runtime=settings.sandbox_runtime,
    )


def _make_client(settings: Settings) -> OpenAIChatClient:
    return OpenAIChatClient(
        api_key=read_api_key(),
        base_url=settings.base_url,
        usage_url=usage_url_for(settings.base_url),
        timeout_s=60.0,
    )


app.add_typer(eval_app, name="eval")


def _print_left_out(console: Console, paths: SessionPaths) -> None:
    left_out = describe_left_out(paths)
    if left_out is not None:
        console.print(left_out, markup=False, highlight=False, soft_wrap=True)


def _print_blocked(console: Console, outcome: TaskOutcome, source: Path) -> None:
    console.print(
        describe_blocked(
            outcome.apply_decision(), source, outcome.paths, outcome.patch, outcome.by_hand
        ),
        markup=False,
        highlight=False,
        soft_wrap=True,
    )


def _exit_on_usage_limit(outcome: TaskOutcome) -> None:
    if outcome.result.usage_limit is not None:
        typer.echo(outcome.result.usage_limit, err=True)
        raise typer.Exit(code=1)


def _apply_if_allowed(console: Console, outcome: TaskOutcome, source: Path) -> bool:
    if not outcome.apply_decision().allowed:
        return False
    try:
        applied = apply_workspace(outcome.paths, source)
    except WorkspaceError as exc:
        typer.echo(f"Could not apply changes: {exc}", err=True)
        return False
    console.print(f"Applied {len(applied)} changed paths to {source}")
    return True


def _display_outcome(console: Console, outcome: TaskOutcome, source: Path | None) -> None:
    result = outcome.result
    console.print(
        f"\nSession: {result.session_id}\nDatabase: {result.database_path}",
        soft_wrap=True,
    )
    console.print(f"Workspace: {outcome.paths.workspace}", soft_wrap=True)
    if source is None:
        console.print("The original folder is missing, so changes cannot be listed.")
    elif outcome.changed:
        console.print(f"Patch: {outcome.paths.patch}", soft_wrap=True)
        names = ", ".join(display_name(name) for name in outcome.changed)
        console.print(f"Changed files: {names}", markup=False, soft_wrap=True)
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
    if source is not None and outcome.changed and not outcome.apply_decision().allowed:
        _print_blocked(console, outcome, source)


async def _run_task(
    task: str,
    settings: Settings,
    api_key: str,
    *,
    source_dir: Path,
    state_dir: Path,
    console: Console,
    include: list[str],
) -> TaskOutcome:
    session_id = uuid.uuid4().hex
    paths = start_session(source_dir, state_dir, session_id, include)
    _print_left_out(console, paths)
    sandbox = ContainerSandbox(
        workspace=paths.workspace,
        artifacts_dir=paths.artifacts,
        image=settings.sandbox_image,
        runtime=settings.sandbox_runtime,
    )
    await sandbox.start()
    store = SessionStore(
        state_dir / "latch.db", session_id, session_redactor(paths, source_dir)
    )
    client = OpenAIChatClient(
        api_key=api_key,
        base_url=settings.base_url,
        usage_url=usage_url_for(settings.base_url),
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
            client=RetryingModelClient(client),
            tools=default_registry(),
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
            reasoning_effort=settings.reasoning_effort,
            on_text=on_text,
            context_config=ContextConfig(
                window_tokens=settings.context_window_tokens,
                clear_enabled=settings.clearing_enabled,
                compact_enabled=settings.compaction_enabled,
            ),
            doom_loop_enabled=settings.doom_loop_enabled,
            raise_usage_limit=False,
        )
    finally:
        await client.aclose()
        await sandbox.close()
    if streamed:
        console.print()
    patch, changed, by_hand = diff_workspace(paths, source_dir)
    return TaskOutcome(result, paths, patch, changed, by_hand)


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="What you want Latch to do.")],
    path: Annotated[
        Path | None,
        typer.Option("--path", "-C", help="Repository directory to copy into the session."),
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option(
            "--include",
            help="Also copy this file or folder when Git ignores it. Repeatable. "
            "Files that may hold secrets are never copied.",
        ),
    ] = None,
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
    apply_changes: Annotated[
        bool,
        typer.Option(
            "--apply",
            help="Apply changes to the path once they are verified. "
            "Verification is not available yet, so they stay in a patch.",
        ),
    ] = False,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Model id.")] = None,
    image: Annotated[
        str | None, typer.Option("--image", help="Sandbox container image.")
    ] = None,
    runtime: Annotated[
        str | None,
        typer.Option("--runtime", help="Container runtime (docker or podman)."),
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="Maximum model steps.")
    ] = None,
    max_cost: Annotated[
        float | None, typer.Option("--max-cost", min=0.0, help="Maximum cost in USD.")
    ] = None,
    max_time: Annotated[
        float | None, typer.Option("--max-time", min=0.1, help="Maximum wall time in seconds.")
    ] = None,
    max_output_tokens: Annotated[
        int | None,
        typer.Option("--max-output-tokens", min=1, help="Maximum output tokens per reply."),
    ] = None,
    context_window: Annotated[
        int | None,
        typer.Option("--context-window", min=1, help="Context window budget in tokens."),
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        typer.Option("--reasoning-effort", help="Model reasoning effort level."),
    ] = None,
    clearing: Annotated[
        bool | None, typer.Option("--clearing/--no-clearing", help="Clear old tool results.")
    ] = None,
    compaction: Annotated[
        bool | None,
        typer.Option("--compaction/--no-compaction", help="Summarize old history."),
    ] = None,
    doom_loop: Annotated[
        bool | None,
        typer.Option("--doom-loop/--no-doom-loop", help="Detect repeated failing calls."),
    ] = None,
) -> None:
    try:
        api_key = read_api_key()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    source = (path or Path.cwd()).resolve()
    state = (state_dir or default_state_dir()).resolve()
    try:
        base = load_settings()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    settings = _settings_from_options(
        base,
        model=model,
        image=image,
        runtime=runtime,
        max_steps=max_steps,
        max_cost=max_cost,
        max_time=max_time,
        max_output_tokens=max_output_tokens,
        context_window=context_window,
        reasoning_effort=reasoning_effort,
        clearing=clearing,
        compaction=compaction,
        doom_loop=doom_loop,
    )
    _check_folders(source, state)
    _agree_to_send(source, state, settings.base_url)
    _remove_old_sessions(state)
    console = Console(stderr=False, emoji=False)
    try:
        outcome = asyncio.run(
            _run_task(
                task,
                settings,
                api_key,
                source_dir=source,
                state_dir=state,
                console=console,
                include=include or [],
            )
        )
    except KeyboardInterrupt as exc:
        typer.echo("Run cancelled.", err=True)
        raise typer.Exit(code=130) from exc
    except (WorkspaceError, SandboxError, ModelError) as exc:
        typer.echo(f"Latch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _export_session_trace(state, outcome.result.session_id)
    _display_outcome(console, outcome, source)
    if outcome.result.stop_reason == "cancelled":
        typer.echo("Run cancelled.", err=True)
        raise typer.Exit(code=130)
    _exit_on_usage_limit(outcome)
    if outcome.result.stop_reason != "completed":
        typer.echo(f"Run stopped: {outcome.result.stop_reason}", err=True)
        raise typer.Exit(code=1)
    if apply_changes and outcome.changed and not _apply_if_allowed(console, outcome, source):
        raise typer.Exit(code=1)


async def _resume_task(
    store: SessionStore,
    started: SessionStartedEvent,
    base_url: str,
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
    source_raw = config.get("source_dir")
    if isinstance(source_raw, str):
        accept_applied_changes(paths, Path(source_raw))
    raw_effort = config.get("reasoning_effort")
    reasoning_effort = raw_effort if isinstance(raw_effort, str) and raw_effort else None
    sandbox = ContainerSandbox(
        workspace=paths.workspace,
        artifacts_dir=paths.artifacts,
        image=image,
        runtime=runtime,
    )
    await sandbox.start()
    client = OpenAIChatClient(
        api_key=api_key,
        base_url=base_url,
        usage_url=usage_url_for(base_url),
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
            client=RetryingModelClient(client),
            tools=default_registry(),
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
            reasoning_effort=reasoning_effort,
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
            raise_usage_limit=False,
        )
    finally:
        await client.aclose()
        await sandbox.close()
    if streamed:
        console.print()
    if isinstance(source_raw, str) and Path(source_raw).is_dir():
        patch, changed, by_hand = diff_workspace(paths, Path(source_raw))
    else:
        patch, changed, by_hand = "", [], []
    return TaskOutcome(result, paths, patch, changed, by_hand)


@app.command()
def resume(
    session_id: Annotated[str, typer.Argument(help="Session id to resume.")],
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
    apply_changes: Annotated[
        bool,
        typer.Option(
            "--apply",
            help="Apply changes to the source once they are verified. "
            "Verification is not available yet, so they stay in a patch.",
        ),
    ] = False,
) -> None:
    state = (state_dir or default_state_dir()).resolve()
    try:
        events = read_events(state / "latch.db", session_id)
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
    source_raw = started.config.get("source_dir")
    recorded = Path(source_raw) if isinstance(source_raw, str) else None
    paths = session_paths(state, session_id)
    try:
        api_key = read_api_key()
        base_url = check_base_url(str(started.config.get("base_url", DEFAULT_BASE_URL)))
        current_url = load_settings().base_url
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if recorded is not None and recorded.is_dir():
        _check_folders(recorded, state)
    _agree_to_send(recorded or paths.workspace, state, base_url, current_url=current_url)
    _remove_old_sessions(state, keep=session_id)
    store = SessionStore(state / "latch.db", session_id, session_redactor(paths, recorded))
    console = Console(stderr=False, emoji=False)
    try:
        outcome = asyncio.run(_resume_task(store, started, base_url, state, api_key, console))
    except KeyboardInterrupt as exc:
        typer.echo("Run cancelled.", err=True)
        raise typer.Exit(code=130) from exc
    except (WorkspaceError, SandboxError, ModelError) as exc:
        typer.echo(f"Latch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _export_session_trace(state, session_id)
    source = recorded if recorded is not None and recorded.is_dir() else None
    _display_outcome(console, outcome, source)
    _exit_on_usage_limit(outcome)
    if outcome.result.stop_reason != "completed":
        typer.echo(f"Run stopped: {outcome.result.stop_reason}", err=True)
        raise typer.Exit(code=1)
    if apply_changes:
        if source is None:
            typer.echo("The session's original folder is missing or was not recorded.", err=True)
            raise typer.Exit(code=1)
        if outcome.changed and not _apply_if_allowed(console, outcome, source):
            raise typer.Exit(code=1)


@app.command()
def trace(
    session_id: Annotated[str, typer.Argument(help="Session id to print.")],
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
) -> None:
    state = (state_dir or default_state_dir()).resolve()
    try:
        events = _read_hidden_events(state, session_id)
    except (SessionStoreError, OSError) as exc:
        typer.echo(f"Could not read session: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not events:
        typer.echo(f"No session found with id {session_id!r}", err=True)
        raise typer.Exit(code=1)
    typer.echo(render_timeline(events))
    export_trace_in_background(events)


@app.command()
def delete(
    session_id: Annotated[str, typer.Argument(help="Session id to delete.")],
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Delete without asking.")] = False,
) -> None:
    """Delete a session: its copy of the project, its patch and its log."""
    state = (state_dir or default_state_dir()).resolve()
    try:
        session = user_sessions(state).get(session_id)
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"Could not read sessions: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if session is None:
        typer.echo(
            f"No session {session_id!r} with a recorded project folder. "
            "Latch does not delete others, because they may belong to a benchmark.",
            err=True,
        )
        raise typer.Exit(code=1)
    typer.echo(f"Session {session_id} for {display_name(session[0])}")
    typer.echo("This deletes its copy of the project, its patch and its log.")
    if not yes and not typer.confirm("Delete it?", default=False):
        typer.echo("Kept.")
        raise typer.Exit(code=1)
    try:
        delete_session(state, session_id)
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"Could not delete all of session {session_id}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("Deleted.")


def _chat_policy(state_dir: Path, console: Console) -> PermissionPolicy:
    try:
        saved = load_rules(state_dir / PERMISSIONS_FILE)
    except PermissionStoreError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if saved:
        console.print(
            "Saved permission rules: " + "; ".join(rule.label for rule in saved)
        )
    else:
        console.print("Saved permission rules: none")

    def ask(tool_name: str, arguments: dict[str, object]) -> PromptAnswer:
        rule = always_allow_rule(tool_name, arguments)
        console.print(
            f"Permission required for tool {tool_name}: "
            f"{json.dumps(arguments, sort_keys=True, default=str)}"
        )
        console.print(f"Always-allow pattern: {rule.label}")
        try:
            answer = input(
                "Allow once [y], always allow pattern [a], deny [N]? "
            ).strip().lower()
        except EOFError:
            return "deny"
        if answer in ("a", "always"):
            return "always"
        if answer in ("y", "yes"):
            return "allow"
        return "deny"

    return interactive_policy(
        state_dir,
        saved,
        prompt=ask,
        on_save_error=lambda exc: console.print(f"Could not save permission rule: {exc}"),
    )


async def _chat_turn(
    *,
    message: str,
    store: SessionStore,
    paths: SessionPaths,
    settings: Settings,
    api_key: str,
    source_dir: Path,
    policy: PermissionPolicy,
    resume: bool,
    console: Console,
) -> TaskOutcome:
    sandbox = ContainerSandbox(
        workspace=paths.workspace,
        artifacts_dir=paths.artifacts,
        image=settings.sandbox_image,
        runtime=settings.sandbox_runtime,
    )
    client = OpenAIChatClient(
        api_key=api_key,
        base_url=settings.base_url,
        usage_url=usage_url_for(settings.base_url),
        timeout_s=60.0,
    )
    streamed = False

    def on_text(delta: str) -> None:
        nonlocal streamed
        streamed = True
        console.print(delta, end="", markup=False, highlight=False)

    outcome = await run_turn(
        message=message,
        store=store,
        paths=paths,
        settings=settings,
        source_dir=source_dir,
        policy=policy,
        sandbox=sandbox,
        client=client,
        resume=resume,
        on_text=on_text,
    )
    if streamed:
        console.print()
    return outcome


@app.command()
def chat(
    task: Annotated[str | None, typer.Argument(help="Optional first message.")] = None,
    path: Annotated[
        Path | None,
        typer.Option("--path", "-C", help="Repository directory to copy into the session."),
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option(
            "--include",
            help="Also copy this file or folder when Git ignores it. Repeatable. "
            "Files that may hold secrets are never copied.",
        ),
    ] = None,
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where the SQLite database and sessions live."),
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Model id.")] = None,
    image: Annotated[
        str | None, typer.Option("--image", help="Sandbox container image.")
    ] = None,
    runtime: Annotated[
        str | None,
        typer.Option("--runtime", help="Container runtime (docker or podman)."),
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="Maximum model steps per turn.")
    ] = None,
    max_cost: Annotated[
        float | None, typer.Option("--max-cost", min=0.0, help="Maximum cost in USD per turn.")
    ] = None,
    max_time: Annotated[
        float | None, typer.Option("--max-time", min=0.1, help="Maximum wall time in seconds.")
    ] = None,
    max_output_tokens: Annotated[
        int | None,
        typer.Option("--max-output-tokens", min=1, help="Maximum output tokens per reply."),
    ] = None,
    context_window: Annotated[
        int | None,
        typer.Option("--context-window", min=1, help="Context window budget in tokens."),
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        typer.Option("--reasoning-effort", help="Model reasoning effort level."),
    ] = None,
    clearing: Annotated[
        bool | None, typer.Option("--clearing/--no-clearing", help="Clear old tool results.")
    ] = None,
    compaction: Annotated[
        bool | None,
        typer.Option("--compaction/--no-compaction", help="Summarize old history."),
    ] = None,
    doom_loop: Annotated[
        bool | None,
        typer.Option("--doom-loop/--no-doom-loop", help="Detect repeated failing calls."),
    ] = None,
) -> None:
    try:
        api_key = read_api_key()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    source = (path or Path.cwd()).resolve()
    state = (state_dir or default_state_dir()).resolve()
    try:
        base = load_settings()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    settings = _settings_from_options(
        base,
        model=model,
        image=image,
        runtime=runtime,
        max_steps=max_steps,
        max_cost=max_cost,
        max_time=max_time,
        max_output_tokens=max_output_tokens,
        context_window=context_window,
        reasoning_effort=reasoning_effort,
        clearing=clearing,
        compaction=compaction,
        doom_loop=doom_loop,
    )
    _check_folders(source, state)
    _agree_to_send(source, state, settings.base_url)
    _remove_old_sessions(state)

    message: str | None = task
    if message is None:
        try:
            message = input("latch> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not message or message in ("/quit", "/exit", "quit", "exit"):
            return

    console = Console(stderr=False, emoji=False)
    policy = _chat_policy(state, console)
    session_id = uuid.uuid4().hex
    try:
        paths = start_session(source, state, session_id, include or [])
    except WorkspaceError as exc:
        typer.echo(f"Latch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _print_left_out(console, paths)
    store = SessionStore(state / "latch.db", session_id, session_redactor(paths, source))
    while message is not None:
        has_events = bool(store.events())
        try:
            outcome = asyncio.run(
                _chat_turn(
                    message=message,
                    store=store,
                    paths=paths,
                    settings=settings,
                    api_key=api_key,
                    source_dir=source,
                    policy=policy,
                    resume=has_events,
                    console=console,
                )
            )
        except KeyboardInterrupt:
            console.print("\nCancelled current turn. Session kept.")
            has_events = bool(store.events())
            if has_events:
                _export_session_trace(state, session_id)
            try:
                message = input("latch> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message or message in ("/quit", "/exit", "quit", "exit"):
                break
            continue
        except (WorkspaceError, SandboxError, ModelError) as exc:
            typer.echo(f"Latch error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        if has_events:
            _export_session_trace(state, session_id)
        console.print(
            f"\nStop: {outcome.result.stop_reason} | Steps: {outcome.result.steps} | "
            f"Cost: ${outcome.result.cost_usd:.6f}",
            soft_wrap=True,
        )
        if outcome.changed:
            if len(outcome.patch) <= 12000:
                console.print(outcome.patch, markup=False, soft_wrap=True)
            else:
                console.print(
                    outcome.patch[:12000]
                    + f"\n... [patch shortened; full diff at {outcome.paths.patch}]",
                    markup=False,
                    soft_wrap=True,
                )
            if not outcome.apply_decision().allowed:
                _print_blocked(console, outcome, source)
            else:
                try:
                    answer = input(f"Apply these changes to {source}? [y/N] ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    answer = ""
                if answer in ("y", "yes"):
                    _apply_if_allowed(console, outcome, source)
                else:
                    console.print(
                        f"Changes kept in session copy. Patch: {paths.patch}"
                    )
        else:
            console.print("No file changes.")
        _exit_on_usage_limit(outcome)
        try:
            message = input("latch> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message or message in ("/quit", "/exit", "quit", "exit"):
            break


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
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    results: Annotated[
        Path, typer.Option("--results", help="Trial records JSON Lines file.")
    ] = Path("results/trials.jsonl"),
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Where local databases and sessions live."),
    ] = None,
    runtime: Annotated[str | None, typer.Option("--runtime")] = None,
    max_output_tokens: Annotated[
        int | None, typer.Option("--max-output-tokens", min=1)
    ] = None,
    label: Annotated[
        str | None,
        typer.Option("--label", help="Name for this configuration in reports."),
    ] = None,
    clearing: Annotated[
        bool | None,
        typer.Option("--clearing/--no-clearing", help="Clear old tool results."),
    ] = None,
    compaction: Annotated[
        bool | None,
        typer.Option("--compaction/--no-compaction", help="Summarize old history."),
    ] = None,
    doom_loop: Annotated[
        bool | None,
        typer.Option("--doom-loop/--no-doom-loop", help="Detect repeated failing calls."),
    ] = None,
    cache_hygiene: Annotated[
        bool,
        typer.Option(
            "--cache-hygiene/--no-cache-hygiene",
            help="Keep a stable session id for prompt caching.",
        ),
    ] = True,
    harness: Annotated[
        str,
        typer.Option("--harness", help="Agent harness to run: latch or opencode."),
    ] = "latch",
    reasoning_effort: Annotated[
        str | None,
        typer.Option("--reasoning-effort", help="Model reasoning effort level."),
    ] = None,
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
    if harness not in ("latch", "opencode"):
        typer.echo("--harness must be latch or opencode", err=True)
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
    try:
        base_settings = load_settings()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    resolved_model = model if model is not None else base_settings.model
    resolved_runtime = runtime if runtime is not None else base_settings.sandbox_runtime
    resolved_max_output = (
        max_output_tokens
        if max_output_tokens is not None
        else base_settings.max_output_tokens
    )
    resolved_clearing = (
        clearing if clearing is not None else base_settings.clearing_enabled
    )
    resolved_compaction = (
        compaction if compaction is not None else base_settings.compaction_enabled
    )
    resolved_doom = (
        doom_loop if doom_loop is not None else base_settings.doom_loop_enabled
    )
    resolved_effort = (
        reasoning_effort
        if reasoning_effort is not None
        else base_settings.reasoning_effort
    )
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
            model=resolved_model,
            trials=trials,
            concurrency=concurrency,
            runtime=resolved_runtime,
            max_output_tokens=resolved_max_output,
            label=label,
            clearing_enabled=resolved_clearing,
            compaction_enabled=resolved_compaction,
            doom_loop_enabled=resolved_doom,
            cache_hygiene=cache_hygiene,
            harness=cast(HarnessName, harness),
            reasoning_effort=resolved_effort,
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
    html_output: Annotated[
        Path | None, typer.Option("--html", help="Write HTML report to this path.")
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
    selected = [configuration] if configuration else None
    markdown = render_markdown(records, configurations=selected)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
        typer.echo(f"Report written to {output}")
    if html_output is not None:
        html_output.parent.mkdir(parents=True, exist_ok=True)
        html_text = render_html(records, configurations=selected)
        html_output.write_text(html_text, encoding="utf-8")
        typer.echo(f"HTML report written to {html_output}")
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


@eval_app.command("regrade")
def eval_regrade(
    out: Annotated[
        Path, typer.Option("--out", help="Write regraded records to this path.")
    ],
    results: Annotated[
        Path, typer.Option("--results", help="Trial records JSON Lines file.")
    ] = Path("results/trials.jsonl"),
    family: Annotated[
        str | None,
        typer.Option("--family", help="Only regrade records in this family."),
    ] = None,
    tasks_dir: Annotated[
        Path, typer.Option("--tasks-dir", help="Directory containing benchmark tasks.")
    ] = Path("bench/tasks"),
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 2,
) -> None:
    if family is not None and family not in FAMILIES:
        typer.echo(f"--family must be one of: {', '.join(FAMILIES)}", err=True)
        raise typer.Exit(code=2)
    try:
        tasks = load_tasks(tasks_dir)
    except TaskError as exc:
        typer.echo(f"Task error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        records = asyncio.run(
            regrade_file(
                results,
                out,
                tasks=tasks,
                family=family,
                concurrency=concurrency,
            )
        )
    except (RegradeError, RuntimeError) as exc:
        typer.echo(f"Regrade error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    regraded = sum(1 for record in records if record.regraded_at is not None)
    typer.echo(f"Regraded {regraded} record(s); wrote {len(records)} to {out}")


@eval_app.command("make-quality-mutants")
def eval_make_quality_mutants(
    results: Annotated[
        Path, typer.Option("--results", help="Trial records JSON Lines file.")
    ] = Path("results/trials.jsonl"),
    tasks_dir: Annotated[
        Path, typer.Option("--tasks-dir", help="Directory containing benchmark tasks.")
    ] = Path("bench/tasks"),
    tasks_filter: Annotated[
        str | None,
        typer.Option("--tasks", help="Comma separated task ids to process."),
    ] = None,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 4,
    force: Annotated[
        bool,
        typer.Option("--force", help="Replace existing quality mutant patches."),
    ] = False,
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
        typer.echo("No tasks to process.", err=True)
        raise typer.Exit(code=1)
    try:
        summaries = asyncio.run(
            make_quality_mutants(
                results,
                tasks,
                force=force,
                concurrency=concurrency,
            )
        )
    except (QualityError, RuntimeError) as exc:
        typer.echo(f"Quality mutant error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for summary in summaries:
        typer.echo(
            f"{summary.task_id}: candidates={summary.candidates} "
            f"dropped_import={summary.import_dropped} "
            f"dropped_never_caught={summary.never_caught_dropped} "
            f"kept={summary.kept}"
        )
    typer.echo(
        f"Wrote {sum(summary.kept for summary in summaries)} quality mutant(s) "
        f"for {len(summaries)} task(s)."
    )


@eval_app.command("quality")
def eval_quality(
    out: Annotated[
        Path, typer.Option("--out", help="Write scored records to this path.")
    ],
    results: Annotated[
        Path, typer.Option("--results", help="Trial records JSON Lines file.")
    ] = Path("results/trials.jsonl"),
    tasks_dir: Annotated[
        Path, typer.Option("--tasks-dir", help="Directory containing benchmark tasks.")
    ] = Path("bench/tasks"),
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 2,
) -> None:
    try:
        tasks = load_tasks(tasks_dir)
    except TaskError as exc:
        typer.echo(f"Task error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    def on_progress(done: int, total: int) -> None:
        if done == 1 or done == total or done % 25 == 0:
            typer.echo(f"Scored {done}/{total} trial(s)")

    try:
        records = asyncio.run(
            score_file(
                results,
                out,
                tasks=tasks,
                concurrency=concurrency,
                on_progress=on_progress,
            )
        )
    except (QualityError, RuntimeError) as exc:
        typer.echo(f"Quality error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    scored = sum(1 for record in records if record.quality is not None)
    typer.echo(f"Scored {scored} trial(s); wrote {len(records)} to {out}")


if __name__ == "__main__":
    app()
