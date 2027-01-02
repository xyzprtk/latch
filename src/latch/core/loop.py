import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latch.context.compaction import ContextConfig, ContextManager
from latch.core.context_edits import make_room
from latch.core.events import SessionFinishedEvent, StopReason
from latch.core.limits import BudgetState, Limits
from latch.core.model_turn import take_model_turn
from latch.core.run_state import RunState, restore_session, start_session
from latch.core.session import SessionStore
from latch.core.tool_batch import run_tool_batch
from latch.models.base import ModelClient
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.base import Sandbox
from latch.tools.base import SessionToolState, ToolContext
from latch.tools.registry import ToolRegistry


@dataclass(frozen=True)
class RunResult:
    session_id: str
    database_path: Path
    stop_reason: StopReason
    final_text: str
    steps: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    duration_ms: int
    cost_incomplete: bool = False
    provider_wait_s: float = 0.0
    usage_limit: str | None = None


async def run_loop(
    *,
    log: SessionStore,
    user_task: str,
    model: str,
    client: ModelClient,
    tools: ToolRegistry,
    sandbox: Sandbox,
    artifacts_dir: Path,
    permissions: PermissionPolicy | None = None,
    system_prompt: str,
    limits: Limits,
    config_snapshot: dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    on_text: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    resume: bool = False,
    context_config: ContextConfig | None = None,
    doom_loop_enabled: bool = True,
    new_user_message: bool = False,
    fresh_budget: bool = False,
    raise_usage_limit: bool = True,
) -> RunResult:
    """Ask the model, run its tool calls, and repeat until there is a reason to stop."""
    context = ContextManager(context_config)
    if max_output_tokens is not None:
        max_output_tokens = min(max_output_tokens, context.config.window_tokens // 4)
    workspace_hash = await sandbox.state_hash() if doom_loop_enabled else ""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    started_at = clock()
    run = RunState(
        log=log,
        client=client,
        model=model,
        tools=tools,
        tool_definitions=tools.definitions(),
        tool_context=ToolContext(
            session_id=log.session_id,
            sandbox=sandbox,
            state=SessionToolState(),
            hide=log.hide,
        ),
        artifacts_dir=artifacts_dir,
        policy=permissions or PermissionPolicy.headless(),
        context=context,
        limits=limits,
        budget=BudgetState(started_at=started_at),
        clock=clock,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        on_text=on_text,
        doom_loop_enabled=doom_loop_enabled,
        workspace_hash=workspace_hash,
    )
    user_task = log.hide(user_task)
    if resume and log.events():
        restore_session(
            run,
            new_message=user_task if new_user_message else None,
            fresh_budget=fresh_budget,
        )
    else:
        start_session(
            run,
            system_prompt=system_prompt,
            user_task=user_task,
            config=dict(config_snapshot or {}),
        )

    stop: StopReason | None = None
    while stop is None:
        stop = run.budget.exhausted_reason(limits, clock()) or await make_room(run)
        if stop is None:
            turn = await take_model_turn(run)
            stop = turn.stop
            if turn.tool_calls:
                stop = await run_tool_batch(run, turn.tool_calls)

    result = _finish_run(run, stop, started_at)
    if run.usage_limit is not None and raise_usage_limit:
        raise run.usage_limit
    return result


def _finish_run(run: RunState, stop_reason: StopReason, started_at: float) -> RunResult:
    budget = run.budget
    duration_ms = int(max(0.0, (run.clock() - started_at) * 1000))
    provider_wait_s = max(0.0, budget.started_at - started_at - run.human_wait_s)
    run.log.emit(
        SessionFinishedEvent,
        stop_reason=stop_reason,
        steps=budget.steps,
        input_tokens=budget.input_tokens,
        output_tokens=budget.output_tokens,
        cached_tokens=budget.cached_tokens,
        cost_usd=budget.cost_usd,
        duration_ms=duration_ms,
        cost_incomplete=run.cost_incomplete,
        provider_wait_s=provider_wait_s,
    )
    return RunResult(
        session_id=run.log.session_id,
        database_path=run.log.db_path,
        stop_reason=stop_reason,
        final_text=run.final_text,
        steps=budget.steps,
        input_tokens=budget.input_tokens,
        output_tokens=budget.output_tokens,
        cached_tokens=budget.cached_tokens,
        cost_usd=budget.cost_usd,
        duration_ms=duration_ms,
        cost_incomplete=run.cost_incomplete,
        provider_wait_s=provider_wait_s,
        usage_limit=run.log.hide(str(run.usage_limit)) if run.usage_limit is not None else None,
    )
