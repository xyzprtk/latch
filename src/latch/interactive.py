import asyncio
import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from latch.apply import ApplyDecision, Verification, decide_apply
from latch.config import Settings
from latch.context.compaction import ContextConfig
from latch.context.prompt import SYSTEM_PROMPT
from latch.core.limits import Limits
from latch.core.loop import RunResult, run_loop
from latch.core.session import SessionStore
from latch.models.base import ModelClient
from latch.models.retry import RetryingModelClient
from latch.permissions.policy import PermissionPolicy, PermissionPrompt, PermissionRule
from latch.permissions.store import append_rule
from latch.sandbox.base import Sandbox, SandboxError
from latch.sandbox.workspace import SessionPaths, accept_applied_changes, diff_workspace
from latch.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from latch.tools.registry import ToolRegistry
from latch.tools.search import GrepTool, ListFilesTool
from latch.tools.shell import BashTool
from latch.tools.testing import CoverageReportTool, RunTestsTool

CONFIRMATIONS_FILE = "confirmed_directories.json"
PERMISSIONS_FILE = "permissions.json"


class TurnSandbox(Sandbox, Protocol):
    async def start(self) -> None: ...


class TurnClient(ModelClient, Protocol):
    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class TaskOutcome:
    result: RunResult
    paths: SessionPaths
    patch: str
    changed: list[str]
    by_hand: list[str] = field(default_factory=list)
    verification: Verification | None = None

    def apply_decision(self) -> ApplyDecision:
        return decide_apply(
            self.result.stop_reason, self.changed, self.patch, self.verification, self.by_hand
        )


def default_registry() -> ToolRegistry:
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


def confirmed_directories(state_dir: Path) -> list[str]:
    path = Path(state_dir) / CONFIRMATIONS_FILE
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, str)]


def save_confirmed_directory(source: Path, state_dir: Path) -> None:
    confirmed = {*confirmed_directories(state_dir), str(source)}
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / CONFIRMATIONS_FILE
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(json.dumps(sorted(confirmed), indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def interactive_policy(
    state_dir: Path,
    saved: list[PermissionRule],
    *,
    prompt: PermissionPrompt | None,
    on_save_error: Callable[[OSError], None],
) -> PermissionPolicy:
    read_only_allows = [
        PermissionRule(tool=name, outcome="allow")
        for name in ("read_file", "list_files", "grep")
    ]

    def on_added(rule: PermissionRule) -> None:
        try:
            append_rule(state_dir / PERMISSIONS_FILE, rule)
        except OSError as exc:
            on_save_error(exc)

    return PermissionPolicy(
        [*saved, *read_only_allows],
        default="ask",
        interactive=True,
        prompt=prompt,
        on_rule_added=on_added,
    )


async def _start_sandbox(sandbox: TurnSandbox) -> None:
    starting = asyncio.ensure_future(sandbox.start())
    try:
        await asyncio.shield(starting)
    except asyncio.CancelledError:
        with contextlib.suppress(SandboxError):
            await starting
        raise


async def run_turn(
    *,
    message: str,
    store: SessionStore,
    paths: SessionPaths,
    settings: Settings,
    source_dir: Path,
    policy: PermissionPolicy,
    sandbox: TurnSandbox,
    client: TurnClient,
    resume: bool,
    on_text: Callable[[str], None],
) -> TaskOutcome:
    snapshot = settings.snapshot()
    snapshot["source_dir"] = str(source_dir)
    snapshot["chat"] = True
    try:
        await asyncio.to_thread(accept_applied_changes, paths, source_dir)
        await _start_sandbox(sandbox)
        result = await run_loop(
            log=store,
            user_task=message,
            model=settings.model,
            client=RetryingModelClient(client),
            tools=default_registry(),
            sandbox=sandbox,
            artifacts_dir=paths.artifacts,
            permissions=policy,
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
            resume=resume,
            new_user_message=resume,
            fresh_budget=True,
            raise_usage_limit=False,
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
    patch, changed, by_hand = await asyncio.to_thread(diff_workspace, paths, source_dir)
    return TaskOutcome(result, paths, patch, changed, by_hand)
