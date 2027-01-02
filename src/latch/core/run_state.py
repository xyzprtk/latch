import asyncio
import hashlib
import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from latch.context.compaction import ContextManager
from latch.core.events import (
    ContextEditedEvent,
    ErrorEvent,
    Event,
    ModelResponseEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
    UserMessageEvent,
)
from latch.core.limits import BudgetState, Limits
from latch.core.messages import Message, SystemMessage, ToolDefinition, UserMessage
from latch.core.session import SessionStore, rebuild_conversation, repair_session
from latch.models.base import ModelClient, UsageLimitError
from latch.permissions.policy import PermissionPolicy
from latch.tools.base import ToolContext
from latch.tools.registry import ToolRegistry

DOOM_LOOP_WINDOW = 8


def parse_arguments(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass
class RunState:
    """What one run needs, and what has changed so far. Every step of the loop shares it."""

    log: SessionStore
    client: ModelClient
    model: str
    tools: ToolRegistry
    tool_definitions: list[ToolDefinition]
    tool_context: ToolContext
    artifacts_dir: Path
    policy: PermissionPolicy
    context: ContextManager
    limits: Limits
    budget: BudgetState
    clock: Callable[[], float]
    max_output_tokens: int | None
    temperature: float | None
    reasoning_effort: str | None
    on_text: Callable[[str], None] | None
    doom_loop_enabled: bool
    workspace_hash: str

    messages: list[Message] = field(default_factory=list)
    changed_files: set[str] = field(default_factory=set)
    tests_run: list[str] = field(default_factory=list)
    failures: deque[tuple[str, str, str]] = field(
        default_factory=lambda: deque(maxlen=DOOM_LOOP_WINDOW)
    )
    final_text: str = ""
    usage_limit: UsageLimitError | None = None
    cost_incomplete: bool = False
    human_wait_s: float = 0.0
    empty_replies: int = 0
    force_context_edit: bool = False
    context_error_retried: bool = False

    def remaining_time(self) -> float:
        return self.limits.max_time_s - (self.clock() - self.budget.started_at)

    def pause_deadline(self, deadline: asyncio.Timeout, delay_s: float) -> None:
        """Do not count time spent waiting for the provider."""
        self.budget.started_at += delay_s
        when = deadline.when()
        if when is not None:
            deadline.reschedule(when + delay_s)

    def log_error(self, kind: str, message: str, *, retried: bool = False) -> None:
        self.log.emit(ErrorEvent, kind=kind, message=message, retried=retried)

    def note_changed_file(self, tool_name: str, arguments: dict[str, Any] | None) -> None:
        if tool_name in ("write_file", "edit_file") and isinstance(arguments, dict):
            path = arguments.get("path")
            if isinstance(path, str):
                self.changed_files.add(path)

    def note_test_run(self, tool_name: str, result: str) -> None:
        if tool_name == "run_tests" and result:
            self.tests_run.append(result.splitlines()[0][:120])


def _fingerprint(
    system_prompt: str,
    tool_definitions: list[ToolDefinition],
    config_snapshot: dict[str, Any],
) -> str:
    payload = {
        "system_prompt": system_prompt,
        "tool_definitions": [tool.model_dump(mode="json") for tool in tool_definitions],
        "config": config_snapshot,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def start_session(
    run: RunState, *, system_prompt: str, user_task: str, config: dict[str, Any]
) -> None:
    run.log.emit(
        SessionStartedEvent,
        system_prompt=system_prompt,
        tool_definitions=run.tool_definitions,
        config=config,
        fingerprint=_fingerprint(system_prompt, run.tool_definitions, config),
    )
    run.log.emit(UserMessageEvent, text=user_task, origin="human")
    run.messages = [SystemMessage(content=system_prompt), UserMessage(content=user_task)]


def restore_session(run: RunState, *, new_message: str | None, fresh_budget: bool) -> None:
    """Rebuild the conversation, the budget and the notes from the session log."""
    events = repair_session(run.log.db_path, run.log.session_id)
    run.messages = rebuild_conversation([run.log.hide_event(event) for event in events])
    for event in events:
        _restore_event(run, event, fresh_budget=fresh_budget)
    if new_message is not None:
        if not new_message.strip():
            raise ValueError("new_user_message requires non-empty user_task")
        run.log.emit(UserMessageEvent, text=new_message, origin="human")
        run.messages.append(UserMessage(content=new_message))


def _restore_event(run: RunState, event: Event, *, fresh_budget: bool) -> None:
    if isinstance(event, ModelResponseEvent | ContextEditedEvent):
        if fresh_budget:
            return
        if isinstance(event, ModelResponseEvent):
            run.budget.steps += 1
        run.budget.add(
            event.input_tokens, event.output_tokens, event.cached_tokens, event.cost_usd
        )
    elif isinstance(event, ToolStartedEvent):
        run.note_changed_file(
            event.name,
            event.arguments
            if event.arguments is not None
            else parse_arguments(event.raw_arguments),
        )
    elif isinstance(event, ToolFinishedEvent):
        run.note_test_run(event.name, event.result)
