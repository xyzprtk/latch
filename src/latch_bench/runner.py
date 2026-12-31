import asyncio
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from latch.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_USAGE_URL,
    default_state_dir,
    read_api_key,
)
from latch.context.compaction import ContextConfig
from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import (
    ContextEditedEvent,
    Event,
    ModelResponseEvent,
    SessionFinishedEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    UserMessageEvent,
)
from latch.core.limits import Limits
from latch.core.loop import run_loop
from latch.core.messages import ToolDefinition
from latch.core.session import SessionStore
from latch.models.base import ModelClient, ModelRequest, StreamEvent, UsageLimitError
from latch.models.openai_chat import OpenAIChatClient
from latch.models.retry import RetryingModelClient
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.base import SandboxInfraError
from latch.sandbox.container import ContainerSandbox
from latch.sandbox.workspace import (
    SessionPaths,
    create_session_workspace,
    session_paths,
)
from latch.tools.base import Tool
from latch.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from latch.tools.registry import ToolRegistry
from latch.tools.search import GrepTool, ListFilesTool
from latch.tools.shell import BashTool
from latch.tools.testing import CoverageReportTool, RunTestsTool
from latch_bench.fingerprint import Fingerprint, compute_fingerprint
from latch_bench.grader import Grader, GradeResult
from latch_bench.opencode_harness import OpenCodeEnvironment, opencode_version
from latch_bench.stats import request_cache_metrics
from latch_bench.task import Task, bench_instruction

MINIMAL_PROMPT = (
    "You are a coding agent. Work in /workspace and use bash to inspect files, "
    "edit code, and run tests.\nFinish with a short summary."
)
NOOP_PROMPT = "No-op baseline. Do not change anything."
Configuration = Literal["full", "minimal", "noop"]
HarnessName = Literal["latch", "opencode"]


class EvalPaused(RuntimeError):
    pass


@dataclass(frozen=True)
class RunnerConfig:
    configuration: Configuration = "full"
    model: str = DEFAULT_MODEL
    trials: int = 5
    concurrency: int = 2
    runtime: str = "docker"
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float | None = None
    label: str | None = None
    clearing_enabled: bool = True
    compaction_enabled: bool = True
    doom_loop_enabled: bool = True
    cache_hygiene: bool = True
    harness: HarnessName = "latch"
    reasoning_effort: str | None = None


class RotatingSessionClient:
    def __init__(self, inner: ModelClient) -> None:
        self._inner = inner

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        varied = request.model_copy(
            update={"session_id": f"{request.session_id}-{uuid.uuid4().hex}"}
        )
        async for event in self._inner.complete(varied):
            yield event

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()


class TrialRecord(BaseModel):
    task_id: str
    family: str
    split: str
    trial: int
    configuration: str
    harness: str = "latch"
    model: str = ""
    reasoning_effort: str | None = None
    task_source: str = "project"
    fingerprint: str
    uncommitted: bool
    status: Literal["complete", "infra_error"]
    passed: bool | None
    component_scores: dict[str, Any]
    failure_category: str | None
    stop_reason: str
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    uncached_input_tokens_per_request: float | None = None
    missed_reuse_tokens_per_request: float | None = None
    cost_usd: float = 0.0
    wall_time_s: float = 0.0
    provider_wait_s: float = 0.0
    cost_incomplete: bool = False
    tool_error_count: int = 0
    session_id: str | None = None
    database_path: str | None = None
    workspace_path: str | None = None
    error: str | None = None
    recorded_at: datetime
    regraded_at: datetime | None = None
    regrade_commit: str | None = None
    quality: dict[str, Any] | None = None


@dataclass(frozen=True)
class TrialPlan:
    task: Task
    trial: int
    fingerprint: Fingerprint


@dataclass(frozen=True)
class _RunTotals:
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    wall_time_s: float
    uncached_input_tokens_per_request: float | None = None
    missed_reuse_tokens_per_request: float | None = None
    cost_incomplete: bool = False
    provider_wait_s: float = 0.0


def load_records(results_path: Path) -> list[TrialRecord]:
    path = Path(results_path)
    if not path.exists():
        return []
    records: list[TrialRecord] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(TrialRecord.model_validate_json(line))
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid trial record on line {line_number} of {path}: {exc}"
            ) from exc
    return records


def append_record(results_path: Path, record: TrialRecord) -> None:
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
        handle.flush()


def map_stop_reason(stop_reason: str) -> str:
    if stop_reason in ("max_steps", "max_cost"):
        return "budget_exhausted"
    if stop_reason == "max_time":
        return "timeout"
    return stop_reason


def _latch_request_cache_metrics(
    events: list[Event],
) -> tuple[float | None, float | None]:
    requests: list[tuple[int, int]] = []
    for event in events:
        if isinstance(event, ModelResponseEvent) or (
            isinstance(event, ContextEditedEvent)
            and event.action == "compacted"
            and event.input_tokens > 0
        ):
            requests.append((event.input_tokens, event.cached_tokens))
    return request_cache_metrics(requests)


def _full_tools() -> list[Tool]:
    return [
        ReadFileTool(),
        WriteFileTool(),
        EditFileTool(),
        ListFilesTool(),
        GrepTool(),
        BashTool(),
        RunTestsTool(),
        CoverageReportTool(),
    ]


def _minimal_tools() -> list[Tool]:
    return [BashTool()]


class EvalRunner:
    def __init__(
        self,
        tasks: list[Task],
        config: RunnerConfig,
        *,
        results_path: Path,
        state_dir: Path | None = None,
        api_key: str | None = None,
        repo_root: Path | None = None,
        on_record: Callable[[TrialRecord], None] | None = None,
    ) -> None:
        self.tasks = tasks
        self.config = config
        self.results_path = Path(results_path)
        self.state_dir = Path(state_dir or default_state_dir())
        self.repo_root = repo_root
        self.on_record = on_record
        self._api_key = api_key
        self._write_lock = asyncio.Lock()
        self._image_digits: dict[str, str] = {}
        self._opencode_version: str | None = None
        self._opencode_env: OpenCodeEnvironment | None = None

    def _system_prompt(self) -> str:
        if self.config.configuration == "full":
            return SYSTEM_PROMPT
        if self.config.configuration == "minimal":
            return MINIMAL_PROMPT
        return NOOP_PROMPT

    def _tools(self) -> list[Tool]:
        if self.config.configuration == "full":
            return _full_tools()
        if self.config.configuration == "minimal":
            return _minimal_tools()
        return []

    def _fingerprint_for(self, task: Task) -> Fingerprint:
        opencode = self.config.harness == "opencode"
        registry = ToolRegistry([] if opencode else self._tools())
        if self._opencode_version is None and opencode:
            self._opencode_version = opencode_version()
        fingerprint = compute_fingerprint(
            task=task,
            model=self.config.model if self.config.configuration != "noop" else "noop",
            system_prompt="" if opencode else self._system_prompt(),
            tool_definitions=registry.definitions(),
            max_output_tokens=self.config.max_output_tokens,
            temperature=self.config.temperature,
            configuration=self.config.configuration,
            harness=self.config.harness,
            reasoning_effort=self.config.reasoning_effort,
            harness_version=self._opencode_version if opencode else None,
            features={
                "clearing": self.config.clearing_enabled,
                "compaction": self.config.compaction_enabled,
                "doom_loop": self.config.doom_loop_enabled,
                "cache_hygiene": self.config.cache_hygiene,
            },
            runtime=self.config.runtime,
            repo_root=self.repo_root,
            image_digest=self._image_digits.get(task.image),
        )
        self._image_digits[task.image] = fingerprint.components["image"]
        return fingerprint

    def _plans(self, existing: list[TrialRecord]) -> list[TrialPlan]:
        completed = {
            (record.fingerprint, record.task_id, record.trial)
            for record in existing
            if record.status == "complete" and record.stop_reason != "cancelled"
        }
        plans: list[TrialPlan] = []
        for task in self.tasks:
            fingerprint = self._fingerprint_for(task)
            for trial in range(1, self.config.trials + 1):
                if (fingerprint.value, task.id, trial) in completed:
                    continue
                plans.append(TrialPlan(task=task, trial=trial, fingerprint=fingerprint))
        return plans

    def _api_key_value(self) -> str:
        if self._api_key is None:
            self._api_key = read_api_key()
        return self._api_key

    def _session_id(self, plan: TrialPlan) -> str:
        return f"eval-{plan.fingerprint.value[:12]}-{plan.task.id}-t{plan.trial}"

    def _ensure_workspace(self, task: Task, session_id: str) -> SessionPaths:
        paths = session_paths(self.state_dir, session_id)
        if not paths.workspace.exists():
            return create_session_workspace(task.workspace_dir, self.state_dir, session_id)
        return paths

    def _existing_finished(self, store: SessionStore) -> SessionFinishedEvent | None:
        events = store.events()
        finished = [
            event for event in events if isinstance(event, SessionFinishedEvent)
        ]
        if not finished:
            return None
        last = finished[-1]
        if last.stop_reason in ("infra_error", "cancelled"):
            return None
        return last

    def _noop_events(
        self, plan: TrialPlan, store: SessionStore
    ) -> None:
        if store.events():
            return
        tool_definitions: list[ToolDefinition] = []
        store.emit(
            SessionStartedEvent,
            system_prompt=NOOP_PROMPT,
            tool_definitions=tool_definitions,
            config={
                "configuration": "noop",
                "model": "noop",
                "sandbox_image": plan.task.image,
            },
            fingerprint=plan.fingerprint.value,
        )
        store.emit(UserMessageEvent, text=bench_instruction(plan.task), origin="human")
        store.emit(
            SessionFinishedEvent,
            stop_reason="completed",
            steps=0,
            input_tokens=0,
            output_tokens=0,
            cached_tokens=0,
            cost_usd=0.0,
            duration_ms=0,
        )

    async def _grade_workspace(
        self, plan: TrialPlan, workspace: Path
    ) -> GradeResult:
        grader = Grader(plan.task, runtime=self.config.runtime)
        return await grader.grade(workspace)

    def _build_record(
        self,
        *,
        plan: TrialPlan,
        status: Literal["complete", "infra_error"],
        passed: bool | None,
        component_scores: dict[str, Any],
        failure_category: str | None,
        totals: _RunTotals,
        tool_error_count: int,
        session_id: str | None,
        database_path: str | None,
        workspace_path: str | None,
        error: str | None = None,
    ) -> TrialRecord:
        return TrialRecord(
            task_id=plan.task.id,
            family=plan.task.family,
            split=plan.task.split,
            trial=plan.trial,
            configuration=self.config.label or self.config.configuration,
            harness=self.config.harness,
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            task_source="real" if plan.task.source_url else "project",
            fingerprint=plan.fingerprint.value,
            uncommitted=plan.fingerprint.dirty,
            status=status,
            passed=passed,
            component_scores=component_scores,
            failure_category=failure_category,
            stop_reason=totals.stop_reason,
            steps=totals.steps,
            input_tokens=totals.input_tokens,
            output_tokens=totals.output_tokens,
            cached_tokens=totals.cached_tokens,
            uncached_input_tokens_per_request=(
                totals.uncached_input_tokens_per_request
            ),
            missed_reuse_tokens_per_request=(
                totals.missed_reuse_tokens_per_request
            ),
            cost_usd=totals.cost_usd,
            wall_time_s=totals.wall_time_s,
            cost_incomplete=totals.cost_incomplete,
            provider_wait_s=totals.provider_wait_s,
            tool_error_count=tool_error_count,
            session_id=session_id,
            database_path=database_path,
            workspace_path=workspace_path,
            error=error,
            recorded_at=datetime.now(UTC),
        )

    async def _run_noop_trial(self, plan: TrialPlan) -> TrialRecord:
        started = time.monotonic()
        session_id = self._session_id(plan)
        paths = self._ensure_workspace(plan.task, session_id)
        store = SessionStore(self.state_dir / "latch.db", session_id=session_id)
        self._noop_events(plan, store)
        try:
            grade = await self._grade_workspace(plan, paths.workspace)
        except SandboxInfraError as exc:
            totals = _RunTotals("infra_error", 0, 0, 0, 0, 0.0, time.monotonic() - started)
            return self._build_record(
                plan=plan,
                status="infra_error",
                passed=None,
                component_scores={},
                failure_category=None,
                totals=totals,
                tool_error_count=0,
                session_id=session_id,
                database_path=str(store.db_path),
                workspace_path=str(paths.workspace),
                error=str(exc),
            )
        totals = _RunTotals(
            "completed", 0, 0, 0, 0, 0.0, time.monotonic() - started
        )
        failure = (
            None
            if grade.passed
            else (grade.failure_category or map_stop_reason("completed"))
        )
        return self._build_record(
            plan=plan,
            status="complete",
            passed=grade.passed,
            component_scores=grade.component_scores,
            failure_category=failure,
            totals=totals,
            tool_error_count=0,
            session_id=session_id,
            database_path=str(store.db_path),
            workspace_path=str(paths.workspace),
        )

    async def _run_model_trial(self, plan: TrialPlan) -> TrialRecord:
        started = time.monotonic()
        session_id = self._session_id(plan)
        paths = self._ensure_workspace(plan.task, session_id)
        store = SessionStore(self.state_dir / "latch.db", session_id=session_id)
        existing_finished = self._existing_finished(store)
        if existing_finished is not None:
            existing_events = store.events()
            uncached_per_request, missed_per_request = _latch_request_cache_metrics(
                existing_events
            )
            totals = _RunTotals(
                stop_reason=existing_finished.stop_reason,
                steps=existing_finished.steps,
                input_tokens=existing_finished.input_tokens,
                output_tokens=existing_finished.output_tokens,
                cached_tokens=existing_finished.cached_tokens,
                cost_usd=existing_finished.cost_usd,
                wall_time_s=max(existing_finished.duration_ms / 1000.0, 0.0),
                uncached_input_tokens_per_request=uncached_per_request,
                missed_reuse_tokens_per_request=missed_per_request,
                cost_incomplete=existing_finished.cost_incomplete,
                provider_wait_s=existing_finished.provider_wait_s,
            )
            tool_errors = sum(
                1
                for event in existing_events
                if isinstance(event, ToolFinishedEvent) and event.is_error
            )
            grade = await self._grade_workspace(plan, paths.workspace)
            failure = (
                None
                if grade.passed
                else (
                    grade.failure_category
                    if grade.failure_category is not None
                    else map_stop_reason(totals.stop_reason)
                )
            )
            return self._build_record(
                plan=plan,
                status="complete",
                passed=grade.passed,
                component_scores=grade.component_scores,
                failure_category=failure,
                totals=totals,
                tool_error_count=tool_errors,
                session_id=session_id,
                database_path=str(store.db_path),
                workspace_path=str(paths.workspace),
            )

        tools = self._tools()
        prompt = self._system_prompt()
        sandbox = ContainerSandbox(
            workspace=paths.workspace,
            artifacts_dir=paths.artifacts,
            image=plan.task.image,
            runtime=self.config.runtime,
        )
        await sandbox.start()
        client: OpenAIChatClient | RotatingSessionClient | None = None
        result = None
        try:
            raw_client = OpenAIChatClient(
                api_key=self._api_key_value(),
                base_url=DEFAULT_BASE_URL,
                usage_url=DEFAULT_USAGE_URL,
                timeout_s=60.0,
            )
            client = (
                raw_client
                if self.config.cache_hygiene
                else RotatingSessionClient(raw_client)
            )
            result = await run_loop(
                log=store,
                user_task=bench_instruction(plan.task),
                model=self.config.model,
                client=RetryingModelClient(client),
                tools=ToolRegistry(tools),
                sandbox=sandbox,
                artifacts_dir=paths.artifacts,
                permissions=PermissionPolicy.headless(),
                system_prompt=prompt,
                limits=Limits(
                    max_steps=plan.task.limits.max_steps,
                    max_cost_usd=plan.task.limits.max_cost_usd,
                    max_time_s=plan.task.limits.timeout_s,
                ),
                config_snapshot={
                    "configuration": self.config.label or self.config.configuration,
                    "harness": self.config.harness,
                    "model": self.config.model,
                    "reasoning_effort": self.config.reasoning_effort,
                    "task_id": plan.task.id,
                    "trial": plan.trial,
                    "sandbox_image": plan.task.image,
                },
                max_output_tokens=self.config.max_output_tokens,
                temperature=self.config.temperature,
                reasoning_effort=self.config.reasoning_effort,
                resume=bool(store.events()),
                context_config=ContextConfig(
                    window_tokens=plan.task.limits.context_window_tokens,
                    clear_enabled=self.config.clearing_enabled,
                    compact_enabled=self.config.compaction_enabled,
                ),
                doom_loop_enabled=self.config.doom_loop_enabled,
            )
        finally:
            if client is not None:
                await client.aclose()
            await sandbox.close()
        assert result is not None
        if result.stop_reason == "cancelled":
            raise asyncio.CancelledError
        events = store.events()
        tool_errors = sum(
            1
            for event in events
            if isinstance(event, ToolFinishedEvent) and event.is_error
        )
        uncached_per_request, missed_per_request = _latch_request_cache_metrics(events)
        totals = _RunTotals(
            stop_reason=result.stop_reason,
            steps=result.steps,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cached_tokens=result.cached_tokens,
            cost_usd=result.cost_usd,
            wall_time_s=time.monotonic() - started,
            uncached_input_tokens_per_request=uncached_per_request,
            missed_reuse_tokens_per_request=missed_per_request,
            cost_incomplete=result.cost_incomplete,
            provider_wait_s=result.provider_wait_s,
        )
        if result.stop_reason == "infra_error":
            return self._build_record(
                plan=plan,
                status="infra_error",
                passed=None,
                component_scores={},
                failure_category=None,
                totals=totals,
                tool_error_count=tool_errors,
                session_id=session_id,
                database_path=str(store.db_path),
                workspace_path=str(paths.workspace),
                error="agent run ended with infra_error",
            )
        try:
            grade = await self._grade_workspace(plan, paths.workspace)
        except SandboxInfraError as exc:
            return self._build_record(
                plan=plan,
                status="infra_error",
                passed=None,
                component_scores={},
                failure_category=None,
                totals=totals,
                tool_error_count=tool_errors,
                session_id=session_id,
                database_path=str(store.db_path),
                workspace_path=str(paths.workspace),
                error=str(exc),
            )
        failure = (
            None
            if grade.passed
            else (
                grade.failure_category
                if grade.failure_category is not None
                else map_stop_reason(totals.stop_reason)
            )
        )
        return self._build_record(
            plan=plan,
            status="complete",
            passed=grade.passed,
            component_scores=grade.component_scores,
            failure_category=failure,
            totals=totals,
            tool_error_count=tool_errors,
            session_id=session_id,
            database_path=str(store.db_path),
            workspace_path=str(paths.workspace),
        )

    async def _run_opencode_trial(self, plan: TrialPlan) -> TrialRecord:
        started = time.monotonic()
        session_id = self._session_id(plan)
        paths = session_paths(self.state_dir, session_id)
        if paths.session_dir.exists():
            shutil.rmtree(paths.session_dir)
        paths = create_session_workspace(plan.task.workspace_dir, self.state_dir, session_id)
        home_dir = paths.session_dir / "opencode-home"
        env = self._opencode_env
        if env is None:
            raise SandboxInfraError("OpenCode environment is not running")
        result = await env.run_trial(
            workspace=paths.workspace,
            home_dir=home_dir,
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            instruction=bench_instruction(plan.task),
            limits=plan.task.limits,
        )
        totals = _RunTotals(
            stop_reason=result.stop_reason,
            steps=result.steps,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cached_tokens=result.cached_tokens,
            cost_usd=result.cost_usd,
            wall_time_s=result.wall_time_s or max(time.monotonic() - started, 0.0),
            uncached_input_tokens_per_request=(
                result.uncached_input_tokens_per_request
            ),
            missed_reuse_tokens_per_request=result.missed_reuse_tokens_per_request,
            cost_incomplete=result.cost_incomplete,
            provider_wait_s=result.provider_wait_s,
        )
        if result.stop_reason == "infra_error":
            return self._build_record(
                plan=plan,
                status="infra_error",
                passed=None,
                component_scores={},
                failure_category=None,
                totals=totals,
                tool_error_count=result.tool_error_count,
                session_id=result.session_id or session_id,
                database_path=None,
                workspace_path=str(paths.workspace),
                error=result.error or "OpenCode run failed",
            )
        try:
            grade = await self._grade_workspace(plan, paths.workspace)
        except SandboxInfraError as exc:
            return self._build_record(
                plan=plan,
                status="infra_error",
                passed=None,
                component_scores={},
                failure_category=None,
                totals=totals,
                tool_error_count=result.tool_error_count,
                session_id=result.session_id or session_id,
                database_path=None,
                workspace_path=str(paths.workspace),
                error=str(exc),
            )
        failure = (
            None
            if grade.passed
            else (
                grade.failure_category
                if grade.failure_category is not None
                else map_stop_reason(totals.stop_reason)
            )
        )
        return self._build_record(
            plan=plan,
            status="complete",
            passed=grade.passed,
            component_scores=grade.component_scores,
            failure_category=failure,
            totals=totals,
            tool_error_count=result.tool_error_count,
            session_id=result.session_id or session_id,
            database_path=None,
            workspace_path=str(paths.workspace),
        )

    async def _run_trial(self, plan: TrialPlan) -> TrialRecord | None:
        try:
            if self.config.configuration == "noop":
                record = await self._run_noop_trial(plan)
            elif self.config.harness == "opencode":
                record = await self._run_opencode_trial(plan)
            else:
                record = await self._run_model_trial(plan)
        except UsageLimitError:
            raise
        except SandboxInfraError as exc:
            totals = _RunTotals("infra_error", 0, 0, 0, 0, 0.0, 0.0)
            record = self._build_record(
                plan=plan,
                status="infra_error",
                passed=None,
                component_scores={},
                failure_category=None,
                totals=totals,
                tool_error_count=0,
                session_id=None,
                database_path=None,
                workspace_path=None,
                error=str(exc),
            )
        if record is not None:
            async with self._write_lock:
                append_record(self.results_path, record)
            if self.on_record is not None:
                self.on_record(record)
        return record

    async def run(self) -> list[TrialRecord]:
        existing = load_records(self.results_path)
        plans = self._plans(existing)
        if not plans:
            return []
        if self.config.harness == "opencode" and self.config.configuration != "noop":
            self._opencode_env = OpenCodeEnvironment(
                api_key=self._api_key_value(),
                runtime=self.config.runtime,
            )
            await self._opencode_env.start()
        queue: asyncio.Queue[TrialPlan] = asyncio.Queue()
        for plan in plans:
            queue.put_nowait(plan)
        written: list[TrialRecord] = []
        stop_event = asyncio.Event()
        paused = False

        async def worker() -> None:
            nonlocal paused
            while not stop_event.is_set():
                try:
                    plan = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    record = await self._run_trial(plan)
                    if record is not None:
                        written.append(record)
                except UsageLimitError:
                    paused = True
                    stop_event.set()
                    return
                finally:
                    queue.task_done()

        workers = [
            asyncio.create_task(worker())
            for _ in range(max(1, min(self.config.concurrency, len(plans))))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            if self._opencode_env is not None:
                await self._opencode_env.stop()
                self._opencode_env = None
        if paused:
            raise EvalPaused(
                f"OpenCode Go usage limit reached after {len(written)} trial(s); "
                "completed trials are kept and unfinished trials resume on the next run."
            )
        return written
