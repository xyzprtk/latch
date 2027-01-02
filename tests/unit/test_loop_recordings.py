"""Compare scripted runs of the agent loop with recordings of their events and requests.

After an intended change, run `uv run python tests/unit/test_loop_recordings.py` and review the
difference in the recordings.
"""

import asyncio
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from latch.context.compaction import ContextConfig
from latch.core.events import (
    ContextEditedEvent,
    ModelResponseEvent,
    SessionStartedEvent,
    ToolStartedEvent,
    UserMessageEvent,
)
from latch.core.limits import Limits
from latch.core.loop import run_loop
from latch.core.session import SessionStore
from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    ContextLengthError,
    Finished,
    ModelError,
    ProviderError,
    RetryableModelError,
    TextDelta,
    TokenUsage,
    ToolCallDelta,
    UsageLimitError,
)
from latch.models.scripted import ScriptedModel, ScriptedReply, ScriptItem, tool_call
from latch.permissions.policy import PermissionPolicy, PermissionRule
from latch.sandbox.base import SandboxInfraError
from latch.sandbox.local import LocalSandbox
from latch.secrets import Redactor
from latch.tools.base import ToolContext, ToolResult
from latch.tools.registry import ToolRegistry

RECORDINGS = Path(__file__).parent / "recordings"
SECRET = "Made-Up-Value-77"


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Input(BaseModel):
    do: str = "ok"
    path: str = "a.txt"


class FakeTool:
    description = "Do what the script says."
    input_model: type[BaseModel] = Input
    read_only = False

    def __init__(self, name: str, clock: Clock) -> None:
        self.name = name
        self._clock = clock

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, Input)
        self._clock.now += 2
        if args.do == "write":
            await ctx.sandbox.write_file(args.path, str(self._clock.now).encode())
        elif args.do == "slow":
            self._clock.now += 1000
        elif args.do == "long":
            return ToolResult(content="\n".join(f"row {n}" for n in range(9000)))
        elif args.do == "medium":
            return ToolResult(content="m" * 4000)
        elif args.do == "fail":
            return ToolResult(content="exit_code: 1\nno luck")
        elif args.do == "secret":
            return ToolResult(content=f"password {SECRET}")
        errors: dict[str, BaseException] = {
            "raise": RuntimeError("boom"),
            "cancel": asyncio.CancelledError(),
            "timeout": TimeoutError(),
            "sandbox": SandboxInfraError("container is gone"),
        }
        if args.do in errors:
            raise errors[args.do]
        return ToolResult(content=f"Tests: {args.do} {args.path}")


class CountingSandbox(LocalSandbox):
    """Cancel the run at a chosen check of the workspace."""

    def __init__(self, workspace: Path, cancel_at: int | None) -> None:
        super().__init__(workspace)
        self._checks = 0
        self._cancel_at = cancel_at

    async def state_hash(self) -> str:
        self._checks += 1
        if self._checks == self._cancel_at:
            raise asyncio.CancelledError
        return await super().state_hash()


class TimedModel(ScriptedModel):
    def __init__(self, items: list[ScriptItem], clock: Clock, announces: bool) -> None:
        super().__init__(items)
        self._clock = clock
        self._announces = announces

    async def complete(self, request: Any) -> Any:
        self._clock.now += 1
        async for event in super().complete(request):
            if self._announces or not isinstance(event, AttemptStarted):
                yield event


def _calls(*actions: str | tuple[str, str], cost: float = 0.01) -> ScriptedReply:
    """Reply with one tool call for each action, as "do" or ("tool", "do")."""
    calls = []
    for number, action in enumerate(actions, 1):
        name, do = action if isinstance(action, tuple) else ("act", action)
        arguments: dict[str, object] = {"do": do}
        if name in ("write_file", "edit_file"):
            arguments["path"] = "changed.txt"
        calls.append(tool_call(name, arguments, call_id=f"c{number}"))
    usage = TokenUsage(input_tokens=100, output_tokens=10, cached_tokens=5)
    return ScriptedReply(
        text="Working.",
        reasoning_text="Hm.",
        tool_calls=calls,
        finish_reason="tool_calls",
        usage=usage,
        cost_usd=cost,
    )


def _prompt(answer: str | BaseException) -> Callable[[Clock], PermissionPolicy]:
    def make(clock: Clock) -> PermissionPolicy:
        def ask(tool_name: str, arguments: dict[str, Any]) -> Any:
            clock.now += 500
            if isinstance(answer, BaseException):
                raise answer
            return answer

        return PermissionPolicy([], default="ask", interactive=True, prompt=ask)

    return make


def _rules(outcome: Any) -> Callable[[Clock], PermissionPolicy]:
    return lambda clock: PermissionPolicy([PermissionRule(tool="act", outcome=outcome)])


DONE = ScriptedReply(text="All done.")
BAD_JSON = ScriptedReply(
    tool_calls=[tool_call("act", {}).model_copy(update={"raw_arguments": '{"do": "o'})],
    finish_reason="tool_calls",
)


@dataclass(frozen=True)
class Scenario:
    items: list[ScriptItem]
    options: dict[str, Any] = field(default_factory=dict)
    limits: Limits = Limits(max_steps=8, max_cost_usd=5.0, max_time_s=300.0)
    policy: Callable[[Clock], PermissionPolicy] | None = None
    context: ContextConfig | None = None
    cancel_at_check: int | None = None
    earlier: bool = False
    announces_attempts: bool = True


SMALL = ContextConfig(window_tokens=4000, keep_recent_messages=2, keep_recent_tool_results=1)
LIMITS = Scenario([]).limits
MEDIUM = [_calls("medium"), _calls("medium"), _calls("medium"), _calls("medium")]
FORCED: list[ScriptItem] = [
    _calls(("edit_file", "write")),
    _calls(("run_tests", "ok")),
    _calls("medium"),
    ContextLengthError("too long"),
]

SCENARIOS = {
    "success": Scenario([_calls("ok", ("write_file", "write")), _calls("ok"), DONE]),
    "reply_only": Scenario([DONE], {"on_text": None, "temperature": 0.5}),
    "failed_tools": Scenario([_calls("raise", ("missing", "ok"), "fail"), BAD_JSON, DONE]),
    "long_output": Scenario([_calls("long"), DONE]),
    "secret_output": Scenario([_calls("secret"), DONE], {"user_task": f"use {SECRET}"}),
    "permission_denied": Scenario([_calls("ok"), DONE], policy=_rules("deny")),
    "permission_without_a_person": Scenario([_calls("ok"), DONE], policy=_rules("ask")),
    "permission_given": Scenario([_calls("ok"), DONE], policy=_prompt("allow")),
    "permission_without_a_prompt": Scenario(
        [_calls("ok"), DONE],
        policy=lambda clock: PermissionPolicy([], default="ask", interactive=True),
    ),
    "permission_refused": Scenario([_calls("ok"), DONE], policy=_prompt("deny")),
    "cancel_at_permission": Scenario(
        [_calls("ok", "ok")], policy=_prompt(asyncio.CancelledError())
    ),
    "cancel_in_a_batch": Scenario([_calls("ok", "cancel", "ok", "ok")]),
    "cancel_at_the_workspace_check": Scenario([_calls("ok", "ok")], cancel_at_check=2),
    "cancel_in_a_model_reply": Scenario([_calls("ok"), asyncio.CancelledError()]),
    "time_limit_in_a_batch": Scenario([_calls("ok", "timeout", "ok")]),
    "time_limit_before_a_tool": Scenario([_calls("slow", "ok", "ok")]),
    "time_limit_in_a_model_reply": Scenario([_calls("ok"), TimeoutError()]),
    "time_limit_before_the_first_reply": Scenario([], limits=replace(LIMITS, max_time_s=0)),
    "step_limit": Scenario([_calls("ok")] * 2, limits=replace(LIMITS, max_steps=2)),
    "cost_limit": Scenario([_calls("ok", cost=6.0)]),
    "sandbox_failure": Scenario([_calls("ok", "sandbox", "ok")]),
    "doom_loop": Scenario([_calls("fail")] * 3),
    "doom_loop_in_a_batch": Scenario([_calls("fail", "fail", "fail", "ok")]),
    "doom_loop_then_cancel": Scenario([_calls("fail", "fail", "fail", "cancel")]),
    "doom_loop_off": Scenario([_calls("fail")] * 4 + [DONE], {"doom_loop_enabled": False}),
    "changes_reset_the_doom_loop": Scenario(
        [_calls("fail", "fail", ("write_file", "write"), "fail"), DONE]
    ),
    "cut_off_reply": Scenario([ScriptedReply(text="half", finish_reason="length"), DONE]),
    "cut_off_tool_call": Scenario([replace(_calls("ok"), finish_reason="length"), DONE]),
    "empty_reply_once": Scenario([ScriptedReply(), _calls("ok"), ScriptedReply(), DONE]),
    "empty_reply_twice": Scenario([ScriptedReply(), ScriptedReply()]),
    "reply_without_an_end": Scenario([ScriptedReply(fragments=[TextDelta(text="half")])]),
    "unannounced_attempt": Scenario([_calls("ok"), DONE], announces_attempts=False),
    "tool_call_in_pieces": Scenario(
        [
            ScriptedReply(
                fragments=[
                    ToolCallDelta(index=1, id="c2", name="act", arguments='{"do":'),
                    ToolCallDelta(index=0, name="a"),
                    ToolCallDelta(index=0, name="ct", arguments="{}"),
                    ToolCallDelta(index=1, arguments=' "two"}'),
                    Finished(finish_reason="tool_calls"),
                ]
            ),
            DONE,
        ]
    ),
    "provider_retry": Scenario(
        [
            ScriptedReply(
                fragments=[
                    TextDelta(text="lost"),
                    AttemptFailed(kind="busy", message="later", retried=True, delay_s=30),
                    AttemptStarted(attempt=2),
                    TextDelta(text="kept"),
                    Finished(finish_reason="stop"),
                ]
            )
        ]
    ),
    "provider_rejects": Scenario([ProviderError("no", status_code=401)]),
    "provider_stays_busy": Scenario([RetryableModelError("busy")]),
    "other_model_error": Scenario([ModelError("odd")]),
    "usage_limit": Scenario([_calls("ok"), UsageLimitError("limit")]),
    "usage_limit_returned": Scenario(
        [UsageLimitError(f"limit for {SECRET}")], {"raise_usage_limit": False}
    ),
    "clear_old_results": Scenario([*MEDIUM, DONE], context=replace(SMALL, compact_enabled=False)),
    "compaction": Scenario([*FORCED, ScriptedReply(text="A summary."), DONE], context=SMALL),
    "compaction_retry": Scenario(
        [
            *FORCED,
            ScriptedReply(
                fragments=[
                    TextDelta(text="lost"),
                    AttemptFailed(kind="busy", message="later", retried=True, delay_s=400),
                    AttemptStarted(attempt=2),
                    TextDelta(text="A summary."),
                    Finished(finish_reason="stop"),
                ]
            ),
            DONE,
        ],
        context=SMALL,
    ),
    "compaction_reply_is_empty": Scenario([*FORCED, ScriptedReply(), DONE], context=SMALL),
    "compaction_is_too_long": Scenario(
        [*FORCED, ScriptedReply(text="long " * 3000), DONE], context=SMALL
    ),
    "compaction_reaches_the_cost_limit": Scenario(
        [
            *FORCED,
            ScriptedReply(
                text="A summary.", usage=TokenUsage(input_tokens=9, output_tokens=9), cost_usd=9.0
            ),
        ],
        context=SMALL,
        limits=replace(LIMITS, max_cost_usd=0.01 + 0.01 + 0.01 + 9.0),
    ),
    "compaction_uses_up_the_time": Scenario(
        [*FORCED, ScriptedReply(text="A summary.")],
        context=SMALL,
        limits=replace(LIMITS, max_time_s=10.5),
    ),
    "compaction_cancelled": Scenario([*FORCED, asyncio.CancelledError()], context=SMALL),
    "compaction_reaches_the_time_limit": Scenario([*FORCED, TimeoutError()], context=SMALL),
    "compaction_reaches_the_usage_limit": Scenario(
        [*FORCED, UsageLimitError("limit")], context=SMALL
    ),
    "context_too_long_twice": Scenario(
        [ContextLengthError("too long"), ContextLengthError("still too long")]
    ),
    "context_too_long_again_later": Scenario(
        [
            *FORCED,
            ScriptedReply(text="A summary."),
            _calls("medium"),
            _calls("medium"),
            ContextLengthError("too long"),
            ScriptedReply(text="Another summary."),
            DONE,
        ],
        context=SMALL,
    ),
    "real_token_counts_clear_earlier": Scenario(
        [
            _calls("medium"),
            replace(_calls("medium"), usage=TokenUsage(input_tokens=3000, output_tokens=10)),
            DONE,
        ],
        context=SMALL,
    ),
    "small_window_shortens_replies": Scenario([DONE], context=ContextConfig(window_tokens=900)),
    "context_too_long_to_send": Scenario([], context=ContextConfig(window_tokens=40)),
    "interrupted_resume": Scenario([_calls("ok"), DONE], earlier=True),
    "interrupted_resume_at_the_step_limit": Scenario(
        [], limits=replace(LIMITS, max_steps=1), earlier=True
    ),
    "resume_with_a_new_message": Scenario(
        [DONE],
        {"user_task": "And now this.", "new_user_message": True, "fresh_budget": True},
        limits=replace(LIMITS, max_steps=1),
        earlier=True,
    ),
    "resume_without_a_new_message": Scenario(
        [], {"user_task": " ", "new_user_message": True}, earlier=True
    ),
    "resume_with_compaction": Scenario(
        [
            _calls("medium"),
            ContextLengthError("too long"),
            ScriptedReply(text="A summary."),
            DONE,
        ],
        context=SMALL,
        earlier=True,
    ),
}


def _write_interrupted_session(log: SessionStore) -> None:
    log.emit(
        SessionStartedEvent,
        system_prompt="You are a test.",
        tool_definitions=[],
        config={},
        fingerprint="earlier",
    )
    SessionStore(log.db_path, log.session_id).emit(UserMessageEvent, text=f"use {SECRET}")
    calls = [
        tool_call("edit_file", {"path": "b.txt"}, call_id="e1"),
        tool_call("run_tests", {}, call_id="e2"),
    ]
    log.emit(
        ModelResponseEvent,
        text=None,
        reasoning_text=None,
        tool_calls=calls,
        finish_reason="tool_calls",
        input_tokens=50,
        output_tokens=5,
        cost_usd=0.02,
    )
    log.emit(
        ContextEditedEvent,
        action="cleared",
        description="nothing to clear",
        tokens_before=9,
        tokens_after=9,
        input_tokens=7,
        cost_usd=0.03,
    )
    log.emit(
        ToolStartedEvent, tool_call_id="e1", name="edit_file", raw_arguments='{"path": "b.txt"}'
    )


async def _record(scenario: Scenario, folder: Path) -> dict[str, Any]:
    clock = Clock()
    log = SessionStore(folder / "latch.db", "recorded", Redactor([SECRET]))
    if scenario.earlier:
        _write_interrupted_session(log)
    model = TimedModel(scenario.items, clock, scenario.announces_attempts)
    names = ("act", "write_file", "edit_file", "run_tests")
    streamed: list[str] = []
    options: dict[str, Any] = {
        "user_task": "do the thing",
        "on_text": streamed.append,
        **scenario.options,
    }
    artifacts = folder / "artifacts"
    outcome: dict[str, Any]
    try:
        result = await run_loop(
            log=log,
            model="deepseek-v4.1-flash",
            client=model,
            tools=ToolRegistry([FakeTool(name, clock) for name in names]),
            sandbox=CountingSandbox(folder / "workspace", scenario.cancel_at_check),
            artifacts_dir=artifacts,
            permissions=scenario.policy(clock) if scenario.policy else None,
            system_prompt="You are a test.",
            limits=scenario.limits,
            config_snapshot={"setting": 1},
            max_output_tokens=256,
            reasoning_effort="low",
            clock=clock,
            resume=scenario.earlier,
            context_config=scenario.context,
            **options,
        )
        outcome = asdict(result)
        del outcome["database_path"]
    except (ModelError, ValueError) as exc:
        outcome = {"raised": f"{type(exc).__name__}: {exc}"}
    events = [event.model_dump(mode="json") for event in log.events()]
    for event in events:
        del event["timestamp"], event["session_id"]
    requests = [request.model_dump(mode="json") for request in model.requests]
    for request in requests:
        request["tools"] = [tool["name"] for tool in request["tools"]]
    return {
        "events": events,
        "requests": requests,
        "streamed": "".join(streamed),
        "artifacts": {path.name: len(path.read_text()) for path in sorted(artifacts.iterdir())},
        "result": outcome,
    }


@pytest.mark.parametrize("name", SCENARIOS)
async def test_the_loop_matches_its_recording(name: str, tmp_path: Path) -> None:
    expected = json.loads((RECORDINGS / f"{name}.json").read_text(encoding="utf-8"))
    assert await _record(SCENARIOS[name], tmp_path) == expected


def test_every_recording_has_a_scenario() -> None:
    assert {path.stem for path in RECORDINGS.iterdir()} == set(SCENARIOS)


def _write_recordings() -> None:
    RECORDINGS.mkdir(exist_ok=True)
    for name, scenario in SCENARIOS.items():
        with tempfile.TemporaryDirectory() as folder:
            recorded = asyncio.run(_record(scenario, Path(folder)))
        text = json.dumps(recorded, indent=1, ensure_ascii=False)
        (RECORDINGS / f"{name}.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    _write_recordings()
