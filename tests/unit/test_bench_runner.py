import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from latch.context.prompt import SYSTEM_PROMPT
from latch.models.base import UsageLimitError
from latch.models.retry import RetryingModelClient
from latch_bench.fingerprint import Fingerprint
from latch_bench.runner import (
    EvalPaused,
    EvalRunner,
    RunnerConfig,
    TrialPlan,
    TrialRecord,
    append_record,
    load_records,
    map_stop_reason,
)
from latch_bench.task import load_tasks


def _record(plan: TrialPlan, *, passed: bool = True) -> TrialRecord:
    return TrialRecord(
        task_id=plan.task.id,
        family=plan.task.family,
        split=plan.task.split,
        trial=plan.trial,
        configuration="noop",
        fingerprint=plan.fingerprint.value,
        uncommitted=plan.fingerprint.dirty,
        status="complete",
        passed=passed,
        component_scores={},
        failure_category=None if passed else "tests_fail",
        stop_reason="completed",
        recorded_at=datetime.now(UTC),
    )


class FakeRunner(EvalRunner):
    def __init__(self, *args, responder, fingerprint_value="fp", dirty=False, **kwargs):  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self.responder = responder
        self.fingerprint_value = fingerprint_value
        self.dirty = dirty

    def _fingerprint_for(self, task):  # type: ignore[no-untyped-def]
        return Fingerprint(
            value=self.fingerprint_value,
            dirty=self.dirty,
            components={},
        )

    async def _run_noop_trial(self, plan: TrialPlan) -> TrialRecord:
        result = self.responder(plan)
        if isinstance(result, BaseException):
            raise result
        return result


def test_records_round_trip_and_corrupt_line_raises(tmp_path: Path) -> None:
    task = load_tasks()[0]
    plan = TrialPlan(
        task=task,
        trial=1,
        fingerprint=Fingerprint(value="fp", dirty=False, components={}),
    )
    path = tmp_path / "trials.jsonl"
    record = _record(plan)
    append_record(path, record)
    loaded = load_records(path)
    assert loaded == [record]
    path.write_text(path.read_text(encoding="utf-8") + "not json\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_records(path)
    assert load_records(tmp_path / "missing.jsonl") == []


def test_old_records_without_regrade_fields_load(tmp_path: Path) -> None:
    task = load_tasks()[0]
    plan = TrialPlan(
        task=task,
        trial=1,
        fingerprint=Fingerprint(value="fp", dirty=False, components={}),
    )
    record = _record(plan)
    raw = json.loads(record.model_dump_json())
    raw.pop("regraded_at", None)
    raw.pop("regrade_commit", None)
    raw.pop("uncached_input_tokens_per_request", None)
    raw.pop("missed_reuse_tokens_per_request", None)
    raw.pop("cost_incomplete", None)
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    loaded = load_records(path)
    assert loaded[0].regraded_at is None
    assert loaded[0].regrade_commit is None
    assert loaded[0].uncached_input_tokens_per_request is None
    assert loaded[0].missed_reuse_tokens_per_request is None
    assert loaded[0].cost_incomplete is False


def test_stop_reason_mapping() -> None:
    assert map_stop_reason("max_steps") == "budget_exhausted"
    assert map_stop_reason("max_cost") == "budget_exhausted"
    assert map_stop_reason("max_time") == "timeout"
    assert map_stop_reason("doom_loop") == "doom_loop"
    assert map_stop_reason("completed") == "completed"


def test_baseline_configurations_wire_prompts_and_tools(tmp_path: Path) -> None:
    task = load_tasks()[0]
    full = EvalRunner(
        [task],
        RunnerConfig(configuration="full"),
        results_path=tmp_path / "full.jsonl",
        state_dir=tmp_path / "state",
    )
    assert full._system_prompt() == SYSTEM_PROMPT
    assert {tool.name for tool in full._tools()} >= {
        "read_file",
        "write_file",
        "edit_file",
        "bash",
        "run_tests",
        "coverage_report",
    }
    minimal = EvalRunner(
        [task],
        RunnerConfig(configuration="minimal"),
        results_path=tmp_path / "minimal.jsonl",
        state_dir=tmp_path / "state",
    )
    assert [tool.name for tool in minimal._tools()] == ["bash"]
    assert "bash" in minimal._system_prompt()
    noop = EvalRunner(
        [task],
        RunnerConfig(configuration="noop"),
        results_path=tmp_path / "noop.jsonl",
        state_dir=tmp_path / "state",
    )
    assert noop._tools() == []
    assert "No-op" in noop._system_prompt()


def test_plans_skip_completed_and_retry_infra_error(tmp_path: Path) -> None:
    task = load_tasks()[0]
    results = tmp_path / "trials.jsonl"
    existing = [
        TrialRecord(
            task_id=task.id,
            family=task.family,
            split=task.split,
            trial=1,
            configuration="noop",
            fingerprint="fp",
            uncommitted=False,
            status="complete",
            passed=True,
            component_scores={},
            failure_category=None,
            stop_reason="completed",
            recorded_at=datetime.now(UTC),
        ),
        TrialRecord(
            task_id=task.id,
            family=task.family,
            split=task.split,
            trial=2,
            configuration="noop",
            fingerprint="fp",
            uncommitted=False,
            status="infra_error",
            passed=None,
            component_scores={},
            failure_category=None,
            stop_reason="infra_error",
            recorded_at=datetime.now(UTC),
        ),
    ]
    for record in existing:
        append_record(results, record)
    runner = EvalRunner(
        [task],
        RunnerConfig(configuration="noop", trials=2, concurrency=1),
        results_path=results,
        state_dir=tmp_path / "state",
    )
    # Replace the real Docker-based fingerprint with a deterministic one.
    runner._fingerprint_for = lambda _task: Fingerprint(  # type: ignore[method-assign]
        value="fp", dirty=False, components={}
    )
    plans = runner._plans(existing)
    assert [(plan.task.id, plan.trial) for plan in plans] == [(task.id, 2)]

    changed = list(existing)
    changed[0] = changed[0].model_copy(update={"fingerprint": "old"})
    changed[1] = changed[1].model_copy(update={"fingerprint": "old"})
    assert len(runner._plans(changed)) == 2


async def test_run_pauses_on_usage_limit_then_resumes_without_repeating(tmp_path: Path) -> None:
    task = load_tasks()[0]
    results = tmp_path / "trials.jsonl"
    state_dir = tmp_path / "state"
    calls: list[int] = []

    def responder(plan: TrialPlan):  # type: ignore[no-untyped-def]
        calls.append(plan.trial)
        if plan.trial == 2 and len(calls) == 2:
            return UsageLimitError("limit")
        return _record(plan)

    first = FakeRunner(
        [task],
        RunnerConfig(configuration="noop", trials=2, concurrency=1),
        results_path=results,
        state_dir=state_dir,
        responder=responder,
    )
    with pytest.raises(EvalPaused):
        await first.run()
    records = load_records(results)
    assert [record.trial for record in records] == [1]
    assert records[0].passed is True

    second = FakeRunner(
        [task],
        RunnerConfig(configuration="noop", trials=2, concurrency=1),
        results_path=results,
        state_dir=state_dir,
        responder=lambda plan: _record(plan),
    )
    written = await second.run()
    assert [record.trial for record in written] == [2]
    records = load_records(results)
    assert [record.trial for record in records] == [1, 2]

    assert await second.run() == []


async def test_run_marks_dirty_and_runs_concurrently(tmp_path: Path) -> None:
    tasks = load_tasks()[:2]
    results = tmp_path / "trials.jsonl"
    runner = FakeRunner(
        tasks,
        RunnerConfig(configuration="noop", trials=2, concurrency=2),
        results_path=results,
        state_dir=tmp_path / "state",
        responder=lambda plan: _record(plan, passed=False),
        fingerprint_value="fp-dirty",
        dirty=True,
    )
    written = await runner.run()
    assert len(written) == 4
    assert all(record.uncommitted for record in written)
    assert all(record.passed is False for record in written)
    assert len(load_records(results)) == 4


async def test_rotating_session_client_changes_session_each_request() -> None:
    from latch.models.base import ModelRequest
    from latch.models.scripted import ScriptedModel, ScriptedReply
    from latch_bench.runner import RotatingSessionClient

    inner = ScriptedModel([ScriptedReply(text="one"), ScriptedReply(text="two")])
    client = RotatingSessionClient(inner)
    request = ModelRequest(
        model="deepseek-v4.1-flash",
        messages=[],
        session_id="stable",
    )
    for _ in range(2):
        events = [event async for event in client.complete(request)]
        assert events
    assert len(inner.requests) == 2
    first_id = inner.requests[0].session_id
    second_id = inner.requests[1].session_id
    assert first_id != second_id
    assert first_id.startswith("stable-")
    assert second_id.startswith("stable-")
    await client.aclose()


def test_runner_records_harness_model_and_effort(tmp_path: Path) -> None:
    from latch_bench.opencode_harness import OpenCodeRunResult
    from latch_bench.runner import RunnerConfig, _RunTotals
    from latch_bench.task import load_tasks

    task = load_tasks()[0]
    runner = FakeRunner(
        [task],
        RunnerConfig(
            configuration="full",
            harness="opencode",
            model="muse-ember-1.1",
            reasoning_effort="max",
            label="opencode-muse-max",
        ),
        results_path=tmp_path / "trials.jsonl",
        state_dir=tmp_path / "state",
        responder=lambda plan: _record(plan),
    )
    plan = TrialPlan(
        task=task,
        trial=1,
        fingerprint=Fingerprint(value="fp", dirty=False, components={}),
    )
    record = runner._build_record(
        plan=plan,
        status="complete",
        passed=True,
        component_scores={},
        failure_category=None,
        totals=_RunTotals("completed", 1, 100, 10, 20, 0.001, 1.0),
        tool_error_count=0,
        session_id="s1",
        database_path=None,
        workspace_path=str(tmp_path),
    )
    assert record.harness == "opencode"
    assert record.model == "muse-ember-1.1"
    assert record.reasoning_effort == "max"
    assert record.configuration == "opencode-muse-max"
    assert OpenCodeRunResult is not None


async def test_opencode_trial_builds_record_and_uses_harness_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latch_bench.grader import GradeResult
    from latch_bench.opencode_harness import OpenCodeRunResult
    from latch_bench.runner import (
        EvalRunner,
        RunnerConfig,
        TrialPlan,
    )
    from latch_bench.task import load_tasks

    task = load_tasks()[0]
    runner = EvalRunner(
        [task],
        RunnerConfig(
            configuration="full",
            harness="opencode",
            model="muse-ember-1.1",
            reasoning_effort="max",
            label="opencode-muse-max",
        ),
        results_path=tmp_path / "trials.jsonl",
        state_dir=tmp_path / "state",
        api_key="test-key",
    )
    runner._fingerprint_for = lambda _task: Fingerprint(  # type: ignore[method-assign]
        value="fp", dirty=False, components={}
    )

    class FakeEnv:
        def __init__(self) -> None:
            self.workspace = None

        async def run_trial(self, **kwargs):  # type: ignore[no-untyped-def]
            self.workspace = Path(kwargs["workspace"])
            (self.workspace / "edited.txt").write_text("ok\n", encoding="utf-8")
            return OpenCodeRunResult(
                stop_reason="completed",
                steps=2,
                input_tokens=100,
                output_tokens=20,
                cached_tokens=10,
                cost_usd=0.001,
                wall_time_s=1.5,
                tool_error_count=1,
                session_id="osess",
                error=None,
                uncached_input_tokens_per_request=12.5,
                missed_reuse_tokens_per_request=3.5,
            )

    async def fake_grade(plan, workspace):  # type: ignore[no-untyped-def]
        return GradeResult(True, None, {"ok": True})

    env = FakeEnv()
    runner._opencode_env = env  # type: ignore[assignment]
    monkeypatch.setattr(runner, "_grade_workspace", fake_grade)
    plan = TrialPlan(
        task=task,
        trial=1,
        fingerprint=Fingerprint(value="fp", dirty=False, components={}),
    )
    record = await runner._run_opencode_trial(plan)
    assert record.harness == "opencode"
    assert record.model == "muse-ember-1.1"
    assert record.reasoning_effort == "max"
    assert record.session_id == "osess"
    assert record.passed is True
    assert record.steps == 2
    assert record.tool_error_count == 1
    assert record.database_path is None
    assert record.uncached_input_tokens_per_request == 12.5
    assert record.missed_reuse_tokens_per_request == 3.5
    assert env.workspace is not None and (env.workspace / "edited.txt").exists()


async def test_both_harnesses_receive_the_same_bench_instruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latch_bench import runner as runner_module
    from latch_bench.grader import GradeResult
    from latch_bench.opencode_harness import OpenCodeRunResult
    from latch_bench.task import BENCH_RULES, bench_instruction

    task = load_tasks()[0]
    latch_seen: dict[str, object] = {}
    opencode_seen: dict[str, object] = {}

    class FakeSandbox:
        def __init__(self, **kwargs: object) -> None:
            self.workspace = Path(str(kwargs["workspace"]))

        async def start(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def state_hash(self) -> str:
            return "hash"

    async def fake_run_loop(**kwargs: object):  # type: ignore[no-untyped-def]
        from latch.core.loop import RunResult

        latch_seen.update(kwargs)
        log = kwargs["log"]
        return RunResult(
            session_id=log.session_id,  # type: ignore[union-attr]
            database_path=log.db_path,  # type: ignore[union-attr]
            stop_reason="completed",
            final_text="done",
            steps=1,
            input_tokens=10,
            output_tokens=5,
            cached_tokens=0,
            cost_usd=0.001,
            duration_ms=1,
        )

    class FakeEnv:
        async def run_trial(self, **kwargs: object) -> OpenCodeRunResult:
            opencode_seen.update(kwargs)
            return OpenCodeRunResult(
                stop_reason="completed",
                steps=1,
                input_tokens=10,
                output_tokens=5,
                cached_tokens=0,
                cost_usd=0.001,
                wall_time_s=1.0,
                tool_error_count=0,
                session_id="osess",
                error=None,
                uncached_input_tokens_per_request=12.5,
                missed_reuse_tokens_per_request=3.5,
            )

    async def fake_grade(plan: TrialPlan, workspace: Path) -> GradeResult:
        del plan, workspace
        return GradeResult(True, None, {})

    monkeypatch.setattr(runner_module, "ContainerSandbox", FakeSandbox)
    monkeypatch.setattr(runner_module, "run_loop", fake_run_loop)
    plan = TrialPlan(
        task=task,
        trial=1,
        fingerprint=Fingerprint(value="fp", dirty=False, components={}),
    )
    latch_runner = EvalRunner(
        [task],
        RunnerConfig(configuration="full", harness="latch"),
        results_path=tmp_path / "latch.jsonl",
        state_dir=tmp_path / "state-latch",
        api_key="test-key",
    )
    latch_runner._fingerprint_for = lambda _task: plan.fingerprint  # type: ignore[method-assign]
    monkeypatch.setattr(latch_runner, "_grade_workspace", fake_grade)
    await latch_runner._run_model_trial(plan)

    opencode_runner = EvalRunner(
        [task],
        RunnerConfig(configuration="full", harness="opencode"),
        results_path=tmp_path / "opencode.jsonl",
        state_dir=tmp_path / "state-opencode",
        api_key="test-key",
    )
    opencode_runner._fingerprint_for = lambda _task: plan.fingerprint  # type: ignore[method-assign]
    monkeypatch.setattr(opencode_runner, "_grade_workspace", fake_grade)
    opencode_runner._opencode_env = FakeEnv()  # type: ignore[assignment]
    await opencode_runner._run_opencode_trial(plan)

    expected = bench_instruction(task)
    assert expected == f"{task.instruction.rstrip()}\n\n{BENCH_RULES}"
    assert latch_seen["user_task"] == expected
    assert isinstance(latch_seen["client"], RetryingModelClient)
    assert opencode_seen["instruction"] == expected
    assert str(latch_seen["user_task"]).encode() == str(
        opencode_seen["instruction"]
    ).encode()


def test_latch_cache_metrics_use_recorded_request_tokens(tmp_path: Path) -> None:
    from latch.core.events import (
        ContextEditedEvent,
        ModelResponseEvent,
    )
    from latch.core.session import SessionStore
    from latch_bench.runner import _latch_request_cache_metrics

    store = SessionStore(tmp_path / "events.db", session_id="s1")
    for input_tokens, cached_tokens in ((1000, 0), (1200, 700)):
        store.emit(
            ModelResponseEvent,
            text="x",
            reasoning_text=None,
            tool_calls=[],
            finish_reason="stop",
            input_tokens=input_tokens,
            output_tokens=10,
            cached_tokens=cached_tokens,
            cost_usd=0.001,
            latency_ms=1,
        )
    store.emit(
        ContextEditedEvent,
        action="compacted",
        description="summary",
        tokens_before=2000,
        tokens_after=1000,
        input_tokens=500,
        output_tokens=50,
        cached_tokens=100,
        cost_usd=0.001,
    )
    store.emit(
        ContextEditedEvent,
        action="cleared",
        description="clear",
        tokens_before=2000,
        tokens_after=1000,
    )
    events = store.events()
    uncached, missed = _latch_request_cache_metrics(events)
    assert uncached == pytest.approx((1000 + 500 + 400) / 3)
    assert missed == pytest.approx((300 + 400) / 2)
