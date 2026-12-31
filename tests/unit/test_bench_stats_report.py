from datetime import UTC, datetime

from latch_bench.report import render_markdown
from latch_bench.runner import TrialRecord
from latch_bench.stats import (
    bootstrap_task_interval,
    paired_comparison,
    slice_summaries,
    summarize,
    task_pass_rates,
)


def _record(
    task_id: str,
    trial: int,
    passed: bool,
    *,
    configuration: str = "full",
    cost: float = 0.01,
    steps: int = 3,
    tokens: int = 100,
    wall: float = 1.0,
    status: str = "complete",
    dirty: bool = False,
    failure: str | None = None,
    family: str = "write_tests",
    split: str = "dev",
    task_source: str = "project",
    cached_tokens: int = 0,
    uncached_per_request: float | None = None,
    missed_per_request: float | None = None,
    cost_incomplete: bool = False,
) -> TrialRecord:
    return TrialRecord(
        task_id=task_id,
        family=family,
        split=split,
        trial=trial,
        configuration=configuration,
        task_source=task_source,
        fingerprint="fp",
        uncommitted=dirty,
        status=status,  # type: ignore[arg-type]
        passed=passed if status == "complete" else None,
        component_scores={},
        failure_category=failure if not passed else None,
        stop_reason="completed" if status == "complete" else "infra_error",
        steps=steps,
        input_tokens=tokens,
        output_tokens=0,
        cached_tokens=cached_tokens,
        uncached_input_tokens_per_request=uncached_per_request,
        missed_reuse_tokens_per_request=missed_per_request,
        cost_usd=cost,
        cost_incomplete=cost_incomplete,
        wall_time_s=wall,
        error="boom" if status == "infra_error" else None,
        recorded_at=datetime.now(UTC),
    )


def test_bootstrap_interval_resamples_tasks_not_trials() -> None:
    one_task = [1.0]
    assert bootstrap_task_interval(one_task, resamples=200) == (1.0, 1.0)
    low, high = bootstrap_task_interval([1.0, 1.0, 0.0, 0.0], resamples=2000, seed=1)
    assert 0.0 <= low < 0.5 < high <= 1.0
    assert bootstrap_task_interval([], resamples=10) == (0.0, 0.0)
    assert bootstrap_task_interval(
        [0.5, 0.8], resamples=500, seed=7
    ) == bootstrap_task_interval([0.5, 0.8], resamples=500, seed=7)


def test_task_pass_rates_and_paired_comparison() -> None:
    a = [
        _record("t1", 1, False),
        _record("t1", 2, False),
        _record("t2", 1, True),
        _record("t2", 2, True),
    ]
    b = [
        _record("t1", 1, True),
        _record("t1", 2, True),
        _record("t2", 1, True),
        _record("t2", 2, True),
    ]
    assert task_pass_rates(a) == {"t1": 0.0, "t2": 1.0}
    comparison = paired_comparison(a, b, resamples=500, seed=0)
    assert comparison is not None
    assert comparison.tasks == 2
    assert comparison.mean_difference == 0.5
    assert comparison.is_real is False
    always = paired_comparison(b, b, resamples=100, seed=0)
    assert always is not None
    assert always.mean_difference == 0.0
    assert always.is_real is False
    assert paired_comparison(a, [_record("t3", 1, True)]) is None


def test_summarize_excludes_dirty_and_separates_infra() -> None:
    records = [
        _record("t1", 1, True, cost=0.01, steps=2, tokens=100),
        _record("t1", 2, False, cost=0.03, steps=4, tokens=300, failure="tests_fail"),
        _record("t2", 1, True, cost=0.02, steps=6, tokens=200),
        _record("t2", 2, True, cost=0.02, steps=8, tokens=400),
        _record("t3", 1, True, dirty=True, cost=99.0),
        _record("t4", 1, False, status="infra_error", cost=0.0),
    ]
    summary = summarize(records, configuration="full", resamples=500, seed=1)
    assert summary.task_count == 2
    assert summary.trial_count == 4
    assert summary.pass_rate == 0.75
    assert summary.ci_low <= summary.pass_rate <= summary.ci_high
    assert summary.reliability == 0.5
    assert summary.cost_per_trial == 0.02
    assert summary.cost_per_solved_task == (0.08 / 3)
    assert summary.median_steps == 5.0
    assert summary.median_tokens == 250.0
    assert summary.median_cached_tokens == 0.0
    assert summary.failure_categories == {"tests_fail": 1}
    assert summary.stop_reasons == {"completed": 4}
    assert summary.excluded_dirty == 1
    assert summary.infra_errors == 1
    assert summary.per_task[0].task_id == "t1"
    assert summary.per_task[0].pass_rate == 0.5

    empty = summarize([], configuration="full")
    assert empty.task_count == 0
    assert empty.cost_per_trial is None


def test_report_renders_pilot_summary_and_exclusions() -> None:
    records = [
        _record("t1", 1, True, cost=0.01),
        _record("t1", 2, False, failure="mutants_survived"),
        _record("t2", 1, True, dirty=True),
        _record("t3", 1, False, status="infra_error"),
    ]
    markdown = render_markdown(records, configurations=["full"])
    assert "Pilot" in markdown
    assert "Pass rate:" in markdown
    assert "t1" in markdown
    assert "mutants_survived" in markdown
    assert "Excluded dirty trials: 1" in markdown
    assert "Infrastructure errors: 1" in markdown
    assert "Cost per trial" in markdown
    assert render_markdown([]).startswith("# Latch benchmark report")


def test_report_shows_regraded_record_count() -> None:
    from latch_bench.report import render_html

    original = _record("t1", 1, True, cost=0.01)
    regraded = original.model_copy(
        update={
            "regraded_at": datetime.now(UTC),
            "regrade_commit": "abc123",
        }
    )
    second = _record("t2", 1, True, cost=0.02).model_copy(
        update={
            "regraded_at": datetime.now(UTC),
            "regrade_commit": "abc123",
        }
    )
    markdown = render_markdown([original, regraded, second], configurations=["full"])
    assert "Regraded records: 2" in markdown
    assert "Regraded records" not in render_markdown(
        [original], configurations=["full"]
    )
    html = render_html([original, regraded, second], configurations=["full"])
    assert "<li>Regraded records: 2</li>" in html
    assert "Regraded records" not in render_html([original], configurations=["full"])


def test_report_compares_pass_and_cost_with_intervals() -> None:
    base = [_record(f"t{number}", 1, False, cost=0.03) for number in range(6)]
    better = [
        _record(f"t{number}", 1, True, cost=0.01, configuration="feature")
        for number in range(6)
    ]
    comparison = paired_comparison(base, better, resamples=300, seed=0)
    assert comparison is not None
    assert comparison.mean_difference == 1.0
    assert comparison.is_real is True
    assert round(comparison.cost_mean_difference, 6) == -0.02
    assert comparison.cost_is_real is True
    markdown = render_markdown(base + better, configurations=["full", "feature"], pilot=False)
    assert "Configuration comparisons" in markdown
    assert "Pass diff" in markdown
    assert "Cost diff" in markdown
    assert "real difference" in markdown
    assert "$-0.020000" in markdown

    mixed_full = [
        _record("t1", 1, False, cost=0.03),
        _record("t2", 1, True, cost=0.01),
    ]
    mixed_feature = [
        _record("t1", 1, True, cost=0.01, configuration="feature"),
        _record("t2", 1, False, cost=0.03, configuration="feature"),
    ]
    weak = paired_comparison(mixed_full, mixed_feature, resamples=100, seed=0)
    assert weak is not None
    assert weak.is_real is False
    assert weak.cost_is_real is False
    weak_report = render_markdown(
        mixed_full + mixed_feature, configurations=["full", "feature"], pilot=False
    )
    assert "not measurable at this sample size" in weak_report


def test_html_report_links_trials_and_renders_traces(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from latch.core.events import (
        ModelRequestEvent,
        ModelResponseEvent,
        SessionFinishedEvent,
        SessionStartedEvent,
        UserMessageEvent,
    )
    from latch.core.session import SessionStore, read_events
    from latch_bench.report import render_html

    store = SessionStore(tmp_path / "trace.db", session_id="s1")
    store.emit(
        SessionStartedEvent,
        system_prompt="sys",
        tool_definitions=[],
        config={"model": "deepseek-v4.1-flash"},
        fingerprint="fp",
    )
    store.emit(UserMessageEvent, text="fix tests", origin="human")
    store.emit(
        ModelRequestEvent,
        model="deepseek-v4.1-flash",
        message_count=2,
        estimated_input_tokens=10,
        attempt=1,
    )
    store.emit(
        ModelResponseEvent,
        text="done",
        reasoning_text=None,
        tool_calls=[],
        finish_reason="stop",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.001,
        latency_ms=20,
    )
    store.emit(
        SessionFinishedEvent,
        stop_reason="completed",
        steps=1,
        input_tokens=10,
        output_tokens=5,
        cached_tokens=0,
        cost_usd=0.001,
        duration_ms=20,
    )
    events = read_events(store.db_path, "s1")
    passed = _record("t<1>", 1, True, cost=0.01).model_copy(
        update={"session_id": "s1", "database_path": str(store.db_path)}
    )
    failed = _record("t<1>", 1, False, cost=0.02, failure="tests_fail").model_copy(
        update={"configuration": "feature"}
    )
    html = render_html(
        [passed, failed],
        configurations=["full", "feature"],
        pilot=False,
        traces={"s1": events},
    )
    assert html.startswith("<!doctype html>")
    assert "Configuration comparisons" in html
    assert "Pass result" in html
    assert "Cost result" in html
    assert "t&lt;1&gt;" in html
    assert 'href="#trace-trial-full-t-1-t1-0"' in html
    assert 'id="trace-trial-full-t-1-t1-0"' in html
    assert "step 1" in html
    assert "Trace events are not available" in html
    assert "tests_fail" in html
    assert "$0.010000" in html
    assert "Median cached tokens" in html


def test_slices_report_by_split_family_and_source() -> None:
    records = [
        _record("p1", 1, True, cost=0.02, split="dev", family="write_tests"),
        _record("p2", 1, False, cost=0.06, split="dev", family="write_tests"),
        _record("p3", 1, True, cost=0.04, split="heldout", family="repair_test"),
        _record(
            "r1",
            1,
            True,
            cost=0.08,
            split="heldout",
            family="repair_test",
            task_source="real",
        ),
    ]
    slices = slice_summaries(records, configuration="full", resamples=200)
    by_key = {(item.dimension, item.value): item for item in slices}
    assert by_key[("split", "dev")].task_count == 2
    assert by_key[("split", "dev")].pass_rate == 0.5
    assert by_key[("split", "dev")].trial_count == 2
    assert by_key[("split", "dev")].cost_per_trial == 0.04
    assert by_key[("split", "dev")].cost_per_solved_task == 0.08
    assert by_key[("source", "real")].task_count == 1
    assert by_key[("source", "project")].task_count == 3
    assert by_key[("family", "repair_test")].task_count == 2
    markdown = render_markdown(records, configurations=["full"], pilot=False)
    assert "### Slices" in markdown
    assert "| source | real |" in markdown
    assert "Cost per solved task" in markdown
    assert slice_summaries(records, configuration="empty") == ()


def test_report_adds_harness_and_model_planned_comparisons() -> None:
    records = []
    for model in ("deepseek-v4.1-flash", "glm-5.3-flash"):
        for harness in ("latch", "opencode"):
            label = f"{harness}-{model}"
            for index in range(4):
                record = _record(
                    f"t{index}",
                    1,
                    passed=(harness == "latch" or model == "glm-5.3-flash"),
                    cost=0.01 if harness == "latch" else 0.02,
                    configuration=label,
                ).model_copy(update={"harness": harness, "model": model})
                records.append(record)
    configs = [
        f"{harness}-{model}"
        for model in ("deepseek-v4.1-flash", "glm-5.3-flash")
        for harness in ("latch", "opencode")
    ]
    markdown = render_markdown(records, configurations=configs, pilot=False)
    assert "## Planned comparisons" in markdown
    assert "OpenCode vs Latch: deepseek-v4.1-flash" in markdown
    assert "glm-5.3-flash vs deepseek-v4.1-flash (latch)" in markdown
    assert "glm-5.3-flash vs deepseek-v4.1-flash (opencode)" in markdown
    from latch_bench.report import render_html

    html = render_html(records, configurations=configs, pilot=False)
    assert "Planned comparisons" in html
    assert "OpenCode vs Latch: deepseek-v4.1-flash" in html


def test_cache_metrics_hand_worked_example() -> None:
    from latch_bench.stats import request_cache_metrics

    requests = [(1000, 0), (1200, 700), (1100, 800)]
    uncached, missed = request_cache_metrics(requests)
    assert uncached == (1000 + 500 + 300) / 3
    assert missed == (300 + 300) / 2
    assert request_cache_metrics([(100, 0), (120, 100)]) == (60.0, 0.0)
    assert request_cache_metrics([(100, 20)]) == (80.0, None)
    assert request_cache_metrics([]) == (None, None)


def test_summary_and_reports_show_cache_measures_next_to_hit_rate() -> None:
    from latch_bench.report import render_html

    records = [
        _record(
            "t1",
            1,
            True,
            tokens=1000,
            cached_tokens=500,
            uncached_per_request=200.0,
            missed_per_request=50.0,
            cost_incomplete=True,
        ),
        _record(
            "t2",
            1,
            True,
            tokens=1000,
            cached_tokens=500,
            uncached_per_request=400.0,
            missed_per_request=150.0,
        ),
    ]
    summary = summarize(records, configuration="full")
    assert summary.cache_hit_rate == 0.5
    assert summary.uncached_input_tokens_per_request == 300.0
    assert summary.missed_reuse_tokens_per_request == 100.0
    assert summary.cost_incomplete == 1
    markdown = render_markdown(records, configurations=["full"])
    assert "Cache hit rate: 50.0%" in markdown
    assert "Uncached input tokens per request: 300.0" in markdown
    assert "Missed reuse tokens per request: 100.0" in markdown
    assert "Cost incomplete trials: 1" in markdown
    html = render_html(records, configurations=["full"])
    assert "Cache hit rate: 50.0%" in html
    assert "Uncached input tokens per request: 300.0" in html
    assert "Missed reuse tokens per request: 100.0" in html
    assert "Cost incomplete trials: 1" in html
