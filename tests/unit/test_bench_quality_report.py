from datetime import UTC, datetime

import pytest

from latch_bench.report import render_html, render_markdown
from latch_bench.runner import TrialRecord
from latch_bench.stats import quality_paired_comparison, quality_slices


def _quality(
    strength: float,
    redundancy: float | None,
    test_count: int,
    uninformative: int = 0,
) -> dict[str, float | int | None]:
    return {
        "strength": strength,
        "redundancy": redundancy,
        "needed_tests": 0,
        "test_count": test_count,
        "test_lines": 10,
        "quality_caught": 1,
        "quality_total": 1,
        "uninformative": uninformative,
    }


def _record(
    task_id: str,
    trial: int,
    passed: bool,
    *,
    configuration: str = "latch-deepseek-v4.1-flash",
    harness: str = "latch",
    model: str = "deepseek-v4.1-flash",
    family: str = "write_tests",
    quality: dict[str, float | int | None] | None = None,
    dirty: bool = False,
    status: str = "complete",
) -> TrialRecord:
    return TrialRecord(
        task_id=task_id,
        family=family,
        split="dev",
        trial=trial,
        configuration=configuration,
        harness=harness,
        model=model,
        fingerprint="fp",
        uncommitted=dirty,
        status=status,  # type: ignore[arg-type]
        passed=passed if status == "complete" else None,
        component_scores={},
        failure_category=None if passed else "tests_fail",
        stop_reason="completed" if status == "complete" else "infra_error",
        quality=quality if passed else None,
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_quality_slices_hand_computed_with_failing_zero_and_unscored() -> None:
    records = [
        _record(
            "t1",
            1,
            True,
            quality=_quality(0.8, 0.5, 4, 2),
        ),
        _record(
            "t1",
            2,
            True,
            quality=_quality(1.0, 0.25, 2, 0),
        ),
        _record("t1", 3, False),
        _record(
            "t2",
            1,
            True,
            quality=_quality(0.5, 0.75, 4, 1),
        ),
        _record("t2", 2, True, quality=None),
        _record(
            "t3",
            1,
            True,
            family="reduce_bloat",
            quality=_quality(1.0, 0.0, 5, 1),
        ),
        _record("t3", 2, False, family="reduce_bloat"),
        _record("t1", 4, True, quality=_quality(0.0, 0.0, 99), dirty=True),
        _record("t1", 5, False, status="infra_error"),
        _record(
            "r1",
            1,
            True,
            family="repair_test",
            quality=_quality(0.0, 0.0, 99),
        ),
    ]
    slices = {item.scope: item for item in quality_slices(records, "latch-deepseek-v4.1-flash")}
    assert list(slices) == ["all", "write_tests", "reduce_bloat"]
    overall = slices["all"]
    assert overall.task_count == 3
    assert overall.strength_tasks == 3
    assert overall.strength_mean == pytest.approx(1.6 / 3)
    assert overall.strength_median == pytest.approx(0.5)
    assert overall.redundancy_tasks == 3
    assert overall.redundancy_mean == pytest.approx(1.125 / 3)
    assert overall.redundancy_median == pytest.approx(0.375)
    assert overall.test_count_tasks == 3
    assert overall.test_count_mean == pytest.approx(4.0)
    assert overall.test_count_median == pytest.approx(4.0)
    assert overall.uninformative == 4
    assert overall.unscored_passing == 1
    write = slices["write_tests"]
    assert write.task_count == 2
    assert write.strength_mean == pytest.approx(0.55)
    assert write.redundancy_mean == pytest.approx(0.5625)
    assert write.test_count_mean == pytest.approx(3.5)
    assert write.uninformative == 3
    assert write.unscored_passing == 1
    reduce = slices["reduce_bloat"]
    assert reduce.task_count == 1
    assert reduce.strength_mean == pytest.approx(0.5)
    assert reduce.redundancy_mean == pytest.approx(0.0)
    assert reduce.test_count_mean == pytest.approx(5.0)
    assert reduce.uninformative == 1
    assert reduce.unscored_passing == 0


def test_quality_paired_comparison_hand_computed() -> None:
    latch = [
        _record(
            "t1",
            1,
            True,
            quality=_quality(0.5, 0.6, 4),
        ),
        _record("t1", 2, False),
        _record(
            "t2",
            1,
            True,
            quality=_quality(0.5, 0.5, 4),
        ),
        _record(
            "t3",
            1,
            True,
            quality=_quality(1.0, 0.2, 3),
        ),
        _record("t4", 1, False),
        _record("t5", 1, False),
    ]
    opencode = [
        _record(
            "t1",
            1,
            True,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
            quality=_quality(1.0, 0.4, 2),
        ),
        _record(
            "t2",
            1,
            True,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
            quality=_quality(0.5, 0.5, 4),
        ),
        _record(
            "t3",
            1,
            False,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
        ),
        _record(
            "t4",
            1,
            True,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
            quality=_quality(1.0, 0.8, 8),
        ),
        _record(
            "t5",
            1,
            False,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
        ),
    ]
    comparison = quality_paired_comparison(latch, opencode)
    assert comparison is not None
    assert comparison.strength is not None
    assert comparison.strength.tasks == 5
    assert comparison.strength.mean_difference == pytest.approx(0.15)
    assert comparison.redundancy is not None
    assert comparison.redundancy.tasks == 2
    assert comparison.redundancy.mean_difference == pytest.approx(-0.1)
    assert comparison.redundancy.is_real is False
    assert comparison.test_count is not None
    assert comparison.test_count.tasks == 2
    assert comparison.test_count.mean_difference == pytest.approx(-1.0)
    assert comparison.test_count.is_real is False
    assert quality_paired_comparison(latch, []) is None


def test_report_renders_quality_tables_when_scores_exist() -> None:
    latch = [
        _record(
            "t1",
            1,
            True,
            quality=_quality(0.8, 0.5, 4, 2),
        ),
        _record(
            "t1",
            2,
            True,
            quality=_quality(1.0, 0.25, 2, 0),
        ),
        _record("t1", 3, False),
        _record(
            "t2",
            1,
            True,
            family="reduce_bloat",
            quality=_quality(0.5, 0.75, 4, 1),
        ),
        _record("t2", 2, True, family="reduce_bloat", quality=None),
    ]
    opencode = [
        _record(
            "t1",
            1,
            True,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
            quality=_quality(0.5, 0.25, 3, 0),
        ),
        _record(
            "t1",
            2,
            False,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
        ),
        _record(
            "t2",
            1,
            True,
            configuration="opencode-deepseek-v4.1-flash",
            harness="opencode",
            family="reduce_bloat",
            quality=_quality(0.5, 0.5, 2, 0),
        ),
    ]
    configs = ["latch-deepseek-v4.1-flash", "opencode-deepseek-v4.1-flash"]
    markdown = render_markdown(latch + opencode, configurations=configs, pilot=False)
    assert "Suite quality" in markdown
    assert "| all | 2 |" in markdown
    assert "| write_tests | 1 |" in markdown
    assert "| reduce_bloat | 1 |" in markdown
    assert "Strength avg" in markdown
    assert "Redundancy median" in markdown
    assert "Test count median" in markdown
    assert "Uninformative" in markdown
    assert "Unscored passing" in markdown
    assert "Suite quality comparisons" in markdown
    assert "OpenCode vs Latch: deepseek-v4.1-flash" in markdown
    assert "Strength tasks" in markdown
    assert "Solved tasks" in markdown
    html = render_html(latch + opencode, configurations=configs, pilot=False)
    assert "Suite quality" in html
    assert "Suite quality comparisons" in html
    assert "OpenCode vs Latch: deepseek-v4.1-flash" in html
    assert "<td>write_tests</td>" in html
    assert "Unscored passing" in html

    without_quality = [
        record.model_copy(update={"quality": None})
        for record in latch + opencode
    ]
    assert "Suite quality" not in render_markdown(
        without_quality, configurations=configs, pilot=False
    )
    assert "Suite quality" not in render_html(
        without_quality, configurations=configs, pilot=False
    )
