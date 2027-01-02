from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from latch_bench.runner import TrialRecord

from latch_bench.task import QUALITY_FAMILIES


@dataclass(frozen=True)
class TaskSummary:
    task_id: str
    family: str | None
    split: str | None
    trials: int
    passes: int
    pass_rate: float
    avg_cost_usd: float


@dataclass(frozen=True)
class ConfigSummary:
    configuration: str
    task_count: int
    trial_count: int
    pass_rate: float
    ci_low: float
    ci_high: float
    reliability: float
    cost_per_trial: float | None
    cost_per_solved_task: float | None
    median_steps: float | None
    median_tokens: float | None
    median_cached_tokens: float | None
    median_wall_time_s: float | None
    cache_hit_rate: float | None
    uncached_input_tokens_per_request: float | None
    missed_reuse_tokens_per_request: float | None
    cost_incomplete: int
    failure_categories: dict[str, int]
    stop_reasons: dict[str, int]
    per_task: tuple[TaskSummary, ...]
    excluded_dirty: int
    infra_errors: int


@dataclass(frozen=True)
class SliceSummary:
    dimension: str
    value: str
    task_count: int
    trial_count: int
    pass_rate: float
    ci_low: float
    ci_high: float
    cost_per_trial: float
    cost_per_solved_task: float | None


@dataclass(frozen=True)
class PairedComparison:
    tasks: int
    mean_difference: float
    ci_low: float
    ci_high: float
    is_real: bool
    cost_mean_difference: float
    cost_ci_low: float
    cost_ci_high: float
    cost_is_real: bool


def request_cache_metrics(
    requests: Sequence[tuple[int, int]],
) -> tuple[float | None, float | None]:
    if not requests:
        return None, None
    uncached_total = sum(
        input_tokens - cached_tokens for input_tokens, cached_tokens in requests
    )
    uncached = uncached_total / len(requests)
    missed_values = [
        max(0, min(previous_input, current_input) - current_cached)
        for (previous_input, _previous_cached), (
            current_input,
            current_cached,
        ) in zip(requests, requests[1:], strict=False)
    ]
    missed = sum(missed_values) / len(missed_values) if missed_values else None
    return float(uncached), missed


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_task_interval(
    task_rates: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    if not task_rates:
        return 0.0, 0.0
    rng = random.Random(seed)
    count = len(task_rates)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += task_rates[rng.randrange(count)]
        means.append(total / count)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low = max(0.0, min(1.0, _percentile(means, alpha)))
    high = max(0.0, min(1.0, _percentile(means, 1.0 - alpha)))
    return low, high


def task_pass_rates(records: Sequence[TrialRecord]) -> dict[str, float]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        if record.status == "complete" and record.passed is not None:
            grouped[record.task_id].append(record.passed)
    return {
        task_id: sum(values) / len(values)
        for task_id, values in sorted(grouped.items())
        if values
    }


def task_avg_costs(records: Sequence[TrialRecord]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if record.status == "complete" and record.passed is not None:
            grouped[record.task_id].append(record.cost_usd)
    return {
        task_id: sum(values) / len(values)
        for task_id, values in sorted(grouped.items())
        if values
    }


def paired_comparison(
    records_a: Sequence[TrialRecord],
    records_b: Sequence[TrialRecord],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> PairedComparison | None:
    rates_a = task_pass_rates(records_a)
    rates_b = task_pass_rates(records_b)
    common = sorted(set(rates_a) & set(rates_b))
    if not common:
        return None
    costs_a = task_avg_costs(records_a)
    costs_b = task_avg_costs(records_b)
    differences = [rates_b[task_id] - rates_a[task_id] for task_id in common]
    cost_differences = [
        costs_b.get(task_id, 0.0) - costs_a.get(task_id, 0.0) for task_id in common
    ]
    mean_difference = sum(differences) / len(differences)
    cost_mean_difference = sum(cost_differences) / len(cost_differences)
    rng = random.Random(seed)
    pass_means: list[float] = []
    cost_means: list[float] = []
    for _ in range(resamples):
        pass_total = 0.0
        cost_total = 0.0
        for _ in range(len(differences)):
            index = rng.randrange(len(differences))
            pass_total += differences[index]
            cost_total += cost_differences[index]
        pass_means.append(pass_total / len(differences))
        cost_means.append(cost_total / len(cost_differences))
    pass_means.sort()
    cost_means.sort()
    alpha = (1.0 - confidence) / 2.0
    low = _percentile(pass_means, alpha)
    high = _percentile(pass_means, 1.0 - alpha)
    cost_low = _percentile(cost_means, alpha)
    cost_high = _percentile(cost_means, 1.0 - alpha)
    return PairedComparison(
        tasks=len(common),
        mean_difference=mean_difference,
        ci_low=low,
        ci_high=high,
        is_real=low > 0.0 or high < 0.0,
        cost_mean_difference=cost_mean_difference,
        cost_ci_low=cost_low,
        cost_ci_high=cost_high,
        cost_is_real=cost_low > 0.0 or cost_high < 0.0,
    )


def filter_clean(
    records: Sequence[TrialRecord], configuration: str
) -> list[TrialRecord]:
    return [
        record
        for record in records
        if record.configuration == configuration
        and record.status == "complete"
        and not record.uncommitted
    ]


def _slice_value(record: TrialRecord, dimension: str) -> str:
    if dimension == "split":
        return record.split
    if dimension == "family":
        return record.family
    return record.task_source


def slice_summaries(
    records: Sequence[TrialRecord],
    *,
    configuration: str,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[SliceSummary, ...]:
    clean = filter_clean(records, configuration)
    if not clean:
        return ()
    dimensions = ("split", "family", "source")
    result: list[SliceSummary] = []
    for dimension in dimensions:
        values = sorted({_slice_value(record, dimension) for record in clean})
        for value in values:
            group = [
                record
                for record in clean
                if _slice_value(record, dimension) == value
            ]
            by_task: dict[str, list[TrialRecord]] = defaultdict(list)
            for record in group:
                by_task[record.task_id].append(record)
            rates = [
                sum(1 for record in task_records if record.passed) / len(task_records)
                for task_records in by_task.values()
            ]
            ci_low, ci_high = bootstrap_task_interval(
                rates,
                confidence=confidence,
                resamples=resamples,
                seed=seed,
            )
            total_cost = sum(record.cost_usd for record in group)
            passed_trials = sum(1 for record in group if record.passed)
            result.append(
                SliceSummary(
                    dimension=dimension,
                    value=value,
                    task_count=len(by_task),
                    trial_count=len(group),
                    pass_rate=sum(rates) / len(rates),
                    ci_low=ci_low,
                    ci_high=ci_high,
                    cost_per_trial=total_cost / len(group),
                    cost_per_solved_task=(
                        total_cost / passed_trials if passed_trials else None
                    ),
                )
            )
    return tuple(result)


def summarize(
    records: Sequence[TrialRecord],
    *,
    configuration: str,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> ConfigSummary:
    config_records = [r for r in records if r.configuration == configuration]
    complete = [r for r in config_records if r.status == "complete"]
    dirty = [r for r in complete if r.uncommitted]
    clean = [r for r in complete if not r.uncommitted]
    infra_errors = sum(1 for r in config_records if r.status == "infra_error")
    if not clean:
        return ConfigSummary(
            configuration=configuration,
            task_count=0,
            trial_count=0,
            pass_rate=0.0,
            ci_low=0.0,
            ci_high=0.0,
            reliability=0.0,
            cost_per_trial=None,
            cost_per_solved_task=None,
            median_steps=None,
            median_tokens=None,
            median_cached_tokens=None,
            median_wall_time_s=None,
            cache_hit_rate=None,
            uncached_input_tokens_per_request=None,
            missed_reuse_tokens_per_request=None,
            cost_incomplete=0,
            failure_categories={},
            stop_reasons={},
            per_task=(),
            excluded_dirty=len(dirty),
            infra_errors=infra_errors,
        )
    grouped: dict[str, list[TrialRecord]] = defaultdict(list)
    for record in clean:
        grouped[record.task_id].append(record)
    task_rows: list[TaskSummary] = []
    task_rates: list[float] = []
    reliability_count = 0
    for task_id, task_records in sorted(grouped.items()):
        task_records.sort(key=lambda item: item.trial)
        passes = sum(1 for item in task_records if item.passed)
        rate = passes / len(task_records)
        task_rates.append(rate)
        if all(item.passed for item in task_records):
            reliability_count += 1
        first = task_records[0]
        avg_cost = (
            sum(item.cost_usd for item in task_records) / len(task_records)
            if task_records
            else 0.0
        )
        task_rows.append(
            TaskSummary(
                task_id=task_id,
                family=first.family,
                split=first.split,
                trials=len(task_records),
                passes=passes,
                pass_rate=rate,
                avg_cost_usd=avg_cost,
            )
        )
    pass_rate = sum(task_rates) / len(task_rates)
    ci_low, ci_high = bootstrap_task_interval(
        task_rates,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    total_cost = sum(item.cost_usd for item in clean)
    passed_trials = sum(1 for item in clean if item.passed)
    failure_categories = Counter(
        item.failure_category
        for item in clean
        if not item.passed and item.failure_category
    )
    stop_reasons = Counter(item.stop_reason for item in clean)
    median_steps = statistics.median(item.steps for item in clean)
    median_tokens = statistics.median(
        item.input_tokens + item.output_tokens for item in clean
    )
    median_cached_tokens = statistics.median(item.cached_tokens for item in clean)
    median_wall = statistics.median(
        item.wall_time_s - item.provider_wait_s for item in clean
    )
    total_input_tokens = sum(item.input_tokens for item in clean)
    cache_hit_rate = (
        sum(item.cached_tokens for item in clean) / total_input_tokens
        if total_input_tokens
        else None
    )
    uncached_values = [
        item.uncached_input_tokens_per_request
        for item in clean
        if item.uncached_input_tokens_per_request is not None
    ]
    missed_values = [
        item.missed_reuse_tokens_per_request
        for item in clean
        if item.missed_reuse_tokens_per_request is not None
    ]
    uncached_mean = (
        sum(uncached_values) / len(uncached_values) if uncached_values else None
    )
    missed_mean = sum(missed_values) / len(missed_values) if missed_values else None
    return ConfigSummary(
        configuration=configuration,
        task_count=len(task_rows),
        trial_count=len(clean),
        pass_rate=pass_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        reliability=reliability_count / len(task_rows),
        cost_per_trial=total_cost / len(clean),
        cost_per_solved_task=total_cost / passed_trials if passed_trials else None,
        median_steps=float(median_steps),
        median_tokens=float(median_tokens),
        median_cached_tokens=float(median_cached_tokens),
        median_wall_time_s=float(median_wall),
        cache_hit_rate=cache_hit_rate,
        uncached_input_tokens_per_request=uncached_mean,
        missed_reuse_tokens_per_request=missed_mean,
        cost_incomplete=sum(1 for item in clean if item.cost_incomplete),
        failure_categories=dict(sorted(failure_categories.items())),
        stop_reasons=dict(sorted(stop_reasons.items())),
        per_task=tuple(task_rows),
        excluded_dirty=len(dirty),
        infra_errors=infra_errors,
    )


@dataclass(frozen=True)
class QualitySliceSummary:
    scope: str
    task_count: int
    strength_tasks: int
    strength_mean: float | None
    strength_median: float | None
    redundancy_tasks: int
    redundancy_mean: float | None
    redundancy_median: float | None
    test_count_tasks: int
    test_count_mean: float | None
    test_count_median: float | None
    uninformative: int
    unscored_passing: int


@dataclass(frozen=True)
class PairedDifference:
    tasks: int
    mean_difference: float
    ci_low: float
    ci_high: float
    is_real: bool


@dataclass(frozen=True)
class QualityPairedComparison:
    strength: PairedDifference | None
    redundancy: PairedDifference | None
    test_count: PairedDifference | None


def _task_strength_means(records: Sequence[TrialRecord]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if record.passed is True:
            if record.quality is None:
                continue
            value = record.quality.get("strength")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                grouped[record.task_id].append(float(value))
        elif record.passed is False:
            grouped[record.task_id].append(0.0)
    return {
        task_id: sum(values) / len(values)
        for task_id, values in sorted(grouped.items())
        if values
    }


def _task_metric_means(
    records: Sequence[TrialRecord], key: str
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if record.passed is not True or record.quality is None:
            continue
        value = record.quality.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            grouped[record.task_id].append(float(value))
    return {
        task_id: sum(values) / len(values)
        for task_id, values in sorted(grouped.items())
        if values
    }


def _mean_and_median(
    task_means: dict[str, float],
) -> tuple[int, float | None, float | None]:
    if not task_means:
        return 0, None, None
    values = list(task_means.values())
    return (
        len(values),
        sum(values) / len(values),
        float(statistics.median(values)),
    )


def _quality_slice(
    scope: str, records: Sequence[TrialRecord]
) -> QualitySliceSummary:
    strength_tasks, strength_mean, strength_median = _mean_and_median(
        _task_strength_means(records)
    )
    redundancy_tasks, redundancy_mean, redundancy_median = _mean_and_median(
        _task_metric_means(records, "redundancy")
    )
    test_count_tasks, test_count_mean, test_count_median = _mean_and_median(
        _task_metric_means(records, "test_count")
    )
    uninformative = 0
    unscored_passing = 0
    for record in records:
        if record.passed is not True:
            continue
        if record.quality is None:
            unscored_passing += 1
            continue
        value = record.quality.get("uninformative", 0)
        if isinstance(value, int) and not isinstance(value, bool):
            uninformative += value
    return QualitySliceSummary(
        scope=scope,
        task_count=len({record.task_id for record in records}),
        strength_tasks=strength_tasks,
        strength_mean=strength_mean,
        strength_median=strength_median,
        redundancy_tasks=redundancy_tasks,
        redundancy_mean=redundancy_mean,
        redundancy_median=redundancy_median,
        test_count_tasks=test_count_tasks,
        test_count_mean=test_count_mean,
        test_count_median=test_count_median,
        uninformative=uninformative,
        unscored_passing=unscored_passing,
    )


def quality_slices(
    records: Sequence[TrialRecord], configuration: str
) -> tuple[QualitySliceSummary, ...]:
    clean = [
        record
        for record in records
        if record.configuration == configuration
        and record.status == "complete"
        and not record.uncommitted
        and record.family in QUALITY_FAMILIES
    ]
    if not clean:
        return ()
    result = [_quality_slice("all", clean)]
    for family in QUALITY_FAMILIES:
        family_records = [
            record for record in clean if record.family == family
        ]
        if family_records:
            result.append(_quality_slice(family, family_records))
    return tuple(result)


def _paired_difference(
    differences: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> PairedDifference | None:
    if not differences:
        return None
    mean_difference = sum(differences) / len(differences)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(len(differences)):
            total += differences[rng.randrange(len(differences))]
        means.append(total / len(differences))
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low = _percentile(means, alpha)
    high = _percentile(means, 1.0 - alpha)
    return PairedDifference(
        tasks=len(differences),
        mean_difference=mean_difference,
        ci_low=low,
        ci_high=high,
        is_real=low > 0.0 or high < 0.0,
    )


def quality_paired_comparison(
    records_a: Sequence[TrialRecord],
    records_b: Sequence[TrialRecord],
) -> QualityPairedComparison | None:
    clean_a = [
        record
        for record in records_a
        if record.status == "complete"
        and not record.uncommitted
        and record.family in QUALITY_FAMILIES
    ]
    clean_b = [
        record
        for record in records_b
        if record.status == "complete"
        and not record.uncommitted
        and record.family in QUALITY_FAMILIES
    ]
    strength_a = _task_strength_means(clean_a)
    strength_b = _task_strength_means(clean_b)
    common_strength = sorted(set(strength_a) & set(strength_b))
    strength_difference = _paired_difference(
        [strength_b[task_id] - strength_a[task_id] for task_id in common_strength]
    )
    solved_a = {record.task_id for record in clean_a if record.passed is True}
    solved_b = {record.task_id for record in clean_b if record.passed is True}
    redundancy_a = _task_metric_means(clean_a, "redundancy")
    redundancy_b = _task_metric_means(clean_b, "redundancy")
    redundancy_tasks = sorted(
        set(redundancy_a) & set(redundancy_b) & solved_a & solved_b
    )
    redundancy_difference = _paired_difference(
        [
            redundancy_b[task_id] - redundancy_a[task_id]
            for task_id in redundancy_tasks
        ]
    )
    test_count_a = _task_metric_means(clean_a, "test_count")
    test_count_b = _task_metric_means(clean_b, "test_count")
    test_count_tasks = sorted(
        set(test_count_a) & set(test_count_b) & solved_a & solved_b
    )
    test_count_difference = _paired_difference(
        [
            test_count_b[task_id] - test_count_a[task_id]
            for task_id in test_count_tasks
        ]
    )
    if (
        strength_difference is None
        and redundancy_difference is None
        and test_count_difference is None
    ):
        return None
    return QualityPairedComparison(
        strength=strength_difference,
        redundancy=redundancy_difference,
        test_count=test_count_difference,
    )
