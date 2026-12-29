from collections.abc import Sequence
from typing import TYPE_CHECKING

from latch_bench.stats import ConfigSummary, filter_clean, paired_comparison, summarize

if TYPE_CHECKING:
    from latch_bench.runner import TrialRecord


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _render_config(summary: ConfigSummary, *, pilot: bool) -> list[str]:
    lines = [f"## Configuration: `{summary.configuration}`", ""]
    if summary.trial_count == 0:
        lines.append("No clean complete trials for this configuration.")
        if summary.excluded_dirty:
            lines.append(
                f"Excluded {summary.excluded_dirty} trial(s) from an uncommitted tree."
            )
        if summary.infra_errors:
            lines.append(f"Infrastructure errors: {summary.infra_errors}")
        lines.append("")
        return lines
    if pilot:
        lines.append(
            "Pilot results: this is a small task sample, so intervals are wide. "
            "Effects whose interval includes zero are not measurable at this sample size."
        )
        lines.append("")
    lines.extend(
        [
            f"- Tasks: {summary.task_count}",
            f"- Trials: {summary.trial_count}",
            f"- Pass rate: {_percent(summary.pass_rate)} "
            f"(95% interval {_percent(summary.ci_low)} to {_percent(summary.ci_high)})",
            f"- Reliability (all trials passed): {_percent(summary.reliability)}",
            f"- Cost per trial: {_money(summary.cost_per_trial)}",
            f"- Cost per solved task: {_money(summary.cost_per_solved_task)}",
            f"- Median steps: {_number(summary.median_steps)}",
            f"- Median tokens: {_number(summary.median_tokens)}",
            f"- Median cached tokens: {_number(summary.median_cached_tokens)}",
            f"- Median wall time: {_number(summary.median_wall_time_s)} s",
            f"- Excluded dirty trials: {summary.excluded_dirty}",
            f"- Infrastructure errors: {summary.infra_errors}",
            "",
            "### Results by task",
            "",
            "| Task | Family | Split | Trials | Passed | Pass rate | Avg cost |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for task in summary.per_task:
        lines.append(
            f"| {task.task_id} | {task.family or 'unknown'} | {task.split or 'unknown'} | "
            f"{task.trials} | {task.passes} | {_percent(task.pass_rate)} | "
            f"{_money(task.avg_cost_usd)} |"
        )
    lines.extend(["", "### Failure categories", ""])
    if summary.failure_categories:
        lines.append("| Category | Count |")
        lines.append("|---|---:|")
        for category, count in summary.failure_categories.items():
            lines.append(f"| {category} | {count} |")
    else:
        lines.append("None.")
    lines.extend(["", "### Stop reasons", ""])
    if summary.stop_reasons:
        lines.append("| Stop reason | Count |")
        lines.append("|---|---:|")
        for reason, count in summary.stop_reasons.items():
            lines.append(f"| {reason} | {count} |")
    else:
        lines.append("None.")
    lines.append("")
    return lines


def render_markdown(
    records: Sequence["TrialRecord"],
    *,
    configurations: Sequence[str] | None = None,
    pilot: bool | None = None,
) -> str:
    lines = ["# Latch benchmark report", ""]
    if not records:
        lines.append("No trial records found.")
        return "\n".join(lines) + "\n"
    available = sorted({record.configuration for record in records})
    selected = list(configurations) if configurations is not None else available
    summaries = [summarize(records, configuration=name) for name in selected]
    if pilot is None:
        max_tasks = max((summary.task_count for summary in summaries), default=0)
        pilot = 0 < max_tasks <= 12
    if pilot:
        lines.append(
            "Pilot report: small sample size. All intervals resample tasks, not individual trials."
        )
        lines.append("")
    if len(selected) > 1:
        base_name = selected[0]
        base_records = filter_clean(records, base_name)
        lines.extend(
            [
                "## Configuration comparisons",
                "",
                "Differences are compared configuration minus baseline. Positive cost "
                "means the compared configuration was more expensive.",
                "",
                "| Baseline | Compared | Tasks | Pass diff | Pass 95% interval | "
                "Pass result | Cost diff | Cost 95% interval | Cost result |",
                "|---|---|---:|---:|---|---|---:|---|---|",
            ]
        )
        for other_name in selected[1:]:
            comparison = paired_comparison(
                base_records, filter_clean(records, other_name)
            )
            if comparison is None:
                lines.append(
                    f"| {base_name} | {other_name} | 0 | n/a | n/a | no shared tasks "
                    "| n/a | n/a | no shared tasks |"
                )
                continue
            pass_outcome = (
                "real difference"
                if comparison.is_real
                else "not measurable at this sample size"
            )
            cost_outcome = (
                "real difference"
                if comparison.cost_is_real
                else "not measurable at this sample size"
            )
            lines.append(
                f"| {base_name} | {other_name} | {comparison.tasks} | "
                f"{comparison.mean_difference:+.3f} | "
                f"[{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}] | "
                f"{pass_outcome} | "
                f"${comparison.cost_mean_difference:+.6f} | "
                f"[${comparison.cost_ci_low:+.6f}, ${comparison.cost_ci_high:+.6f}] | "
                f"{cost_outcome} |"
            )
        lines.append("")
    for summary in summaries:
        lines.extend(_render_config(summary, pilot=bool(pilot)))
    return "\n".join(lines).rstrip() + "\n"
