from collections.abc import Sequence
from typing import TYPE_CHECKING

from latch_bench.stats import ConfigSummary, summarize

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
    for summary in summaries:
        lines.extend(_render_config(summary, pilot=bool(pilot)))
    return "\n".join(lines).rstrip() + "\n"
