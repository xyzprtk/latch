from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from latch.core.events import Event
from latch_bench.stats import (
    ConfigSummary,
    PairedComparison,
    SliceSummary,
    filter_clean,
    paired_comparison,
    slice_summaries,
    summarize,
)

if TYPE_CHECKING:
    from latch_bench.runner import TrialRecord


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _render_config(
    summary: ConfigSummary,
    *,
    pilot: bool,
    meta: dict[str, set[str]] | None = None,
    slices: Sequence[SliceSummary] = (),
) -> list[str]:
    lines = [f"## Configuration: `{summary.configuration}`", ""]
    if meta:
        for label, key in (
            ("Harness", "harness"),
            ("Model", "model"),
            ("Reasoning effort", "reasoning_effort"),
        ):
            values = sorted(value for value in meta.get(key, set()) if value)
            if values:
                lines.append(f"- {label}: {', '.join(values)}")
        if any(meta.get(key) for key in ("harness", "model", "reasoning_effort")):
            lines.append("")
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
        ]
    )
    if slices:
        lines.extend(
            [
                "### Slices",
                "",
                "| Dimension | Slice | Tasks | Trials | Pass rate | 95% interval | "
                "Cost per trial | Cost per solved task |",
                "|---|---|---:|---:|---:|---|---:|---:|",
            ]
        )
        for item in slices:
            lines.append(
                f"| {item.dimension} | {item.value} | {item.task_count} | "
                f"{item.trial_count} | {_percent(item.pass_rate)} | "
                f"{_percent(item.ci_low)} to {_percent(item.ci_high)} | "
                f"{_money(item.cost_per_trial)} | "
                f"{_money(item.cost_per_solved_task)} |"
            )
        lines.append("")
    lines.extend(
        [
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
        config_records = [
            record
            for record in records
            if record.configuration == summary.configuration
            and record.status == "complete"
            and not record.uncommitted
        ]
        meta = {
            "harness": {record.harness for record in config_records},
            "model": {record.model for record in config_records},
            "reasoning_effort": {
                record.reasoning_effort
                for record in config_records
                if record.reasoning_effort
            },
        }
        lines.extend(
            _render_config(
                summary,
                pilot=bool(pilot),
                meta=meta,
                slices=slice_summaries(records, configuration=summary.configuration),
            )
        )
    return "\n".join(lines).rstrip() + "\n"


def _esc(value: object) -> str:
    import html

    return html.escape(str(value), quote=True)


def _slug(value: str) -> str:
    import re

    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value)
    return cleaned.strip("-") or "item"


def _trace_events(
    record: "TrialRecord", traces: Mapping[str, Sequence[Event]] | None
) -> list[Event]:
    if traces is not None:
        return list(traces.get(record.session_id or "", ()))
    if not record.database_path or not record.session_id:
        return []
    from pathlib import Path

    from latch.core.session import read_events

    db_path = Path(record.database_path)
    if not db_path.exists():
        return []
    try:
        return list(read_events(db_path, record.session_id))
    except Exception:
        return []


def render_html(
    records: Sequence["TrialRecord"],
    *,
    configurations: Sequence[str] | None = None,
    pilot: bool | None = None,
    traces: Mapping[str, Sequence[Event]] | None = None,
) -> str:
    from latch.telemetry.timeline import build_timeline

    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<title>Latch benchmark report</title>",
        "<style>",
        "body{font-family:system-ui,sans-serif;margin:2rem;line-height:1.45;color:#1f2937}",
        "table{border-collapse:collapse;margin:1rem 0;width:100%}",
        "th,td{border:1px solid #d1d5db;padding:.35rem .5rem;text-align:left;"
        "vertical-align:top}",
        "th{background:#f3f4f6}",
        "td.num{text-align:right;font-variant-numeric:tabular-nums}",
        "section{margin:2rem 0}",
        ".muted{color:#6b7280}",
        ".fail{color:#b91c1c;font-weight:600}",
        ".pass{color:#166534;font-weight:600}",
        "pre{white-space:pre-wrap;background:#f9fafb;padding:1rem;overflow:auto}",
        "</style></head><body>",
        "<h1>Latch benchmark report</h1>",
    ]
    if not records:
        parts.append("<p>No trial records found.</p></body></html>")
        return "\n".join(parts) + "\n"
    available = sorted({record.configuration for record in records})
    selected = list(configurations) if configurations is not None else available
    summaries = [summarize(records, configuration=name) for name in selected]
    if pilot is None:
        max_tasks = max((summary.task_count for summary in summaries), default=0)
        pilot = 0 < max_tasks <= 12
    if pilot:
        parts.append(
            '<p class="muted">Pilot report: small sample size. All intervals resample '
            "tasks, not individual trials.</p>"
        )

    comparisons: list[tuple[str, PairedComparison]] = []
    if len(selected) > 1:
        base_name = selected[0]
        base_records = filter_clean(records, base_name)
        for other_name in selected[1:]:
            comparison = paired_comparison(
                base_records, filter_clean(records, other_name)
            )
            if comparison is not None:
                comparisons.append((other_name, comparison))
        if comparisons:
            parts.extend(
                [
                    "<section><h2>Configuration comparisons</h2>",
                    '<p class="muted">Differences are compared configuration minus '
                    "baseline. Positive cost means the compared configuration was more "
                    "expensive.</p>",
                    "<table><thead><tr><th>Baseline</th><th>Compared</th><th>Tasks</th>"
                    "<th>Pass diff</th><th>Pass 95% interval</th><th>Pass result</th>"
                    "<th>Cost diff</th><th>Cost 95% interval</th><th>Cost result</th>"
                    "</tr></thead><tbody>",
                ]
            )
            for other_name, comparison in comparisons:
                pass_result = (
                    "real difference"
                    if comparison.is_real
                    else "not measurable at this sample size"
                )
                cost_result = (
                    "real difference"
                    if comparison.cost_is_real
                    else "not measurable at this sample size"
                )
                parts.append(
                    f"<tr><td>{_esc(base_name)}</td>"
                    f'<td><a href="#cfg-{_slug(other_name)}">{_esc(other_name)}</a></td>'
                    f'<td class="num">{comparison.tasks}</td>'
                    f'<td class="num">{comparison.mean_difference:+.3f}</td>'
                    f"<td>[{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}]</td>"
                    f"<td>{_esc(pass_result)}</td>"
                    f'<td class="num">${comparison.cost_mean_difference:+.6f}</td>'
                    f"<td>[${comparison.cost_ci_low:+.6f}, ${comparison.cost_ci_high:+.6f}]</td>"
                    f"<td>{_esc(cost_result)}</td></tr>"
                )
            parts.append("</tbody></table></section>")

    for summary in summaries:
        slug = _slug(summary.configuration)
        config_records = [
            record for record in records if record.configuration == summary.configuration
        ]
        parts.append(f'<section id="cfg-{slug}">')
        parts.append(f"<h2>Configuration: <code>{_esc(summary.configuration)}</code></h2>")
        first_clean = next(
            (
                record
                for record in config_records
                if record.status == "complete" and not record.uncommitted
            ),
            None,
        )
        if first_clean is not None:
            meta_parts = [f"Harness: {_esc(first_clean.harness)}"]
            if first_clean.model:
                meta_parts.append(f"Model: {_esc(first_clean.model)}")
            if first_clean.reasoning_effort:
                meta_parts.append(
                    f"Reasoning effort: {_esc(first_clean.reasoning_effort)}"
                )
            parts.append(f'<p class="muted">{"; ".join(meta_parts)}</p>')
        if summary.trial_count == 0:
            parts.append(
                '<p>No clean complete trials for this configuration.'
                f" Excluded dirty trials: {summary.excluded_dirty}."
                f" Infrastructure errors: {summary.infra_errors}.</p></section>"
            )
            continue
        parts.append("<ul>")
        parts.append(
            f'<li>Tasks: <a href="#cfg-{slug}-tasks">{summary.task_count}</a></li>'
        )
        parts.append(
            f'<li>Trials: <a href="#trials-{slug}">{summary.trial_count}</a></li>'
        )
        parts.append(
            f'<li>Pass rate: {_percent(summary.pass_rate)} (95% interval '
            f"{_percent(summary.ci_low)} to {_percent(summary.ci_high)})</li>"
        )
        parts.append(f"<li>Reliability (all trials passed): {_percent(summary.reliability)}</li>")
        parts.append(f"<li>Cost per trial: {_money(summary.cost_per_trial)}</li>")
        parts.append(f"<li>Cost per solved task: {_money(summary.cost_per_solved_task)}</li>")
        parts.append(f"<li>Median steps: {_number(summary.median_steps)}</li>")
        parts.append(f"<li>Median tokens: {_number(summary.median_tokens)}</li>")
        parts.append(f"<li>Median cached tokens: {_number(summary.median_cached_tokens)}</li>")
        parts.append(f"<li>Median wall time: {_number(summary.median_wall_time_s)} s</li>")
        parts.append(f"<li>Excluded dirty trials: {summary.excluded_dirty}</li>")
        parts.append(f"<li>Infrastructure errors: {summary.infra_errors}</li>")
        parts.append("</ul>")

        slices = slice_summaries(records, configuration=summary.configuration)
        if slices:
            parts.append(f'<h3 id="cfg-{slug}-slices">Slices</h3>')
            parts.append(
                "<table><thead><tr><th>Dimension</th><th>Slice</th><th>Tasks</th>"
                "<th>Trials</th><th>Pass rate</th><th>95% interval</th>"
                "<th>Cost per trial</th><th>Cost per solved task</th>"
                "</tr></thead><tbody>"
            )
            for item in slices:
                parts.append(
                    f"<tr><td>{_esc(item.dimension)}</td><td>{_esc(item.value)}</td>"
                    f'<td class="num">{item.task_count}</td>'
                    f'<td class="num">{item.trial_count}</td>'
                    f'<td class="num">{_percent(item.pass_rate)}</td>'
                    f"<td>{_percent(item.ci_low)} to {_percent(item.ci_high)}</td>"
                    f'<td class="num">{_money(item.cost_per_trial)}</td>'
                    f'<td class="num">{_money(item.cost_per_solved_task)}</td></tr>'
                )
            parts.append("</tbody></table>")

        parts.append(f'<h3 id="cfg-{slug}-tasks">Results by task</h3>')
        parts.append(
            "<table><thead><tr><th>Task</th><th>Family</th><th>Split</th>"
            "<th>Trials</th><th>Passed</th><th>Pass rate</th><th>Avg cost</th>"
            "</tr></thead><tbody>"
        )
        for task in summary.per_task:
            task_slug = _slug(task.task_id)
            group_id = f"group-{slug}-{task_slug}"
            parts.append(
                f"<tr><td><a href=\"#{group_id}\">{_esc(task.task_id)}</a></td>"
                f"<td>{_esc(task.family or 'unknown')}</td>"
                f"<td>{_esc(task.split or 'unknown')}</td>"
                f'<td class="num"><a href="#{group_id}">{task.trials}</a></td>'
                f'<td class="num"><a href="#{group_id}">{task.passes}</a></td>'
                f'<td class="num"><a href="#{group_id}">{_percent(task.pass_rate)}</a></td>'
                f'<td class="num"><a href="#{group_id}">{_money(task.avg_cost_usd)}</a></td>'
                "</tr>"
            )
        parts.append("</tbody></table>")

        parts.append("<h3>Failure categories</h3>")
        if summary.failure_categories:
            parts.append(
                "<table><thead><tr><th>Category</th><th>Count</th></tr></thead><tbody>"
            )
            for category, count in summary.failure_categories.items():
                parts.append(
                    f'<tr><td><a href="#trials-{slug}">{_esc(category)}</a></td>'
                    f'<td class="num">{count}</td></tr>'
                )
            parts.append("</tbody></table>")
        else:
            parts.append("<p>None.</p>")
        parts.append("<h3>Stop reasons</h3>")
        if summary.stop_reasons:
            parts.append(
                "<table><thead><tr><th>Stop reason</th><th>Count</th></tr></thead><tbody>"
            )
            for reason, count in summary.stop_reasons.items():
                parts.append(
                    f'<tr><td><a href="#trials-{slug}">{_esc(reason)}</a></td>'
                    f'<td class="num">{count}</td></tr>'
                )
            parts.append("</tbody></table>")
        else:
            parts.append("<p>None.</p>")

        parts.append(f'<h3 id="trials-{slug}">Trials</h3>')
        parts.append(
            "<table><thead><tr><th>Trial</th><th>Task</th><th>Outcome</th>"
            "<th>Failure</th><th>Stop</th><th>Steps</th><th>Tokens</th>"
            "<th>Cached</th><th>Cost</th><th>Trace</th></tr></thead>"
        )
        clean_records = [
            record
            for record in config_records
            if record.status == "complete" and not record.uncommitted
        ]
        clean_records.sort(key=lambda item: (item.task_id, item.trial, item.session_id or ""))
        current_task: str | None = None
        for index, record in enumerate(clean_records):
            task_slug = _slug(record.task_id)
            anchor = f"trial-{slug}-{task_slug}-t{record.trial}-{index}"
            group_id = f"group-{slug}-{task_slug}"
            if record.task_id != current_task:
                if current_task is not None:
                    parts.append("</tbody>")
                current_task = record.task_id
                parts.append(f'<tbody id="{group_id}">')
            outcome = "PASS" if record.passed else "FAIL"
            outcome_class = "pass" if record.passed else "fail"
            parts.append(
                f'<tr id="{anchor}">'
                f"<td>{record.trial}</td>"
                f'<td><a href="#{group_id}">{_esc(record.task_id)}</a></td>'
                f'<td class="{outcome_class}">{outcome}</td>'
                f"<td>{_esc(record.failure_category or '')}</td>"
                f"<td>{_esc(record.stop_reason)}</td>"
                f'<td class="num">{record.steps}</td>'
                f'<td class="num">{record.input_tokens + record.output_tokens}</td>'
                f'<td class="num">{record.cached_tokens}</td>'
                f'<td class="num">${record.cost_usd:.6f}</td>'
                f'<td><a href="#trace-{anchor}">trace</a></td></tr>'
            )
        if current_task is not None:
            parts.append("</tbody>")
        parts.append("</table>")

        for index, record in enumerate(clean_records):
            task_slug = _slug(record.task_id)
            anchor = f"trial-{slug}-{task_slug}-t{record.trial}-{index}"
            events = _trace_events(record, traces)
            parts.append(f'<section class="trace" id="trace-{anchor}">')
            parts.append(
                f"<h4>Trace: {_esc(record.task_id)} trial {record.trial} "
                f"({_esc(record.configuration)})</h4>"
            )
            if not events:
                parts.append('<p class="muted">Trace events are not available.</p>')
            else:
                entries = build_timeline(events)
                parts.append(
                    "<table><thead><tr><th>Offset</th><th>Kind</th><th>Label</th>"
                    "<th>Duration</th><th>Tokens in</th><th>Tokens out</th>"
                    "<th>Cached</th><th>Cost</th><th>Detail</th></tr></thead><tbody>"
                )
                for entry in entries:
                    parts.append(
                        f'<tr><td class="num">{entry.offset_ms} ms</td>'
                        f"<td>{_esc(entry.kind)}</td><td>{_esc(entry.label)}</td>"
                        f'<td class="num">{entry.duration_ms} ms</td>'
                        f'<td class="num">{entry.input_tokens}</td>'
                        f'<td class="num">{entry.output_tokens}</td>'
                        f'<td class="num">{entry.cached_tokens}</td>'
                        f'<td class="num">${entry.cost_usd:.6f}</td>'
                        f"<td>{_esc(entry.detail)}</td></tr>"
                    )
                parts.append("</tbody></table>")
            parts.append("</section>")
        parts.append("</section>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
