from pathlib import Path

import pytest
from opentelemetry.trace import StatusCode

from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import ErrorEvent
from latch.core.limits import Limits
from latch.core.loop import run_loop
from latch.core.session import SessionStore, read_events
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.sandbox.local import LocalSandbox
from latch.telemetry.timeline import build_timeline, render_timeline
from latch.telemetry.tracing import build_trace, export_trace_in_background
from latch.tools.echo import EchoTool
from latch.tools.registry import ToolRegistry
from latch.tools.shell import BashTool


async def _session_events(tmp_path: Path) -> list:
    log = SessionStore(tmp_path / "latch.db", session_id="s1")
    client = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[
                    tool_call("echo", {"message": "hello"}, call_id="c1"),
                    tool_call(
                        "bash",
                        {"command": "echo bad >&2; exit 3"},
                        call_id="c2",
                    ),
                ],
                finish_reason="tool_calls",
                text="working",
                usage=None,
            ),
            ScriptedReply(
                text="done",
                usage=None,
            ),
        ]
    )
    await run_loop(
        log=log,
        user_task="do the thing",
        model="deepseek-v4.1-flash",
        client=client,
        tools=ToolRegistry([EchoTool(), BashTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={"model": "deepseek-v4.1-flash"},
        max_output_tokens=256,
    )
    return read_events(log.db_path, "s1")


@pytest.mark.asyncio
async def test_timeline_and_text_show_step_tokens_cost_and_errors(tmp_path: Path) -> None:
    events = await _session_events(tmp_path)
    entries = build_timeline(events)
    kinds = [entry.kind for entry in entries]
    assert "model" in kinds
    assert "tool" in kinds
    model_entries = [entry for entry in entries if entry.kind == "model"]
    assert [entry.label for entry in model_entries] == ["step 1", "step 2"]
    assert all(entry.input_tokens > 0 for entry in model_entries)
    assert all(entry.duration_ms >= 0 for entry in model_entries)
    tool_entries = [entry for entry in entries if entry.kind == "tool"]
    assert [entry.label for entry in tool_entries] == ["echo", "bash"]
    assert "error" in tool_entries[1].detail

    text = render_timeline(events)
    assert "Session s1" in text
    assert "step 1" in text
    assert "step 2" in text
    assert "in=" in text and "cost=$" in text
    assert "execute_tool" not in text
    assert "Summary: stop=completed" in text
    assert "No events" in render_timeline([])


@pytest.mark.asyncio
async def test_failed_session_timeline_lists_error_events(tmp_path: Path) -> None:
    log = SessionStore(tmp_path / "fail.db", session_id="s2")
    from latch.models.base import ProviderError

    await run_loop(
        log=log,
        user_task="task",
        model="deepseek-v4.1-flash",
        client=ScriptedModel([ProviderError("bad request", status_code=400)]),
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={},
    )
    events = read_events(log.db_path, "s2")
    text = render_timeline(events)
    assert "Summary: stop=model_error" in text
    assert "Errors:" in text
    assert "ProviderError" in text
    assert any(isinstance(event, ErrorEvent) for event in events)


@pytest.mark.asyncio
async def test_spans_follow_genai_attributes_and_hide_content_by_default(
    tmp_path: Path,
) -> None:
    events = await _session_events(tmp_path)
    exporter = build_trace(events)
    spans = exporter.get_finished_spans()
    names = [span.name for span in spans]
    assert "latch.session" in names
    assert "chat deepseek-v4.1-flash" in names
    assert "execute_tool echo" in names
    assert "execute_tool bash" in names

    root = next(span for span in spans if span.name == "latch.session")
    root_ctx = root.context
    assert root_ctx is not None
    children = [span for span in spans if span.parent == root_ctx]
    assert len(children) == 4
    assert root.attributes is not None
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.usage.input_tokens"] > 0
    assert root.attributes["latch.stop_reason"] == "completed"
    assert root.status.status_code is StatusCode.UNSET

    model_spans = [span for span in spans if span.name.startswith("chat ")]
    assert len(model_spans) == 2
    first_model = model_spans[0]
    assert first_model.attributes is not None
    assert first_model.attributes["gen_ai.operation.name"] == "chat"
    assert first_model.attributes["gen_ai.request.model"] == "deepseek-v4.1-flash"
    assert list(first_model.attributes["gen_ai.response.finish_reasons"]) == ["tool_calls"]
    assert "latch.response.text" not in first_model.attributes
    assert "latch.response.text_length" in first_model.attributes

    bash_span = next(span for span in spans if span.name == "execute_tool bash")
    assert bash_span.attributes is not None
    assert bash_span.attributes["gen_ai.operation.name"] == "execute_tool"
    assert bash_span.attributes["gen_ai.tool.name"] == "bash"
    assert bash_span.attributes["latch.tool.is_error"] is False
    assert "latch.tool.arguments" not in bash_span.attributes
    assert "latch.tool.result" not in bash_span.attributes

    captured = build_trace(events, capture_content=True)
    captured_model = next(
        span for span in captured.get_finished_spans() if span.name.startswith("chat ")
    )
    assert captured_model.attributes is not None
    assert "working" in str(captured_model.attributes["latch.response.text"])
    captured_tool = next(
        span for span in captured.get_finished_spans() if span.name == "execute_tool bash"
    )
    assert captured_tool.attributes is not None
    assert "echo bad" in str(captured_tool.attributes["latch.tool.arguments"])


@pytest.mark.asyncio
async def test_failed_session_root_span_is_error_and_log_without_finish_is_safe(
    tmp_path: Path,
) -> None:
    log = SessionStore(tmp_path / "fail.db", session_id="s2")
    from latch.models.base import ProviderError

    await run_loop(
        log=log,
        user_task="task",
        model="deepseek-v4.1-flash",
        client=ScriptedModel([ProviderError("bad request", status_code=400)]),
        tools=ToolRegistry([EchoTool()]),
        sandbox=LocalSandbox(tmp_path / "workspace"),
        artifacts_dir=tmp_path / "artifacts",
        system_prompt=SYSTEM_PROMPT,
        limits=Limits(max_steps=5, max_cost_usd=10.0, max_time_s=100.0),
        config_snapshot={},
    )
    events = read_events(log.db_path, "s2")
    spans = build_trace(events).get_finished_spans()
    root = next(span for span in spans if span.name == "latch.session")
    assert root.status.status_code is StatusCode.ERROR
    assert root.attributes is not None
    assert root.attributes["latch.stop_reason"] == "model_error"

    truncated = [event for event in events if event.event_type != "session_finished"]
    partial_root = next(
        span for span in build_trace(truncated).get_finished_spans() if span.name == "latch.session"
    )
    assert partial_root.status.status_code is StatusCode.ERROR


async def test_background_export_is_disabled_without_endpoint_and_swallows_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = await _session_events(tmp_path)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    assert export_trace_in_background(events) is None

    import latch.telemetry.tracing as tracing

    def exploding_exporter(**kwargs: object) -> object:
        raise RuntimeError("collector unavailable")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", exploding_exporter)
    thread = export_trace_in_background(events, endpoint="http://127.0.0.1:9/v1/traces")
    assert thread is not None
    thread.join(timeout=2.0)
    assert not thread.is_alive()
