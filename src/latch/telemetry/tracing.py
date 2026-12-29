import os
import threading
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span, Status, StatusCode, Tracer, set_span_in_context

from latch.core.events import (
    ContextEditedEvent,
    ErrorEvent,
    Event,
    ModelRequestEvent,
    ModelResponseEvent,
    SessionFinishedEvent,
    SessionStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
)
from latch.telemetry.timeline import _tool_failed

OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
SERVICE_NAME = "latch"


class _SafeSpanExporter(SpanExporter):
    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            return self._inner.export(spans)
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        try:
            self._inner.shutdown()
        except Exception:
            return

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        try:
            return self._inner.force_flush(timeout_millis)
        except Exception:
            return False


def _ns(timestamp: datetime) -> int:
    return int(timestamp.timestamp() * 1_000_000_000)


def _base_attributes() -> dict[str, Any]:
    return {
        "gen_ai.system": "opencode-go",
        "gen_ai.agent.name": "latch",
        "service.name": SERVICE_NAME,
    }


class _SpanBuilder:
    def __init__(
        self,
        tracer: Tracer,
        *,
        capture_content: bool,
    ) -> None:
        self.tracer = tracer
        self.capture_content = capture_content
        self.root: Span | None = None
        self.root_context: Context | None = None
        self.pending_model: Span | None = None
        self.pending_model_request: ModelRequestEvent | None = None
        self.pending_tools: dict[str, tuple[Span, ToolStartedEvent]] = {}
        self.pending_model_step = 0

    def _ensure_root(self, event: Event) -> None:
        if self.root is not None:
            return
        self.root = self.tracer.start_span(
            "latch.session",
            start_time=_ns(event.timestamp),
            attributes={
                **_base_attributes(),
                "gen_ai.operation.name": "invoke_agent",
                "session.id": event.session_id,
            },
        )
        self.root_context = set_span_in_context(self.root)

    def _close_pending_model(self, timestamp: datetime, reason: str) -> None:
        if self.pending_model is None:
            return
        self.pending_model.set_status(
            Status(StatusCode.ERROR, reason),
        )
        self.pending_model.end(end_time=_ns(timestamp))
        self.pending_model = None
        self.pending_model_request = None

    def consume(self, event: Event) -> None:
        self._ensure_root(event)
        if isinstance(event, SessionStartedEvent) and self.root is not None:
            model = event.config.get("model")
            if isinstance(model, str):
                self.root.set_attribute("gen_ai.request.model", model)
            self.root.set_attribute(
                "latch.message_count",
                len(event.tool_definitions),
            )
            if self.capture_content:
                self.root.set_attribute("latch.system_prompt", event.system_prompt)
        elif isinstance(event, ModelRequestEvent):
            if self.pending_model is not None:
                self._close_pending_model(event.timestamp, "attempt failed or was replaced")
            pending_step = self.pending_model_step + 1
            attributes: dict[str, Any] = {
                **_base_attributes(),
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": event.model,
                "latch.attempt": event.attempt,
                "latch.message_count": event.message_count,
                "latch.estimated_input_tokens": event.estimated_input_tokens,
                "latch.step": pending_step,
            }
            self.pending_model = self.tracer.start_span(
                f"chat {event.model}",
                context=self.root_context,
                start_time=_ns(event.timestamp),
                attributes=attributes,
            )
            self.pending_model_request = event
            self.pending_model_step = pending_step
        elif isinstance(event, ModelResponseEvent):
            span = self.pending_model
            request_event = self.pending_model_request
            if span is None:
                step = self.pending_model_step + 1
                self.pending_model_step = step
                span = self.tracer.start_span(
                    "chat unknown",
                    context=self.root_context,
                    start_time=_ns(event.timestamp),
                    attributes={
                        **_base_attributes(),
                        "gen_ai.operation.name": "chat",
                        "latch.step": step,
                    },
                )
            else:
                self.pending_model_step = max(self.pending_model_step, 1)
            start_ns = _ns(request_event.timestamp) if request_event else _ns(event.timestamp)
            span.set_attribute("gen_ai.usage.input_tokens", event.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", event.output_tokens)
            span.set_attribute("latch.cached_tokens", event.cached_tokens)
            span.set_attribute("latch.usage_estimated", event.usage_estimated)
            span.set_attribute("latch.cost_usd", event.cost_usd)
            span.set_attribute("latch.latency_ms", event.latency_ms)
            span.set_attribute("gen_ai.response.finish_reasons", [event.finish_reason])
            span.set_attribute("latch.response.text_length", len(event.text or ""))
            span.set_attribute("latch.response.reasoning_length", len(event.reasoning_text or ""))
            span.set_attribute("latch.response.tool_call_count", len(event.tool_calls))
            if self.capture_content:
                span.set_attribute("latch.response.text", event.text or "")
            end_ns = max(start_ns + 1, _ns(event.timestamp))
            span.end(end_time=end_ns)
            self.pending_model = None
            self.pending_model_request = None
        elif isinstance(event, ToolStartedEvent):
            span = self.tracer.start_span(
                f"execute_tool {event.name}",
                context=self.root_context,
                start_time=_ns(event.timestamp),
                attributes={
                    **_base_attributes(),
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": event.name,
                    "gen_ai.tool.call.id": event.tool_call_id,
                    "latch.tool.arguments_size": len(event.raw_arguments),
                },
            )
            if self.capture_content:
                span.set_attribute("latch.tool.arguments", event.raw_arguments)
            self.pending_tools[event.tool_call_id] = (span, event)
        elif isinstance(event, ToolFinishedEvent):
            pending = self.pending_tools.pop(event.tool_call_id, None)
            if pending is not None:
                span, started = pending
                start_ns = _ns(started.timestamp)
            else:
                span = self.tracer.start_span(
                    f"execute_tool {event.name}",
                    context=self.root_context,
                    start_time=_ns(event.timestamp),
                    attributes={
                        **_base_attributes(),
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": event.name,
                        "gen_ai.tool.call.id": event.tool_call_id,
                    },
                )
                start_ns = _ns(event.timestamp)
            span.set_attribute("latch.tool.result_size", len(event.result))
            failed = _tool_failed(event)
            span.set_attribute("latch.tool.is_error", event.is_error)
            span.set_attribute("latch.tool.failed", failed)
            span.set_attribute("latch.tool.truncated", event.truncated)
            span.set_attribute("latch.duration_ms", event.duration_ms)
            if self.capture_content:
                span.set_attribute("latch.tool.result", event.result)
            if failed:
                span.set_status(Status(StatusCode.ERROR, "tool returned an error"))
            span.end(end_time=max(start_ns + 1, _ns(event.timestamp)))
        elif isinstance(event, ContextEditedEvent):
            if self.root is not None:
                attrs: dict[str, Any] = {
                    "latch.context.action": event.action,
                    "latch.context.tokens_before": event.tokens_before,
                    "latch.context.tokens_after": event.tokens_after,
                    "latch.context.cost_usd": event.cost_usd,
                }
                if self.capture_content and event.summary:
                    attrs["latch.context.summary"] = event.summary
                self.root.add_event("context_edited", attrs, timestamp=_ns(event.timestamp))
        elif isinstance(event, ErrorEvent):
            if self.root is not None:
                attrs = {
                    "latch.error.kind": event.kind,
                    "latch.error.retried": event.retried,
                    "latch.error.message_length": len(event.message),
                }
                if self.capture_content:
                    attrs["latch.error.message"] = event.message
                self.root.add_event("error", attrs, timestamp=_ns(event.timestamp))
            if event.kind in (
                "ProviderError",
                "RetryableModelError",
                "context_length",
                "usage_limit",
                "ModelError",
            ) and not event.retried:
                self._close_pending_model(event.timestamp, event.kind)
        elif isinstance(event, SessionFinishedEvent) and self.root is not None:
            self.root.set_attribute("gen_ai.usage.input_tokens", event.input_tokens)
            self.root.set_attribute("gen_ai.usage.output_tokens", event.output_tokens)
            self.root.set_attribute("latch.cached_tokens", event.cached_tokens)
            self.root.set_attribute("latch.cost_usd", event.cost_usd)
            self.root.set_attribute("latch.steps", event.steps)
            self.root.set_attribute("latch.duration_ms", event.duration_ms)
            self.root.set_attribute("latch.stop_reason", event.stop_reason)
            if event.stop_reason != "completed":
                self.root.set_status(
                    Status(StatusCode.ERROR, f"stop reason: {event.stop_reason}")
                )
            self._close_pending_model(event.timestamp, event.stop_reason)
            for span, _started in self.pending_tools.values():
                span.set_status(Status(StatusCode.ERROR, "missing tool result"))
                span.end(end_time=_ns(event.timestamp))
            self.pending_tools.clear()
            self.root.end(end_time=_ns(event.timestamp))
            self.root = None

    def finish(self, timestamp: datetime) -> None:
        if self.pending_model is not None:
            self._close_pending_model(timestamp, "missing response")
        if self.root is not None:
            if self.pending_tools:
                for span, _started in self.pending_tools.values():
                    span.set_status(Status(StatusCode.ERROR, "missing tool result"))
                    span.end(end_time=_ns(timestamp))
                self.pending_tools.clear()
            self.root.set_status(Status(StatusCode.ERROR, "session log has no finish event"))
            self.root.end(end_time=_ns(timestamp))
            self.root = None


def _export_with(
    events: list[Event],
    exporter: SpanExporter,
    *,
    capture_content: bool,
) -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        tracer = provider.get_tracer("latch")
        builder = _SpanBuilder(tracer, capture_content=capture_content)
        for event in events:
            builder.consume(event)
        if events:
            builder.finish(events[-1].timestamp)
        provider.force_flush()
    finally:
        provider.shutdown()


def build_trace(
    events: list[Event],
    *,
    capture_content: bool = False,
) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    _export_with(events, exporter, capture_content=capture_content)
    return exporter


def export_trace_in_background(
    events: list[Event],
    *,
    endpoint: str | None = None,
    capture_content: bool = False,
) -> threading.Thread | None:
    resolved = endpoint or os.environ.get(OTLP_ENDPOINT_ENV, "").strip()
    if not resolved:
        return None
    snapshot = list(events)

    def worker() -> None:
        try:
            exporter = OTLPSpanExporter(endpoint=resolved, timeout=2.0)
            _export_with(snapshot, _SafeSpanExporter(exporter), capture_content=capture_content)
        except Exception:
            return

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread
