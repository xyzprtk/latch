import json
import re
from pathlib import Path
from typing import Any, ClassVar

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Markdown, Static

from latch.core.events import (
    ContextEditedEvent,
    ErrorEvent,
    Event,
    ModelRequestEvent,
    ModelResponseEvent,
    PermissionDecisionEvent,
    SessionFinishedEvent,
    StopReason,
    ToolFinishedEvent,
    ToolStartedEvent,
    UserMessageEvent,
)
from latch.telemetry.timeline import _tool_failed
from latch_tui.text import (
    clean_text,
    first_line,
    format_duration,
    split_unfinished_escape,
)

STOP_NOTES: dict[StopReason, str] = {
    "max_steps": "Stopped: the step limit for this turn was reached.",
    "max_cost": "Stopped: the cost limit for this turn was reached.",
    "max_time": "Stopped: the time limit for this turn was reached.",
    "cancelled": "Cancelled. Any unfinished reply was dropped.",
    "doom_loop": "Stopped: the same failing tool call kept repeating.",
    "context_overflow": "Stopped: the conversation no longer fits the model's context.",
    "model_error": "Stopped: the model returned an error.",
    "infra_error": "Stopped: the provider or the sandbox failed.",
}


def tool_target(arguments: dict[str, Any] | None) -> str:
    for key in ("path", "command", "pattern", "args"):
        value = (arguments or {}).get(key)
        if isinstance(value, str) and value:
            return first_line(clean_text(value))
    return ""


class UserMessage(Vertical):
    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = clean_text(text)

    def compose(self) -> ComposeResult:
        yield Static("You", classes="speaker")
        yield Static(self._text, markup=False)


class Reply(Vertical):
    def __init__(self) -> None:
        super().__init__()
        self._pending = ""
        self._markdown = Markdown(open_links=False)

    def compose(self) -> ComposeResult:
        yield Static("Latch", classes="speaker")
        yield self._markdown

    def on_mount(self) -> None:
        self.set_interval(1 / 15, self._flush)

    def add_text(self, text: str) -> None:
        self._pending += text

    async def _flush(self) -> None:
        text, self._pending = split_unfinished_escape(self._pending)
        if text:
            await self._markdown.append(clean_text(text))


class ToolCallView(Vertical, can_focus=True):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter,space", "toggle_details", "Show details")
    ]

    def __init__(self, event: ToolStartedEvent | ToolFinishedEvent, artifacts: Path) -> None:
        super().__init__()
        self.tool_name = clean_text(event.name)
        self.state = "running"
        self._arguments = event.arguments if isinstance(event, ToolStartedEvent) else None
        self._raw_arguments = (
            event.raw_arguments if isinstance(event, ToolStartedEvent) else ""
        )
        self._artifacts = artifacts
        self._result = ""
        self._status = Static("running", classes="tool-status")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="tool-line"):
            yield Static(self.tool_name, classes="tool-name", markup=False)
            yield Static(tool_target(self._arguments), classes="tool-target", markup=False)
            yield self._status

    def set_denied(self) -> None:
        self.state = "denied"

    def finish(self, event: ToolFinishedEvent) -> None:
        if self.state != "denied":
            interrupted = event.is_error and event.result.startswith("Interrupted:")
            self.state = (
                "stopped" if interrupted else "failed" if _tool_failed(event) else "ok"
            )
        self._result = re.sub(
            r"/artifacts/(tool-[\w.-]+\.txt)",
            lambda match: str(self._artifacts / match.group(1)),
            clean_text(event.result),
        )
        self._status.update(f"{self.state}  {format_duration(event.duration_ms / 1000)}")
        self.set_class(self.state in ("failed", "denied"), "-failed")

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.action_toggle_details()

    def action_toggle_details(self) -> None:
        opened = self.query(".tool-detail")
        if opened:
            opened.remove()
            return
        arguments = (
            json.dumps(self._arguments, indent=2, ensure_ascii=False)
            if self._arguments is not None
            else self._raw_arguments
        )
        result = self._result if self.state != "running" else "Still running."
        self.mount(
            Static(
                f"{clean_text(arguments)}\n\n{result}".strip(),
                classes="tool-detail",
                markup=False,
            )
        )
        if isinstance(self.parent, Transcript):
            self.parent.following = False
            self.call_after_refresh(self.scroll_visible, top=True, animate=False)


class Transcript(VerticalScroll, can_focus=False):
    def __init__(self) -> None:
        super().__init__()
        self.artifacts = Path()
        self.following = True
        self._reply: Reply | None = None
        self._pending_user: UserMessage | None = None
        self._tools: dict[str, ToolCallView] = {}

    def watch_virtual_size(self) -> None:
        if self.following:
            self.scroll_end(animate=False)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        self.following = new_value >= self.max_scroll_y

    def note(self, text: str, *, error: bool = False) -> None:
        self.mount(
            Static(
                clean_text(text), classes="note -error" if error else "note", markup=False
            )
        )

    def show_pending_user(self, text: str) -> None:
        self._pending_user = UserMessage(text)
        self.mount(self._pending_user)

    def drop_pending_user(self) -> bool:
        if self._pending_user is None:
            return False
        self._pending_user.remove()
        self._pending_user = None
        return True

    def add_text(self, text: str) -> None:
        if self._reply is None:
            self._reply = Reply()
            self.mount(self._reply)
        self._reply.add_text(text)

    def drop_reply(self) -> None:
        if self._reply is not None:
            self._reply.remove()
            self._reply = None

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        event.stop()
        self.app.notify(clean_text(event.href), title="Link, not opened", markup=False)

    def add_event(self, event: Event) -> None:
        if isinstance(event, UserMessageEvent):
            if event.origin == "harness":
                self.note(f"Latch told the model: {event.text}")
            elif self._pending_user is not None:
                self._pending_user = None
            else:
                self.mount(UserMessage(event.text))
        elif isinstance(event, ModelRequestEvent):
            self.drop_reply()
        elif isinstance(event, ModelResponseEvent):
            if self._reply is None and event.text:
                self.add_text(event.text)
            self._reply = None
        elif isinstance(event, ToolStartedEvent):
            self._tools[event.tool_call_id] = ToolCallView(event, self.artifacts)
            self.mount(self._tools[event.tool_call_id])
        elif isinstance(event, PermissionDecisionEvent):
            tool = self._tools.get(event.tool_call_id)
            if tool is not None and event.outcome != "allow":
                tool.set_denied()
        elif isinstance(event, ToolFinishedEvent):
            tool = self._tools.pop(event.tool_call_id, None)
            if tool is None:
                tool = ToolCallView(event, self.artifacts)
                self.mount(tool)
            tool.finish(event)
        elif isinstance(event, ContextEditedEvent):
            self.note(
                f"Older context was {event.action} to save space "
                f"({event.tokens_before:,} to {event.tokens_after:,} tokens)."
            )
        elif isinstance(event, ErrorEvent):
            if event.kind in ("cancelled", "max_time", "doom_loop"):
                return
            suffix = " Trying again." if event.retried else ""
            self.note(f"{event.kind}: {event.message}{suffix}", error=not event.retried)
        elif isinstance(event, SessionFinishedEvent):
            self.drop_reply()
            if event.stop_reason in STOP_NOTES:
                self.note(STOP_NOTES[event.stop_reason])
