import asyncio
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Footer, Static, TextArea
from textual.worker import Worker

from latch.config import ConfigError, Settings
from latch.core.events import (
    ContextEditedEvent,
    Event,
    ModelRequestEvent,
    ModelResponseEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
)
from latch.core.session import SessionStore, TEvent
from latch.interactive import (
    TurnClient,
    TurnSandbox,
    confirmed_directories,
    interactive_policy,
    run_turn,
    save_confirmed_directory,
)
from latch.models.base import UsageLimitError
from latch.permissions.policy import PermissionRule
from latch.sandbox.workspace import SessionPaths, create_session_workspace
from latch.telemetry.tracing import export_trace_in_background
from latch_tui.dialogs import ConfirmFolder
from latch_tui.text import clean_text, format_duration
from latch_tui.transcript import Transcript


class ObservedSessionStore(SessionStore):
    def __init__(
        self, db_path: Path, session_id: str, listener: Callable[[Event], None]
    ) -> None:
        super().__init__(db_path, session_id=session_id)
        self._listener = listener

    def emit(self, event_cls: type[TEvent], **fields: Any) -> TEvent:
        event = super().emit(event_cls, **fields)
        self._listener(event)  # type: ignore[arg-type]
        return event


class MessageBox(TextArea):
    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "submit", "Send", priority=True),
        Binding("ctrl+j", "new_line", "New line", priority=True),
    ]

    def action_submit(self) -> None:
        if self.text.strip():
            self.post_message(self.Submitted(self.text.strip()))

    def action_new_line(self) -> None:
        self.insert("\n")


class StatusBar(Horizontal):
    def __init__(self, max_steps: int) -> None:
        super().__init__()
        self._max_steps = max_steps
        self._activity = ""
        self._activity_started = 0.0
        self._steps = 0
        self._turn_cost = 0.0
        self._session_cost = 0.0
        self._left = Static("ready", id="activity", markup=False)
        self._right = Static("", id="totals", markup=False)

    def compose(self) -> ComposeResult:
        yield self._left
        yield self._right

    def on_mount(self) -> None:
        self.set_interval(0.5, self._tick)
        self._show_totals()

    def start_turn(self) -> None:
        self._steps = 0
        self._turn_cost = 0.0
        self.set_activity("starting sandbox")
        self._show_totals()

    def set_activity(self, activity: str) -> None:
        if activity != self._activity:
            self._activity = activity
            self._activity_started = time.monotonic()
        self._tick()

    def add_event(self, event: Event) -> None:
        if isinstance(event, ModelRequestEvent):
            self.set_activity("thinking")
        elif isinstance(event, ToolStartedEvent):
            self.set_activity(f"running {clean_text(event.name)}")
        elif isinstance(event, ToolFinishedEvent):
            self.set_activity("working")
        elif isinstance(event, ModelResponseEvent | ContextEditedEvent):
            self._steps += isinstance(event, ModelResponseEvent)
            self._turn_cost += event.cost_usd
            self._session_cost += event.cost_usd
            self._show_totals()

    def _tick(self) -> None:
        if not self._activity:
            self._left.update("ready")
            return
        elapsed = format_duration(time.monotonic() - self._activity_started)
        self._left.update(f"{self._activity}  {elapsed}")

    def _show_totals(self) -> None:
        self._right.update(
            f"step {self._steps}/{self._max_steps} | turn ${self._turn_cost:.4f} | "
            f"session ${self._session_cost:.4f}"
        )


class LatchApp(App[None]):
    TITLE = "latch"
    CSS_PATH = "style.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [Binding("ctrl+q", "quit", "Quit", priority=True)]

    def __init__(
        self,
        *,
        source: Path,
        state_dir: Path,
        settings: Settings,
        saved_rules: list[PermissionRule],
        make_sandbox: Callable[[SessionPaths, Settings], TurnSandbox],
        make_client: Callable[[Settings], TurnClient],
    ) -> None:
        super().__init__()
        self._source = source
        self._state_dir = state_dir
        self._settings = settings
        self._make_sandbox = make_sandbox
        self._make_client = make_client
        self._policy = interactive_policy(
            state_dir,
            saved_rules,
            prompt=None,
            on_save_error=lambda exc: self._transcript.note(
                f"Could not save permission rule: {exc}", error=True
            ),
        )
        self._store: ObservedSessionStore | None = None
        self._paths: SessionPaths | None = None
        self._turn: Worker[None] | None = None
        self._transcript = Transcript()
        self._status = StatusBar(settings.max_steps)
        self._message_box = MessageBox(
            placeholder="Ask Latch to write, trim or repair tests",
            highlight_cursor_line=False,
            compact=True,
        )

    def compose(self) -> ComposeResult:
        with Horizontal(id="header"):
            yield Static("latch", id="brand")
            yield Static(str(self._source), id="folder", markup=False)
            yield Static(self._settings.model, id="model", markup=False)
        yield self._transcript
        yield self._message_box
        yield self._status
        yield Footer()

    def on_mount(self) -> None:
        self._transcript.note(
            "Latch works on a copy of this folder. Your files stay as they are."
        )
        self._message_box.focus()

    def on_key(self, event: events.Key) -> None:
        if (
            event.is_printable
            and event.character
            and event.key != "space"
            and len(self.screen_stack) == 1
        ):
            self._message_box.focus()
            self._message_box.insert(event.character)

    def on_message_box_submitted(self, message: MessageBox.Submitted) -> None:
        if self._turn is not None and not self._turn.is_finished:
            self.notify("Wait for this turn to finish. Your message is kept.")
            return
        self._turn = self.run_worker(
            self._run_turn(message.text), name="turn", exit_on_error=False
        )

    async def action_quit(self) -> None:
        turn = self._turn
        if turn is not None and not turn.is_finished:
            turn.cancel()
            self._status.set_activity("stopping")
            self.run_worker(self._quit_after(turn), name="quit")
            return
        self.exit()

    async def _quit_after(self, turn: Worker[None]) -> None:
        while not turn.is_finished:
            await asyncio.sleep(0.05)
        self.exit()

    def _on_session_event(self, event: Event) -> None:
        self._transcript.add_event(event)
        self._status.add_event(event)

    def _on_reply_text(self, text: str) -> None:
        self._transcript.add_text(text)
        self._status.set_activity("replying")

    async def _confirm_folder(self) -> bool:
        if str(self._source) in confirmed_directories(self._state_dir):
            return True
        if not await self.push_screen_wait(ConfirmFolder(self._source)):
            return False
        save_confirmed_directory(self._source, self._state_dir)
        return True

    async def _open_session(self) -> tuple[ObservedSessionStore, SessionPaths]:
        if self._store is None or self._paths is None:
            session_id = uuid.uuid4().hex
            self._paths = await asyncio.to_thread(
                create_session_workspace, self._source, self._state_dir, session_id
            )
            self._transcript.artifacts = self._paths.artifacts
            self._store = ObservedSessionStore(
                self._state_dir / "latch.db", session_id, self._on_session_event
            )
        return self._store, self._paths

    async def _run_turn(self, message: str) -> None:
        try:
            client = self._make_client(self._settings)
        except ConfigError as exc:
            self._transcript.note(str(exc), error=True)
            return
        if not await self._confirm_folder():
            self._transcript.note("Nothing was sent. Your message is kept.")
            await client.aclose()
            return
        self._message_box.clear()
        self._transcript.show_pending_user(message)
        self._status.start_turn()
        try:
            store, paths = await self._open_session()
            await run_turn(
                message=message,
                store=store,
                paths=paths,
                settings=self._settings,
                source_dir=self._source,
                policy=self._policy,
                sandbox=self._make_sandbox(paths, self._settings),
                client=client,
                resume=bool(store.events()),
                on_text=self._on_reply_text,
            )
            export_trace_in_background(store.events())
        except UsageLimitError:
            pass
        except Exception as exc:
            self._transcript.note(f"{type(exc).__name__}: {exc}", error=True)
        finally:
            if self._transcript.drop_pending_user():
                self._message_box.text = message
            self._status.set_activity("")
