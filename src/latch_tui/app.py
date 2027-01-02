import asyncio
import os
import signal
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Footer, Static, TextArea
from textual.worker import Worker

from latch.apply import describe_blocked
from latch.config import ConfigError, Settings
from latch.consent import consent_for, describe_consent, load_consents, save_consent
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
    TaskOutcome,
    TurnClient,
    TurnSandbox,
    interactive_policy,
    run_turn,
)
from latch.permissions.policy import PermissionRule, PromptAnswer
from latch.sandbox.admission import WorkspaceError, check_folders, display_name
from latch.sandbox.workspace import (
    SessionPaths,
    describe_left_out,
)
from latch.secrets import Redactor
from latch.sessions import describe_removed, remove_old_sessions, session_redactor, start_session
from latch.telemetry.tracing import export_trace_in_background
from latch_tui.dialogs import AskPermission, ConfirmFolder
from latch_tui.text import clean_text, format_duration
from latch_tui.transcript import Transcript

TAnswer = TypeVar("TAnswer")
QUIT_AGAIN_S = 2.0


class ObservedSessionStore(SessionStore):
    def __init__(
        self,
        db_path: Path,
        session_id: str,
        redactor: Redactor,
        listener: Callable[[Event], None],
    ) -> None:
        super().__init__(db_path, session_id, redactor)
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
        Binding("enter", "submit", "Send"),
        Binding("ctrl+j", "new_line", "New line"),
    ]

    async def _on_key(self, event: events.Key) -> None:
        if event.key not in ("enter", "ctrl+j"):
            await super()._on_key(event)
            return
        event.stop()
        event.prevent_default()
        if event.key == "enter":
            self.action_submit()
        else:
            self.action_new_line()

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
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel_turn", "Cancel"),
        Binding("ctrl+c", "interrupt", "Cancel or quit", show=False, priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]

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
            prompt=self._ask_permission,
            on_save_error=lambda exc: self._transcript.note(
                f"Could not save permission rule: {exc}", error=True
            ),
        )
        self._store: ObservedSessionStore | None = None
        self._paths: SessionPaths | None = None
        self._saved_rules = saved_rules
        self._turn: Worker[None] | None = None
        self._stopping = False
        self._quitting = False
        self._interrupted_at = float("-inf")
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
        if self._saved_rules:
            labels = "\n".join(f"  {rule.label}" for rule in self._saved_rules)
            self._transcript.note(f"Saved permission rules:\n{labels}")
        self._message_box.focus()
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, self._on_stop_signal)

        def terminal_closed(*_: object) -> None:
            self._leave_terminal()
            loop.call_soon_threadsafe(self._on_stop_signal)

        # The kernel sends SIGCONT next, and Textual then restarts its output.
        # A loop handler would run too late to stop that reaching the dead terminal.
        if not self.is_headless:
            signal.signal(signal.SIGHUP, terminal_closed)

    async def on_event(self, event: events.Event) -> None:
        if (
            isinstance(event, events.Key)
            and isinstance(self.screen, AskPermission)
            and (event.is_printable or event.key == "enter")
            and self.screen.still_typing()
        ):
            if event.character and event.is_printable:
                self._message_box.insert(event.character)
            return
        await super().on_event(event)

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
        if self._turn_active:
            self.notify("Wait for this turn to finish. Your message is kept.")
            return
        self._stopping = False
        self._turn = self.run_worker(
            self._run_turn(message.text), name="turn", exit_on_error=False
        )
        self.refresh_bindings()

    def on_worker_state_changed(self) -> None:
        self.refresh_bindings()

    @property
    def _turn_active(self) -> bool:
        return self._turn is not None and not self._turn.is_finished

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "cancel_turn":
            return self._turn_active and not self._stopping
        return super().check_action(action, parameters)

    def action_cancel_turn(self) -> None:
        if self._turn is None or not self._turn_active or self._stopping:
            return
        self._stopping = True
        self._turn.cancel()
        self._status.set_activity("stopping")
        self.refresh_bindings()

    def action_interrupt(self) -> None:
        selected = self.screen.get_selected_text() or self._message_box.selected_text
        if selected:
            self.copy_to_clipboard(selected)
        elif self._turn_active:
            self.action_cancel_turn()
        elif time.monotonic() - self._interrupted_at < QUIT_AGAIN_S:
            self.exit()
        else:
            self._interrupted_at = time.monotonic()
            self.notify("Press ctrl+c again to quit.")

    async def action_quit(self) -> None:
        if self._turn is None or not self._turn_active or self._quitting:
            self.exit()
            return
        self._quitting = True
        self.action_cancel_turn()
        self.run_worker(self._quit_after(self._turn), name="quit")

    async def _quit_after(self, turn: Worker[None]) -> None:
        while not turn.is_finished:
            await asyncio.sleep(0.05)
        self.exit()

    def _leave_terminal(self) -> None:
        nowhere = os.open(os.devnull, os.O_RDWR)
        for stream in (sys.__stdin__, sys.__stdout__, sys.__stderr__):
            if stream is not None:
                os.dup2(nowhere, stream.fileno())
        os.close(nowhere)

    def _on_stop_signal(self) -> None:
        if not self._quitting:
            self.run_worker(self.action_quit(), name="stop signal")

    def _on_session_event(self, event: Event) -> None:
        self._transcript.add_event(event)
        if not self._stopping:
            self._status.add_event(event)

    def _on_reply_text(self, text: str) -> None:
        self._transcript.add_text(text)
        self._status.set_activity("replying")

    async def _ask(self, dialog: ModalScreen[TAnswer]) -> TAnswer:
        try:
            return await self.push_screen_wait(dialog)
        except asyncio.CancelledError:
            while dialog in self.screen_stack:
                self.pop_screen()
            raise

    async def _ask_permission(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> PromptAnswer:
        self._status.set_activity("waiting for you")
        self.bell()
        answer = await self._ask(AskPermission(tool_name, arguments))
        self._status.set_activity(f"running {clean_text(tool_name)}")
        return answer

    async def _confirm_folder(self) -> bool:
        check_folders(self._source, self._state_dir)
        consent = consent_for(self._source, self._settings.base_url)
        if consent in load_consents(self._state_dir):
            return True
        details = describe_consent(consent, self._state_dir)
        if not await self._ask(ConfirmFolder(self._source, details)):
            return False
        save_consent(consent, self._state_dir)
        return True

    async def _open_session(self) -> tuple[ObservedSessionStore, SessionPaths]:
        if self._store is None or self._paths is None:
            session_id = uuid.uuid4().hex
            removed = await asyncio.to_thread(remove_old_sessions, self._state_dir)
            if removed:
                self._transcript.note(describe_removed(removed))
            self._paths = await asyncio.to_thread(
                start_session, self._source, self._state_dir, session_id
            )
            self._transcript.artifacts = self._paths.artifacts
            left_out = describe_left_out(self._paths)
            if left_out is not None:
                self._transcript.note(left_out)
            redactor = await asyncio.to_thread(session_redactor, self._paths, self._source)
            self._store = ObservedSessionStore(
                self._state_dir / "latch.db", session_id, redactor, self._on_session_event
            )
        return self._store, self._paths

    def _show_outcome(self, outcome: TaskOutcome) -> None:
        lines = [f"Stop: {outcome.result.stop_reason}"]
        if outcome.changed:
            names = ", ".join(display_name(name) for name in outcome.changed)
            lines.append(f"Changed files: {names}")
            lines.append(
                describe_blocked(
                    outcome.apply_decision(),
                    self._source,
                    outcome.paths,
                    outcome.patch,
                    outcome.by_hand,
                )
            )
        else:
            lines.append("No file changes.")
        self._transcript.note("\n".join(lines))

    async def _run_turn(self, message: str) -> None:
        try:
            client = self._make_client(self._settings)
        except ConfigError as exc:
            self._transcript.note(str(exc), error=True)
            return
        confirmed = False
        try:
            confirmed = await self._confirm_folder()
        except WorkspaceError as exc:
            self._transcript.note(str(exc), error=True)
        finally:
            if not confirmed:
                await client.aclose()
        if not confirmed:
            self._transcript.note("Nothing was sent. Your message is kept.")
            return
        self._message_box.clear()
        self._transcript.show_pending_user(message)
        self._status.start_turn()
        try:
            store, paths = await self._open_session()
            outcome = await run_turn(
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
            self._show_outcome(outcome)
            export_trace_in_background(store.events())
        except Exception as exc:
            self._transcript.note(f"{type(exc).__name__}: {exc}", error=True)
        finally:
            if self._transcript.drop_pending_user():
                self._message_box.text = message
                self._transcript.note("This message was not sent. It is back in the box.")
            self._status.set_activity("")
