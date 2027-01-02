import json
from pathlib import Path
from typing import Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Static

from latch.permissions.policy import PromptAnswer, always_allow_rule
from latch_tui.text import reveal_controls

QUIET_S = 0.5


class ConfirmFolder(ModalScreen[bool]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "answer(True)", "Send"),
        Binding("n,escape", "answer(False)", "Do not send"),
    ]

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self._folder = folder

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static("Send this folder to the model?", classes="dialog-title")
            yield Static(str(self._folder), classes="dialog-subject", markup=False)
            yield Static(
                "Latch copies the folder and sends the contents of files it reads to "
                "OpenCode Go. Only use it on open-source code. "
                "You will be asked once per folder."
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("[u]N[/u]o, do not send", id="no")
                yield Button("[u]Y[/u]es, send", id="yes")

    def on_mount(self) -> None:
        self.query_one("#no", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_answer(self, answer: bool) -> None:
        self.dismiss(answer)


def describe_request(arguments: dict[str, Any]) -> str:
    known = dict(arguments)
    parts = []
    for key in ("command", "path"):
        value = known.pop(key, None)
        if isinstance(value, str):
            parts.append(value)
    if isinstance(known.get("old_text"), str) and isinstance(known.get("new_text"), str):
        removed = [f"- {line}" for line in known.pop("old_text").splitlines()]
        added = [f"+ {line}" for line in known.pop("new_text").splitlines()]
        parts.append("\n".join(removed + added))
    content = known.pop("content", None)
    if isinstance(content, str):
        parts.append(content)
    known = {key: value for key, value in known.items() if value not in (None, "")}
    if known:
        parts.append("\n".join(f"{key}: {json.dumps(value)}" for key, value in known.items()))
    return reveal_controls("\n\n".join(parts))


class AskPermission(ModalScreen[PromptAnswer]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "answer('allow')", "Allow once"),
        Binding("a", "answer('always')", "Always allow"),
        Binding("n,escape", "answer('deny')", "Deny"),
    ]

    def __init__(self, tool_name: str, arguments: dict[str, Any]) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._arguments = arguments
        self._quiet: Timer | None = None
        self.ready = False

    def compose(self) -> ComposeResult:
        rule = always_allow_rule(self._tool_name, self._arguments)
        with Vertical(classes="dialog"):
            yield Static(
                f"Allow {reveal_controls(self._tool_name)}?",
                classes="dialog-title",
                markup=False,
            )
            with VerticalScroll(classes="dialog-request"):
                yield Static(describe_request(self._arguments), markup=False)
            with VerticalScroll(classes="dialog-rule"):
                yield Static(
                    f"Always allow would save this rule:\n{reveal_controls(rule.label)}",
                    markup=False,
                )
            with Horizontal(classes="dialog-buttons"):
                yield Button("[u]N[/u]o, deny", id="deny", disabled=True)
                yield Button("[u]A[/u]lways allow", id="always", disabled=True)
                yield Button("[u]Y[/u]es, once", id="allow", disabled=True)

    def on_mount(self) -> None:
        self._quiet = self.set_timer(QUIET_S, self._set_ready)

    def still_typing(self) -> bool:
        if not self.ready and self._quiet is not None:
            self._quiet.reset()
        return not self.ready

    def _set_ready(self) -> None:
        self.ready = True
        for button in self.query(Button):
            button.disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        answers: dict[str | None, PromptAnswer] = {"allow": "allow", "always": "always"}
        self.dismiss(answers.get(event.button.id, "deny"))

    def action_answer(self, answer: PromptAnswer) -> None:
        self.dismiss(answer)
