from pathlib import Path
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static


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
