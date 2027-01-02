import ast
import asyncio
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from textual.pilot import Pilot
from textual.widgets import Markdown, Static
from typer.testing import CliRunner

import latch.cli as cli
from latch.config import ConfigError, Settings
from latch.interactive import TurnClient, save_confirmed_directory
from latch.models.base import (
    AttemptStarted,
    Finished,
    ModelRequest,
    RetryableModelError,
    StreamEvent,
    TextDelta,
)
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.sandbox.base import SandboxInfraError
from latch.sandbox.local import LocalSandbox
from latch_tui.app import LatchApp, MessageBox
from latch_tui.dialogs import ConfirmFolder
from latch_tui.text import clean_text
from latch_tui.transcript import Reply, ToolCallView, UserMessage

SRC = Path(__file__).resolve().parents[2] / "src"


class FakeSandbox(LocalSandbox):
    closed = 0

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        FakeSandbox.closed += 1
        await super().close()


class FakeModel(ScriptedModel):
    async def aclose(self) -> None:
        return None


def _app(
    tmp_path: Path,
    make_client: Callable[[Settings], TurnClient],
    *,
    confirmed: bool = True,
    sandbox: type[FakeSandbox] = FakeSandbox,
) -> LatchApp:
    source = tmp_path / "repo"
    source.mkdir(exist_ok=True)
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    state = tmp_path / "state"
    if confirmed:
        save_confirmed_directory(source, state)
    return LatchApp(
        source=source,
        state_dir=state,
        settings=Settings(),
        saved_rules=[],
        make_sandbox=lambda paths, settings: sandbox(paths.workspace),
        make_client=make_client,
    )


async def _until(pilot: Pilot[None], ready: Callable[[], bool]) -> None:
    for _ in range(200):
        await pilot.pause(0.02)
        if ready():
            return
    raise AssertionError("the app did not reach the expected state")


async def _send(pilot: Pilot[None], text: str) -> None:
    box = pilot.app.query_one(MessageBox)
    box.focus()
    box.insert(text)
    await pilot.press("enter")


def _notes(app: LatchApp) -> str:
    return "\n".join(str(note.render()) for note in app.query(".note").results(Static))


def _idle(app: LatchApp) -> bool:
    return app._turn is not None and app._turn.is_finished


async def test_turn_shows_message_tool_calls_and_reply(tmp_path: Path) -> None:
    replies = [
        ScriptedReply(
            tool_calls=[
                tool_call("read_file", {"path": "app.py"}, call_id="c1"),
                tool_call("read_file", {"path": "gone.py"}, call_id="c2"),
                tool_call("bash", {"command": "ls"}, call_id="c3"),
            ],
            finish_reason="tool_calls",
            cost_usd=0.25,
        ),
        ScriptedReply(text="All **done**."),
    ]
    model = FakeModel(list(replies))
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test(size=(120, 40)) as pilot:
        await _send(pilot, "look around")
        await _until(pilot, lambda: _idle(app) and "done" in app.query_one(Markdown).source)
        assert len(app.query(UserMessage)) == 1
        assert app.query_one(Markdown).source == "All **done**."
        tools = list(app.query(ToolCallView))
        assert [(tool.tool_name, tool.state) for tool in tools] == [
            ("read_file", "ok"),
            ("read_file", "failed"),
            ("bash", "denied"),
        ]
        assert "step 2/20" in str(app.query_one("#totals", Static).render())

        tools[0].focus()
        await pilot.press("enter")
        await pilot.pause()
        assert "x = 1" in str(tools[0].query_one(".tool-detail", Static).render())
        await pilot.press("enter")
        await pilot.pause()
        assert not tools[0].query(".tool-detail")

        model._items.append(ScriptedReply(text="second answer"))
        await _send(pilot, "again")
        await _until(pilot, lambda: _idle(app) and len(app.query(Reply)) == 2)
        assert len(app.query(UserMessage)) == 2


async def test_tool_call_is_shown_while_it_runs(tmp_path: Path) -> None:
    release = asyncio.Event()

    class SlowSandbox(FakeSandbox):
        async def read_file(self, path: str) -> bytes:
            await release.wait()
            return await super().read_file(path)

    model = FakeModel(
        [
            ScriptedReply(
                tool_calls=[tool_call("read_file", {"path": "app.py"})],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="ok"),
        ]
    )
    app = _app(tmp_path, lambda settings: model, sandbox=SlowSandbox)
    async with app.run_test() as pilot:
        await _send(pilot, "read")
        await _until(pilot, lambda: bool(app.query(ToolCallView)))
        assert app.query_one(ToolCallView).state == "running"
        assert "running read_file" in str(app.query_one("#activity", Static).render())
        await _send(pilot, "too early")
        assert app.query_one(MessageBox).text == "too early"
        assert len(app.query(UserMessage)) == 1
        release.set()
        await _until(pilot, lambda: _idle(app))
        assert app.query_one(ToolCallView).state == "ok"


async def test_nothing_is_copied_or_sent_before_confirmation(tmp_path: Path) -> None:
    model = FakeModel([ScriptedReply(text="hello")])
    app = _app(tmp_path, lambda settings: model, confirmed=False)
    async with app.run_test() as pilot:
        await _send(pilot, "my message")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmFolder))
        await pilot.press("enter")
        await _until(pilot, lambda: _idle(app))
        assert not (tmp_path / "state").exists()
        assert model.requests == []
        assert app.query_one(MessageBox).text == "my message"

        await pilot.press("enter")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmFolder))
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and bool(app.query(Reply)))
        assert len(model.requests) == 1


async def test_retry_does_not_repeat_partial_text(tmp_path: Path) -> None:
    class DroppedOnce:
        calls = 0

        async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            del request
            self.calls += 1
            if self.calls == 1:
                yield TextDelta(text="Half a rep")
                await asyncio.sleep(0.2)
                raise RetryableModelError("dropped", retry_after=0.05)
            yield TextDelta(text="Full reply")
            yield Finished(finish_reason="stop")

        async def aclose(self) -> None:
            return None

    client = DroppedOnce()
    app = _app(tmp_path, lambda settings: client)
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(
            pilot,
            lambda: _idle(app)
            and [item.source for item in app.query(Markdown)] == ["Full reply"],
        )
        assert "Trying again" in _notes(app)


async def test_sandbox_failure_keeps_the_message(tmp_path: Path) -> None:
    class NoDocker(FakeSandbox):
        async def start(self) -> None:
            raise SandboxInfraError("docker is not running")

    app = _app(tmp_path, lambda settings: FakeModel([]), sandbox=NoDocker)
    async with app.run_test() as pilot:
        await _send(pilot, "please help")
        await _until(pilot, lambda: _idle(app))
        await pilot.pause()
        assert "docker is not running" in _notes(app)
        assert app.query_one(MessageBox).text == "please help"
        assert not app.query(UserMessage)


async def test_missing_api_key_is_explained(tmp_path: Path) -> None:
    def no_key(settings: Settings) -> TurnClient:
        raise ConfigError("OPENCODE_API_KEY is not set.")

    app = _app(tmp_path, no_key)
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: _idle(app))
        assert "OPENCODE_API_KEY is not set." in _notes(app)
        assert app.query_one(MessageBox).text == "hi"


async def test_quit_during_a_turn_closes_the_sandbox(tmp_path: Path) -> None:
    class Hanging:
        async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            del request
            yield AttemptStarted(attempt=1)
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            return None

    FakeSandbox.closed = 0
    app = _app(tmp_path, lambda settings: Hanging())
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: app._status._activity == "thinking")
        await pilot.press("ctrl+q")
        await _until(pilot, lambda: _idle(app))
    assert FakeSandbox.closed == 1


async def test_message_box_new_line_and_markup_stay_literal(tmp_path: Path) -> None:
    model = FakeModel([ScriptedReply(text="[red]plain[/red] \x1b[31mred\x1b[0m")])
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+j", "b")
        assert app.query_one(MessageBox).text == "a\nb"
        await pilot.press("enter")
        await _until(pilot, lambda: _idle(app) and bool(app.query_one(Markdown).source))
        assert app.query_one(Markdown).source == "[red]plain[/red] red"


async def test_view_follows_new_text_only_from_the_bottom(tmp_path: Path) -> None:
    app = _app(tmp_path, lambda settings: FakeModel([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = app._transcript
        assert transcript.scroll_y == 0
        for number in range(40):
            transcript.note(f"line {number}")
        await _until(pilot, lambda: transcript.scroll_y > 0)
        await _until(pilot, lambda: transcript.scroll_y == transcript.max_scroll_y)
        transcript.scroll_to(y=5, animate=False)
        await _until(pilot, lambda: transcript.scroll_y == 5)
        transcript.note("arrives while reading")
        await pilot.pause(0.1)
        assert transcript.scroll_y == 5


async def test_typing_returns_to_the_message_box(tmp_path: Path) -> None:
    replies = [
        ScriptedReply(
            tool_calls=[tool_call("read_file", {"path": "app.py"})],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="ok"),
    ]
    model = FakeModel(list(replies))
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test() as pilot:
        await _send(pilot, "read")
        await _until(pilot, lambda: _idle(app))
        app.query_one(ToolCallView).focus()
        await pilot.press("h", "i")
        assert app.query_one(MessageBox).text == "hi"
        assert app.focused is app.query_one(MessageBox)


def test_clean_text_removes_terminal_control() -> None:
    assert clean_text("a\x1b[2Jb\x1b]0;title\x07c\x9bd‮e\tf\n") == "abcde   f\n"
    assert clean_text("[bold]kept[/bold]") == "[bold]kept[/bold]"


def test_harness_and_benchmark_do_not_depend_on_the_app() -> None:
    found = []
    for path in [*(SRC / "latch").rglob("*.py"), *(SRC / "latch_bench").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(name.split(".")[0] in ("latch_tui", "textual") for name in names):
                found.append(path.relative_to(SRC).as_posix())
    assert found == ["latch/cli.py"]
    code = "import sys, latch.cli; sys.exit('textual' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_bare_command_prints_help_without_a_terminal() -> None:
    result = CliRunner().invoke(cli.app, [])
    assert result.exit_code == 2
    assert "Usage:" in result.output
    assert "chat" in result.output


def test_bare_command_opens_the_app_in_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[dict[str, Any]] = []

    class FakeApp:
        def __init__(self, **kwargs: Any) -> None:
            opened.append(kwargs)

        def run(self) -> None:
            return None

    class Terminal:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr("latch_tui.app.LatchApp", FakeApp)
    monkeypatch.setenv("LATCH_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "sys", type("Sys", (), {"stdin": Terminal(), "stdout": Terminal()}))
    result = CliRunner().invoke(cli.app, [])
    assert result.exit_code == 0, result.output
    assert opened[0]["source"] == tmp_path.resolve()
    assert opened[0]["state_dir"] == (tmp_path / "state").resolve()
