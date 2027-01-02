import ast
import asyncio
import fcntl
import os
import pty
import subprocess
import sys
import termios
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from textual import events
from textual.pilot import Pilot
from textual.widgets import Button, Markdown, Static
from typer.testing import CliRunner

import latch.cli as cli
from latch.config import ConfigError, Settings
from latch.consent import consent_for, save_consent
from latch.interactive import TurnClient
from latch.models.base import (
    AttemptStarted,
    Finished,
    ModelRequest,
    RetryableModelError,
    StreamEvent,
    TextDelta,
    UsageLimitError,
)
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.permissions.policy import PermissionRule
from latch.permissions.store import load_rules
from latch.sandbox.base import SandboxInfraError
from latch.sandbox.local import LocalSandbox
from latch_tui.app import LatchApp, MessageBox
from latch_tui.dialogs import AskPermission, ConfirmFolder, describe_request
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
    saved_rules: list[PermissionRule] | None = None,
) -> LatchApp:
    source = tmp_path / "repo"
    source.mkdir(exist_ok=True)
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    state = tmp_path / "state"
    if confirmed:
        save_consent(consent_for(source, Settings().base_url), state)
    return LatchApp(
        source=source,
        state_dir=state,
        settings=Settings(),
        saved_rules=saved_rules or [],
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
    FakeSandbox.closed = 0
    app = _app(tmp_path, lambda settings: Hanging())
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: bool(app.query(Reply)))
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


async def test_keys_arriving_together_are_all_sent(tmp_path: Path) -> None:
    app = _app(tmp_path, lambda settings: FakeModel([ScriptedReply(text="Done.")]))
    async with app.run_test() as pilot:
        for key in ("g", "ctrl+j", "o", "enter"):
            app.post_message(events.Key(key, key if len(key) == 1 else None))
        await _until(pilot, lambda: _idle(app))
        assert app.query_one(UserMessage)._text == "g\no"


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


class Hanging:
    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        del request
        yield AttemptStarted(attempt=1)
        yield TextDelta(text="unfinished")
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        return None


def _write_call(path: str, call_id: str = "w1") -> ScriptedReply:
    return ScriptedReply(
        tool_calls=[
            tool_call("write_file", {"path": path, "content": "x\n"}, call_id=call_id)
        ],
        finish_reason="tool_calls",
    )


async def _dialog(pilot: Pilot[None]) -> AskPermission:
    await _until(
        pilot,
        lambda: isinstance(pilot.app.screen, AskPermission) and pilot.app.screen.ready,
    )
    assert isinstance(pilot.app.screen, AskPermission)
    return pilot.app.screen


def _tool_states(app: LatchApp) -> list[str]:
    return [tool.state for tool in app.query(ToolCallView)]


async def test_permission_allow_once_and_deny(tmp_path: Path) -> None:
    model = FakeModel(
        [_write_call("a.txt", "w1"), _write_call("a.txt", "w2"), ScriptedReply(text="end")]
    )
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test() as pilot:
        await _send(pilot, "write")
        dialog = await _dialog(pilot)
        shown = "\n".join(str(item.render()) for item in dialog.query(Static))
        assert "Allow write_file?" in shown
        assert "a.txt" in shown
        assert "allow:write_file:" in shown
        assert "waiting for you" in str(app._status._left.render())
        await pilot.press("y")
        await _until(pilot, lambda: app.screen is not dialog)
        await _dialog(pilot)
        await pilot.press("escape")
        await _until(pilot, lambda: _idle(app))
        assert _tool_states(app) == ["ok", "denied"]
    assert not (tmp_path / "state" / "permissions.json").exists()
    assert app._paths is not None
    assert (app._paths.workspace / "a.txt").exists()
    assert not (tmp_path / "repo" / "a.txt").exists()


async def test_permission_always_is_saved_and_used_after_restart(tmp_path: Path) -> None:
    first = FakeModel(
        [_write_call("a.txt", "w1"), _write_call("a.txt", "w2"), ScriptedReply(text="end")]
    )
    app = _app(tmp_path, lambda settings: first)
    async with app.run_test() as pilot:
        await _send(pilot, "write")
        await _dialog(pilot)
        await pilot.press("a")
        await _until(pilot, lambda: _idle(app))
        assert _tool_states(app) == ["ok", "ok"]

    saved = load_rules(tmp_path / "state" / "permissions.json")
    assert [rule.tool for rule in saved] == ["write_file"]
    second = FakeModel([_write_call("a.txt"), ScriptedReply(text="end")])
    app = _app(tmp_path, lambda settings: second, saved_rules=saved)
    async with app.run_test() as pilot:
        assert saved[0].label in _notes(app)
        await _send(pilot, "write again")
        await _until(pilot, lambda: _idle(app))
        assert _tool_states(app) == ["ok"]


async def test_permission_buttons_fit_a_small_terminal(tmp_path: Path) -> None:
    app = _app(tmp_path, lambda settings: FakeModel([]))
    async with app.run_test(size=(80, 24)) as pilot:
        dialog = AskPermission("bash", {"command": "echo a long command\n" * 40})
        app.push_screen(dialog)
        await _until(pilot, lambda: dialog.ready)
        box = dialog.query_one(".dialog").content_region
        for button in dialog.query(Button):
            assert box.contains_region(button.region)


async def test_typing_when_the_prompt_opens_does_not_answer_it(tmp_path: Path) -> None:
    asked = asyncio.Event()

    class WaitsToAsk(FakeModel):
        async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            await asked.wait()
            async for event in super().complete(request):
                yield event

    model = WaitsToAsk([_write_call("a.txt"), ScriptedReply(text="end")])
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test() as pilot:
        await _send(pilot, "write")
        await _until(pilot, lambda: _model_called(app))
        await pilot.press("h", "e")
        asked.set()
        await _until(pilot, lambda: isinstance(app.screen, AskPermission))
        await pilot.press("y", "a", "n", "enter")
        assert isinstance(app.screen, AskPermission)
        assert app._message_box.text == "heyan"
        await _dialog(pilot)
        await pilot.press("n")
        await _until(pilot, lambda: _idle(app))
        assert _tool_states(app) == ["denied"]


def _model_called(app: LatchApp) -> bool:
    return app._status._activity == "thinking"


async def _assert_next_message_works(
    pilot: Pilot[None], app: LatchApp, clients: list[TurnClient]
) -> None:
    clients.append(FakeModel([ScriptedReply(text="still working")]))
    await _send(pilot, "next")
    await _until(
        pilot,
        lambda: _idle(app)
        and bool(app.query(Markdown))
        and app.query(Markdown).last().source == "still working",
    )


@pytest.mark.parametrize("key", ["escape", "ctrl+c"])
async def test_cancel_during_a_reply(tmp_path: Path, key: str) -> None:
    clients: list[TurnClient] = [Hanging()]
    app = _app(tmp_path, lambda settings: clients.pop(0))
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: bool(app.query(Reply)))
        await pilot.press(key)
        await _until(pilot, lambda: _idle(app) and not app.query(Reply))
        assert "Cancelled." in _notes(app)
        await _assert_next_message_works(pilot, app, clients)


async def test_cancel_during_a_command_stops_it(tmp_path: Path) -> None:
    command = "sleep 1.5; echo late > late.txt"
    clients: list[TurnClient] = [
        FakeModel(
            [
                ScriptedReply(
                    tool_calls=[tool_call("bash", {"command": command})],
                    finish_reason="tool_calls",
                )
            ]
        )
    ]
    app = _app(tmp_path, lambda settings: clients.pop(0))
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        await pilot.press("y")
        await _until(pilot, lambda: app._status._activity == "running bash")
        await pilot.pause(0.2)
        await pilot.press("escape")
        await _until(pilot, lambda: _idle(app))
        assert _tool_states(app) == ["stopped"]
        await pilot.pause(1.6)
        assert app._paths is not None
        assert not (app._paths.workspace / "late.txt").exists()
        await _assert_next_message_works(pilot, app, clients)


async def test_cancel_at_a_permission_prompt(tmp_path: Path) -> None:
    clients: list[TurnClient] = [FakeModel([_write_call("a.txt")])]
    app = _app(tmp_path, lambda settings: clients.pop(0))
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: _idle(app))
        assert len(app.screen_stack) == 1
        assert _tool_states(app) == ["stopped"]
        await _assert_next_message_works(pilot, app, clients)


async def test_cancel_while_the_sandbox_starts_returns_the_message(tmp_path: Path) -> None:
    class SlowStart(FakeSandbox):
        async def start(self) -> None:
            starting.set()
            await cancelled.wait()

    starting = asyncio.Event()
    cancelled = asyncio.Event()
    FakeSandbox.closed = 0
    app = _app(tmp_path, lambda settings: FakeModel([]), sandbox=SlowStart)
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, starting.is_set)
        await pilot.press("escape")
        await pilot.press("escape")
        cancelled.set()
        await _until(pilot, lambda: _idle(app))
        await pilot.pause()
        assert app.query_one(MessageBox).text == "hi"
        assert "not sent" in _notes(app)
    assert FakeSandbox.closed == 1


async def test_ctrl_c_copies_or_quits_when_idle(tmp_path: Path) -> None:
    app = _app(tmp_path, lambda settings: FakeModel([]))
    async with app.run_test() as pilot:
        box = app.query_one(MessageBox)
        box.insert("copy me")
        box.select_all()
        await pilot.press("ctrl+c", "ctrl+c", "ctrl+c")
        assert app.clipboard == "copy me"
        assert app.is_running
        box.clear()
        await pilot.press("ctrl+c")
        assert app._exit is False
        await pilot.press("ctrl+c")
        assert app._exit is True


def test_closing_the_terminal_ends_the_app() -> None:
    master, slave = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, str(SRC.parent / "scripts" / "tui_demo.py")],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "TERM": "xterm-256color"},
        start_new_session=True,
        preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0),
    )
    os.close(slave)
    try:
        output = b""
        deadline = time.monotonic() + 20
        while b"ready" not in output and time.monotonic() < deadline:
            output += os.read(master, 65536)
        os.close(master)
        assert process.wait(timeout=10) == 0
    finally:
        process.kill()
        process.wait()


def test_permission_request_shows_hidden_characters() -> None:
    assert describe_request({"command": "ls\x1b[8m; rm -rf .\x1b[0m\r"}) == (
        "ls\\x1b[8m; rm -rf .\\x1b[0m\\r"
    )
    assert describe_request(
        {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2\ny = 3"}
    ) == "a.py\n\n- x = 1\n+ x = 2\n+ y = 3"
    assert describe_request({"args": "-x", "timeout_s": 5.0}) == 'args: "-x"\ntimeout_s: 5.0'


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


def _original(tmp_path: Path) -> dict[str, str]:
    return {path.name: path.read_text() for path in (tmp_path / "repo").iterdir()}


async def test_finished_turn_shows_changes_as_not_applied(tmp_path: Path) -> None:
    model = FakeModel([_write_call("new.txt"), ScriptedReply(text="All tests pass.")])
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and "Not applied" in _notes(app))
        assert app._paths is not None
        notes = _notes(app)
        assert "Stop: completed" in notes
        assert "Changed files: new.txt" in notes
        assert "have not been verified" in notes
        assert str(app._paths.patch) in notes
        assert "+++ b/new.txt" in app._paths.patch.read_text(encoding="utf-8")
    assert _original(tmp_path) == {"app.py": "x = 1\n"}


async def test_cancelled_draft_is_shown_as_unfinished(tmp_path: Path) -> None:
    class WriteThenHang(Hanging):
        calls = 0

        async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            self.calls += 1
            first = FakeModel([_write_call("draft.txt")])
            stream = first.complete(request) if self.calls == 1 else super().complete(request)
            async for event in stream:
                yield event

    FakeSandbox.closed = 0
    client = WriteThenHang()
    app = _app(tmp_path, lambda settings: client)
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        await pilot.press("y")
        await _until(pilot, lambda: bool(app.query(Reply)) and client.calls == 2)
        await pilot.press("escape")
        await _until(pilot, lambda: _idle(app) and "Not applied" in _notes(app))
        assert "Stop: cancelled" in _notes(app)
        assert "Changed files: draft.txt" in _notes(app)
        assert "did not finish" in _notes(app)
    assert FakeSandbox.closed == 1
    assert _original(tmp_path) == {"app.py": "x = 1\n"}


async def test_cancel_at_the_folder_prompt_sends_nothing(tmp_path: Path) -> None:
    class Client(FakeModel):
        closed = 0

        async def aclose(self) -> None:
            self.closed += 1

    model = Client([ScriptedReply(text="still working")])
    app = _app(tmp_path, lambda settings: model, confirmed=False)
    async with app.run_test() as pilot:
        await _send(pilot, "my message")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmFolder))
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: _idle(app))
        assert len(app.screen_stack) == 1
        assert model.requests == []
        assert model.closed == 1
        assert not (tmp_path / "state").exists()
        assert app.query_one(MessageBox).text == "my message"

        await pilot.press("enter")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmFolder))
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and bool(app.query(Reply)))
        assert len(model.requests) == 1


async def test_cancel_while_waiting_to_retry(tmp_path: Path) -> None:
    class AlwaysBusy:
        calls = 0

        async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            del request
            self.calls += 1
            raise RetryableModelError("busy", retry_after=30)
            yield

        async def aclose(self) -> None:
            return None

    FakeSandbox.closed = 0
    busy = AlwaysBusy()
    clients: list[TurnClient] = [busy]
    app = _app(tmp_path, lambda settings: clients.pop(0))
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: busy.calls == 1 and "Trying again" in _notes(app))
        await pilot.press("escape")
        await _until(pilot, lambda: _idle(app))
        assert busy.calls == 1
        assert "Stop: cancelled" in _notes(app)
        assert FakeSandbox.closed == 1
        await _assert_next_message_works(pilot, app, clients)
    assert _original(tmp_path) == {"app.py": "x = 1\n"}


async def test_usage_limit_still_shows_the_changes(tmp_path: Path) -> None:
    model = FakeModel([_write_call("new.txt"), UsageLimitError("limit")])
    app = _app(tmp_path, lambda settings: model)
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and "Not applied" in _notes(app))
        assert "Changed files: new.txt" in _notes(app)
        assert "git -c" in _notes(app)


async def test_overlapping_edit_is_listed_to_merge_by_hand(tmp_path: Path) -> None:
    call = tool_call("bash", {"command": "echo 'x = 2' > app.py"})
    replies = [
        ScriptedReply(tool_calls=[call], finish_reason="tool_calls"),
        ScriptedReply(text="done"),
    ]
    app = _app(tmp_path, lambda settings: FakeModel(replies))
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        (tmp_path / "repo" / "app.py").write_text("x = 3\n")
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and "Not applied" in _notes(app))
        assert "Merge by hand: app.py" in _notes(app)
    assert (tmp_path / "repo" / "app.py").read_text() == "x = 3\n"


async def test_applied_patch_is_not_called_a_user_edit_later(tmp_path: Path) -> None:
    clients: list[TurnClient] = [
        FakeModel([_write_call("new.txt"), ScriptedReply(text="one")]),
        FakeModel(
            [
                ScriptedReply(
                    tool_calls=[tool_call("bash", {"command": "echo more >> new.txt"})],
                    finish_reason="tool_calls",
                ),
                ScriptedReply(text="two"),
            ]
        ),
    ]
    app = _app(tmp_path, lambda settings: clients.pop(0))
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _dialog(pilot)
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and "Not applied" in _notes(app))
        assert app._paths is not None
        source = tmp_path / "repo"
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        subprocess.run(
            ["git", "-C", str(source), "apply", str(app._paths.patch)], check=True
        )
        await _send(pilot, "more")
        await _dialog(pilot)
        await pilot.press("y")
        await _until(pilot, lambda: _idle(app) and _notes(app).count("Not applied") == 2)
        assert "Merge by hand" not in _notes(app)
        subprocess.run(
            ["git", "-C", str(source), "apply", str(app._paths.patch)], check=True
        )
        assert (source / "new.txt").read_text() == "x\nmore\n"


async def test_overlapping_state_folder_is_refused_before_anything_is_written(
    tmp_path: Path,
) -> None:
    source = tmp_path / "repo"
    app = _app(tmp_path, lambda settings: FakeModel([]), confirmed=False)
    app._state_dir = source / "state"
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: _idle(app) and "inside each other" in _notes(app))
    assert not (source / "state").exists()


async def test_files_left_out_of_the_session_are_shown(tmp_path: Path) -> None:
    app = _app(tmp_path, lambda settings: FakeModel([ScriptedReply(text="hello")]))
    (tmp_path / "repo" / ".env").write_text("TOKEN=x\n", encoding="utf-8")
    async with app.run_test() as pilot:
        await _send(pilot, "hi")
        await _until(pilot, lambda: _idle(app))
        assert ".env (may hold secrets)" in _notes(app)
