import hashlib
import sqlite3
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import pytest
from test_cli import FakeClient, FakeContainerSandbox
from typer.testing import CliRunner, Result

import latch.cli as cli
import latch.interactive as interactive
from latch.apply import Verification, patch_digest
from latch.core.events import StopReason
from latch.core.loop import run_loop
from latch.models.base import UsageLimitError
from latch.models.scripted import ScriptedReply, tool_call
from latch.sandbox.admission import WorkspaceError

COMMANDS = ["run", "resume", "chat"]
STOP_REASONS = get_args(StopReason.__value__)


def _hashes(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def _edits() -> list[object]:
    return [
        ScriptedReply(
            tool_calls=[
                tool_call("write_file", {"path": "new.txt", "content": "new\n"}, call_id="c1"),
                tool_call("bash", {"command": "echo 2 > app.py; rm old.txt"}, call_id="c2"),
            ],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="All tests pass."),
    ]


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "app.py").write_text("1\n", encoding="utf-8")
    (folder / "old.txt").write_text("old\n", encoding="utf-8")
    return folder


def _invoke(
    command: str, source: Path, args: list[str] | None = None, *, chat_input: str = "y\ny\ny\ny\n"
) -> Result:
    state = source.parent / "state"
    options = ["--state-dir", str(state), *(args or [])]
    runner = CliRunner()
    env = {"OPENCODE_API_KEY": "k"}
    if command == "run":
        return runner.invoke(
            cli.app, ["run", "go", "-C", str(source), "--apply", *options], env=env, input="y\n"
        )
    if command == "chat":
        return runner.invoke(
            cli.app, ["chat", "go", "-C", str(source), *options], env=env, input=chat_input
        )
    replies, FakeClient.replies = FakeClient.replies, [RuntimeError("simulated crash")]
    runner.invoke(
        cli.app, ["run", "go", "-C", str(source), *options], env=env, input="y\n"
    )
    FakeClient.replies = replies
    with sqlite3.connect(state / "latch.db") as conn:
        session_id = conn.execute("SELECT DISTINCT session_id FROM events").fetchone()[0]
    return runner.invoke(
        cli.app, ["resume", session_id, "--state-dir", str(state), "--apply"], env=env
    )


def _stop_with(monkeypatch: pytest.MonkeyPatch, stop_reason: str) -> None:
    async def loop(**kwargs: Any) -> Any:
        return replace(await run_loop(**kwargs), stop_reason=stop_reason)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "run_loop", loop)
    monkeypatch.setattr(interactive, "run_loop", loop)


def _verify(monkeypatch: pytest.MonkeyPatch, verdict: Any = "passed") -> None:
    def verified(turn: Callable[..., Any]) -> Callable[..., Any]:
        async def call(*args: Any, **kwargs: Any) -> Any:
            outcome = await turn(*args, **kwargs)
            return replace(
                outcome, verification=Verification(verdict, patch_digest(outcome.patch))
            )

        return call

    for name in ("_run_task", "_resume_task", "_chat_turn"):
        monkeypatch.setattr(cli, name, verified(getattr(cli, name)))


@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize("stop_reason", [*STOP_REASONS, "something_new"])
@pytest.mark.parametrize("command", COMMANDS)
def test_only_completed_and_verified_changes_reach_the_original(
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    stop_reason: str,
    verified: bool,
) -> None:
    before = _hashes(source)
    FakeClient.replies = _edits()
    _stop_with(monkeypatch, stop_reason)
    if verified:
        _verify(monkeypatch)
    result = _invoke(command, source)
    if stop_reason == "completed" and verified:
        assert "Applied 3 changed paths" in result.output
        assert _hashes(source) != before
        assert (source / "new.txt").read_text(encoding="utf-8") == "new\n"
        assert (source / "app.py").read_text(encoding="utf-8") == "2\n"
        assert not (source / "old.txt").exists()
        return
    assert _hashes(source) == before
    assert "Applied" not in result.output
    patch = next((source.parent / "state").glob("sessions/*/patch.diff"))
    assert "+++ b/new.txt" in patch.read_text(encoding="utf-8")
    assert "Not applied:" in result.output
    assert str(patch) in result.output
    if command != "chat":
        assert result.exit_code == (130 if (command, stop_reason) == ("run", "cancelled") else 1)


@pytest.mark.parametrize("verdict", ["rejected", "inconclusive"])
@pytest.mark.parametrize("command", COMMANDS)
def test_failed_verification_blocks_the_write(
    source: Path, monkeypatch: pytest.MonkeyPatch, command: str, verdict: str
) -> None:
    before = _hashes(source)
    FakeClient.replies = _edits()
    _verify(monkeypatch, verdict)
    result = _invoke(command, source)
    assert _hashes(source) == before
    assert verdict in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_run_without_changes_writes_nothing(source: Path, command: str) -> None:
    before = _hashes(source)
    FakeClient.replies = [ScriptedReply(text="Nothing to do.")]
    result = _invoke(command, source)
    assert result.exit_code == 0, result.output
    assert "No file changes." in result.output
    assert _hashes(source) == before


def test_step_limit_reached_for_real_writes_nothing(source: Path) -> None:
    before = _hashes(source)
    FakeClient.replies = _edits()
    result = _invoke("run", source, ["--max-steps", "1"])
    assert "Run stopped: max_steps" in result.output
    assert _hashes(source) == before


def test_chat_does_not_offer_to_apply_unverified_changes(source: Path) -> None:
    FakeClient.replies = _edits()
    result = _invoke("chat", source)
    assert "Apply these changes" not in result.output


@pytest.mark.parametrize("answer", ["n", "", "maybe"])
def test_chat_keeps_verified_changes_when_declined(
    source: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    before = _hashes(source)
    FakeClient.replies = _edits()
    _verify(monkeypatch)
    result = _invoke("chat", source, chat_input=f"y\ny\ny\n{answer}\n")
    assert "Apply these changes" in result.output
    assert "Changes kept in session copy" in result.output
    assert _hashes(source) == before


def test_resume_with_a_missing_original_says_so(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeClient.replies = _edits()

    async def loop(**kwargs: Any) -> Any:
        if kwargs.get("resume"):
            source.rename(source.with_name("moved"))
        return await run_loop(**kwargs)

    monkeypatch.setattr(cli, "run_loop", loop)
    result = _invoke("resume", source)
    assert result.exit_code == 1
    assert "original folder is missing" in result.output
    assert "No file changes." not in result.output
    assert str(source.parent / "state") in result.output
    assert not source.exists()


def _edit_during_run(
    monkeypatch: pytest.MonkeyPatch, edit: Callable[[], object]
) -> None:
    async def loop(**kwargs: Any) -> Any:
        result = await run_loop(**kwargs)
        edit()
        return result

    monkeypatch.setattr(cli, "run_loop", loop)
    monkeypatch.setattr(interactive, "run_loop", loop)


def _patch(source: Path) -> str:
    patches = (source.parent / "state").glob("sessions/*/patch.diff")
    return max(patches, key=lambda path: path.stat().st_mtime_ns).read_text(encoding="utf-8")


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("edited", ["app.py", "new.txt", "old.txt"])
def test_file_edited_by_both_stays_out_of_the_patch(
    source: Path, monkeypatch: pytest.MonkeyPatch, command: str, edited: str
) -> None:
    _edit_during_run(
        monkeypatch, lambda: (source / edited).write_text("user edit\n", encoding="utf-8")
    )
    FakeClient.replies = _edits()
    result = _invoke(command, source)
    assert f"Merge by hand: {edited}" in result.output
    assert f"b/{edited}" not in _patch(source)
    assert "git -c" in result.output
    assert (source / edited).read_text(encoding="utf-8") == "user edit\n"


def test_file_the_user_deleted_stays_out_of_the_patch(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _edit_during_run(monkeypatch, (source / "app.py").unlink)
    FakeClient.replies = _edits()
    assert "Merge by hand: app.py" in _invoke("run", source).output


@pytest.mark.parametrize("command", COMMANDS)
def test_users_edits_to_other_files_stay_out_of_the_patch(
    source: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    (source / "notes.txt").write_text("before\n", encoding="utf-8")

    def edit() -> None:
        (source / "notes.txt").write_text("user edit\n", encoding="utf-8")
        (source / "mine.py").write_text("user file\n", encoding="utf-8")

    _edit_during_run(monkeypatch, edit)
    FakeClient.replies = _edits()
    result = _invoke(command, source)
    assert "Merge by hand" not in result.output
    assert "git -c" in result.output
    assert "notes.txt" not in _patch(source)
    assert "mine.py" not in _patch(source)


@pytest.mark.parametrize("command", COMMANDS)
def test_usage_limit_keeps_and_shows_the_patch(source: Path, command: str) -> None:
    before = _hashes(source)
    FakeClient.replies = [_edits()[0], UsageLimitError("usage limit reached: limit")]
    result = _invoke(command, source)
    assert result.exit_code == 1
    assert result.output.count("usage limit reached") == 1
    assert "Not applied: the run did not finish" in result.output
    assert "git -c" in result.output
    assert "+++ b/new.txt" in _patch(source)
    assert _hashes(source) == before


@pytest.mark.parametrize("command", ["run", "resume"])
def test_refused_write_is_reported_as_a_failure(
    source: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    def refuse(*args: object) -> None:
        raise WorkspaceError("changed meanwhile")

    monkeypatch.setattr(cli, "apply_workspace", refuse)
    FakeClient.replies = _edits()
    _verify(monkeypatch)
    result = _invoke(command, source)
    assert result.exit_code == 1
    assert "Could not apply changes" in result.output
    assert not (source / "new.txt").exists()


@pytest.mark.parametrize("command", COMMANDS)
def test_output_is_printed_without_emoji_replacement(source: Path, command: str) -> None:
    folder = source.rename(source.with_name("job:a:x"))
    (folder / "app.py").write_text("'x:a:y'\n", encoding="utf-8")
    FakeClient.replies = _edits()
    output = _invoke(command, folder).output
    assert f"-C {folder} apply" in output
    assert "-'x:a:y'" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_verified_changes_are_blocked_when_a_file_needs_merging(
    source: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _edit_during_run(
        monkeypatch, lambda: (source / "app.py").write_text("user edit\n", encoding="utf-8")
    )
    FakeClient.replies = _edits()
    _verify(monkeypatch)
    result = _invoke(command, source)
    assert "Not applied: some files need merging by hand." in result.output
    assert not (source / "new.txt").exists()


def test_resume_accepts_changes_applied_by_hand(source: Path) -> None:
    state = source.parent / "state"
    options = ["--state-dir", str(state)]
    env = {"OPENCODE_API_KEY": "k"}
    FakeClient.replies = [_edits()[0], RuntimeError("simulated crash")]
    CliRunner().invoke(cli.app, ["run", "go", "-C", str(source), *options], env=env, input="y\n")
    session = next((state / "sessions").iterdir())
    for name in ("new.txt", "app.py"):
        (source / name).write_bytes((session / "workspace" / name).read_bytes())
    FakeClient.replies = [
        ScriptedReply(
            tool_calls=[tool_call("bash", {"command": "echo 3 > app.py"}, call_id="c9")],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="done"),
    ]
    result = CliRunner().invoke(cli.app, ["resume", session.name, *options], env=env)
    assert "Merge by hand" not in result.output
    assert "Changed files: app.py, old.txt" in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_secrets_never_reach_the_model_or_the_output(
    source: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    marker = "SYNTHETIC-SECRET"
    (source / ".env").write_text(marker, encoding="utf-8")
    requests: list[str] = []

    class RecordingClient(FakeClient):
        def complete(self, request):  # type: ignore[no-untyped-def]
            requests.append(request.model_dump_json())
            return super().complete(request)

    monkeypatch.setattr(cli, "OpenAIChatClient", RecordingClient)
    FakeClient.replies = [
        ScriptedReply(
            tool_calls=[
                tool_call("bash", {"command": "cat .env; grep -r SYNTHETIC ."}, call_id="c1"),
                tool_call("read_file", {"path": ".env"}, call_id="c2"),
            ],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="done"),
    ]
    result = _invoke(command, source)
    assert len(requests) >= 2
    assert not any(marker in request for request in requests)
    assert marker not in result.output
    if command != "resume":
        assert ".env (may hold secrets)" in result.output
    for path in (source.parent / "state").rglob("*"):
        if path.is_file():
            assert marker.encode() not in path.read_bytes(), path


@pytest.mark.parametrize("command", ["run", "chat"])
def test_include_copies_an_ignored_file(source: Path, command: str) -> None:
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / ".gitignore").write_text("_version.py\n", encoding="utf-8")
    (source / "_version.py").write_text("1\n", encoding="utf-8")
    FakeClient.replies = [ScriptedReply(text="done")]
    result = _invoke(command, source, ["--include", "_version.py"])
    assert result.exit_code == 0, result.output
    assert "Left out" not in result.output
    copies = (source.parent / "state").glob("sessions/*/workspace/_version.py")
    assert len(list(copies)) == 1


@pytest.mark.parametrize("command", ["run", "chat"])
def test_overlapping_state_folder_is_refused_before_any_request(
    source: Path, command: str
) -> None:
    FakeClient.replies = []
    result = CliRunner().invoke(
        cli.app,
        [command, "go", "-C", str(source), "--state-dir", str(source / "state")],
        env={"OPENCODE_API_KEY": "k"},
        input="y\n",
    )
    assert result.exit_code == 1
    assert "must not be inside each other" in result.output
    assert not (source / "state").exists()
