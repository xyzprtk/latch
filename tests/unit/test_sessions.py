import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

import latch.cli as cli
import latch.sessions as sessions
from latch.core.events import SessionStartedEvent, UserMessageEvent
from latch.core.session import SessionStore
from latch.sandbox.workspace import create_session_workspace
from latch.sessions import remove_old_sessions, start_session, user_sessions

OLD = datetime.now(UTC) - timedelta(days=31)
RECENT = datetime.now(UTC) - timedelta(days=29)


@pytest.fixture
def state(tmp_path: Path) -> Path:
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "app.py").write_text("made-up-content-771\n")
    return tmp_path / "state"


def _add(state: Path, session_id: str, used: datetime, *, user: bool = True) -> Path:
    """Add a session. Benchmark trials (user=False) have no recorded project folder."""
    source = state.parent / "repo"
    create = start_session if user else create_session_workspace
    paths = create(source, state, session_id)
    store = SessionStore(state / "latch.db", session_id)
    config = {"source_dir": str(source)} if user else {}
    store.emit(
        SessionStartedEvent, system_prompt="", tool_definitions=[], config=config, fingerprint=""
    )
    store.emit(UserMessageEvent, text=f"message-{session_id}-5521")
    with sqlite3.connect(state / "latch.db") as conn:
        conn.execute(
            "UPDATE events SET timestamp = ? WHERE session_id = ? AND seq = 2",
            (used.isoformat(), session_id),
        )
    if user:
        os.utime(paths.session_dir / "source.json", (used.timestamp(), used.timestamp()))
    return paths.session_dir


def _logged(state: Path) -> set[str]:
    with sqlite3.connect(state / "latch.db") as conn:
        return {row[0] for row in conn.execute("SELECT DISTINCT session_id FROM events")}


def _delete(state: Path, session_id: str, *args: str, answers: str = "") -> Result:
    return CliRunner().invoke(
        cli.app, ["delete", session_id, "--state-dir", str(state), *args], input=answers
    )


def test_only_old_user_sessions_are_removed(state: Path) -> None:
    for name, used, user in (
        ("old", OLD, True),
        ("recent", RECENT, True),
        ("resumed", OLD, True),
        ("trial", OLD, False),
    ):
        _add(state, name, used, user=user)
    assert remove_old_sessions(state, keep="resumed") == 1
    kept = {"recent", "resumed", "trial"}
    assert {path.name for path in (state / "sessions").iterdir()} == kept
    assert _logged(state) == kept
    assert (state.parent / "repo" / "app.py").exists()


def test_sessions_with_unclear_details_are_kept(state: Path) -> None:
    _add(state, "no-time", OLD)
    _add(state, "no-start", OLD, user=False)
    with sqlite3.connect(state / "latch.db") as conn:
        conn.execute("UPDATE events SET timestamp = 'x' WHERE session_id = 'no-time'")
        conn.execute("UPDATE events SET payload = 'x' WHERE session_id = 'no-start'")
    (state / "sessions" / "stranger").mkdir()
    link = state / "sessions" / "link"
    link.symlink_to(state / "sessions" / "no-time")
    assert remove_old_sessions(state) == 0
    assert _logged(state) == {"no-time", "no-start"}
    assert link.is_symlink() and (state / "sessions" / "stranger").is_dir()


def test_a_session_that_stopped_before_its_first_event_is_removed(state: Path) -> None:
    paths = start_session(state.parent / "repo", state, "early")
    assert remove_old_sessions(state) == 0
    os.utime(paths.session_dir / "source.json", (OLD.timestamp(), OLD.timestamp()))
    assert remove_old_sessions(state) == 1
    assert not paths.session_dir.exists()


def test_one_failure_does_not_stop_the_others(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a", "b"):
        _add(state, name, OLD)
    real = sessions.delete_session

    def delete(state_dir: Path, session_id: str) -> None:
        if session_id == "a":
            raise PermissionError("no")
        real(state_dir, session_id)

    monkeypatch.setattr(sessions, "delete_session", delete)
    assert remove_old_sessions(state) == 1
    assert _logged(state) == {"a"}


def test_nothing_happens_without_a_usable_database(state: Path) -> None:
    assert remove_old_sessions(state) == 0
    assert not state.exists()
    state.mkdir()
    (state / "latch.db").write_text("not a database, just some text that is long enough")
    assert remove_old_sessions(state) == 0


def test_delete_removes_the_files_and_the_log(state: Path) -> None:
    folder = _add(state, "mine", RECENT)
    _add(state, "other", RECENT)
    outside = state.parent / "outside"
    outside.mkdir()
    outside.chmod(0o755)
    (outside / "keep.txt").write_text("keep")
    locked = folder / "workspace" / "locked" / "inner"
    locked.mkdir(parents=True)
    (locked / "file").write_text("x")
    (locked.parent / "link").symlink_to(outside)
    locked.chmod(0)
    locked.parent.chmod(0o500)

    kept = _delete(state, "mine", answers="n\n")
    assert kept.exit_code == 1 and folder.exists()
    done = _delete(state, "mine", answers="y\n")
    assert done.exit_code == 0, done.output
    assert str(state.parent / "repo") in done.output
    assert not folder.exists()
    assert _logged(state) == {"other"}
    data = b"".join(path.read_bytes() for path in state.glob("latch.db*"))
    assert b"message-mine-5521" not in data
    assert b"message-other-5521" in data
    assert (outside / "keep.txt").read_text() == "keep"
    assert outside.stat().st_mode & 0o777 == 0o755
    assert _delete(state, "other", "--yes").exit_code == 0


def test_delete_removes_only_a_link_to_a_folder(state: Path) -> None:
    folder = _add(state, "mine", RECENT)
    target = folder.rename(state.parent / "moved")
    (target / "workspace").chmod(0o755)
    folder.symlink_to(target)
    assert _delete(state, "mine", "--yes").exit_code == 0
    assert not folder.is_symlink()
    assert (target / "workspace" / "app.py").exists()
    assert (target / "workspace").stat().st_mode & 0o777 == 0o755
    assert _logged(state) == set()


@pytest.mark.parametrize("session_id", ["trial", "gone", "..", "../repo", "", "."])
def test_delete_refuses_what_is_not_a_user_session(state: Path, session_id: str) -> None:
    _add(state, "trial", OLD, user=False)
    (state / "source.json").write_text(json.dumps({"source_dir": "/x"}))
    result = _delete(state, session_id, "--yes")
    assert result.exit_code == 1
    assert "may belong to a benchmark" in result.output
    assert (state / "sessions" / "trial" / "workspace" / "app.py").exists()
    assert _logged(state) == {"trial"}
    assert (state.parent / "repo" / "app.py").exists()


def test_an_old_session_is_removed_at_the_next_run(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_cli import FakeClient, FakeContainerSandbox

    from latch.models.scripted import ScriptedReply

    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    FakeClient.replies = [ScriptedReply(text="ok")]
    _add(state, "old", OLD)
    result = CliRunner().invoke(
        cli.app,
        ["run", "go", "-C", str(state.parent / "repo"), "--state-dir", str(state)],
        env={"OPENCODE_API_KEY": "k"},
        input="y\n",
    )
    assert result.exit_code == 0, result.output
    assert "Removed 1 session not used for 30 days." in result.output
    assert "old" not in _logged(state)
    assert len(user_sessions(state)) == 1
