import contextlib
import json
import os
import re
import shutil
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from latch.config import API_KEY_ENV
from latch.core.session import delete_events, session_starts
from latch.sandbox.workspace import (
    SessionPaths,
    create_session_workspace,
    left_out_secrets,
    session_paths,
)
from latch.secrets import Redactor, read_secret_values

SOURCE_FILE = "source.json"
KEEP_FOR = timedelta(days=30)
SESSION_ID = re.compile(r"[A-Za-z0-9_-]+")


def start_session(
    source: Path, state_dir: Path, session_id: str, include: Sequence[str] = ()
) -> SessionPaths:
    """Copy the project and record where it came from, so that Latch may remove it later."""
    paths = create_session_workspace(source, state_dir, session_id, include)
    (paths.session_dir / SOURCE_FILE).write_text(
        json.dumps({"source_dir": str(source)}), encoding="utf-8"
    )
    return paths


def session_redactor(paths: SessionPaths, source: Path | None) -> Redactor:
    """Hide the API key and the secrets in the files that the session left out."""
    values = read_secret_values(source, left_out_secrets(paths)) if source is not None else set()
    return Redactor({*values, os.environ.get(API_KEY_ENV, "").strip()})


def _recorded_source(paths: SessionPaths) -> str | None:
    try:
        source = json.loads((paths.session_dir / SOURCE_FILE).read_text("utf-8"))["source_dir"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return source if isinstance(source, str) else None


def user_sessions(state_dir: Path) -> dict[str, tuple[str, datetime | None]]:
    """Map each session with a recorded project folder to that folder and its last use, if clear.

    Benchmark trials share the state folder and have no project folder, so they are not listed.
    """
    found: dict[str, tuple[str, datetime | None]] = {}
    logged = session_starts(state_dir / "latch.db")
    for session_id, (config, last_used) in logged.items():
        source = config.get("source_dir") or _recorded_source(session_paths(state_dir, session_id))
        if isinstance(source, str) and SESSION_ID.fullmatch(session_id):
            found[session_id] = (source, last_used)
    root = state_dir / "sessions"
    for folder in root.iterdir() if root.is_dir() else ():
        paths = session_paths(state_dir, folder.name)
        source = _recorded_source(paths)
        if source is None or folder.is_symlink() or folder.name in logged:
            continue
        modified = (paths.session_dir / SOURCE_FILE).stat().st_mtime
        found[folder.name] = (source, datetime.fromtimestamp(modified, UTC))
    return found


def delete_session(state_dir: Path, session_id: str) -> None:
    folder = session_paths(state_dir, session_id).session_dir
    if folder.is_symlink():
        folder.unlink()
    elif folder.is_dir():
        for parent, names, _ in os.walk(folder):
            for name in names:
                path = os.path.join(parent, name)
                if not os.path.islink(path):
                    os.chmod(path, 0o700)
        shutil.rmtree(folder)
    delete_events(state_dir / "latch.db", session_id)


def remove_old_sessions(state_dir: Path, *, keep: str | None = None) -> int:
    """Remove the user's sessions that were not used for 30 days."""
    limit = datetime.now(UTC) - KEEP_FOR
    try:
        sessions = user_sessions(state_dir)
    except (OSError, sqlite3.Error):
        return 0
    removed = 0
    for session_id, (_, last_used) in sessions.items():
        if session_id == keep or last_used is None or last_used >= limit:
            continue
        with contextlib.suppress(OSError, sqlite3.Error):
            delete_session(state_dir, session_id)
            removed += 1
    return removed


def describe_removed(count: int) -> str:
    return f"Removed {count} session{'s' if count != 1 else ''} not used for 30 days."
