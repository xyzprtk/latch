import json
from pathlib import Path

import pytest

from latch.sandbox.workspace import (
    WorkspaceError,
    apply_workspace,
    create_session_workspace,
    diff_workspace,
    session_paths,
)


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "app.py").write_text("value = 1\n", encoding="utf-8")
    (source / "notes.md").write_text("keep\n", encoding="utf-8")
    (source / "remove.txt").write_text("bye\n", encoding="utf-8")
    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "app.pyc").write_bytes(b"cache")
    (source / ".git").mkdir()
    (source / ".git" / "config").write_text("git\n", encoding="utf-8")
    return source


def test_workspace_copy_and_ignored_paths(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    assert paths.workspace.is_dir()
    assert (paths.workspace / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    assert not (paths.workspace / "__pycache__").exists()
    assert not (paths.workspace / ".git").exists()
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert sorted(manifest) == ["app.py", "notes.md", "remove.txt"]
    assert paths == session_paths(tmp_path / "state", "s1")
    assert paths.artifacts.is_dir()


def test_diff_and_apply_changes_only_original(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "app.py").write_text("value = 2\n", encoding="utf-8")
    (paths.workspace / "remove.txt").unlink()
    (paths.workspace / "added.py").write_text("new = True\n", encoding="utf-8")

    assert (source / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    assert (source / "remove.txt").exists()

    patch, changed = diff_workspace(paths, source)
    assert changed == ["added.py", "app.py", "remove.txt"]
    assert "value = 2" in patch
    assert "+++ b/added.py" in patch
    assert "--- a/remove.txt" in patch
    assert paths.patch.read_text(encoding="utf-8") == patch

    applied = apply_workspace(paths, source)
    assert applied == ["added.py", "app.py", "remove.txt"]
    assert (source / "app.py").read_text(encoding="utf-8") == "value = 2\n"
    assert not (source / "remove.txt").exists()
    assert (source / "added.py").read_text(encoding="utf-8") == "new = True\n"


def test_apply_refuses_when_original_changed_since_copy(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (source / "app.py").write_text("user changed\n", encoding="utf-8")
    (paths.workspace / "app.py").write_text("agent changed\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="changed since session start"):
        apply_workspace(paths, source)


def test_apply_refuses_new_conflicting_original_file(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "new.py").write_text("agent\n", encoding="utf-8")
    (source / "new.py").write_text("user\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="conflicting file"):
        apply_workspace(paths, source)


def test_apply_can_be_repeated_after_source_is_synced(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "app.py").write_text("value = 2\n", encoding="utf-8")
    assert apply_workspace(paths, source) == ["app.py"]
    (paths.workspace / "app.py").write_text("value = 3\n", encoding="utf-8")
    assert apply_workspace(paths, source) == ["app.py"]
    assert (source / "app.py").read_text(encoding="utf-8") == "value = 3\n"
    (source / "app.py").write_text("user edited\n", encoding="utf-8")
    (paths.workspace / "app.py").write_text("value = 4\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="changed since session start"):
        apply_workspace(paths, source)
