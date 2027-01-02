import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from latch.sandbox.admission import WorkspaceError
from latch.sandbox.workspace import (
    SessionPaths,
    accept_applied_changes,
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
    subprocess.run(["git", "init", "-q", str(source)], check=True)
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

    patch, changed, by_hand = diff_workspace(paths, source)
    assert by_hand == []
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


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param({"a.py": b"x = 1\n"}, {"a.py": b"x = 2\n"}, id="edit"),
        pytest.param({"a.py": b"x = 1"}, {"a.py": b"x = 2\n"}, id="newline added at the end"),
        pytest.param({"a.py": b"x = 1\n"}, {"a.py": b"x = 2"}, id="newline removed at the end"),
        pytest.param({"a.py": b"x\ny"}, {"a.py": b"z\ny"}, id="no newline on unchanged line"),
        pytest.param({}, {"a.py": b"x = 1", "b.py": b"y = 1\n"}, id="new files"),
        pytest.param({}, {"pkg/__init__.py": b""}, id="new empty file"),
        pytest.param({"a.py": b""}, {}, id="deleted empty file"),
        pytest.param({"a.py": b"x = 1"}, {}, id="deleted file"),
        pytest.param({"a.py": b""}, {"a.py": b"x = 1\n"}, id="empty file filled"),
        pytest.param({"a.py": b"x = 1\n"}, {"a.py": b""}, id="file emptied"),
        pytest.param({"a.py": b"x\r\ny\r\n"}, {"a.py": b"x\r\nz\r\n"}, id="windows lines"),
        pytest.param(
            {"a.py": b"x\x0cy\rz\xe2\x80\xa8w\n"}, {"a.py": b"x\x0cy\rq\n"}, id="odd line breaks"
        ),
        pytest.param({"a.py": b"caf\xe9\n"}, {"a.py": b"caf\xe8\n"}, id="not utf-8"),
        pytest.param(
            {"a.bin": bytes(range(256)) * 3, "gone.bin": b"\0\1"},
            {"a.bin": bytes(range(255)) * 3, "new.bin": b"\0" * 53},
            id="binary",
        ),
        pytest.param({}, {'my "odd"\n\u00e9 file.py': b"x\n"}, id="odd file name"),
        pytest.param({"my file.py": b"x\n"}, {"my file.py": b"y\n"}, id="space in file name"),
    ],
)
def test_git_can_apply_the_patch_exactly(
    tmp_path: Path, before: dict[str, bytes], after: dict[str, bytes]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for name, data in before.items():
        (source / name).write_bytes(data)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    for name in before.keys() - after.keys():
        (paths.workspace / name).unlink()
    for name, data in after.items():
        (paths.workspace / name).parent.mkdir(exist_ok=True)
        (paths.workspace / name).write_bytes(data)

    diff_workspace(paths, source)
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "apply", str(paths.patch)], check=True)

    result = {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }
    assert result == after


def test_patch_keeps_the_executable_bit_of_a_new_file(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "run.sh").write_text("true\n", encoding="utf-8")
    (paths.workspace / "run.sh").chmod(0o755)
    diff_workspace(paths, source)
    subprocess.run(["git", "apply", str(paths.patch)], cwd=source, check=True)
    assert os.access(source / "run.sh", os.X_OK)


def _apply_by_hand(source: Path, paths: SessionPaths) -> int:
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    command = ["git", "-C", str(source), "apply", str(paths.patch)]
    return subprocess.run(command, capture_output=True).returncode


def test_an_earlier_apply_command_cannot_undo_a_later_user_edit(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "app.py").write_text("value = 2\n", encoding="utf-8")
    diff_workspace(paths, source)

    accept_applied_changes(paths, source)
    (source / "app.py").write_text("value = 1\nmine = True\n", encoding="utf-8")
    (paths.workspace / "notes.md").write_text("agent\n", encoding="utf-8")
    _, changed, by_hand = diff_workspace(paths, source)
    assert changed == ["app.py", "notes.md"]
    assert by_hand == ["app.py"]
    assert _apply_by_hand(source, paths) == 0
    assert (source / "app.py").read_text(encoding="utf-8") == "value = 1\nmine = True\n"
    assert (source / "notes.md").read_text(encoding="utf-8") == "agent\n"


def test_undone_change_is_reported_when_it_is_still_in_the_original(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "app.py").write_text("value = 2\n", encoding="utf-8")
    diff_workspace(paths, source)
    assert _apply_by_hand(source, paths) == 0
    (source / "app.py").write_text("value = 2\nmine = True\n", encoding="utf-8")

    accept_applied_changes(paths, source)
    (paths.workspace / "app.py").write_text("value = 1\n", encoding="utf-8")
    assert diff_workspace(paths, source) == ("", ["app.py"], ["app.py"])


def test_applied_changes_become_the_starting_point(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "app.py").write_text("value = 2\n", encoding="utf-8")
    (paths.workspace / "remove.txt").unlink()
    diff_workspace(paths, source)
    assert _apply_by_hand(source, paths) == 0
    assert diff_workspace(paths, source) == ("", [], [])

    accept_applied_changes(paths, source)
    (source / "app.py").write_text("only the user\n", encoding="utf-8")
    (source / "remove.txt").write_text("the user wants it back\n", encoding="utf-8")
    assert diff_workspace(paths, source) == ("", [], [])


def test_missing_original_does_not_lose_a_pending_deletion(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "remove.txt").unlink()
    moved = source.rename(tmp_path / "moved")
    accept_applied_changes(paths, source)
    moved.rename(source)
    assert diff_workspace(paths, source)[1] == ["remove.txt"]


def test_file_replaced_by_a_link_is_not_deleted_by_the_patch(tmp_path: Path) -> None:
    source = _source(tmp_path)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "app.py").unlink()
    (paths.workspace / "app.py").symlink_to("notes.md")
    assert diff_workspace(paths, source) == ("", ["app.py"], ["app.py"])


def test_folder_replaced_by_a_link_is_not_deleted_by_the_patch(tmp_path: Path) -> None:
    source = _source(tmp_path)
    (source / "pkg").mkdir()
    (source / "pkg" / "a.py").write_text("x\n", encoding="utf-8")
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "pkg" / "a.py").unlink()
    (paths.workspace / "pkg").rmdir()
    (paths.workspace / "pkg").symlink_to("missing")
    assert diff_workspace(paths, source) == ("", ["pkg", "pkg/a.py"], ["pkg", "pkg/a.py"])


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


def _shape(tmp_path: Path, files: dict[str, str]) -> tuple[Path, SessionPaths]:
    source = tmp_path / "source"
    for name, text in {**files, "other.py": "o = 1\n"}.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(text)
    paths = create_session_workspace(source, tmp_path / "state", "s1")
    (paths.workspace / "other.py").write_text("o = 2\n")
    return source, paths


def _file_to_folder(workspace: Path) -> None:
    (workspace / "data").unlink()
    (workspace / "data").mkdir()
    (workspace / "data" / "a.json").write_text("{}\n")


def _folder_to_file(workspace: Path) -> None:
    shutil.rmtree(workspace / "data")
    (workspace / "data").write_text("flat\n")


@pytest.mark.parametrize(
    ("files", "change"),
    [({"data": "x\n"}, _file_to_folder), ({"data/a.json": "x\n"}, _folder_to_file)],
)
def test_file_and_folder_can_swap_places(
    tmp_path: Path, files: dict[str, str], change: Callable[[Path], None]
) -> None:
    source, paths = _shape(tmp_path, files)
    change(paths.workspace)
    _, _, by_hand = diff_workspace(paths, source)
    assert by_hand == []
    assert _apply_by_hand(source, paths) == 0
    assert _tree(source) == _tree(paths.workspace)
    accept_applied_changes(paths, source)
    assert diff_workspace(paths, source) == ("", [], [])
    assert _tree(paths.base) == _tree(paths.workspace)


@pytest.mark.parametrize(
    ("files", "change", "edited", "expected"),
    [
        ({"data": "x\n"}, _file_to_folder, "data", ["data", "data/a.json"]),
        ({"data/a.json": "x\n"}, _folder_to_file, "data/a.json", ["data", "data/a.json"]),
        ({"data/a.json": "x\n"}, _folder_to_file, "data/mine", ["data", "data/a.json"]),
        ({"data/a.json": "x\n"}, _folder_to_file, "data/sub/mine", ["data", "data/a.json"]),
    ],
)
def test_user_edit_in_the_way_of_a_swap_does_not_block_other_files(
    tmp_path: Path,
    files: dict[str, str],
    change: Callable[[Path], None],
    edited: str,
    expected: list[str],
) -> None:
    source, paths = _shape(tmp_path, files)
    change(paths.workspace)
    (source / edited).parent.mkdir(exist_ok=True)
    (source / edited).write_text("user\n")
    before = _tree(source)
    _, _, by_hand = diff_workspace(paths, source)
    assert by_hand == expected
    assert _apply_by_hand(source, paths) == 0
    assert _tree(source) == {**before, "other.py": "o = 2\n"}


def test_change_undone_in_a_failed_turn_is_dropped_from_the_saved_patch(tmp_path: Path) -> None:
    source, paths = _shape(tmp_path, {})
    diff_workspace(paths, source)
    accept_applied_changes(paths, source)
    (paths.workspace / "other.py").write_text("o = 1\n")
    accept_applied_changes(paths, source)
    assert paths.patch.read_text() == ""


def test_new_file_applied_during_a_turn_and_then_undone_is_reported(tmp_path: Path) -> None:
    source, paths = _shape(tmp_path, {})
    (paths.workspace / "new.py").write_text("n = 1\n")
    diff_workspace(paths, source)
    accept_applied_changes(paths, source)
    assert _apply_by_hand(source, paths) == 0
    (paths.workspace / "new.py").unlink()
    _, changed, by_hand = diff_workspace(paths, source)
    assert (changed, by_hand) == (["new.py"], ["new.py"])


@pytest.mark.parametrize("dies", [True, False])
def test_undone_change_the_user_takes_later_is_reported_once(tmp_path: Path, dies: bool) -> None:
    source, paths = _shape(tmp_path, {})
    diff_workspace(paths, source)
    accept_applied_changes(paths, source)
    (paths.workspace / "other.py").write_text("o = 1\n")
    if not dies:
        assert diff_workspace(paths, source) == ("", [], [])
    (source / "other.py").write_text("o = 2\n")
    reports = []
    for _ in range(3):
        accept_applied_changes(paths, source)
        reports.append(diff_workspace(paths, source)[2])
    assert reports == [["other.py"], [], []]


def test_users_permission_change_is_kept(tmp_path: Path) -> None:
    source, paths = _shape(tmp_path, {})
    (source / "other.py").chmod(0o755)
    assert diff_workspace(paths, source)[1:] == (["other.py"], [])
    assert _apply_by_hand(source, paths) == 0
    assert (source / "other.py").read_text() == "o = 2\n"
    assert os.access(source / "other.py", os.X_OK)


@pytest.mark.parametrize(
    "obstacle", ["file in place of the folder", "empty folder", "linked folder"]
)
def test_obstacles_in_the_folder_do_not_block_other_files(tmp_path: Path, obstacle: str) -> None:
    source, paths = _shape(tmp_path, {"data/a.json": "x\n"})
    if obstacle == "file in place of the folder":
        (paths.workspace / "new").mkdir()
        (paths.workspace / "new" / "a.py").write_text("n\n")
        (source / "new").write_text("user\n")
    else:
        _folder_to_file(paths.workspace)
        if obstacle == "linked folder":
            (source / "full").mkdir()
            (source / "full" / "mine.py").write_text("user\n")
            (source / "data" / "link").symlink_to("../full")
        else:
            (source / "data" / "empty").mkdir()
    _, _, by_hand = diff_workspace(paths, source)
    assert by_hand == (["new/a.py"] if "place" in obstacle else ["data", "data/a.json"])
    assert _apply_by_hand(source, paths) == 0
    assert (source / "other.py").read_text() == "o = 2\n"


def test_change_from_a_failed_turn_is_remembered(tmp_path: Path) -> None:
    source, paths = _shape(tmp_path, {})
    accept_applied_changes(paths, source)
    (paths.workspace / "other.py").write_text("o = 1\n")
    assert _apply_by_hand(source, paths) == 0
    accept_applied_changes(paths, source)
    accept_applied_changes(paths, source)
    assert diff_workspace(paths, source)[2] == ["other.py"]
