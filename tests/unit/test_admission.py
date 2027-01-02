import filecmp
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import latch.sandbox.workspace as workspace
from latch.sandbox.admission import IGNORED_NAMES, WorkspaceError, is_secret
from latch.sandbox.base import hash_workspace
from latch.sandbox.workspace import (
    SessionPaths,
    accept_applied_changes,
    create_session_workspace,
    describe_left_out,
    diff_workspace,
)

TASKS = sorted((Path(__file__).resolve().parents[2] / "bench" / "tasks").glob("**/workspace"))
MARKER = "SYNTHETIC-SECRET"


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _write(root, {"app.py": "x = 1\n", "tests/test_app.py": "y = 1\n"})
    return root


def _session(source: Path, *include: str) -> SessionPaths:
    return create_session_workspace(source, source.parent / "state", "s1", include)


def _names(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix() for path in root.rglob("*") if not path.is_dir()
    )


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        ".env.local",
        "prod.env",
        "config/.ENV",
        "id_rsa",
        "id_ed25519_work",
        "server.pem",
        "tls/server.key",
        ".aws/config",
        "deploy/.ssh/config",
        "credentials.json",
        "terraform.tfstate",
        ".npmrc",
    ],
)
def test_secret_names_are_recognised(name: str) -> None:
    assert is_secret(name)


@pytest.mark.parametrize(
    "name",
    [".env.example", "id_rsa.pub", "secrets.py", "tests/test_env.py", "keys.py", "environment.yml"],
)
def test_ordinary_names_are_not_secret(name: str) -> None:
    assert not is_secret(name)


@pytest.mark.parametrize("state", ["no repository", "tracked", "untracked", "ignored"])
def test_secrets_never_enter_the_session(source: Path, state: str) -> None:
    _write(
        source,
        {
            ".env": MARKER,
            "conf/id_rsa": MARKER,
            "notes.txt": f"-----BEGIN OPENSSH PRIVATE KEY-----\n{MARKER}\n",
        },
    )
    if state != "no repository":
        _git(source, "init", "-q")
    if state == "tracked":
        _git(source, "add", "-A", "-f")
    if state == "ignored":
        _write(source, {".gitignore": ".env\nconf/\nnotes.txt\n"})
    paths = _session(source, ".env", "conf", "notes.txt")
    for path in paths.session_dir.rglob("*"):
        if path.is_file():
            assert MARKER not in path.read_text(encoding="utf-8"), path
    assert {"app.py", "tests/test_app.py"} <= set(_names(paths.workspace))
    summary = describe_left_out(paths)
    assert summary is not None
    for name in (".env", "conf/id_rsa", "notes.txt"):
        assert f"{name} (may hold secrets)" in summary


def test_ignored_files_stay_out_unless_included(source: Path) -> None:
    _git(source, "init", "-q")
    _write(source, {".gitignore": "_version.py\ndist/\n", "_version.py": "1", "dist/a.txt": "a"})
    paths = _session(source)
    assert _names(paths.workspace) == [".gitignore", "app.py", "tests/test_app.py"]
    assert "_version.py (ignored by Git)" in (describe_left_out(paths) or "")
    included = create_session_workspace(
        source, source.parent / "state", "s2", ["_version.py", "dist"]
    )
    assert {"_version.py", "dist/a.txt"} <= set(_names(included.workspace))


@pytest.mark.parametrize("name", ["missing.py", "../outside.txt", "/etc/hostname", "."])
def test_include_must_name_something_inside_the_folder(source: Path, name: str) -> None:
    _write(source.parent, {"outside.txt": "x"})
    with pytest.raises(WorkspaceError, match="--include"):
        _session(source, name)
    assert not (source.parent / "state" / "sessions" / "s1").exists()


def test_project_that_its_parent_repository_ignores_is_still_copied(tmp_path: Path) -> None:
    _write(tmp_path, {"repo/.gitignore": "scratch/\n", "repo/scratch/app.py": "x"})
    _git(tmp_path / "repo", "init", "-q")
    paths = create_session_workspace(tmp_path / "repo" / "scratch", tmp_path / "state", "s1")
    assert _names(paths.workspace) == ["app.py"]


def test_project_settings_cannot_start_a_program(source: Path) -> None:
    _git(source, "init", "-q")
    hook = source.parent / "hook.sh"
    hook.write_text(f"#!/bin/sh\ntouch {source.parent}/ran\n", encoding="utf-8")
    hook.chmod(0o755)
    _git(source, "add", "-A")
    _git(source, "config", "core.fsmonitor", str(hook))
    _session(source)
    assert not (source.parent / "ran").exists()


def test_links_and_special_files(source: Path) -> None:
    _write(source.parent, {"outside/secret.txt": MARKER})
    (source / "good.py").symlink_to("app.py")
    (source / "bad.txt").symlink_to("../outside/secret.txt")
    (source / "bad_folder").symlink_to("../outside")
    (source / "absolute.py").symlink_to(source / "app.py")
    (source / "loop").symlink_to("loop")
    os.mkfifo(source / "pipe")
    paths = _session(source)
    assert _names(paths.workspace) == ["app.py", "good.py", "tests/test_app.py"]
    assert os.readlink(paths.workspace / "good.py") == "app.py"
    summary = describe_left_out(paths) or ""
    for name in ("bad.txt", "bad_folder", "absolute.py", "loop"):
        assert f"{name} (link that leaves the folder)" in summary
    assert "pipe (not a regular file)" in summary
    assert diff_workspace(paths, source) == ("", [], [])


@pytest.mark.parametrize("change", ["edit", "add", "delete"])
def test_folder_that_changes_while_copied_is_refused(
    source: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    read = workspace._read_source_file

    def read_then_change(path: Path) -> tuple[bytes, os.stat_result]:
        result = read(path)
        if path.name == "test_app.py":
            if change == "edit":
                _write(source, {"app.py": "x = 2\n"})
            elif change == "add":
                _write(source, {"new.py": ""})
            else:
                (source / "app.py").unlink()
        return result

    monkeypatch.setattr(workspace, "_read_source_file", read_then_change)
    with pytest.raises(WorkspaceError):
        _session(source)
    assert not (source.parent / "state" / "sessions" / "s1").exists()


@pytest.mark.parametrize("state", ["repo/.state", "repo", "."])
def test_state_and_project_must_not_overlap(source: Path, state: str) -> None:
    with pytest.raises(WorkspaceError, match="inside each other"):
        create_session_workspace(source, source.parent / state, "s1")
    assert _names(source) == ["app.py", "tests/test_app.py"]


def test_unreadable_file_is_left_out(source: Path) -> None:
    _write(source, {"locked.txt": "x"})
    (source / "locked.txt").chmod(0)
    if os.access(source / "locked.txt", os.R_OK):
        pytest.skip("running as root")
    assert "locked.txt (cannot be read)" in (describe_left_out(_session(source)) or "")


def test_base_and_session_start_identical_and_separate(source: Path) -> None:
    (source / "app.py").chmod(0o755)
    paths = _session(source)
    for root in (paths.base, paths.workspace):
        assert _names(root) == _names(source)
        assert (root / "app.py").stat().st_mode == (source / "app.py").stat().st_mode
        assert (root / "app.py").stat().st_mtime_ns == (source / "app.py").stat().st_mtime_ns
    (paths.workspace / "app.py").write_text("changed", encoding="utf-8")
    assert (paths.base / "app.py").read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.parametrize("task", TASKS, ids=lambda path: path.parent.name)
def test_benchmark_workspaces_are_copied_as_before(task: Path, tmp_path: Path) -> None:
    before = tmp_path / "before"
    shutil.copytree(
        task, before, symlinks=True, ignore=shutil.ignore_patterns(*IGNORED_NAMES)
    )
    paths = create_session_workspace(task, tmp_path / "state", "s1")
    assert _names(paths.workspace) == _names(before)
    for name in _names(before):
        assert filecmp.cmp(before / name, paths.workspace / name, shallow=False)
        assert (before / name).stat().st_mode == (paths.workspace / name).stat().st_mode
    assert describe_left_out(paths) is None


def test_all_benchmark_tasks_are_checked() -> None:
    assert len(TASKS) == 40


LINES = "".join(f"line {number}\n" for number in range(20))


def _apply(source: Path, paths: SessionPaths) -> None:
    if not (source / ".git").exists():
        _git(source, "init", "-q")
    _git(source, "apply", str(paths.patch))


def test_edits_to_different_parts_of_one_file_are_merged(source: Path) -> None:
    _write(source, {"app.py": LINES})
    paths = _session(source)
    _write(paths.workspace, {"app.py": LINES.replace("line 2\n", "agent\n")})
    _write(source, {"app.py": LINES.replace("line 17\n", "user\n")})
    _, changed, by_hand = diff_workspace(paths, source)
    assert (changed, by_hand) == (["app.py"], [])
    _apply(source, paths)
    expected = LINES.replace("line 2\n", "agent\n").replace("line 17\n", "user\n")
    assert (source / "app.py").read_text(encoding="utf-8") == expected
    assert diff_workspace(paths, source) == ("", [], [])


def test_undo_after_apply_keeps_the_users_later_edit(source: Path) -> None:
    _write(source, {"app.py": LINES})
    paths = _session(source)
    _write(paths.workspace, {"app.py": LINES.replace("line 2\n", "agent\n")})
    diff_workspace(paths, source)
    _apply(source, paths)
    applied = (source / "app.py").read_text(encoding="utf-8")
    _write(source, {"app.py": applied.replace("line 17\n", "user\n")})

    accept_applied_changes(paths, source)
    _write(paths.workspace, {"app.py": LINES})
    assert diff_workspace(paths, source)[2] == []
    _apply(source, paths)
    assert (source / "app.py").read_text(encoding="utf-8") == LINES.replace("line 17\n", "user\n")


def test_executable_bit_changes_are_in_the_patch(source: Path) -> None:
    paths = _session(source)
    (paths.workspace / "app.py").chmod(0o755)
    assert diff_workspace(paths, source)[1:] == (["app.py"], [])
    _apply(source, paths)
    assert os.access(source / "app.py", os.X_OK)
    assert (source / "app.py").read_text(encoding="utf-8") == "x = 1\n"


def test_new_links_are_reported(source: Path) -> None:
    paths = _session(source)
    (paths.workspace / "alias.py").symlink_to("app.py")
    assert diff_workspace(paths, source) == ("", ["alias.py"], ["alias.py"])


def test_agent_file_at_the_path_of_a_left_out_file_is_not_in_the_patch(source: Path) -> None:
    _write(source, {".env": MARKER})
    paths = _session(source)
    _write(paths.workspace, {".env": "agent\n"})
    patch, _, by_hand = diff_workspace(paths, source)
    assert by_hand == [".env"]
    assert patch == ""


def test_older_session_gets_its_base_back_or_is_refused(source: Path) -> None:
    paths = _session(source)
    shutil.rmtree(paths.base)
    _write(paths.workspace, {"app.py": "x = 2\n"})
    accept_applied_changes(paths, source)
    assert diff_workspace(paths, source)[1:] == (["app.py"], [])

    shutil.rmtree(paths.base)
    _write(source, {"app.py": "user\n"})
    with pytest.raises(WorkspaceError, match="older Latch"):
        accept_applied_changes(paths, source)


def test_file_names_that_are_not_utf8_work(source: Path) -> None:
    name = os.fsdecode(b"caf\xe9.py")
    (source / name).write_text("x\n", encoding="utf-8")
    paths = _session(source)
    hash_workspace(paths.workspace)
    (paths.workspace / name).write_text("y\n", encoding="utf-8")
    assert diff_workspace(paths, source)[1:] == ([name], [])
    _apply(source, paths)
    assert (source / name).read_text(encoding="utf-8") == "y\n"
