import contextlib
import filecmp
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import latch.sandbox.admission as admission
import latch.sandbox.workspace as workspace
from latch.sandbox.admission import IGNORED_NAMES, WorkspaceError, is_secret, run_git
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
        ".terraformrc",
        ".env-local",
        ".env~",
        ".env/prod",
        "prod.env.local",
        ".secrets",
        "secret.json",
        "credentials.yaml",
        "credentials.bak",
        "serviceAccountKey.json",
        "client_secret_123.json",
        "terraform.tfvars.json",
        "kubeconfig",
        "putty.ppk",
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


@pytest.mark.parametrize("name", ["scratch", "scratch/deep", "scratch/very/deep"])
@pytest.mark.parametrize("rule", ["scratch/", "/scratch/", "*"])
def test_project_in_an_ignored_folder_is_still_copied(
    tmp_path: Path, name: str, rule: str
) -> None:
    project = tmp_path / "repo" / name
    _write(project, {"app.py": "x", "sub/b.py": "x", "out.txt": "x", ".gitignore": "out.txt\n"})
    _write(tmp_path, {"repo/.gitignore": f"{rule}\n"})
    _git(tmp_path / "repo", "init", "-q")
    paths = create_session_workspace(project, tmp_path / "state", "s1")
    assert _names(paths.workspace) == [".gitignore", "app.py", "sub/b.py"]
    _git(project, "add", "-f", "app.py")
    forced = create_session_workspace(project, tmp_path / "state", "s2")
    assert _names(forced.workspace) == ["app.py"]
    assert "  sub" in (describe_left_out(forced) or "")


@pytest.mark.parametrize(
    "rules",
    [
        "*.cfg\npasswords",
        "*\n!*/\n!*.py",
        "*\n!*/\n!*.*\n*.cfg",
        "conf/*\n!conf/*.py",
        "conf/*",
        "conf/**",
    ],
)
def test_folder_with_only_ignored_files_is_refused(tmp_path: Path, rules: str) -> None:
    conf = tmp_path / "repo" / "conf"
    _write(conf, {"database.cfg": MARKER, "passwords": MARKER})
    _write(tmp_path, {"repo/.gitignore": f"{rules}\n"})
    _git(tmp_path / "repo", "init", "-q")
    with pytest.raises(WorkspaceError, match="ignores everything"):
        create_session_workspace(conf, tmp_path / "state", "s1")
    named = create_session_workspace(conf, tmp_path / "state", "s2", ["passwords"])
    assert _names(named.workspace) == ["passwords"]
    assert "database.cfg (ignored by Git)" in (describe_left_out(named) or "")


def test_own_repository_counts_even_when_a_parent_ignores_it(source: Path) -> None:
    _git(source.parent, "init", "-q")
    _write(source.parent, {".gitignore": "repo/\n"})
    _git(source, "init", "-q")
    (source / ".git" / "info" / "exclude").write_text("*\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="ignores everything"):
        _session(source)


def test_empty_git_folder_above_the_project_is_not_a_repository(source: Path) -> None:
    (source.parent / ".git").mkdir()
    assert _names(_session(source).workspace) == ["app.py", "tests/test_app.py"]


def test_broken_repository_above_the_project_is_named(source: Path) -> None:
    (source.parent / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match=rf"\(repository: {source.parent}/.git\)"):
        _session(source)


@pytest.mark.parametrize("other", ["other", "."])
def test_repository_of_another_folder_is_refused(source: Path, other: str) -> None:
    _write(source, {".gitignore": "passwords.txt\n", "passwords.txt": MARKER})
    _write(source.parent, {"other/passwords.txt": ""})
    _git(source, "init", "-q")
    _git(source, "config", "core.worktree", str(source.parent / other))
    with pytest.raises(WorkspaceError):
        _session(source)


@pytest.mark.parametrize(
    "locked", [".git", ".gitignore", "repo/.gitignore", ".git/info/exclude", "link"]
)
def test_ignore_rules_that_cannot_be_read_stop_the_copy(source: Path, locked: str) -> None:
    top = source.parent / "top"
    _write(top, {"repo/app.py": "", "repo/passwords.txt": MARKER, "rules": "passwords.txt\n"})
    _write(top, {".gitignore": "passwords.txt\n", "repo/.gitignore": "x\n"})
    _git(top, "init", "-q")
    path = top / (".gitignore" if locked == "link" else locked)
    if locked == "link":
        path.unlink()
        path.symlink_to("rules")
    else:
        path.chmod(0)
        if os.access(path, os.R_OK):
            pytest.skip("running as root")
    with pytest.raises(WorkspaceError, match="Git could not list"):
        create_session_workspace(top / "repo", source.parent / "state", "s1")
    if locked != "link":
        path.chmod(0o755)


@pytest.mark.parametrize("name", ["with space", "line\nbreak", "ends\n", "h\u00e9llo", ":odd"])
def test_unusual_project_names(tmp_path: Path, name: str) -> None:
    for index, root in enumerate((tmp_path / name, tmp_path / "home" / "deep" / name)):
        _write(root, {"app.py": "", ".gitignore": "out.txt\n", "out.txt": ""})
        if index == 0:
            _git(root, "init", "-q")
        else:
            _write(tmp_path / "home", {".gitignore": "*\n"})
            _git(tmp_path / "home", "init", "-q")
        paths = create_session_workspace(root, tmp_path / "state", f"s{index}")
        assert _names(paths.workspace) == [".gitignore", "app.py"]


def test_linked_worktree_and_submodule(source: Path) -> None:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    _write(source, {".gitignore": "out.txt\n"})
    _git(source, "init", "-q")
    _git(source, "add", "-A")
    _git(source, *identity, "commit", "-qm", "start")
    tree, top = source.parent / "tree", source.parent / "top"
    _git(source, "worktree", "add", "-q", str(tree))
    top.mkdir()
    _git(top, "init", "-q")
    _git(top, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(source), "lib")
    for index, project in enumerate((tree, top / "lib")):
        _write(project, {"out.txt": "x"})
        paths = create_session_workspace(project, source.parent / "state", f"w{index}")
        assert _names(paths.workspace) == [".gitignore", "app.py", "tests/test_app.py"]
    outer = create_session_workspace(top, source.parent / "state", "outer")
    assert "lib (separate repository)" in (describe_left_out(outer) or "")
    whole = create_session_workspace(top, source.parent / "state", "whole", ["lib"])
    assert "lib/app.py" in _names(whole.workspace)
    assert "separate repository" not in (describe_left_out(whole) or "")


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
    paths = _session(source, "pipe")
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


@pytest.mark.parametrize("original", ["unchanged", "missing"])
def test_older_session_is_refused(source: Path, original: str) -> None:
    paths = _session(source)
    shutil.rmtree(paths.base)
    if original == "missing":
        shutil.rmtree(source)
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


@pytest.mark.parametrize(
    "text",
    [
        "\ufeff-----BEGIN RSA PRIVATE KEY-----\n",
        "# my key\n-----BEGIN PRIVATE KEY-----\n",
        "Bag Attributes\n    x: y\n-----BEGIN ENCRYPTED PRIVATE KEY-----\n",
        "key: |\n  -----BEGIN EC PRIVATE KEY-----\n",
        "PuTTY-User-Key-File-3: ssh-ed25519\n",
        "---- BEGIN SSH2 ENCRYPTED PRIVATE KEY ----\n",
    ],
)
def test_private_keys_are_found_by_their_content(source: Path, text: str) -> None:
    _write(source, {"notes.txt": text, "test_keys.py": f'KEY = """\n{text}"""\n'})
    paths = _session(source)
    assert _names(paths.workspace) == ["app.py", "test_keys.py", "tests/test_app.py"]
    assert "notes.txt (may hold secrets)" in (describe_left_out(paths) or "")


@pytest.mark.parametrize("url", ["ssh://127.0.0.1/x", "ext::HOOK"])
def test_missing_objects_cannot_start_a_program(
    source: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    hook = source.parent / "hook.sh"
    hook.write_text(f"#!/bin/sh\nenv > {source.parent}/ran\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    _write(source, {"sub/.gitignore": "ignored\n", "sub/other.txt": "x"})
    _git(source, "init", "-q")
    _git(source, "add", "-A")
    blob = subprocess.run(
        ["git", "-C", str(source), "rev-parse", ":sub/.gitignore"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    _git(source, "update-index", "--skip-worktree", "sub/.gitignore")
    (source / "sub/.gitignore").unlink()
    _write(source, {"sub/untracked.txt": "x"})
    (source / ".git/objects" / blob[:2] / blob[2:]).unlink()
    for key, value in {
        "core.repositoryformatversion": "1",
        "extensions.partialClone": "origin",
        "remote.origin.promisor": "true",
        "remote.origin.url": url.replace("HOOK", str(hook)),
        "core.sshCommand": str(hook),
        "protocol.ext.allow": "always",
    }.items():
        _git(source, "config", key, value)
    monkeypatch.setenv("OPENCODE_API_KEY", "fake")
    with contextlib.suppress(WorkspaceError):
        _session(source)
    assert not (source.parent / "ran").exists()
    assert b"OPENCODE_API_KEY" not in run_git(["-c", "alias.e=!env", "e"], source).stdout


@pytest.mark.parametrize("damage", ["index", "config", "version", "no git"])
def test_git_failure_stops_instead_of_copying_ignored_files(
    source: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    _write(source, {".gitignore": "passwords.txt\n", "passwords.txt": MARKER})
    _git(source, "init", "-q")
    _git(source, "add", "-A")
    if damage == "version":
        _git(source, "config", "core.repositoryformatversion", "99")
    elif damage == "no git":
        monkeypatch.setenv("PATH", str(source.parent / "nowhere"))
    else:
        (source / ".git" / damage).write_text("[broken", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="(?i)git"):
        _session(source)
    assert not (source.parent / "state" / "sessions" / "s1").exists()


@pytest.mark.parametrize("where", ["new repository", "no repository", "ignored by its parent"])
def test_projects_own_ignore_rules_always_count(source: Path, where: str) -> None:
    _write(source, {".gitignore": "*\n!*/\n!*.py\n", "passwords.txt": MARKER})
    if where == "new repository":
        _git(source, "init", "-q")
    elif where == "ignored by its parent":
        _git(source.parent, "init", "-q")
        _write(source.parent, {".gitignore": "repo/\n"})
    paths = _session(source)
    assert _names(paths.workspace) == ["app.py", "tests/test_app.py"]
    assert "passwords.txt (ignored by Git)" in (describe_left_out(paths) or "")


def test_git_variables_do_not_redirect_the_listing(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(source, "init", "-q")
    _write(tmp_path / "other", {"elsewhere.py": ""})
    _git(tmp_path / "other", "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "other"))
    assert _names(_session(source).workspace) == ["app.py", "tests/test_app.py"]


@pytest.mark.parametrize("now", ["file", "loop", "locked", "link"])
def test_tracked_folder_that_became_something_else(source: Path, now: str) -> None:
    _write(source, {"data/a.json": MARKER})
    _write(source.parent, {"outside/a.json": MARKER})
    _git(source, "init", "-q")
    _git(source, "add", "-A")
    data = source / "data"
    if now == "locked":
        data.chmod(0)
        if os.access(data, os.X_OK):
            pytest.skip("running as root")
    else:
        shutil.rmtree(data)
        if now == "file":
            data.write_text("flat\n", encoding="utf-8")
        else:
            data.symlink_to("data" if now == "loop" else "../outside")
    paths = _session(source)
    data.chmod(0o755) if now == "locked" else None
    expected = ["app.py", *(["data"] if now == "file" else []), "tests/test_app.py"]
    assert _names(paths.workspace) == expected


@pytest.mark.parametrize("swap", ["link", "pipe"])
def test_file_swapped_during_the_copy_is_not_followed(
    source: Path, monkeypatch: pytest.MonkeyPatch, swap: str
) -> None:
    _write(source.parent, {"outside.txt": MARKER})
    read = workspace._read_source_file

    def swap_then_read(path: Path) -> tuple[bytes, os.stat_result]:
        if path.name == "app.py":
            path.unlink()
            if swap == "link":
                path.symlink_to("../outside.txt")
            else:
                os.mkfifo(path)
        data, info = read(path)
        assert MARKER.encode() not in data
        return data, info

    monkeypatch.setattr(workspace, "_read_source_file", swap_then_read)
    with pytest.raises(WorkspaceError, match="Could not copy"):
        _session(source)


def test_interrupted_copy_leaves_nothing_behind(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(path: Path) -> tuple[bytes, os.stat_result]:
        raise KeyboardInterrupt

    monkeypatch.setattr(workspace, "_read_source_file", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _session(source)
    assert not (source.parent / "state" / "sessions" / "s1").exists()


def test_git_that_never_answers_is_stopped(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _git(source, "init", "-q")
    os.mkfifo(source / ".gitignore")
    monkeypatch.setattr(admission, "GIT_TIMEOUT_S", 0.5)
    with pytest.raises(WorkspaceError, match="did not finish"):
        _session(source)


def test_include_through_a_linked_folder_lists_nothing_from_outside(source: Path) -> None:
    _write(source.parent, {"outside/sub/private-name.txt": "x"})
    (source / "linked").symlink_to("../outside")
    summary = describe_left_out(_session(source, "linked/sub")) or ""
    assert "linked/sub (inside a linked folder)" in summary
    assert "private-name" not in summary


def test_project_path_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    source = tmp_path / os.fsdecode(b"r\xe9po")
    _write(source, {"app.py": ""})
    with pytest.raises(WorkspaceError, match="not valid UTF-8"):
        create_session_workspace(source, tmp_path / "state", "s1")


@pytest.mark.parametrize("other", [".env", "linked", "nested/app.py"])
def test_folder_with_other_files_left_out_is_not_called_ignored(tmp_path: Path, other: str) -> None:
    new = tmp_path / "top" / "new"
    _write(new, {"debug.log": "x"})
    _write(tmp_path, {"top/.gitignore": "*.log\n"})
    _git(tmp_path / "top", "init", "-q")
    if other == "linked":
        (new / other).symlink_to("/tmp")
    else:
        _write(new, {other: MARKER})
    if other.startswith("nested"):
        _git(new / "nested", "init", "-q")
    paths = create_session_workspace(new, tmp_path / "state", "s1")
    assert _names(paths.workspace) == []
    summary = describe_left_out(paths) or ""
    assert other.split("/")[0] in summary
    assert "debug.log (ignored by Git)" in summary


def test_folder_with_only_a_safe_link_is_used(source: Path) -> None:
    _git(source, "init", "-q")
    _write(source, {".gitignore": "*\n!alias.py\n"})
    (source / "alias.py").symlink_to("app.py")
    assert _names(_session(source).workspace) == ["alias.py"]


@pytest.mark.parametrize("repository", [True, False])
@pytest.mark.parametrize("mode", [0o000, 0o111])
def test_unreadable_folder_is_listed(source: Path, repository: bool, mode: int) -> None:
    _write(source, {"pgdata/f": "x", ".gitignore": "skipped/\n", "skipped/f": "x"})
    if repository:
        _git(source, "init", "-q")
    for name in ("pgdata", "skipped"):
        (source / name).chmod(mode)
    if os.access(source / "pgdata", os.R_OK):
        pytest.skip("running as root")
    summary = describe_left_out(_session(source)) or ""
    for name in ("pgdata", "skipped"):
        (source / name).chmod(0o755)
    assert "pgdata (cannot be read)" in summary
    assert "skipped (ignored by Git)" in summary


def test_failed_ignore_check_does_not_drop_the_parents_rules(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(source.parent, "init", "-q")
    _write(source.parent, {".gitignore": "repo/\n"})

    def fail(arguments: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
        result = run_git(arguments, cwd)
        if "check-ignore" in arguments:
            result.returncode = 128
        return result

    monkeypatch.setattr(admission, "run_git", fail)
    with pytest.raises(WorkspaceError, match="ignores everything"):
        _session(source)
