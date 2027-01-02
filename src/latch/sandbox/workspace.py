import base64
import difflib
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from latch.private import private_folder
from latch.sandbox.admission import (
    IGNORED_NAMES,
    SECRET,
    UNREADABLE,
    WorkspaceError,
    admit,
    check_folders,
    display_name,
    holds_private_key,
    run_git,
    walk,
)

TOUCHED_FILE = "touched.json"
LEFT_OUT_FILE = "left_out.json"
LEFT_OUT_SHOWN = 8


@dataclass(frozen=True)
class SessionPaths:
    session_dir: Path
    base: Path
    workspace: Path
    artifacts: Path
    manifest: Path
    patch: Path


@dataclass(frozen=True)
class FileState:
    """A file's hash and executable bit, or a link's target. Anything else has neither."""

    sha256: str | None = None
    executable: bool = False
    link: str | None = None


def session_paths(state_dir: Path, session_id: str) -> SessionPaths:
    session_dir = Path(state_dir) / "sessions" / session_id
    return SessionPaths(
        session_dir=session_dir,
        base=session_dir / "base",
        workspace=session_dir / "workspace",
        artifacts=session_dir / "artifacts",
        manifest=session_dir / "manifest.json",
        patch=session_dir / "patch.diff",
    )


def _iter_files(root: Path) -> dict[str, Path]:
    if not root.exists():
        return {}
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in IGNORED_NAMES for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        files[relative.as_posix()] = path
    return files


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_state(root: Path, relative: str) -> FileState | None:
    path = root / relative
    for parent in Path(relative).parents:
        if (root / parent).is_symlink() and parent != Path("."):
            return FileState(link=f"{parent}/")
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if stat.S_ISLNK(info.st_mode):
        return FileState(link=os.readlink(path))
    if stat.S_ISREG(info.st_mode):
        return FileState(sha256=_sha256(path), executable=bool(info.st_mode & stat.S_IXUSR))
    if stat.S_ISDIR(info.st_mode):
        return None
    return FileState()


def _place(root: Path, relative: str, data: bytes, info: os.stat_result) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    target.chmod(stat.S_IMODE(info.st_mode))
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))


def _signature(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_source_file(path: Path) -> tuple[bytes, os.stat_result]:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(descriptor, "rb") as file:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"Not a regular file: {path}")
        return file.read(), info


def create_session_workspace(
    source_dir: Path,
    state_dir: Path,
    session_id: str,
    include: Sequence[str] = (),
) -> SessionPaths:
    source = Path(source_dir).resolve()
    if not source.is_dir():
        raise WorkspaceError(f"Source directory does not exist: {source}")
    check_folders(source, state_dir)
    paths = session_paths(state_dir, session_id)
    if paths.session_dir.exists():
        raise WorkspaceError(f"Session directory already exists: {paths.session_dir}")
    admission = admit(source, include)
    private_folder(paths.session_dir.parent)
    paths.session_dir.mkdir(mode=0o700)
    try:
        for folder in (paths.artifacts, paths.base, paths.workspace):
            folder.mkdir()
        manifest: dict[str, str] = {}
        signatures: dict[str, tuple[int, int, int, int]] = {}
        left_out = dict(admission.left_out)
        for relative in admission.files:
            try:
                data, info = _read_source_file(source / relative)
            except PermissionError:
                left_out[relative] = UNREADABLE
                continue
            signatures[relative] = _signature(info)
            if holds_private_key(relative, data):
                left_out[relative] = SECRET
                continue
            manifest[relative] = hashlib.sha256(data).hexdigest()
            _place(paths.base, relative, data, info)
            _place(paths.workspace, relative, data, info)
        for relative, target in admission.links.items():
            for root in (paths.base, paths.workspace):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).symlink_to(target)
        unchanged = admit(source, include) == admission and all(
            _signature(os.lstat(source / relative)) == signature
            for relative, signature in signatures.items()
        )
        if not unchanged:
            raise WorkspaceError("The folder changed while it was being copied. Try again.")
        _write_manifest(paths, manifest)
        (paths.session_dir / LEFT_OUT_FILE).write_text(json.dumps(left_out), encoding="utf-8")
    except BaseException as exc:
        shutil.rmtree(paths.session_dir)
        if isinstance(exc, OSError):
            raise WorkspaceError(f"Could not copy the folder: {exc}") from exc
        raise
    return paths


def _read_left_out(paths: SessionPaths) -> dict[str, str]:
    path = paths.session_dir / LEFT_OUT_FILE
    left_out: dict[str, str] = json.loads(path.read_text("utf-8")) if path.exists() else {}
    return left_out


def left_out_secrets(paths: SessionPaths) -> list[str]:
    return [name for name, reason in _read_left_out(paths).items() if reason == SECRET]


def describe_left_out(paths: SessionPaths) -> str | None:
    """Say which files the session cannot see, most sensitive first."""
    left_out = _read_left_out(paths)
    if not left_out:
        return None
    ordered = sorted(left_out.items(), key=lambda item: (item[1] != SECRET, item))
    lines = ["Left out of the session:"]
    lines += [f"  {display_name(name)} ({reason})" for name, reason in ordered[:LEFT_OUT_SHOWN]]
    if len(ordered) > LEFT_OUT_SHOWN:
        lines.append(f"  and {len(ordered) - LEFT_OUT_SHOWN} more")
    return "\n".join(lines)


def _text_lines(data: bytes) -> list[str] | None:
    """Split on newlines only, as git does. Return None when git needs a binary patch."""
    if b"\x00" in data:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return [line for line in re.split(r"(?<=\n)", text) if line]


def _patch_name(prefix: str, relative: str) -> str:
    name = f"{prefix}/{relative}"
    if not re.search(r'[\x00-\x1f"\\\x7f\udc80-\udcff]', name):
        return name
    quoted = "".join(
        chr(byte) if 32 <= byte < 127 and byte not in b'"\\' else f"\\{byte:03o}"
        for byte in os.fsencode(name)
    )
    return f'"{quoted}"'


def _blob_id(data: bytes | None) -> str:
    if data is None:
        return "0" * 40
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _binary_literal(data: bytes) -> Iterator[str]:
    yield f"literal {len(data)}\n"
    packed = zlib.compress(data)
    for start in range(0, len(packed), 52):
        chunk = packed[start : start + 52]
        size = chr(ord("A") + len(chunk) - 1 if len(chunk) <= 26 else ord("a") + len(chunk) - 27)
        yield f"{size}{base64.b85encode(chunk, pad=True).decode('ascii')}\n"
    yield "\n"


def _file_patch(
    relative: str, old: bytes | None, new: bytes | None, was_executable: bool, executable: bool
) -> Iterator[str]:
    old_name, new_name = _patch_name("a", relative), _patch_name("b", relative)
    yield f"diff --git {old_name} {new_name}\n"
    old_mode = "100755" if was_executable else "100644"
    new_mode = "100755" if executable else "100644"
    if old is None:
        yield f"new file mode {new_mode}\n"
    elif new is None:
        yield f"deleted file mode {old_mode}\n"
    elif old_mode != new_mode:
        yield f"old mode {old_mode}\nnew mode {new_mode}\n"
    if old == new:
        return
    old_lines, new_lines = _text_lines(old or b""), _text_lines(new or b"")
    if old_lines is None or new_lines is None:
        yield f"index {_blob_id(old)}..{_blob_id(new)}\nGIT binary patch\n"
        yield from _binary_literal(new or b"")
        yield from _binary_literal(old or b"")
        return
    for line in difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=old_name if old is not None else "/dev/null",
        tofile=new_name if new is not None else "/dev/null",
    ):
        yield line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"


def _read_manifest(paths: SessionPaths) -> dict[str, str]:
    manifest: dict[str, str] = json.loads(paths.manifest.read_text(encoding="utf-8"))
    return manifest


def _write_manifest(paths: SessionPaths, manifest: dict[str, str]) -> None:
    paths.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _read_touched(paths: SessionPaths) -> dict[str, bool]:
    """Files the session has changed, and whether the user was told of an undone change."""
    path = paths.session_dir / TOUCHED_FILE
    touched: dict[str, bool] = json.loads(path.read_text("utf-8")) if path.exists() else {}
    return touched


def _write_touched(paths: SessionPaths, touched: dict[str, bool]) -> None:
    (paths.session_dir / TOUCHED_FILE).write_text(json.dumps(touched), encoding="utf-8")


def _merge_text(base: bytes, session: bytes, original: bytes) -> bytes | None:
    """Merge two edits of one file. Return None when they overlap or cannot be merged."""
    if session in (base, original):
        return original
    if original == base:
        return session
    with tempfile.TemporaryDirectory(prefix="latch-merge-") as temp:
        names = ("original", "base", "session")
        for name, data in zip(names, (original, base, session), strict=True):
            Path(temp, name).write_bytes(data)
        result = run_git(["merge-file", "-p", "-q", *names], Path(temp))
    return result.stdout if result.returncode == 0 else None


@dataclass(frozen=True)
class _Merged:
    old: bytes | None
    new: bytes | None
    was_executable: bool
    executable: bool

    @property
    def changes_original(self) -> bool:
        return self.old != self.new or self.was_executable != self.executable


def _merge(paths: SessionPaths, original_dir: Path, relative: str) -> _Merged | None:
    """Combine the session's change with the original as it is now, or return None."""
    roots = (paths.base, paths.workspace, original_dir)
    states = [_file_state(root, relative) for root in roots]
    if any(state is not None and state.sha256 is None for state in states):
        return None
    base, session, original = states
    old, was_executable = None, False
    if original is not None:
        old, was_executable = (original_dir / relative).read_bytes(), original.executable
    if session is None or base is None or original is None:
        if original != base:
            return None
        if session is None:
            return _Merged(old, None, was_executable, was_executable)
        return _Merged(
            old, (paths.workspace / relative).read_bytes(), was_executable, session.executable
        )
    new = _merge_text(
        (paths.base / relative).read_bytes(),
        (paths.workspace / relative).read_bytes(),
        old or b"",
    )
    if new is None:
        return None
    changed_mode = session.executable != base.executable
    return _Merged(old, new, was_executable, session.executable if changed_mode else was_executable)


def accept_applied_changes(paths: SessionPaths, original_dir: Path) -> None:
    """Treat changes the user already applied by hand as part of the starting point."""
    if not paths.base.exists():
        raise WorkspaceError(
            "This session was made by an older Latch, which did not keep secrets and ignored "
            f"files out. Start a new session. The old session's files are in {paths.workspace}"
        )
    original_dir = Path(original_dir)
    if not original_dir.is_dir():
        return
    manifest = _read_manifest(paths)
    touched = _read_touched(paths)
    relatives = {*walk(paths.base), *walk(paths.workspace), *touched}
    for relative in sorted(
        relatives, key=lambda name: (os.path.lexists(paths.workspace / name), name)
    ):
        session = _file_state(paths.workspace, relative)
        if session != _file_state(original_dir, relative):
            if relative not in touched:
                continue
            if session == _file_state(paths.base, relative):
                if touched[relative]:
                    del touched[relative]
                continue
            merged = _merge(paths, original_dir, relative)
            if merged is None or merged.changes_original:
                continue
        touched.pop(relative, None)
        if session == _file_state(paths.base, relative):
            continue
        base = paths.base / relative
        if base.is_dir() and not base.is_symlink():
            shutil.rmtree(base)
        base.unlink(missing_ok=True)
        manifest.pop(relative, None)
        if session is not None and session.sha256 is not None:
            _place(paths.base, relative, *_read_source_file(paths.workspace / relative))
            manifest[relative] = session.sha256
        elif session is not None and session.link is not None:
            base.parent.mkdir(parents=True, exist_ok=True)
            base.symlink_to(session.link)
    _write_manifest(paths, manifest)
    _write_touched(paths, touched)
    _, changed, _ = diff_workspace(paths, original_dir)
    _write_touched(paths, {**dict.fromkeys(changed, False), **touched})


def _stays_in_the_way(
    original_dir: Path, relative: str, merges: dict[str, _Merged | None]
) -> bool:
    """Check whether a new file needs a path that the patch does not free."""

    def is_deleted(path: Path) -> bool:
        merged = merges.get(path.relative_to(original_dir).as_posix())
        return merged is not None and merged.new is None

    target = original_dir / relative
    for parent in target.parents:
        if parent == original_dir:
            break
        if os.path.lexists(parent) and not parent.is_dir() and not is_deleted(parent):
            return True
    if not target.is_dir():
        return False
    return any(
        not folders and not files or any(not is_deleted(Path(root, name)) for name in files)
        for root, folders, files in os.walk(target)
    ) or any(path.is_symlink() for path in target.rglob("*"))


def diff_workspace(
    paths: SessionPaths, original_dir: Path
) -> tuple[str, list[str], list[str]]:
    """Save a patch that adds the session's changes to the original as it is now.

    Returns the patch, all changed files, and those left out of the patch because they
    need a person: the user's edits overlap, or a link or a folder is in the way.
    """
    original_dir = Path(original_dir)
    touched = _read_touched(paths)
    merges: dict[str, _Merged | None] = {}
    for relative in sorted({*walk(paths.base), *walk(paths.workspace), *touched}):
        session = _file_state(paths.workspace, relative)
        undone = session == _file_state(paths.base, relative)
        if undone and relative not in touched:
            continue
        if session == _file_state(original_dir, relative):
            continue
        merged = None if undone else _merge(paths, original_dir, relative)
        if merged is not None and not merged.changes_original:
            continue
        merges[relative] = merged
        touched[relative] = undone
    blocked = {
        relative
        for relative, merged in merges.items()
        if merged is None
        or merged.old is None
        and _stays_in_the_way(original_dir, relative, merges)
    }
    chunks: list[str] = []
    changed = list(merges)
    by_hand: list[str] = []
    for relative, merged in merges.items():
        if merged is None or blocked & {relative, *map(str, Path(relative).parents)}:
            by_hand.append(relative)
            continue
        chunks.extend(
            _file_patch(relative, merged.old, merged.new, merged.was_executable, merged.executable)
        )
    patch = "".join(chunks)
    paths.patch.write_bytes(patch.encode("utf-8"))
    _write_touched(paths, touched)
    return patch, changed, by_hand


def apply_workspace(paths: SessionPaths, original_dir: Path) -> list[str]:
    original_dir = Path(original_dir)
    if not paths.manifest.exists():
        raise WorkspaceError("Session manifest is missing")
    manifest: dict[str, str] = json.loads(paths.manifest.read_text(encoding="utf-8"))
    original_files = _iter_files(original_dir)
    workspace_files = _iter_files(paths.workspace)
    for relative, expected_hash in manifest.items():
        path = original_files.get(relative)
        if path is None or _sha256(path) != expected_hash:
            raise WorkspaceError(
                f"Original directory changed since session start: {relative}"
            )
    for relative in workspace_files:
        if relative not in manifest and relative in original_files:
            raise WorkspaceError(f"Original directory has a new conflicting file: {relative}")

    changed: list[str] = []
    for relative in sorted(set(manifest) | set(workspace_files)):
        source = workspace_files.get(relative)
        target = original_dir / relative
        if source is not None:
            source_hash = _sha256(source)
            if (
                manifest.get(relative) == source_hash
                and target.exists()
                and _sha256(target) == source_hash
            ):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            changed.append(relative)
        else:
            if target.exists():
                target.unlink()
                changed.append(relative)
    updated_manifest = {
        relative: _sha256(path) for relative, path in _iter_files(paths.workspace).items()
    }
    paths.manifest.write_text(
        json.dumps(updated_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return changed
