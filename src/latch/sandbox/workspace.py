import base64
import difflib
import hashlib
import json
import os
import re
import shutil
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

IGNORED_NAMES = {
    ".git",
    ".latch",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".tox",
    "node_modules",
    ".coverage",
    "htmlcov",
}

TOUCHED_FILE = "touched.json"


class WorkspaceError(RuntimeError):
    pass


@dataclass(frozen=True)
class SessionPaths:
    session_dir: Path
    workspace: Path
    artifacts: Path
    manifest: Path
    patch: Path


def session_paths(state_dir: Path, session_id: str) -> SessionPaths:
    session_dir = Path(state_dir) / "sessions" / session_id
    return SessionPaths(
        session_dir=session_dir,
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


def _write_manifest(original_dir: Path, manifest_path: Path) -> dict[str, str]:
    manifest = {relative: _sha256(path) for relative, path in _iter_files(original_dir).items()}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def create_session_workspace(
    source_dir: Path,
    state_dir: Path,
    session_id: str,
) -> SessionPaths:
    source = Path(source_dir).resolve()
    if not source.is_dir():
        raise WorkspaceError(f"Source directory does not exist: {source}")
    paths = session_paths(state_dir, session_id)
    if paths.session_dir.exists():
        raise WorkspaceError(f"Session directory already exists: {paths.session_dir}")
    paths.session_dir.mkdir(parents=True)
    paths.artifacts.mkdir(parents=True)
    shutil.copytree(
        source,
        paths.workspace,
        symlinks=True,
        ignore=shutil.ignore_patterns(*IGNORED_NAMES),
    )
    _write_manifest(source, paths.manifest)
    return paths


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


def _file_patch(relative: str, before: Path | None, after: Path | None) -> Iterator[str]:
    old = before.read_bytes() if before is not None else None
    new = after.read_bytes() if after is not None else None
    old_name, new_name = _patch_name("a", relative), _patch_name("b", relative)
    yield f"diff --git {old_name} {new_name}\n"
    present = after or before
    mode = "100755" if present is not None and os.access(present, os.X_OK) else "100644"
    if before is None:
        yield f"new file mode {mode}\n"
    elif after is None:
        yield f"deleted file mode {mode}\n"
    old_lines, new_lines = _text_lines(old or b""), _text_lines(new or b"")
    if old_lines is None or new_lines is None:
        yield f"index {_blob_id(old)}..{_blob_id(new)}\nGIT binary patch\n"
        yield from _binary_literal(new or b"")
        yield from _binary_literal(old or b"")
        return
    for line in difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=old_name if before is not None else "/dev/null",
        tofile=new_name if after is not None else "/dev/null",
    ):
        yield line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"


def _read_manifest(paths: SessionPaths) -> dict[str, str]:
    manifest: dict[str, str] = json.loads(paths.manifest.read_text(encoding="utf-8"))
    return manifest


def _hash_or_none(path: Path | None) -> str | None:
    return _sha256(path) if path is not None and path.is_file() else None


def _read_touched(paths: SessionPaths) -> set[str]:
    path = paths.session_dir / TOUCHED_FILE
    return set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()


def _write_touched(paths: SessionPaths, touched: set[str]) -> None:
    (paths.session_dir / TOUCHED_FILE).write_text(json.dumps(sorted(touched)), encoding="utf-8")


def accept_applied_changes(paths: SessionPaths, original_dir: Path) -> None:
    """Treat changes the user already applied by hand as part of the starting point."""
    if not Path(original_dir).is_dir():
        return
    manifest = _read_manifest(paths)
    touched = _read_touched(paths)
    original = _iter_files(Path(original_dir))
    workspace = _iter_files(paths.workspace)
    for relative in set(manifest) | set(workspace):
        current = _hash_or_none(workspace.get(relative))
        if current != _hash_or_none(original.get(relative)):
            continue
        touched.discard(relative)
        if current is None:
            manifest.pop(relative, None)
        else:
            manifest[relative] = current
    paths.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _write_touched(paths, touched)


def diff_workspace(
    paths: SessionPaths, original_dir: Path
) -> tuple[str, list[str], list[str]]:
    """Save a patch of the session's changes.

    Returns the patch, all changed files, and those left out of the patch because
    applying it would lose something: the user edited them too, or they became links.
    """
    manifest = _read_manifest(paths)
    touched = _read_touched(paths)
    original = _iter_files(Path(original_dir))
    workspace = _iter_files(paths.workspace)
    chunks: list[str] = []
    changed: list[str] = []
    by_hand: list[str] = []
    for relative in sorted(set(manifest) | set(workspace) | touched):
        before = original.get(relative)
        after = workspace.get(relative)
        before_hash, after_hash = _hash_or_none(before), _hash_or_none(after)
        started_as = manifest.get(relative)
        if after_hash == before_hash or (after_hash == started_as and relative not in touched):
            continue
        changed.append(relative)
        became_link = after is None and (
            (paths.workspace / relative).exists()
            or any(
                (paths.workspace / part).is_symlink()
                for part in (Path(relative), *Path(relative).parents)
            )
        )
        if before_hash != started_as or became_link:
            by_hand.append(relative)
        else:
            chunks.extend(_file_patch(relative, before, after))
    patch = "".join(chunks)
    paths.patch.write_bytes(patch.encode("utf-8"))
    _write_touched(paths, touched | set(changed))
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
