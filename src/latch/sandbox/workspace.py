import difflib
import hashlib
import json
import shutil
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


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def diff_workspace(paths: SessionPaths, original_dir: Path) -> tuple[str, list[str]]:
    original = _iter_files(Path(original_dir))
    workspace = _iter_files(paths.workspace)
    chunks: list[str] = []
    changed: list[str] = []
    for relative in sorted(set(original) | set(workspace)):
        before = original.get(relative)
        after = workspace.get(relative)
        if before is not None and after is not None and _sha256(before) == _sha256(after):
            continue
        changed.append(relative)
        before_bytes = before.read_bytes() if before is not None else b""
        after_bytes = after.read_bytes() if after is not None else b""
        if _is_binary(before_bytes) or _is_binary(after_bytes):
            chunks.append(f"Binary files a/{relative} and b/{relative} differ\n")
            continue
        before_lines = before_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        after_lines = after_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        diff = difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{relative}" if before is not None else "/dev/null",
            tofile=f"b/{relative}" if after is not None else "/dev/null",
            lineterm="\n",
        )
        chunks.append("".join(diff))
    patch = "".join(chunks)
    paths.patch.write_text(patch, encoding="utf-8")
    return patch, changed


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
