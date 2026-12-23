from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SandboxError(RuntimeError):
    pass


class SandboxInfraError(SandboxError):
    pass


class SandboxPathError(SandboxError):
    pass


class SandboxFileError(SandboxError):
    pass


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: int = 0


class Sandbox(Protocol):
    async def exec(self, command: str, timeout_s: float) -> ExecResult: ...

    async def read_file(self, path: str) -> bytes: ...

    async def write_file(self, path: str, data: bytes) -> None: ...

    async def close(self) -> None: ...


def resolve_workspace_path(workspace: Path, path: str) -> Path:
    if "\x00" in path:
        raise SandboxPathError("Path contains a null byte")
    if path == "/workspace":
        path = "."
    elif path.startswith("/workspace/"):
        path = path[len("/workspace/") :]
    if Path(path).is_absolute():
        raise SandboxPathError(f"Absolute paths are not allowed: {path!r}")
    root = workspace.resolve()
    candidate = (root / path).resolve(strict=False)
    if not candidate.is_relative_to(root):
        raise SandboxPathError(f"Path escapes the workspace: {path!r}")
    return candidate
