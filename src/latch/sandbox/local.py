import asyncio
import contextlib
import os
import signal
import sys
import time
from pathlib import Path

from latch.sandbox.base import (
    ExecResult,
    SandboxFileError,
    SandboxPathError,
    hash_workspace,
    resolve_workspace_path,
)


class LocalSandbox:
    """A sandbox with no isolation, for unit tests only."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)

    async def exec(self, command: str, timeout_s: float) -> ExecResult:
        started = time.perf_counter()
        env = {
            "PATH": os.pathsep.join(
                [str(Path(sys.executable).parent), os.environ.get("PATH", "/usr/bin:/bin")]
            ),
            "HOME": os.environ.get("HOME", "/tmp"),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        process = await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            command,
            cwd=self.workspace,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        stdout_reader = process.stdout.read() if process.stdout is not None else None
        stderr_reader = process.stderr.read() if process.stderr is not None else None
        stdout_task = asyncio.create_task(stdout_reader) if stdout_reader else None
        stderr_task = asyncio.create_task(stderr_reader) if stderr_reader else None
        timed_out = False
        try:
            await asyncio.wait_for(process.wait(), timeout=max(timeout_s, 0.001))
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                await process.wait()
            if stdout_task is not None:
                stdout_task.cancel()
            if stderr_task is not None:
                stderr_task.cancel()
            raise
        stdout = b""
        stderr = b""
        if stdout_task is not None and stderr_task is not None:
            try:
                stdout, stderr = await asyncio.wait_for(
                    asyncio.gather(stdout_task, stderr_task), timeout=1.0
                )
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                stdout_task.cancel()
                stderr_task.cancel()
        exit_code = (
            124
            if timed_out
            else (process.returncode if process.returncode is not None else 1)
        )
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    async def read_file(self, path: str) -> bytes:
        resolved = resolve_workspace_path(self.workspace, path)
        try:
            return await asyncio.to_thread(resolved.read_bytes)
        except FileNotFoundError as exc:
            raise SandboxFileError(f"File not found: {path}") from exc
        except IsADirectoryError as exc:
            raise SandboxFileError(f"Path is a directory: {path}") from exc

    async def write_file(self, path: str, data: bytes) -> None:
        resolved = resolve_workspace_path(self.workspace, path)
        if resolved == self.workspace.resolve():
            raise SandboxPathError("Cannot write to the workspace root as a file")

        def write() -> None:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_bytes(data)

        await asyncio.to_thread(write)

    async def state_hash(self) -> str:
        return await asyncio.to_thread(hash_workspace, self.workspace)

    async def close(self) -> None:
        return None
