import asyncio
import contextlib
import os
import shlex
import shutil
import time
import uuid
from pathlib import Path

from latch.sandbox.base import (
    ExecResult,
    SandboxFileError,
    SandboxInfraError,
    SandboxPathError,
    hash_workspace,
    resolve_workspace_path,
)

WORKSPACE_MOUNT = "/workspace"
ARTIFACT_MOUNT = "/artifacts"


def container_run_args(
    *,
    runtime: str,
    image: str,
    name: str,
    workspace: Path,
    artifacts_dir: Path,
    uid: int | None = None,
    gid: int | None = None,
    memory: str = "1g",
    cpus: str = "2",
    pids_limit: int = 256,
    tmpfs_size: str = "64m",
) -> list[str]:
    user = f"{os.getuid() if uid is None else uid}:{os.getgid() if gid is None else gid}"
    return [
        runtime,
        "run",
        "-d",
        "--rm",
        "--name",
        name,
        "--init",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,nosuid,nodev,size={tmpfs_size}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        user,
        "--workdir",
        WORKSPACE_MOUNT,
        "--memory",
        memory,
        "--cpus",
        cpus,
        "--pids-limit",
        str(pids_limit),
        "-v",
        f"{Path(workspace)}:{WORKSPACE_MOUNT}:z",
        "-v",
        f"{Path(artifacts_dir)}:{ARTIFACT_MOUNT}:ro,z",
        image,
        "sleep",
        "infinity",
    ]


async def _run_command(
    args: list[str], *, timeout_s: float
) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        with contextlib.suppress(ProcessLookupError):
            await process.wait()
        raise SandboxInfraError(f"Command timed out: {args[0]}") from None
    return (
        process.returncode if process.returncode is not None else 1,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


class ContainerSandbox:
    def __init__(
        self,
        *,
        workspace: Path,
        artifacts_dir: Path,
        image: str,
        runtime: str = "docker",
        name: str | None = None,
        memory: str = "1g",
        cpus: str = "2",
        pids_limit: int = 256,
        tmpfs_size: str = "64m",
    ) -> None:
        self.workspace = Path(workspace)
        self.artifacts_dir = Path(artifacts_dir)
        self.image = image
        self.runtime = runtime
        self.name = name or f"latch-{uuid.uuid4().hex[:12]}"
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.tmpfs_size = tmpfs_size
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        if shutil.which(self.runtime) is None:
            raise SandboxInfraError(
                f"{self.runtime!r} is not installed. Install Docker or Podman and try again."
            )
        code, _stdout, stderr = await _run_command(
            [self.runtime, "info"], timeout_s=10.0
        )
        if code != 0:
            raise SandboxInfraError(
                f"{self.runtime} is not running or not reachable. "
                f"Start it and try again. {stderr[:300]}"
            )
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        if not self.workspace.is_dir():
            raise SandboxInfraError(f"Workspace does not exist: {self.workspace}")
        args = container_run_args(
            runtime=self.runtime,
            image=self.image,
            name=self.name,
            workspace=self.workspace,
            artifacts_dir=self.artifacts_dir,
            memory=self.memory,
            cpus=self.cpus,
            pids_limit=self.pids_limit,
            tmpfs_size=self.tmpfs_size,
        )
        code, stdout, stderr = await _run_command(args, timeout_s=30.0)
        if code != 0:
            raise SandboxInfraError(
                f"Could not start the sandbox container from image {self.image!r}. "
                "Build the image first with "
                "`docker build -t latch-bench/py312:dev -f bench/images/py312.Dockerfile .`. "
                f"{stderr[:500]}"
            )
        self._started = True

    async def _ensure_running(self) -> None:
        if not self._started:
            raise SandboxInfraError("Sandbox is not running")
        code, stdout, stderr = await _run_command(
            [self.runtime, "inspect", "-f", "{{.State.Running}}", self.name],
            timeout_s=20.0,
        )
        if code != 0 or stdout.strip().lower() != "true":
            self._started = False
            raise SandboxInfraError(
                f"Sandbox container is not running: {stderr[:300]}"
            )

    async def _kill_exec_group(self, pid_file: str) -> None:
        if not self._started:
            return
        helper = (
            "import os, signal, sys, time\n"
            "path = sys.argv[1]\n"
            "try:\n"
            "    session = int(open(path).read().strip())\n"
            "except Exception:\n"
            "    sys.exit(0)\n"
            "def victims():\n"
            "    found = []\n"
            "    for name in os.listdir('/proc'):\n"
            "        if not name.isdigit(): continue\n"
            "        try:\n"
            "            text = open('/proc/' + name + '/stat').read()\n"
            "            rest = text[text.rfind(')') + 2:].split()\n"
            "            if int(rest[3]) == session:\n"
            "                found.append(int(name))\n"
            "        except Exception:\n"
            "            pass\n"
            "    return found\n"
            "for target in victims():\n"
            "    try: os.kill(target, signal.SIGTERM)\n"
            "    except Exception: pass\n"
            "time.sleep(0.1)\n"
            "for target in victims():\n"
            "    try: os.kill(target, signal.SIGKILL)\n"
            "    except Exception: pass\n"
            "try: os.unlink(path)\n"
            "except OSError: pass\n"
        )
        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                _run_command(
                    [
                        self.runtime,
                        "exec",
                        self.name,
                        "python3",
                        "-c",
                        helper,
                        pid_file,
                    ],
                    timeout_s=2.0,
                ),
                timeout=3.0,
            )

    async def exec(self, command: str, timeout_s: float) -> ExecResult:
        if not self._started:
            raise SandboxInfraError("Sandbox is not running")
        started = time.perf_counter()
        timeout = max(timeout_s, 0.001)
        token = uuid.uuid4().hex
        pid_file = f"/tmp/latch-exec-{token}.pid"
        inner = f"timeout --kill-after=1s {timeout:.3f}s /bin/sh -c {shlex.quote(command)}"
        wrapper = (
            f"echo $$ > {shlex.quote(pid_file)}; "
            f"{inner}; rc=$?; rm -f {shlex.quote(pid_file)}; exit $rc"
        )
        args = [
            self.runtime,
            "exec",
            self.name,
            "setsid",
            "--wait",
            "/bin/sh",
            "-c",
            wrapper,
        ]
        process = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=timeout + 5.0
            )
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(ProcessLookupError):
                await process.wait()
            raise SandboxInfraError("Docker exec did not return in time") from None
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(process.wait(), timeout=1.0)
            await asyncio.shield(self._kill_exec_group(pid_file))
            raise
        duration_ms = int((time.perf_counter() - started) * 1000)
        stderr_text = stderr.decode("utf-8", errors="replace")
        code = process.returncode if process.returncode is not None else 1
        lowered = stderr_text.lower()
        if code != 0 and (
            "no such container" in lowered
            or "is not running" in lowered
            or "cannot exec in a stopped container" in lowered
        ):
            self._started = False
            raise SandboxInfraError(f"Sandbox container is not running: {stderr_text[:300]}")
        timed_out = code == 124 or (code == 137 and duration_ms >= int(timeout * 1000))
        return ExecResult(
            exit_code=124 if timed_out else code,
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr_text,
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    async def read_file(self, path: str) -> bytes:
        await self._ensure_running()
        resolved = resolve_workspace_path(self.workspace, path)
        try:
            return await asyncio.to_thread(resolved.read_bytes)
        except FileNotFoundError as exc:
            raise SandboxFileError(f"File not found: {path}") from exc
        except IsADirectoryError as exc:
            raise SandboxFileError(f"Path is a directory: {path}") from exc

    async def write_file(self, path: str, data: bytes) -> None:
        await self._ensure_running()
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
        if not self._started:
            return
        self._started = False
        with contextlib.suppress(SandboxInfraError, ProcessLookupError):
            await _run_command(
                [self.runtime, "rm", "-f", self.name], timeout_s=30.0
            )
