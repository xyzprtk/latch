import os
import shutil
import subprocess
from pathlib import Path

import pytest

from latch.sandbox.base import SandboxInfraError
from latch.sandbox.container import ContainerSandbox


def _skip_or_fail(message: str) -> None:
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


IMAGE = "latch-bench/py312:dev"


def _require_container_image() -> None:
    if shutil.which("docker") is None:
        _skip_or_fail("docker is not installed")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        _skip_or_fail("docker daemon is not running")
    if subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True
    ).returncode != 0:
        _skip_or_fail(f"sandbox image {IMAGE} is not built")


async def test_container_sandbox_isolation_limits_and_timeout(tmp_path: Path) -> None:
    _require_container_image()
    workspace = tmp_path / "workspace"
    artifacts = tmp_path / "artifacts"
    workspace.mkdir()
    artifacts.mkdir()
    (workspace / "hello.txt").write_text("hi", encoding="utf-8")
    (artifacts / "out.txt").write_text("artifact", encoding="utf-8")
    sandbox = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
        name=f"latch-test-{os.getpid()}",
    )
    await sandbox.start()
    try:
        result = await sandbox.exec(
            "id -u; cat hello.txt; python3 --version; cat /artifacts/out.txt", 10
        )
        assert result.exit_code == 0, result.stderr
        assert result.stdout.splitlines()[0] == str(os.getuid())
        assert "hi" in result.stdout
        assert "Python 3.12" in result.stdout
        assert "artifact" in result.stdout

        tmp_result = await sandbox.exec("echo ok > /tmp/x && cat /tmp/x", 5)
        assert tmp_result.exit_code == 0
        assert tmp_result.stdout == "ok\n"

        read_only_root = await sandbox.exec("echo nope > /etc/latch-test", 5)
        assert read_only_root.exit_code != 0
        assert "Read-only file system" in read_only_root.stderr

        read_only_artifacts = await sandbox.exec("echo nope > /artifacts/new.txt", 5)
        assert read_only_artifacts.exit_code != 0

        no_network = await sandbox.exec(
            "python3 -c \"import socket; "
            "socket.create_connection(('1.1.1.1', 80), timeout=1)\"",
            5,
        )
        assert no_network.exit_code != 0

        await sandbox.write_file("nested/f.txt", b"data")
        assert await sandbox.read_file("nested/f.txt") == b"data"
        assert (workspace / "nested" / "f.txt").read_bytes() == b"data"

        timed = await sandbox.exec("sleep 30 & echo $!; wait", 0.4)
        assert timed.timed_out is True
        pid = timed.stdout.strip()
        assert pid
        still_running = await sandbox.exec(f"kill -0 {pid}", 2)
        assert still_running.exit_code != 0
    finally:
        await sandbox.close()


async def test_container_restart_reuses_workspace(tmp_path: Path) -> None:
    _require_container_image()
    workspace = tmp_path / "workspace"
    artifacts = tmp_path / "artifacts"
    workspace.mkdir()
    artifacts.mkdir()
    (workspace / "persist.txt").write_text("keep", encoding="utf-8")
    first = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
        name=f"latch-first-{os.getpid()}",
    )
    await first.start()
    try:
        await first.write_file("edited.txt", b"data")
    finally:
        await first.close()

    second = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
        name=f"latch-second-{os.getpid()}",
    )
    await second.start()
    try:
        result = await second.exec("cat persist.txt; cat edited.txt", 5)
        assert result.exit_code == 0
        assert result.stdout == "keepdata"
        assert (workspace / "persist.txt").read_text(encoding="utf-8") == "keep"
    finally:
        await second.close()


async def test_container_death_is_detected(tmp_path: Path) -> None:
    _require_container_image()
    workspace = tmp_path / "workspace"
    artifacts = tmp_path / "artifacts"
    workspace.mkdir()
    artifacts.mkdir()
    sandbox = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
        name=f"latch-death-{os.getpid()}",
    )
    await sandbox.start()
    try:
        subprocess.run(["docker", "kill", sandbox.name], check=True, capture_output=True)
        with pytest.raises(SandboxInfraError):
            await sandbox.exec("echo hi", 2)
        with pytest.raises(SandboxInfraError):
            await sandbox.read_file("anything")
    finally:
        await sandbox.close()


async def test_container_exec_cancellation_kills_command_and_keeps_container(
    tmp_path: Path,
) -> None:
    import asyncio

    _require_container_image()
    workspace = tmp_path / "workspace"
    artifacts = tmp_path / "artifacts"
    workspace.mkdir()
    artifacts.mkdir()
    sandbox = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
        name=f"latch-cancel-{os.getpid()}",
    )
    await sandbox.start()
    try:
        task = asyncio.create_task(
            sandbox.exec(
                "touch /workspace/started-marker; sleep 1; touch /workspace/cancelled-marker",
                10,
            )
        )
        for _ in range(40):
            if (workspace / "started-marker").exists():
                break
            await asyncio.sleep(0.05)
        assert (workspace / "started-marker").exists()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(1.1)
        assert not (workspace / "cancelled-marker").exists()
        alive = await sandbox.exec("echo alive", 5)
        assert alive.exit_code == 0
        assert alive.stdout == "alive\n"
    finally:
        await sandbox.close()
