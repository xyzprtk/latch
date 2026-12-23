import os
import time
from pathlib import Path

import pytest

from latch.sandbox.base import SandboxFileError, SandboxInfraError, SandboxPathError
from latch.sandbox.container import ContainerSandbox, container_run_args
from latch.sandbox.local import LocalSandbox


async def test_local_exec_returns_output_and_exit_code(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)
    result = await sandbox.exec("printf hi; printf oops >&2; exit 3", timeout_s=5)
    assert result.stdout == "hi"
    assert result.stderr == "oops"
    assert result.exit_code == 3
    assert result.timed_out is False


async def test_local_exec_does_not_pass_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "secret-value")
    sandbox = LocalSandbox(tmp_path)
    result = await sandbox.exec("printf '%s' \"${OPENCODE_API_KEY:-missing}\"", timeout_s=5)
    assert result.stdout == "missing"


async def test_local_exec_timeout_kills_whole_process_group(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)
    result = await sandbox.exec("sleep 30 & echo $!; wait", timeout_s=0.2)
    assert result.timed_out is True
    assert result.exit_code == 124
    pid = int(result.stdout.strip())
    await_time = time.monotonic() + 1.0
    while time.monotonic() < await_time:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_local_paths_resolve_inside_workspace_only(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    sandbox = LocalSandbox(workspace)

    for path in ["../outside.txt", "/etc/passwd", str(outside)]:
        with pytest.raises(SandboxPathError):
            await sandbox.read_file(path)

    (workspace / "link").symlink_to(outside)
    with pytest.raises(SandboxPathError):
        await sandbox.read_file("link")

    with pytest.raises(SandboxFileError):
        await sandbox.read_file("missing.txt")

    await sandbox.write_file("nested/file.txt", b"hello")
    assert (workspace / "nested" / "file.txt").read_bytes() == b"hello"
    assert (await sandbox.read_file("nested/file.txt")) == b"hello"
    assert (await sandbox.read_file("/workspace/nested/file.txt")) == b"hello"

    with pytest.raises(SandboxFileError):
        await sandbox.read_file("nested")
    await sandbox.close()


def test_container_run_args_are_hardened(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    artifacts = tmp_path / "artifacts"
    args = container_run_args(
        runtime="docker",
        image="latch-bench/py312:dev",
        name="latch-test",
        workspace=workspace,
        artifacts_dir=artifacts,
        uid=1000,
        gid=1000,
        memory="512m",
        cpus="1",
        pids_limit=64,
        tmpfs_size="32m",
    )
    text = " ".join(args)
    assert args[:4] == ["docker", "run", "-d", "--rm"]
    assert "--network none" in text
    assert "--read-only" in text
    assert "--cap-drop ALL" in text
    assert "--security-opt no-new-privileges" in text
    assert "--user 1000:1000" in text
    assert "--workdir /workspace" in text
    assert "--memory 512m" in text
    assert "--cpus 1" in text
    assert "--pids-limit 64" in text
    assert "--tmpfs /tmp:rw,nosuid,nodev,size=32m" in text
    assert f"{workspace}:/workspace:z" in args
    assert f"{artifacts}:/artifacts:ro,z" in args
    assert args[-3:] == ["latch-bench/py312:dev", "sleep", "infinity"]
    assert "OPENCODE_API_KEY" not in text
    assert "env" not in args


async def test_container_sandbox_reports_missing_runtime(tmp_path: Path) -> None:
    sandbox = ContainerSandbox(
        workspace=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        image="latch-bench/py312:dev",
        runtime="definitely-no-such-runtime",
    )
    with pytest.raises(SandboxInfraError, match="not installed"):
        await sandbox.start()
    await sandbox.close()
