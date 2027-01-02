import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from latch.models.base import UsageLimitError
from latch_bench.opencode_harness import OpenCodeEnvironment
from latch_bench.task import TaskLimits


def _skip_or_fail(message: str) -> None:
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


IMAGE = "latch-bench/py312:dev"


def _require_image() -> None:
    if shutil.which("docker") is None:
        _skip_or_fail("docker is not installed")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        _skip_or_fail("docker daemon is not running")
    if subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True
    ).returncode != 0:
        _skip_or_fail(f"sandbox image {IMAGE} is not built")


async def test_opencode_environment_runs_fake_cli_and_parses_usage(tmp_path: Path) -> None:
    _require_image()
    fake = tmp_path / "fake-opencode"
    fake.write_text(
        "#!/bin/sh\n"
        "python3 -c 'import json; print(json.dumps({\"type\":\"text\","
        "\"sessionID\":\"fake-session\",\"part\":{\"text\":\"x\"*100000}}))'\n"
        "echo '{\"type\":\"step_start\",\"sessionID\":\"fake-session\"}'\n"
        "echo '{\"type\":\"tool_use\",\"sessionID\":\"fake-session\","
        "\"part\":{\"type\":\"tool\",\"state\":{\"status\":\"error\"}}}'\n"
        "echo '{\"type\":\"step_finish\",\"sessionID\":\"fake-session\","
        "\"part\":{\"type\":\"step-finish\",\"reason\":\"stop\","
        "\"tokens\":{\"input\":100,\"output\":10,\"reasoning\":5,"
        "\"cache\":{\"read\":20,\"write\":0}}}}'\n"
        "echo edited > /workspace/edited.txt\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "opencode-home"
    env = OpenCodeEnvironment(api_key="fake-key", binary=fake)
    await env.start()
    limit_fake = tmp_path / "limit-opencode"
    limit_fake.write_text(
        "#!/bin/sh\n"
        "echo '{\"type\":\"error\",\"sessionID\":\"fake-session\","
        "\"error\":{\"type\":\"provider.rate_limit\","
        "\"message\":\"Usage limit reached\"}}'\n"
        "exit 1\n",
        encoding="utf-8",
    )
    limit_fake.chmod(0o755)
    limit_workspace = tmp_path / "limit-workspace"
    limit_workspace.mkdir()
    timeout_fake = tmp_path / "timeout-opencode"
    timeout_fake.write_text(
        "#!/bin/sh\n"
        "echo '{\"type\":\"step_start\",\"sessionID\":\"fake-session\"}'\n"
        "sleep 5\n"
        "exit 0\n",
        encoding="utf-8",
    )
    timeout_fake.chmod(0o755)
    timeout_workspace = tmp_path / "timeout-workspace"
    timeout_workspace.mkdir()
    busy_event = json.dumps(
        {
            "type": "retry",
            "timestamp": 1000,
            "nextRetryAt": 4000,
            "error": {
                "type": "provider.rate-limit",
                "message": "Rate limit exceeded. Please try again later.",
            },
        }
    )
    busy_fake = tmp_path / "busy-opencode"
    busy_fake.write_text(
        f"#!/bin/sh\necho '{busy_event}'\nsleep 3\nexit 0\n", encoding="utf-8"
    )
    busy_fake.chmod(0o755)
    busy_workspace = tmp_path / "busy-workspace"
    busy_workspace.mkdir()
    try:
        result = await env.run_trial(
            workspace=workspace,
            home_dir=home,
            model="deepseek-v4.1-flash",
            reasoning_effort="max",
            instruction="do the thing",
            limits=TaskLimits(max_steps=3, max_cost_usd=1.0, timeout_s=30.0),
        )
        env.binary = limit_fake
        with pytest.raises(UsageLimitError):
            await env.run_trial(
                workspace=limit_workspace,
                home_dir=tmp_path / "limit-home",
                model="deepseek-v4.1-flash",
                reasoning_effort="max",
                instruction="do the thing",
                limits=TaskLimits(max_steps=3, max_cost_usd=1.0, timeout_s=30.0),
            )
        env.binary = timeout_fake
        timed_out = await env.run_trial(
            workspace=timeout_workspace,
            home_dir=tmp_path / "timeout-home",
            model="deepseek-v4.1-flash",
            reasoning_effort="max",
            instruction="do the thing",
            limits=TaskLimits(max_steps=3, max_cost_usd=1.0, timeout_s=2.0),
        )
        env.binary = busy_fake
        waited = await env.run_trial(
            workspace=busy_workspace,
            home_dir=tmp_path / "busy-home",
            model="deepseek-v4.1-flash",
            reasoning_effort="max",
            instruction="do the thing",
            limits=TaskLimits(max_steps=3, max_cost_usd=1.0, timeout_s=2.0),
        )
    finally:
        await env.stop()
    assert result.stop_reason == "completed"
    assert result.steps == 1
    assert result.input_tokens == 120
    assert result.cached_tokens == 20
    assert result.output_tokens == 15
    assert result.cost_usd > 0
    assert result.tool_error_count == 1
    assert result.session_id == "fake-session"
    assert result.cost_incomplete is False
    assert timed_out.stop_reason == "max_time"
    assert timed_out.cost_incomplete is True
    assert waited.stop_reason == "completed"
    assert waited.provider_wait_s == 3.0
    assert (workspace / "edited.txt").read_text() == "edited\n"
    assert (home.parent / "opencode-events.jsonl").exists()
