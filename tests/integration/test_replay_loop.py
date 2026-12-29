import shutil
import subprocess
from pathlib import Path

import pytest

from latch.context.prompt import SYSTEM_PROMPT
from latch.core.events import ToolFinishedEvent
from latch.core.limits import Limits
from latch.core.loop import run_loop
from latch.core.session import SessionStore, read_events
from latch.models.replay import ReplayError, ReplayModelClient
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.container import ContainerSandbox
from latch.sandbox.local import LocalSandbox
from latch.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from latch.tools.registry import ToolRegistry
from latch.tools.search import GrepTool, ListFilesTool
from latch.tools.shell import BashTool
from latch.tools.testing import CoverageReportTool, RunTestsTool

IMAGE = "latch-bench/py312:dev"
FIXTURES = Path(__file__).parent / "fixtures"
REPLAY_TASK = (
    "Run the tests, fix the bug in calc.py, then run the tests again and finish."
)


def _require_image() -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("docker daemon is not running")
    if subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True
    ).returncode != 0:
        pytest.skip(f"sandbox image {IMAGE} is not built")


def _registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ReadFileTool(),
            WriteFileTool(),
            EditFileTool(),
            ListFilesTool(),
            GrepTool(),
            BashTool(),
            RunTestsTool(),
            CoverageReportTool(),
        ]
    )


async def test_replay_client_runs_recorded_session_without_network(tmp_path: Path) -> None:
    _require_image()
    workspace = tmp_path / "workspace"
    shutil.copytree(FIXTURES / "replay_calc" / "workspace", workspace)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    sandbox = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
    )
    await sandbox.start()
    log = SessionStore(tmp_path / "replay.db", session_id="replay-session")
    client = ReplayModelClient(FIXTURES / "replay_calc.jsonl")
    try:
        result = await run_loop(
            log=log,
            user_task=REPLAY_TASK,
            model="deepseek-v4.1-flash",
            client=client,
            tools=_registry(),
            sandbox=sandbox,
            artifacts_dir=artifacts,
            permissions=PermissionPolicy.headless(),
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=10, max_cost_usd=0.2, max_time_s=180.0),
            config_snapshot={"model": "deepseek-v4.1-flash"},
            max_output_tokens=2048,
        )
        check = await sandbox.exec("python3 -m pytest -q", 30.0)
    finally:
        await client.aclose()
        await sandbox.close()
    assert result.stop_reason == "completed"
    assert result.steps == 5
    assert result.final_text.startswith("Fixed and verified")
    assert "return a + b" in (workspace / "calc.py").read_text(encoding="utf-8")
    assert check.exit_code == 0, check.stderr


async def test_replay_unknown_request_fails_without_network(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    shutil.copytree(FIXTURES / "replay_calc" / "workspace", workspace)
    client = ReplayModelClient(FIXTURES / "replay_calc.jsonl")
    with pytest.raises(ReplayError):
        await run_loop(
            log=SessionStore(tmp_path / "replay.db", session_id="unknown"),
            user_task="this instruction was never recorded",
            model="deepseek-v4.1-flash",
            client=client,
            tools=_registry(),
            sandbox=LocalSandbox(workspace),
            artifacts_dir=tmp_path / "artifacts",
            permissions=PermissionPolicy.headless(),
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=3, max_cost_usd=0.2, max_time_s=30.0),
            config_snapshot={},
            max_output_tokens=2048,
        )


async def test_killed_run_resumes_in_new_container_and_clears_read_hashes(
    tmp_path: Path,
) -> None:
    _require_image()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    database = tmp_path / "resume.db"
    log = SessionStore(database, session_id="kill-resume")
    registry = _registry()
    limits = Limits(max_steps=10, max_cost_usd=10.0, max_time_s=120.0)

    first_sandbox = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
    )
    await first_sandbox.start()
    first_client = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[tool_call("read_file", {"path": "app.py"}, call_id="c1")],
                finish_reason="tool_calls",
            ),
            ScriptedReply(
                tool_calls=[
                    tool_call(
                        "write_file",
                        {"path": "app.py", "content": "x = 2\n"},
                        call_id="c2",
                    )
                ],
                finish_reason="tool_calls",
            ),
            RuntimeError("simulated process kill"),
        ]
    )
    try:
        with pytest.raises(RuntimeError, match="simulated process kill"):
            await run_loop(
                log=log,
                user_task="change x from 1 to 3",
                model="deepseek-v4.1-flash",
                client=first_client,
                tools=registry,
                sandbox=first_sandbox,
                artifacts_dir=artifacts,
                permissions=PermissionPolicy.headless(),
                system_prompt=SYSTEM_PROMPT,
                limits=limits,
                config_snapshot={},
                max_output_tokens=256,
            )
    finally:
        await first_sandbox.close()
    assert (workspace / "app.py").read_text(encoding="utf-8") == "x = 2\n"

    second_sandbox = ContainerSandbox(
        workspace=workspace,
        artifacts_dir=artifacts,
        image=IMAGE,
    )
    await second_sandbox.start()
    second_client = ScriptedModel(
        [
            ScriptedReply(
                tool_calls=[
                    tool_call(
                        "edit_file",
                        {"path": "app.py", "old_text": "x = 2", "new_text": "x = 3"},
                        call_id="c3",
                    )
                ],
                finish_reason="tool_calls",
            ),
            ScriptedReply(
                tool_calls=[tool_call("read_file", {"path": "app.py"}, call_id="c4")],
                finish_reason="tool_calls",
            ),
            ScriptedReply(
                tool_calls=[
                    tool_call(
                        "edit_file",
                        {"path": "app.py", "old_text": "x = 2", "new_text": "x = 3"},
                        call_id="c5",
                    )
                ],
                finish_reason="tool_calls",
            ),
            ScriptedReply(text="done"),
        ]
    )
    try:
        result = await run_loop(
            log=SessionStore(database, session_id="kill-resume"),
            user_task="change x from 1 to 3",
            model="deepseek-v4.1-flash",
            client=second_client,
            tools=registry,
            sandbox=second_sandbox,
            artifacts_dir=artifacts,
            permissions=PermissionPolicy.headless(),
            system_prompt=SYSTEM_PROMPT,
            limits=limits,
            config_snapshot={},
            max_output_tokens=256,
            resume=True,
        )
        container_check = await second_sandbox.exec("cat app.py", 10.0)
    finally:
        await second_sandbox.close()
    assert result.stop_reason == "completed"
    assert result.final_text == "done"
    assert container_check.exit_code == 0
    assert container_check.stdout == "x = 3\n"
    events = read_events(database, "kill-resume")
    finished = {
        event.tool_call_id: event
        for event in events
        if isinstance(event, ToolFinishedEvent)
    }
    assert "has not been read yet" in finished["c3"].result
    assert finished["c3"].is_error is True
    assert finished["c5"].result.startswith("Edited app.py")
    assert sum(1 for event in events if event.event_type == "session_started") == 1
    assert sum(1 for event in events if event.event_type == "session_finished") == 1
