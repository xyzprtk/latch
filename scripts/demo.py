import asyncio
import shutil
import sys
import tempfile
from pathlib import Path

from latch.context.prompt import SYSTEM_PROMPT
from latch.core.limits import Limits
from latch.core.loop import run_loop
from latch.core.session import SessionStore
from latch.models.replay import ReplayModelClient
from latch.permissions.policy import PermissionPolicy
from latch.sandbox.local import LocalSandbox
from latch.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from latch.tools.registry import ToolRegistry
from latch.tools.search import GrepTool, ListFilesTool
from latch.tools.shell import BashTool
from latch.tools.testing import CoverageReportTool, RunTestsTool

TASK = "Run the tests, fix the bug in calc.py, then run the tests again and finish."


async def main() -> int:
    root = Path(__file__).resolve().parents[1]
    fixture = root / "tests" / "integration" / "fixtures"
    recording = fixture / "replay_calc.jsonl"
    if not recording.exists():
        print(f"Missing replay recording: {recording}", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="latch-demo-") as temp:
        temp_path = Path(temp)
        workspace = temp_path / "workspace"
        shutil.copytree(fixture / "replay_calc" / "workspace", workspace)
        log = SessionStore(temp_path / "demo.db", session_id="demo")
        tools = ToolRegistry(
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
        client = ReplayModelClient(recording)

        def on_text(delta: str) -> None:
            print(delta, end="", flush=True)

        result = await run_loop(
            log=log,
            user_task=TASK,
            model="deepseek-v4.1-flash",
            client=client,
            tools=tools,
            sandbox=LocalSandbox(workspace),
            artifacts_dir=temp_path / "artifacts",
            permissions=PermissionPolicy.headless(),
            system_prompt=SYSTEM_PROMPT,
            limits=Limits(max_steps=10, max_cost_usd=0.2, max_time_s=180.0),
            config_snapshot={"demo": True},
            max_output_tokens=2048,
            on_text=on_text,
        )
        await client.aclose()
        print()
        print(
            f"Demo finished: stop={result.stop_reason} steps={result.steps} "
            f"cost=${result.cost_usd:.6f}"
        )
        print(f"calc.py now contains: {(workspace / 'calc.py').read_text().strip()!r}")
        if result.stop_reason != "completed":
            return 1
        if "return a + b" not in (workspace / "calc.py").read_text():
            print("Replay did not apply the expected fix.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
