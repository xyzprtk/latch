import asyncio
from pathlib import Path

import pytest

from latch.config import Settings
from latch.core.session import SessionStore
from latch.interactive import interactive_policy, run_turn
from latch.models.scripted import ScriptedModel
from latch.sandbox.local import LocalSandbox
from latch.sandbox.workspace import create_session_workspace


class SlowStartSandbox(LocalSandbox):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.starting = asyncio.Event()
        self.log: list[str] = []

    async def start(self) -> None:
        self.starting.set()
        await asyncio.sleep(0.05)
        self.log.append("started")

    async def close(self) -> None:
        self.log.append("closed")
        await super().close()


class ClosableModel(ScriptedModel):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


async def test_cancel_while_sandbox_starts_still_closes_it(tmp_path: Path) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    state = tmp_path / "state"
    paths = create_session_workspace(source, state, "s1")
    store = SessionStore(state / "latch.db", session_id="s1")
    sandbox = SlowStartSandbox(paths.workspace)
    client = ClosableModel([])
    task = asyncio.create_task(
        run_turn(
            message="hello",
            store=store,
            paths=paths,
            settings=Settings(),
            source_dir=source,
            policy=interactive_policy(
                state, [], prompt=None, on_save_error=lambda exc: None
            ),
            sandbox=sandbox,
            client=client,
            resume=False,
            on_text=lambda delta: None,
        )
    )
    await asyncio.wait_for(sandbox.starting.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)
    assert sandbox.log == ["started", "closed"]
    assert client.closed
    assert store.events() == []
