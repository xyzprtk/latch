import asyncio
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

from latch.config import Settings
from latch.models.base import ModelRequest, StreamEvent, TextDelta, TokenUsage
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.sandbox.local import LocalSandbox
from latch.sandbox.workspace import SessionPaths
from latch_tui.app import LatchApp

SOURCE = '''def total(prices: list[int], discount: int = 0) -> int:
    """Return the sum of prices after a percentage discount."""
    if not 0 <= discount <= 100:
        raise ValueError("discount must be between 0 and 100")
    return sum(prices) * (100 - discount) // 100
'''
TESTS = '''import pytest

from cart import total


def test_total_applies_discount():
    assert total([100, 50], 10) == 135


@pytest.mark.parametrize("discount", [-1, 101])
def test_total_rejects_discount_outside_range(discount):
    with pytest.raises(ValueError):
        total([100], discount)
'''
USAGE = TokenUsage(input_tokens=2100, output_tokens=180, cached_tokens=1500)


def _replies() -> list[ScriptedReply]:
    return [
        ScriptedReply(
            text="I will read the module first.",
            tool_calls=[
                tool_call("list_files", {"pattern": "**/*.py"}, call_id="d1"),
                tool_call("read_file", {"path": "cart.py"}, call_id="d2"),
            ],
            finish_reason="tool_calls",
            usage=USAGE,
        ),
        ScriptedReply(
            tool_calls=[
                tool_call(
                    "write_file",
                    {"path": "tests/test_cart.py", "content": TESTS},
                    call_id="d3",
                ),
                tool_call("run_tests", {"args": "tests/test_cart.py"}, call_id="d4"),
            ],
            finish_reason="tool_calls",
            usage=USAGE,
        ),
        ScriptedReply(
            text=(
                "`total` has two behaviours worth testing:\n\n"
                "- **Discount:** 10% off 150 gives 135.\n"
                "- **Limits:** -1 and 101 are rejected with `ValueError`.\n\n"
                "```python\n"
                "def test_total_applies_discount():\n"
                "    assert total([100, 50], 10) == 135\n"
                "```\n"
            ),
            usage=USAGE,
        ),
    ]


class DemoModel:
    replies: list[ScriptedReply] = []

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if not DemoModel.replies:
            DemoModel.replies = _replies()
        await asyncio.sleep(0.8)
        async for event in ScriptedModel([DemoModel.replies.pop(0)]).complete(request):
            if isinstance(event, TextDelta):
                await asyncio.sleep(0.02)
            yield event

    async def aclose(self) -> None:
        return None


class DemoSandbox(LocalSandbox):
    async def start(self) -> None:
        await asyncio.sleep(0.5)


def _sandbox(paths: SessionPaths, settings: Settings) -> DemoSandbox:
    del settings
    return DemoSandbox(paths.workspace)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="latch-demo-") as temp:
        source = Path(temp) / "shop"
        source.mkdir()
        (source / "cart.py").write_text(SOURCE, encoding="utf-8")
        LatchApp(
            source=source,
            state_dir=Path(temp) / "state",
            settings=Settings(model="scripted-demo"),
            saved_rules=[],
            make_sandbox=_sandbox,
            make_client=lambda settings: DemoModel(),
        ).run()


if __name__ == "__main__":
    main()
