from collections.abc import AsyncIterator

import pytest

from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    Finished,
    ModelRequest,
    ProviderError,
    RetryableModelError,
    StreamEvent,
    TextDelta,
    UsageLimitError,
)
from latch.models.retry import RetryingModelClient, RetryPolicy, parse_retry_after


class FlakyClient:
    def __init__(self, failures: list[Exception]) -> None:
        self._failures = list(failures)
        self.calls = 0

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        del request
        self.calls += 1
        yield AttemptStarted(attempt=1)
        if self._failures:
            yield TextDelta(text="partial")
            raise self._failures.pop(0)
        yield TextDelta(text="ok")
        yield Finished(finish_reason="stop")


async def collect(client: RetryingModelClient, request: ModelRequest) -> list[StreamEvent]:
    return [event async for event in client.complete(request)]


@pytest.mark.asyncio
async def test_retries_after_partial_stream_and_emits_new_attempt() -> None:
    inner = FlakyClient([RetryableModelError("connection reset")])
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = RetryingModelClient(
        inner,
        RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=8.0),
        sleep=fake_sleep,
        random_value=lambda: 0.5,
    )
    events = await collect(client, ModelRequest(model="m", messages=[]))
    assert inner.calls == 2
    assert sleeps == [0.5]
    assert [event.type for event in events] == [
        "attempt_started",
        "text_delta",
        "attempt_failed",
        "attempt_started",
        "text_delta",
        "finished",
    ]
    assert isinstance(events[0], AttemptStarted)
    assert events[0].attempt == 1
    assert isinstance(events[2], AttemptFailed)
    assert events[2].retried is True
    assert events[2].delay_s == 0.5
    assert isinstance(events[3], AttemptStarted)
    assert events[3].attempt == 2


@pytest.mark.asyncio
async def test_exhausts_attempts_and_raises_last_error() -> None:
    inner = FlakyClient(
        [
            RetryableModelError("one"),
            RetryableModelError("two"),
        ]
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = RetryingModelClient(
        inner,
        RetryPolicy(max_attempts=2, base_delay_s=1.0, max_delay_s=8.0),
        sleep=fake_sleep,
        random_value=lambda: 0.5,
    )
    with pytest.raises(RetryableModelError, match="two"):
        await collect(client, ModelRequest(model="m", messages=[]))
    assert inner.calls == 2
    assert sleeps == [1.0]


@pytest.mark.asyncio
async def test_provider_error_and_usage_limit_are_not_retried() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    for error in [ProviderError("bad request", status_code=400), UsageLimitError("limit")]:
        inner = FlakyClient([error])
        client = RetryingModelClient(inner, sleep=fake_sleep)
        with pytest.raises(type(error)):
            await collect(client, ModelRequest(model="m", messages=[]))
        assert inner.calls == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_retry_after_overrides_backoff() -> None:
    inner = FlakyClient([RetryableModelError("rate limited", retry_after=1.25)])
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = RetryingModelClient(inner, sleep=fake_sleep)
    await collect(client, ModelRequest(model="m", messages=[]))
    assert sleeps == [1.25]


def test_parse_retry_after_seconds_and_bad_values() -> None:
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("  ") is None
    assert parse_retry_after("not-a-number") is None


@pytest.mark.asyncio
async def test_long_retry_after_is_not_waited_out() -> None:
    inner = FlakyClient([RetryableModelError("busy", retry_after=3600.0)])
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = RetryingModelClient(inner, sleep=fake_sleep)
    with pytest.raises(RetryableModelError, match="busy"):
        await collect(client, ModelRequest(model="m", messages=[]))
    assert sleeps == []
