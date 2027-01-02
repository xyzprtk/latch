import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from latch.models.base import (
    AttemptFailed,
    AttemptStarted,
    ModelClient,
    ModelRequest,
    ProviderError,
    RetryableModelError,
    StreamEvent,
    UsageLimitError,
)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 8
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    max_retry_after_s: float = 120.0


def parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max((when - datetime.now(UTC)).total_seconds(), 0.0)


class RetryingModelClient:
    def __init__(
        self,
        inner: ModelClient,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        self._inner = inner
        self._policy = policy or RetryPolicy()
        self._sleep = sleep
        self._random = random_value

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        policy = self._policy
        for attempt in range(1, policy.max_attempts + 1):
            yield AttemptStarted(attempt=attempt)
            try:
                async for event in self._inner.complete(request):
                    if isinstance(event, AttemptStarted):
                        continue
                    yield event
                return
            except (UsageLimitError, ProviderError):
                raise
            except RetryableModelError as exc:
                if attempt >= policy.max_attempts or (
                    exc.retry_after is not None
                    and exc.retry_after > policy.max_retry_after_s
                ):
                    raise
                if exc.retry_after is not None:
                    delay = max(exc.retry_after, 0.0)
                else:
                    backoff = min(policy.max_delay_s, policy.base_delay_s * (2 ** (attempt - 1)))
                    delay = backoff * (0.5 + self._random())
                yield AttemptFailed(
                    kind=type(exc).__name__,
                    message=str(exc) or type(exc).__name__,
                    retried=True,
                    delay_s=delay,
                )
                await self._sleep(delay)
