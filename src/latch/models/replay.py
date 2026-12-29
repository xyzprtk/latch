import json
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import TypeAdapter

from latch.models.base import (
    ModelClient,
    ModelRequest,
    StreamEvent,
)

STREAM_EVENT_ADAPTER: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)


class ReplayError(RuntimeError):
    pass


def request_key(request: ModelRequest) -> str:
    data = request.model_dump(mode="json")
    data.pop("session_id", None)
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


class RecordingModelClient:
    def __init__(self, inner: ModelClient, path: Path) -> None:
        self._inner = inner
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        events: list[StreamEvent] = []
        async for event in self._inner.complete(request):
            events.append(event)
            yield event
        record = {
            "request": request.model_dump(mode="json"),
            "events": [event.model_dump(mode="json") for event in events],
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()


class ReplayModelClient:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._queues: dict[str, deque[list[StreamEvent]]] = defaultdict(deque)
        if not self.path.exists():
            raise ReplayError(f"Recording file does not exist: {self.path}")
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                request = ModelRequest.model_validate(record["request"])
                events = [
                    STREAM_EVENT_ADAPTER.validate_python(event)
                    for event in record["events"]
                ]
            except (KeyError, ValueError) as exc:
                raise ReplayError(
                    f"Invalid replay record on line {line_number} of {self.path}"
                ) from exc
            self._queues[request_key(request)].append(events)

    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        key = request_key(request)
        queue = self._queues.get(key)
        if not queue:
            raise ReplayError("No recorded reply matches this model request")
        events = queue.popleft()
        for event in events:
            yield event

    async def aclose(self) -> None:
        return None
