from collections.abc import AsyncIterator

from hypothesis import given
from hypothesis import strategies as st

from latch.models.sse import SSEParser, iter_sse_events


def test_parser_handles_multiline_data_comments_and_crlf() -> None:
    parser = SSEParser()
    events = []
    for line in [
        ": keep-alive",
        "event: message",
        "data: first\r",
        "data: second",
        "",
        "id: 7",
        "data:third",
        "",
    ]:
        parsed = parser.feed_line(line)
        if parsed is not None:
            events.append(parsed)
    assert [event.data for event in events] == ["first\nsecond", "third"]
    assert events[0].event == "message"
    assert events[1].id == "7"
    assert parser.flush() is None


async def test_async_iterator_flushes_final_event() -> None:
    async def lines() -> AsyncIterator[str]:
        yield "data: a"
        yield "data: b"
        yield ""

    async def trailing() -> AsyncIterator[str]:
        yield "data: tail"

    events = [event async for event in iter_sse_events(lines())]
    assert [event.data for event in events] == ["a\nb"]
    tail = [event async for event in iter_sse_events(trailing())]
    assert [event.data for event in tail] == ["tail"]


@given(
    st.lists(
        st.text(
            alphabet=st.characters(blacklist_characters="\r\n", codec="utf-8"),
            max_size=20,
        ),
        min_size=1,
        max_size=5,
    )
)
def test_property_multiline_data_round_trips(data_lines: list[str]) -> None:
    parser = SSEParser()
    events = []
    for line in [*(f"data: {value}" for value in data_lines), ""]:
        event = parser.feed_line(line)
        if event is not None:
            events.append(event)
    assert len(events) == 1
    assert events[0].data == "\n".join(data_lines)
