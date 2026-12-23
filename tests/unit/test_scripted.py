from latch.models.base import Finished, ModelRequest, TextDelta, TokenUsage, UsageReported
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call


async def test_scripted_model_emits_reply_and_records_request() -> None:
    call = tool_call("echo", {"message": "hi"}, call_id="c1")
    model = ScriptedModel(
        [
            ScriptedReply(
                text="hello",
                reasoning_text="think",
                tool_calls=[call],
                finish_reason="tool_calls",
                usage=TokenUsage(input_tokens=5, output_tokens=3),
                cost_usd=0.001,
            )
        ],
        chunk_size=2,
    )
    request = ModelRequest(model="m", messages=[])
    events = [event async for event in model.complete(request)]
    assert model.requests == [request]
    assert [event.type for event in events] == [
        "attempt_started",
        "text_delta",
        "text_delta",
        "text_delta",
        "reasoning_delta",
        "reasoning_delta",
        "reasoning_delta",
        "tool_call_delta",
        "usage_reported",
        "finished",
    ]
    texts = [event.text for event in events if isinstance(event, TextDelta)]
    assert "".join(texts) == "hello"
    usage = [event for event in events if isinstance(event, UsageReported)]
    assert usage[0].cost_usd == 0.001
    finished = [event for event in events if isinstance(event, Finished)]
    assert finished[0].finish_reason == "tool_calls"
