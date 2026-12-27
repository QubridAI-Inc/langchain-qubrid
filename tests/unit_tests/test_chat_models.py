"""Tests for what ChatQubrid adds to the OpenAI message format."""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langchain_qubrid import ChatQubrid

MODEL = "openai/gpt-oss-120b"
USAGE = {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}


def model_for(handler: object, **kwargs: object) -> ChatQubrid:
    client = httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return ChatQubrid(model=MODEL, api_key="test-key", http_client=client, **kwargs)


def test_request_goes_to_qubrid_and_thinking_is_kept() -> None:
    seen: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        message = {"role": "assistant", "content": "4", "reasoning_content": "2+2"}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        body = {"id": "x", "object": "chat.completion", "created": 1, "model": MODEL}
        return httpx.Response(200, json={**body, "choices": [choice], "usage": USAGE})

    result = model_for(reply, max_tokens=50).invoke("What is 2+2?")
    assert str(seen[0].url) == "https://api.qubrid.com/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer test-key"
    sent = json.loads(seen[0].content)
    assert sent["model"] == MODEL
    assert sent["max_tokens"] == 50
    assert result.text == "4"
    assert result.additional_kwargs["reasoning_content"] == "2+2"
    assert [b["type"] for b in result.content_blocks] == ["reasoning", "text"]
    assert result.response_metadata["model_provider"] == "qubrid"
    assert result.usage_metadata and result.usage_metadata["total_tokens"] == 12


def stream_of(deltas: list[dict]) -> httpx.Response:
    base = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": MODEL}
    events = [{**base, "choices": [{"index": 0, "delta": d}]} for d in deltas]
    events.append({**base, "choices": [], "usage": USAGE})
    text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})


def test_stream_keeps_thinking_and_token_counts() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        first = {"role": "assistant", "reasoning_content": "2"}
        return stream_of([first, {"reasoning_content": "+2"}, {"content": "4"}])

    chunks = list(model_for(reply).stream("What is 2+2?"))
    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    assert full.text == "4"
    assert full.additional_kwargs["reasoning_content"] == "2+2"
    assert full.response_metadata["model_provider"] == "qubrid"
    assert full.usage_metadata and full.usage_metadata["output_tokens"] == 7


@pytest.mark.parametrize("output_version", [None, "v1"])
def test_streamed_tool_calls_stay_apart_from_thinking(
    output_version: str | None,
) -> None:
    def call(index: int, arguments: str, **start: str) -> dict:
        name = {"name": start["name"]} if start else {}
        tool = {"index": index, "function": {**name, "arguments": arguments}}
        return {"tool_calls": [{**tool, **({"id": start["id"]} if start else {})}]}

    deltas = [
        {"role": "assistant", "reasoning_content": "Look up "},
        {"reasoning_content": "both"},
        {"content": "One moment"},
        call(0, "", name="weather", id="c1"),
        call(0, '{"city": "Austin"}'),
        call(1, "", name="weather", id="c2"),
        call(1, '{"city": "Paris"}'),
    ]
    model = model_for(lambda _: stream_of(deltas), output_version=output_version)
    chunks = list(model.stream("Weather in Austin and Paris?"))
    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    assert [c["args"] for c in full.tool_calls] == [
        {"city": "Austin"},
        {"city": "Paris"},
    ]
    types = [b["type"] for b in full.content_blocks if b["type"] != "text"]
    assert types == ["reasoning", "tool_call", "tool_call"]
    thinking = [b for b in full.content_blocks if b["type"] == "reasoning"]
    assert thinking[0]["reasoning"] == "Look up both"
    assert full.text == "One moment"


def test_thinking_goes_back_only_with_tool_calls() -> None:
    thinking = {"reasoning_content": "I need the weather"}
    call = {"name": "weather", "args": {"city": "Austin"}, "id": "c1"}
    model = ChatQubrid(model=MODEL, api_key="test-key")
    payload = model._get_request_payload(
        [
            HumanMessage("Hi"),
            AIMessage("Hello", additional_kwargs=thinking),
            HumanMessage("Weather in Austin?"),
            AIMessage("", tool_calls=[call], additional_kwargs=thinking),
            ToolMessage("Sunny", tool_call_id="c1"),
        ]
    )
    sent = payload["messages"]
    assert "reasoning_content" not in sent[1]
    assert sent[3]["reasoning_content"] == "I need the weather"


@pytest.mark.parametrize("key", [None, ""])
def test_missing_key_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    monkeypatch.delenv("QUBRID_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "another-service")
    with pytest.raises(ValueError, match="QUBRID_API_KEY"):
        ChatQubrid(model=MODEL, api_key=key)
