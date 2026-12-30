# SPDX-License-Identifier: Apache-2.0
"""Engine-reported generation failures must reach the client as errors.

The schedulers report a request that failed inside the engine (for example a
Metal out-of-memory error during prefill) as a finished output with
``finish_reason="error"`` and no tokens. Before this fix the server passed that
through: non-streaming requests got HTTP 200 with empty content, and streams
ended normally with ``finish_reason: "error"`` (not an OpenAI value), which
clients read as a successful, empty completion.
"""

import asyncio
import itertools
import json
import time
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

import vllm_mlx.server as srv
from vllm_mlx.engine import BatchedEngine, SimpleEngine
from vllm_mlx.engine.base import GenerationOutput
from vllm_mlx.request import RequestOutput


def _error_output() -> GenerationOutput:
    return GenerationOutput(
        text="",
        new_text="",
        finished=True,
        finish_reason="error",
        prompt_tokens=0,
        completion_tokens=0,
    )


class FailingEngine:
    """Engine whose every request fails the way BatchedEngine reports it."""

    model_name = "test-model"
    is_mllm = False
    preserve_native_tool_format = False
    tokenizer = None

    async def chat(self, messages, **kwargs):
        return _error_output()

    async def generate(self, **kwargs):
        return _error_output()

    async def stream_chat(self, messages, **kwargs):
        yield _error_output()

    async def stream_generate(self, **kwargs):
        yield _error_output()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(srv, "_engine", FailingEngine())
    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_reasoning_parser", None)
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", False)
    monkeypatch.setattr(srv, "_tool_call_parser", None)
    monkeypatch.setattr(srv, "_tool_parser_instance", None)
    return TestClient(srv.app)


def _sse_data(body: str) -> list[str]:
    return [
        line.removeprefix("data: ")
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def _assert_openai_stream_error(body: str) -> None:
    data = _sse_data(body)
    assert data[-1] == "[DONE]"
    payloads = [json.loads(d) for d in data if d != "[DONE]"]
    errors = [p["error"] for p in payloads if "error" in p]
    assert len(errors) == 1
    assert errors[0]["code"] == 500
    assert errors[0]["type"] == "InternalServerError"
    assert errors[0]["message"] == "Internal server error during generation"
    # The internal value must not leak out as a finish reason.
    finish_reasons = [
        choice.get("finish_reason") for p in payloads for choice in p.get("choices", [])
    ]
    assert "error" not in finish_reasons


def test_chat_non_stream_returns_500(client):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 500


def test_chat_stream_emits_error_event_then_done(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    # Headers were already sent when the engine failed, so the status stays 200;
    # the failure is carried by the error event.
    assert response.status_code == 200
    _assert_openai_stream_error(response.text)


def test_completion_non_stream_returns_500(client):
    response = client.post(
        "/v1/completions", json={"model": "test-model", "prompt": "hi"}
    )
    assert response.status_code == 500


def test_completion_stream_emits_error_event_then_done(client):
    response = client.post(
        "/v1/completions",
        json={"model": "test-model", "prompt": "hi", "stream": True},
    )
    assert response.status_code == 200
    _assert_openai_stream_error(response.text)


def test_anthropic_non_stream_returns_500(client):
    response = client.post(
        "/v1/messages",
        json={
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status_code == 500


def test_anthropic_stream_emits_error_event_then_message_stop(client):
    response = client.post(
        "/v1/messages",
        json={
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    events = [
        line.removeprefix("event: ")
        for line in response.text.splitlines()
        if line.startswith("event: ")
    ]
    assert "error" in events
    assert events[-1] == "message_stop"
    error = next(
        json.loads(d) for d in _sse_data(response.text) if '"type": "error"' in d
    )
    assert error["error"]["type"] == "api_error"


def test_responses_non_stream_returns_500(client):
    response = client.post("/v1/responses", json={"model": "test-model", "input": "hi"})
    assert response.status_code == 500


def _simple_engine(tokens, fail, opened):
    """SimpleEngine raises when its model does."""
    with patch("vllm_mlx.engine.simple.is_mllm_model", return_value=False):
        engine = SimpleEngine("test-model")

    def stream_generate(**kwargs):
        opened.append("request")
        try:
            for i in itertools.count():
                if i == tokens:
                    if fail:
                        raise RuntimeError("secret /Users/me")
                    return
                time.sleep(0.01)
                yield SimpleNamespace(
                    text="Hi ",
                    token=1,
                    tokens=[1],
                    prompt_tokens=3,
                    finished=False,
                    finish_reason=None,
                )
        finally:
            opened.remove("request")

    engine._model = MagicMock(stream_generate=stream_generate)
    engine._model.tokenizer.encode.return_value = [1, 2, 3]
    engine._model.tokenizer.apply_chat_template.return_value = "prompt"
    engine._loaded = True
    return engine


def _batched_engine(tokens, fail, opened):
    """BatchedEngine ends with an output whose finish_reason is ``error``."""
    with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=False):
        engine = BatchedEngine("test-model")

    async def stream_outputs(_request_id):
        opened.append("request")
        try:
            for i in itertools.count():
                if i == tokens:
                    if fail:
                        yield RequestOutput(
                            request_id="r", finished=True, finish_reason="error"
                        )
                    return
                await asyncio.sleep(0.01)
                yield RequestOutput(
                    request_id="r", new_text="Hi ", output_text="Hi " * (i + 1)
                )
        finally:
            opened.remove("request")

    engine._engine = SimpleNamespace(
        add_request=AsyncMock(return_value="r"), stream_outputs=stream_outputs
    )
    engine._tokenizer = MagicMock()
    engine._tokenizer.apply_chat_template.return_value = "prompt"
    engine._tokenizer.encode.return_value = [1, 2, 3]
    engine._loaded = True
    return engine


def _response_events(body: str) -> list[dict]:
    events = [json.loads(data) for data in _sse_data(body)]
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    return events


@pytest.mark.parametrize("make_engine", [_simple_engine, _batched_engine])
@pytest.mark.parametrize("tokens", [0, 2])
def test_responses_stream_ends_with_failed_event(
    client, monkeypatch, make_engine, tokens
):
    opened = []
    monkeypatch.setattr(srv, "_engine", make_engine(tokens, True, opened))
    monkeypatch.setattr(srv, "_responses_store", OrderedDict())

    response = client.post(
        "/v1/responses", json={"model": "test-model", "input": "hi", "stream": True}
    )
    chat = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": _MESSAGES, "stream": True},
    )

    assert response.status_code == 200
    events = _response_events(response.text)
    types = [event["type"] for event in events]
    assert types[-1] == "response.failed"
    assert "response.completed" not in types
    assert types.count("response.output_text.delta") == tokens
    failed = events[-1]["response"]
    assert failed["id"] == events[0]["response"]["id"]
    assert failed["status"] == "failed"
    assert failed["output"] == []
    assert failed["usage"] is None
    chat_error = next(
        json.loads(data)["error"] for data in _sse_data(chat.text) if '"error"' in data
    )
    assert failed["error"] == {
        "code": "server_error",
        "message": chat_error["message"],
    }
    assert "secret" not in response.text
    assert srv._responses_store == {}


def test_responses_stream_that_cannot_start_ends_with_failed_event(client, monkeypatch):
    monkeypatch.setattr(srv, "_engine", None)

    response = client.post(
        "/v1/responses", json={"model": "test-model", "input": "hi", "stream": True}
    )

    (event,) = _response_events(response.text)
    assert event["type"] == "response.failed"
    assert event["response"]["error"]["message"] == "Model not loaded"


async def _open_responses_stream():
    body = json.dumps({"model": "test-model", "input": "hi", "stream": True}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    raw_request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )
    request = srv.ResponsesRequest.model_validate_json(body)
    return raw_request, await srv.create_response(request, raw_request)


@pytest.mark.anyio
@pytest.mark.parametrize("make_engine", [_simple_engine, _batched_engine])
@pytest.mark.parametrize("tokens", [0, 2])
async def test_failed_responses_stream_releases_the_request(
    client, monkeypatch, make_engine, tokens
):
    opened = []
    engine = make_engine(tokens, True, opened)
    monkeypatch.setattr(srv, "_engine", engine)

    _, response = await _open_responses_stream()
    async for chunk in response.body_iterator:
        if "response.failed" in chunk:
            break
    else:
        pytest.fail("no response.failed event")

    await asyncio.sleep(0.1)
    assert opened == []
    assert not getattr(engine, "_active_requests", None)


@pytest.mark.anyio
@pytest.mark.parametrize("make_engine", [_simple_engine, _batched_engine])
async def test_responses_stream_stops_when_the_client_disconnects(
    client, monkeypatch, make_engine
):
    opened = []
    engine = make_engine(-1, False, opened)
    monkeypatch.setattr(srv, "_engine", engine)
    monkeypatch.setattr(srv, "_responses_store", OrderedDict())

    raw_request, response = await _open_responses_stream()
    body = ""
    async for chunk in response.body_iterator:
        body += chunk
        if "output_text.delta" in chunk:
            assert opened == ["request"]
            raw_request._is_disconnected = True

    assert "response.failed" not in body
    assert "response.completed" not in body
    assert srv._responses_store == {}
    await asyncio.sleep(0.8)
    assert opened == []
    assert not getattr(engine, "_active_requests", None)


class _RecordingEngine(FailingEngine):
    """Engine that succeeds and records what each request asked for."""

    def __init__(self):
        self.calls = []

    async def chat(self, messages=None, **kwargs):
        self.calls.append(kwargs)
        return GenerationOutput(
            text="ok",
            new_text="ok",
            finished=True,
            finish_reason="stop",
            prompt_tokens=1,
            completion_tokens=1,
        )

    generate = chat

    async def stream_chat(self, messages=None, **kwargs):
        yield await self.chat(**kwargs)

    stream_generate = stream_chat


_MESSAGES = [{"role": "user", "content": "hi"}]
_FULL_SAMPLING_PAYLOADS = {
    "/v1/chat/completions": {"messages": _MESSAGES},
    "/v1/completions": {"prompt": "hi"},
}
_SAMPLING_PAYLOADS = {
    **_FULL_SAMPLING_PAYLOADS,
    "/v1/responses": {"input": "hi"},
    "/v1/messages": {"messages": _MESSAGES, "max_tokens": 16},
}


def _post_sampling(client, endpoint, stream, **sampling):
    # httpx refuses NaN and infinity in ``json=``, but clients can send them.
    body = {
        "model": "test-model",
        "stream": stream,
        **_SAMPLING_PAYLOADS[endpoint],
        **sampling,
    }
    return client.post(
        endpoint,
        content=json.dumps(body),
        headers={"content-type": "application/json"},
    )


def _assert_rejected_before_admission(client, monkeypatch, endpoint, stream, name, bad):
    engine = _RecordingEngine()
    acquired = []
    acquire = srv._acquire_default_engine_for_request

    async def record_acquire(*args, **kwargs):
        acquired.append(endpoint)
        return await acquire(*args, **kwargs)

    monkeypatch.setattr(srv, "_engine", engine)
    monkeypatch.setattr(srv, "_acquire_default_engine_for_request", record_acquire)

    response = _post_sampling(client, endpoint, stream, **{name: bad})

    assert response.status_code == 400, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["detail"].startswith(f"{name} must be ")
    assert acquired == []
    assert engine.calls == []


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("endpoint", _SAMPLING_PAYLOADS)
@pytest.mark.parametrize(
    "name, bad",
    [
        ("temperature", -0.1),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("top_p", float("nan")),
        ("top_p", float("-inf")),
    ],
)
def test_invalid_temperature_and_top_p_return_400(
    client, monkeypatch, endpoint, stream, name, bad
):
    _assert_rejected_before_admission(client, monkeypatch, endpoint, stream, name, bad)


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("endpoint", _FULL_SAMPLING_PAYLOADS)
@pytest.mark.parametrize(
    "name, bad",
    [
        ("min_p", -0.01),
        ("min_p", 2.0),
        ("min_p", float("nan")),
        ("presence_penalty", float("nan")),
        ("presence_penalty", float("-inf")),
        ("repetition_penalty", -1.0),
        ("repetition_penalty", float("nan")),
        ("repetition_penalty", float("inf")),
    ],
)
def test_invalid_min_p_and_penalties_return_400(
    client, monkeypatch, endpoint, stream, name, bad
):
    _assert_rejected_before_admission(client, monkeypatch, endpoint, stream, name, bad)


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize(
    "endpoint, name, value",
    [
        (endpoint, name, value)
        for endpoint in _SAMPLING_PAYLOADS
        for name, value in [("temperature", 0), ("top_p", 0), ("top_p", 1.5)]
    ]
    + [
        (endpoint, name, value)
        for endpoint in _FULL_SAMPLING_PAYLOADS
        for name, value in [
            ("min_p", 0),
            ("min_p", 1),
            ("repetition_penalty", 0),
            ("repetition_penalty", 1e-6),
            ("presence_penalty", -100),
            ("top_k", -1),
        ]
    ],
)
def test_boundary_sampling_values_reach_the_engine(
    client, monkeypatch, endpoint, stream, name, value
):
    engine = _RecordingEngine()
    monkeypatch.setattr(srv, "_engine", engine)

    response = _post_sampling(client, endpoint, stream, **{name: value})

    assert response.status_code == 200, response.text
    assert [call[name] for call in engine.calls] == [value]


@pytest.mark.anyio
async def test_ensure_sse_terminal_reports_unexpected_exceptions_generically():
    """Any mid-stream exception becomes an error event; internals stay in the log."""

    async def exploding():
        yield "data: {}\n\n"
        raise RuntimeError("[METAL] Command buffer execution failed: secret detail")

    chunks = [
        chunk
        async for chunk in srv._ensure_sse_terminal(exploding(), "data: [DONE]\n\n")
    ]
    assert chunks[0] == "data: {}\n\n"
    assert chunks[-1] == "data: [DONE]\n\n"
    error = json.loads(chunks[1].removeprefix("data: "))["error"]
    assert error == {
        "message": "Internal server error",
        "type": "InternalServerError",
        "param": None,
        "code": 500,
    }


@pytest.mark.anyio
async def test_ensure_sse_terminal_no_error_event_on_success():
    async def happy():
        yield "data: {}\n\n"
        yield "data: [DONE]\n\n"

    chunks = [
        chunk async for chunk in srv._ensure_sse_terminal(happy(), "data: [DONE]\n\n")
    ]
    assert chunks == ["data: {}\n\n", "data: [DONE]\n\n"]


@pytest.fixture
def anyio_backend():
    return "asyncio"
