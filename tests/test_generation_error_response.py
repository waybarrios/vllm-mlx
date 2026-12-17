# SPDX-License-Identifier: Apache-2.0
"""Engine-reported generation failures must reach the client as errors.

The schedulers report a request that failed inside the engine (for example a
Metal out-of-memory error during prefill) as a finished output with
``finish_reason="error"`` and no tokens. Before this fix the server passed that
through: non-streaming requests got HTTP 200 with empty content, and streams
ended normally with ``finish_reason: "error"`` (not an OpenAI value), which
clients read as a successful, empty completion.
"""

import json

import pytest
from fastapi.testclient import TestClient

import vllm_mlx.server as srv
from vllm_mlx.engine.base import GenerationOutput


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
