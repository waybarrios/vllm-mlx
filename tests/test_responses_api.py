# SPDX-License-Identifier: Apache-2.0
"""Tests for the OpenAI-compatible Responses API."""

import json
import platform
import sys
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires Apple Silicon",
)


@pytest.fixture()
def client():
    from vllm_mlx.server import app

    return TestClient(app)


@pytest.fixture(autouse=True)
def server_state():
    import vllm_mlx.server as srv

    original_engine = srv._engine
    original_model_name = srv._model_name
    original_store = srv._responses_store
    original_store_max_size = srv._RESPONSES_STORE_MAX_SIZE
    original_api_key = srv._api_key
    original_default_chat_template_kwargs = getattr(
        srv, "_default_chat_template_kwargs", None
    )

    srv._engine = None
    srv._model_name = "test-model"
    srv._responses_store = OrderedDict()
    srv._RESPONSES_STORE_MAX_SIZE = 1000
    srv._api_key = None
    srv._default_chat_template_kwargs = None

    try:
        yield
    finally:
        srv._engine = original_engine
        srv._model_name = original_model_name
        srv._responses_store = original_store
        srv._RESPONSES_STORE_MAX_SIZE = original_store_max_size
        srv._api_key = original_api_key
        srv._default_chat_template_kwargs = original_default_chat_template_kwargs


def _mock_engine(*outputs):
    engine = MagicMock()
    engine.model_name = "test-model"
    engine.preserve_native_tool_format = False
    engine.chat = AsyncMock(side_effect=list(outputs))
    stream_calls = []

    async def _stream_chat(**kwargs):
        stream_calls.append(kwargs)
        for output in getattr(engine, "_stream_outputs", []):
            yield output

    engine._stream_calls = stream_calls
    engine._stream_outputs = []
    engine.stream_chat = _stream_chat
    return engine


def _output(text: str, prompt_tokens: int = 7, completion_tokens: int = 3):
    return SimpleNamespace(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason="stop",
    )


def _stream_output(
    new_text: str,
    prompt_tokens: int = 7,
    completion_tokens: int = 1,
    finish_reason: str | None = None,
):
    return SimpleNamespace(
        new_text=new_text,
        text=new_text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        finished=finish_reason is not None,
    )


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for chunk in body.strip().split("\n\n"):
        if not chunk.strip():
            continue
        event_type = None
        payload = None
        for line in chunk.splitlines():
            if line.startswith("event: "):
                event_type = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: ").strip())
        if event_type is not None and payload is not None:
            events.append((event_type, payload))
    return events


def _use_muse_glimmer_parsers(monkeypatch):
    import vllm_mlx.server as srv
    from vllm_mlx.reasoning import get_parser as get_reasoning_parser

    monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
    monkeypatch.setattr(srv, "_tool_call_parser", "muse_glimmer")
    monkeypatch.setattr(srv, "_tool_parser_instance", None)
    monkeypatch.setattr(srv, "_reasoning_parser_name", "muse_glimmer")
    monkeypatch.setattr(
        srv, "_reasoning_parser", get_reasoning_parser("muse_glimmer")()
    )


def _weather_tool():
    return {
        "type": "function",
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    }


class TestResponsesEndpoint:
    def test_basic_response(self, client):
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(_output("Hello there"))

        resp = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "Say hello"},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "response"
        assert body["output_text"] == "Hello there"
        assert body["output"][0]["type"] == "message"
        assert body["output"][0]["content"][0]["type"] == "output_text"
        assert body["usage"]["input_tokens"] == 7
        assert body["usage"]["output_tokens"] == 3

    @pytest.mark.parametrize("api", ["chat", "responses", "anthropic"])
    @pytest.mark.parametrize("delivery", ["complete", "one chunk", "characters"])
    @pytest.mark.parametrize("reasoning", [False, True])
    @pytest.mark.parametrize("truncated", [False, True])
    @pytest.mark.anyio
    async def test_muse_glimmer_reply_then_tool_channel(
        self, monkeypatch, api, delivery, reasoning, truncated
    ):
        from httpx import ASGITransport, AsyncClient

        import vllm_mlx.server as srv

        output = "to=user<|message|>Sure.<|eom|>"
        if reasoning:
            output = "to=self<|message|>Plan.<|eom|><|start|>assistant " + output
        output += (
            "<|start|>assistant to=get_weather<atem:function_calls>"
            '<atem:invoke name="get_weather">'
            '<atem:parameter name="city">Paris</atem:parameter>'
        )
        if not truncated:
            output += "</atem:invoke></atem:function_calls>"

        engine = _mock_engine(_output(output))
        stream = delivery != "complete"
        if stream:
            deltas = [output] if delivery == "one chunk" else list(output)
            engine._stream_outputs = [
                *(_stream_output(delta) for delta in deltas),
                _stream_output("", finish_reason="length" if truncated else "stop"),
            ]
        srv._engine = engine
        _use_muse_glimmer_parsers(monkeypatch)

        tool = _weather_tool()
        request = {"model": "test-model", "stream": stream}
        if api == "responses":
            path = "/v1/responses"
            request.update(input="Weather?", tools=[tool], store=False)
        else:
            request["messages"] = [{"role": "user", "content": "Weather?"}]
            if api == "chat":
                path = "/v1/chat/completions"
                request["tools"] = [{"type": "function", "function": tool}]
            else:
                path = "/v1/messages"
                request.update(
                    max_tokens=256,
                    tools=[{"name": tool["name"], "input_schema": tool["parameters"]}],
                )

        async with AsyncClient(
            transport=ASGITransport(app=srv.app), base_url="http://testserver"
        ) as client:
            resp = await client.post(path, json=request)
        assert resp.status_code == 200
        if api == "chat":
            if stream:
                messages = [
                    json.loads(line[6:])["choices"][0]["delta"]
                    for line in resp.text.splitlines()
                    if line.startswith("data: {")
                ]
            else:
                messages = [resp.json()["choices"][0]["message"]]
            thought = "".join(msg.get("reasoning_content") or "" for msg in messages)
            content = "".join(msg.get("content") or "" for msg in messages)
            calls = [
                (call["function"]["name"], json.loads(call["function"]["arguments"]))
                for msg in messages
                for call in msg.get("tool_calls") or []
            ]
        elif api == "responses":
            if stream:
                events = _parse_sse_events(resp.text)
                body = next(
                    p["response"] for kind, p in events if kind == "response.completed"
                )
                assert (
                    "".join(
                        p["delta"]
                        for kind, p in events
                        if kind == "response.output_text.delta"
                    )
                    == "Sure."
                )
            else:
                body = resp.json()
            content = body["output_text"]
            thought = "".join(
                part["text"]
                for item in body["output"]
                if item["type"] == "reasoning"
                for part in item["content"]
            )
            calls = [
                (item["name"], json.loads(item["arguments"]))
                for item in body["output"]
                if item["type"] == "function_call"
            ]
        elif stream:
            events = _parse_sse_events(resp.text)
            thought = "".join(
                p["delta"]["thinking"]
                for _, p in events
                if p.get("delta", {}).get("type") == "thinking_delta"
            )
            content = "".join(
                p["delta"]["text"]
                for _, p in events
                if p.get("delta", {}).get("type") == "text_delta"
            )
            inputs = {
                p["index"]: json.loads(p["delta"]["partial_json"])
                for _, p in events
                if p.get("delta", {}).get("type") == "input_json_delta"
            }
            calls = [
                (p["content_block"]["name"], inputs[p["index"]])
                for _, p in events
                if p.get("content_block", {}).get("type") == "tool_use"
            ]
        else:
            blocks = resp.json()["content"]
            thought = "".join(
                block["thinking"] for block in blocks if block["type"] == "thinking"
            )
            content = "".join(
                block["text"] for block in blocks if block["type"] == "text"
            )
            calls = [
                (block["name"], block["input"])
                for block in blocks
                if block["type"] == "tool_use"
            ]
        assert content == "Sure."
        assert thought == ("Plan." if reasoning else "")
        assert calls == ([] if truncated else [("get_weather", {"city": "Paris"})])

    def test_responses_applies_server_default_chat_template_kwargs(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hello there"))
        srv._engine = engine
        srv._default_chat_template_kwargs = {"enable_thinking": False}

        resp = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "Say hello"},
        )

        assert resp.status_code == 200
        assert engine.chat.call_args.kwargs["chat_template_kwargs"] == {
            "enable_thinking": False
        }

    def test_streaming_responses_validates_remote_media_once(self, client, monkeypatch):
        import vllm_mlx.server as srv

        engine = _mock_engine()
        engine._stream_outputs = [_stream_output("Hello there", finish_reason="stop")]
        srv._engine = engine

        validate_calls = []

        def fake_validate(messages):
            validate_calls.append(messages)

        def fake_responses_to_chat(_request):
            return srv.ChatCompletionRequest(
                model="test-model",
                messages=[
                    srv.Message(
                        role="user",
                        content=[
                            {"type": "text", "text": "describe this"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/image.png"},
                            },
                        ],
                    )
                ],
                max_tokens=8,
                stream=True,
            )

        monkeypatch.setattr(srv, "_validate_remote_media_urls", fake_validate)
        monkeypatch.setattr(
            srv, "_responses_request_to_chat_request", fake_responses_to_chat
        )

        resp = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "describe this", "stream": True},
        )

        assert resp.status_code == 200
        assert len(validate_calls) == 1

    def test_responses_request_kwargs_override_server_defaults(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hello there"))
        srv._engine = engine
        srv._default_chat_template_kwargs = {
            "enable_thinking": False,
            "server_default_only": "yes",
        }

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Say hello",
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "request_only": 1,
                },
            },
        )

        assert resp.status_code == 200
        assert engine.chat.call_args.kwargs["chat_template_kwargs"] == {
            "enable_thinking": True,
            "server_default_only": "yes",
            "request_only": 1,
        }

    def test_previous_response_id_reuses_prior_context(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("First answer"), _output("Second answer"))
        srv._engine = engine

        first = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "First prompt"},
        )
        first_id = first.json()["id"]

        second = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "previous_response_id": first_id,
                "input": "Follow-up prompt",
            },
        )

        assert second.status_code == 200
        second_messages = engine.chat.call_args_list[1].kwargs["messages"]
        assert second_messages[0]["role"] == "user"
        assert second_messages[0]["content"] == "First prompt"
        assert second_messages[1]["role"] == "assistant"
        assert second_messages[1]["content"] == "First answer"
        assert second_messages[2]["role"] == "user"
        assert second_messages[2]["content"] == "Follow-up prompt"

    def test_previous_response_id_chains_across_multiple_follow_ups(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(
            _output("First answer"),
            _output("Second answer"),
            _output("Third answer"),
        )
        srv._engine = engine

        first = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "First prompt"},
        )
        first_id = first.json()["id"]

        second = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "previous_response_id": first_id,
                "input": "Second prompt",
            },
        )
        second_id = second.json()["id"]

        third = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "previous_response_id": second_id,
                "input": "Third prompt",
            },
        )

        assert third.status_code == 200
        third_messages = engine.chat.call_args_list[2].kwargs["messages"]
        assert third_messages[0]["role"] == "user"
        assert third_messages[0]["content"] == "First prompt"
        assert third_messages[1]["role"] == "assistant"
        assert third_messages[1]["content"] == "First answer"
        assert third_messages[2]["role"] == "user"
        assert third_messages[2]["content"] == "Second prompt"
        assert third_messages[3]["role"] == "assistant"
        assert third_messages[3]["content"] == "Second answer"
        assert third_messages[4]["role"] == "user"
        assert third_messages[4]["content"] == "Third prompt"

    def test_previous_response_id_does_not_carry_prior_instructions(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("First answer"), _output("Second answer"))
        srv._engine = engine

        first = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "instructions": "First system instruction",
                "input": "First prompt",
            },
        )
        first_id = first.json()["id"]

        second = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "instructions": "Second system instruction",
                "previous_response_id": first_id,
                "input": "Follow-up prompt",
            },
        )

        assert second.status_code == 200
        second_messages = engine.chat.call_args_list[1].kwargs["messages"]
        assert second_messages[0]["role"] == "system"
        assert second_messages[0]["content"] == "Second system instruction"
        assert "First system instruction" not in second_messages[0]["content"]
        assert second_messages[1]["role"] == "user"
        assert second_messages[1]["content"] == "First prompt"
        assert second_messages[2]["role"] == "assistant"
        assert second_messages[3]["role"] == "user"

    def test_previous_response_id_preserves_prior_system_message_items(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("First answer"), _output("Second answer"))
        srv._engine = engine

        first = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": [
                    {"type": "message", "role": "system", "content": "Persist me"},
                    {"type": "message", "role": "user", "content": "First prompt"},
                ],
            },
        )
        first_id = first.json()["id"]

        second = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "previous_response_id": first_id,
                "input": "Follow-up prompt",
            },
        )

        assert second.status_code == 200
        second_messages = engine.chat.call_args_list[1].kwargs["messages"]
        assert second_messages[0]["role"] == "system"
        assert second_messages[0]["content"] == "Persist me"
        assert second_messages[1]["role"] == "user"
        assert second_messages[1]["content"] == "First prompt"
        assert second_messages[2]["role"] == "assistant"
        assert second_messages[3]["role"] == "user"

    def test_previous_response_id_missing_returns_404(self, client):
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(_output("unused"))

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "previous_response_id": "resp_missing",
                "input": "Follow-up prompt",
            },
        )

        assert resp.status_code == 404
        assert "resp_missing" in resp.json()["detail"]

    def test_developer_role_is_normalized_to_system(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Ready"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": [
                    {"type": "message", "role": "user", "content": "Hi"},
                    {"type": "message", "role": "developer", "content": "Be terse"},
                ],
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "Be terse"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "Hi"

    def test_system_prompt_canonicalization_strips_billing_header(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Ready"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "instructions": (
                    "Be terse.\n"
                    "x-anthropic-billing-header: account=abc; cch=rotating-hash\n"
                    "Answer directly."
                ),
                "input": "Say hello",
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "Be terse.\nAnswer directly."

    def test_instructions_and_developer_message_are_merged(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Ready"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "instructions": "System instructions",
                "input": [
                    {
                        "type": "message",
                        "role": "developer",
                        "content": "Developer note",
                    },
                    {"type": "message", "role": "user", "content": "Hi"},
                ],
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert len([m for m in messages if m["role"] == "system"]) == 1
        assert messages[0]["role"] == "system"
        assert "System instructions" in messages[0]["content"]
        assert "Developer note" in messages[0]["content"]
        assert messages[1]["role"] == "user"

    def test_function_call_output_input_is_mapped_cleanly(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Done"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": [
                    {"type": "message", "role": "user", "content": "Run it"},
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "shell",
                        "arguments": '{"cmd":"pwd"}',
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": "/tmp/work",
                    },
                ],
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert messages[1]["role"] == "assistant"
        assert "[Calling tool: shell(" in messages[1]["content"]
        assert messages[2]["role"] == "user"
        assert "[Tool Result (call_1)]" in messages[2]["content"]
        assert "/tmp/work" in messages[2]["content"]

    def test_unsupported_tools_and_items_do_not_fail(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Fallback answer"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": [
                    {"type": "message", "role": "user", "content": "Answer directly"},
                    {
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {"type": "search", "query": "ignored"},
                    },
                ],
                "tools": [
                    {"type": "web_search_preview"},
                    {"type": "file_search", "vector_store_ids": ["vs_123"]},
                    {
                        "type": "function",
                        "name": "shell",
                        "parameters": {"type": "object", "properties": {}},
                    },
                ],
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert "not available on this backend" in messages[0]["content"]
        assert messages[1]["role"] == "user"
        assert engine.chat.call_args.kwargs["tools"][0]["type"] == "function"

    @staticmethod
    def _post_content(client, content, *, stream=False, **item):
        return client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": [{"role": "user", "content": content, **item}],
                "stream": stream,
            },
        )

    @staticmethod
    def _engine_call(engine, stream):
        return engine._stream_calls[0] if stream else engine.chat.call_args.kwargs

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("item", [{"type": "message"}, {}])
    @pytest.mark.parametrize(
        "url", ["data:image/png;base64,aGk=", "https://example.com/cat.png"]
    )
    def test_input_image_reaches_the_engine_like_in_chat(
        self, client, monkeypatch, url, item, stream
    ):
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_validate_url_safety", lambda url: None)
        engine = _mock_engine(_output("A cat"))
        engine.is_mllm = True
        engine._stream_outputs = [_stream_output("A cat", finish_reason="stop")]
        srv._engine = engine

        resp = self._post_content(
            client,
            [
                {"type": "input_text", "text": "Before"},
                {"type": "input_image", "image_url": url, "detail": "high"},
                {"type": "input_image", "image_url": url},
                {"type": "input_text", "text": "After"},
            ],
            stream=stream,
            **item,
        )

        assert resp.status_code == 200
        assert self._engine_call(engine, stream)["messages"] == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Before"},
                    {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "After"},
                ],
            }
        ]

    def test_input_image_is_kept_for_previous_response_id(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("A cat"), _output("Black"))
        engine.is_mllm = True
        srv._engine = engine
        url = "data:image/png;base64,aGk="
        first = self._post_content(client, [{"type": "input_image", "image_url": url}])

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "What color?",
                "previous_response_id": first.json()["id"],
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert messages[0]["content"] == [
            {"type": "image_url", "image_url": {"url": url}}
        ]
        assert [m["content"] for m in messages[1:]] == ["A cat", "What color?"]

    @pytest.mark.parametrize("stream", [False, True])
    def test_unsafe_input_image_url_is_rejected(self, client, stream):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("A cat"))
        engine.is_mllm = True
        srv._engine = engine
        url = "http://127.0.0.1/cat.png"

        resp = self._post_content(
            client, [{"type": "input_image", "image_url": url}], stream=stream
        )
        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": url}}],
                    }
                ],
            },
        )

        assert resp.status_code == 400
        assert resp.json() == chat.json()
        assert not engine.chat.called and not engine._stream_calls

    @pytest.mark.parametrize("stream", [False, True])
    def test_input_image_on_a_text_model_is_rejected(self, client, stream):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("A cat"))
        engine.is_mllm = False
        srv._engine = engine

        resp = self._post_content(
            client,
            [{"type": "input_image", "image_url": "data:image/png;base64,aGk="}],
            stream=stream,
        )

        assert resp.status_code == 400
        assert "does not support image input" in resp.json()["detail"]
        assert not engine.chat.called and not engine._stream_calls

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "role, part, detail",
        [
            ("user", {"type": "input_file", "file_data": "aGk="}, "input_file"),
            ("user", {"type": "input_audio", "input_audio": {}}, "input_audio"),
            ("user", {"type": "input_image", "file_id": "file_1"}, "image_url"),
            ("user", {"type": "input_image", "image_url": ""}, "image_url"),
            (
                "developer",
                {"type": "input_image", "image_url": "data:image/png;base64,aGk="},
                "system",
            ),
        ],
    )
    def test_content_the_server_cannot_use_is_rejected(
        self, client, role, part, detail, stream
    ):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hi"))
        srv._engine = engine

        resp = self._post_content(
            client,
            [{"type": "input_text", "text": "Read this"}, part],
            stream=stream,
            role=role,
        )

        assert resp.status_code == 400
        assert detail in resp.json()["detail"]
        assert not engine.chat.called and not engine._stream_calls

    def test_function_call_output_parts(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Done"))
        srv._engine = engine

        def post(output):
            return client.post(
                "/v1/responses",
                json={
                    "model": "test-model",
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": output,
                        }
                    ],
                },
            )

        text = {"type": "input_text", "text": "/tmp/work"}
        image = {"type": "input_image", "image_url": "data:image/png;base64,aGk="}
        assert post([text]).status_code == 200
        assert engine.chat.call_args.kwargs["messages"] == [
            {"role": "user", "content": "[Tool Result (call_1)]: /tmp/work"}
        ]
        rejected = post([text, image])
        assert rejected.status_code == 400
        assert "tool" in rejected.json()["detail"]
        assert post({"path": "/tmp/work"}).status_code == 400

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "tool_choice, tools, instruction",
        [
            ("auto", ["shell", "search"], None),
            ("none", None, None),
            ("required", ["shell", "search"], "at least one of the available tools"),
            ({"type": "function", "name": "search"}, ["search"], "`search`"),
            (
                {"type": "function", "function": {"name": "search"}},
                ["search"],
                "`search`",
            ),
        ],
    )
    def test_tool_choice_is_applied_like_in_chat(
        self, client, tool_choice, tools, instruction, stream
    ):
        import vllm_mlx.server as srv

        call = '<tool_call>{"name":"search","arguments":{}}</tool_call>'
        engine = _mock_engine(_output(call))
        engine.is_mllm = False
        engine._stream_outputs = [_stream_output(call, finish_reason="stop")]
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Find it",
                "stream": stream,
                "tool_choice": tool_choice,
                "tools": [
                    {"type": "function", "name": name} for name in ("shell", "search")
                ],
            },
        )

        assert resp.status_code == 200
        kwargs = self._engine_call(engine, stream)
        sent = kwargs.get("tools")
        assert (sent and [tool["function"]["name"] for tool in sent]) == tools
        *system, user = kwargs["messages"]
        assert user == {"role": "user", "content": "Find it"}
        if instruction:
            assert instruction in system[0]["content"]
        else:
            assert system == []
        assert kwargs.get("enable_thinking") is (
            False if isinstance(tool_choice, dict) else None
        )
        body = _parse_sse_events(resp.text)[-1][1]["response"] if stream else None
        body = body or resp.json()
        assert body["tool_choice"] == tool_choice
        assert [item["type"] for item in body["output"]] == [
            "message" if tool_choice == "none" else "function_call"
        ]

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("tools", [[], [{"type": "function", "name": "shell"}]])
    @pytest.mark.parametrize("choice", [{"name": "missing"}, {}])
    def test_tool_choice_for_an_unknown_function_is_rejected(
        self, client, choice, tools, stream
    ):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hi"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Find it",
                "stream": stream,
                "tool_choice": {"type": "function", **choice},
                "tools": tools,
            },
        )

        assert resp.status_code == 400
        assert "not found in tools" in resp.json()["detail"]
        assert not engine.chat.called and not engine._stream_calls

    def test_function_call_response_item(self, client):
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(
            _output('<tool_call>{"name":"shell","arguments":{"cmd":"pwd"}}</tool_call>')
        )

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Use a tool",
                "tools": [
                    {
                        "type": "function",
                        "name": "shell",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            },
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["output"][0]["type"] == "function_call"
        assert body["output"][0]["name"] == "shell"
        assert body["output_text"] == ""

    def test_muse_glimmer_reasoning_example_is_not_a_function_call(
        self, client, monkeypatch
    ):
        """A call example inside the ``to=self`` channel stays reasoning.

        Non-streaming Responses runs the tool parser first on the raw output,
        so it has to classify the recipient before it drops the channel: a
        call example that opens the reasoning channel is not a call.
        """
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(
            _output(
                " to=self<atem:function_calls>\n"
                '<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n'
                "</atem:invoke>\n"
                "</atem:function_calls> but no call is needed."
                "<|eom|>assistant to=userNo action needed."
            )
        )
        _use_muse_glimmer_parsers(monkeypatch)

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Weather in Paris?",
                "tools": [_weather_tool()],
            },
        )

        assert resp.status_code == 200
        body = resp.json()
        assert [item["type"] for item in body["output"]] == ["reasoning", "message"]
        assert body["output_text"] == "No action needed."

    def test_muse_glimmer_tool_channel_after_reasoning_is_a_function_call(
        self, client, monkeypatch
    ):
        """A genuine tool channel after the reasoning block is still a call."""
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(
            _output(
                " to=selfCheck the weather.<|eom|>assistant to=get_weather"
                "<atem:function_calls>\n"
                '<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n'
                "</atem:invoke>\n"
                "</atem:function_calls>"
            )
        )
        _use_muse_glimmer_parsers(monkeypatch)

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Weather in Paris?",
                "tools": [_weather_tool()],
            },
        )

        assert resp.status_code == 200
        body = resp.json()
        assert [item["type"] for item in body["output"]] == [
            "reasoning",
            "function_call",
        ]
        assert body["output"][1]["name"] == "get_weather"
        assert json.loads(body["output"][1]["arguments"]) == {"city": "Paris"}

    def test_muse_glimmer_streaming_truncated_tool_call_does_not_leak(
        self, client, monkeypatch
    ):
        """A max_tokens cut inside a tool block never falls back to raw text.

        The streamed deltas are suppressed by the reasoning parser, but the
        final Responses parse runs the tool parser on the raw accumulation. It
        must report "" (not None) so the server does not fall back to the raw
        output and send the reasoning/framing to the client.
        """
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("unused"))
        engine.chat = AsyncMock(
            side_effect=AssertionError("stream path should not call chat")
        )
        engine._stream_outputs = [
            _stream_output(" to=self", completion_tokens=1),
            _stream_output("Check the weather.", completion_tokens=2),
            _stream_output("<|eom|>", completion_tokens=3),
            _stream_output("assistant to=get_weather<|message|>", completion_tokens=4),
            _stream_output("<atem:function_calls>", completion_tokens=5),
            _stream_output(
                '<atem:invoke name="get_weather">' '<atem:parameter name="city">Par',
                completion_tokens=6,
                finish_reason="length",
            ),
        ]
        srv._engine = engine
        _use_muse_glimmer_parsers(monkeypatch)

        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Weather in Paris?",
                "stream": True,
                "tools": [_weather_tool()],
            },
        ) as resp:
            body = "".join(resp.iter_text())

        assert resp.status_code == 200
        events = _parse_sse_events(body)
        text_deltas = [
            payload["delta"]
            for event_type, payload in events
            if event_type == "response.output_text.delta"
        ]
        completed = next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )
        assert text_deltas == []
        assert completed["output_text"] == ""

    def test_muse_glimmer_streaming_truncated_reasoning_does_not_leak(
        self, client, monkeypatch
    ):
        """A max_tokens cut while still reasoning leaves the reply empty."""
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [
            _stream_output(" to=self<|message|>", completion_tokens=1),
            _stream_output(
                "Check the weather.", completion_tokens=2, finish_reason="length"
            ),
        ]
        srv._engine = engine
        _use_muse_glimmer_parsers(monkeypatch)
        request = {
            "model": "test-model",
            "input": "Weather in Paris?",
            "stream": True,
            "tools": [_weather_tool()],
        }

        with client.stream("POST", "/v1/responses", json=request) as resp:
            events = _parse_sse_events("".join(resp.iter_text()))

        completed = next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )
        assert completed["output_text"] == ""

    def test_store_false_skips_persistence(self, client):
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(_output("Ephemeral answer"))

        first = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Do not store this",
                "store": False,
            },
        )

        assert first.status_code == 200
        assert first.json()["store"] is False
        assert first.json()["id"] not in srv._responses_store

        second = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "previous_response_id": first.json()["id"],
                "input": "Follow-up prompt",
            },
        )

        assert second.status_code == 404

    def test_responses_store_is_lru_bounded(self, client):
        import vllm_mlx.server as srv

        srv._RESPONSES_STORE_MAX_SIZE = 2
        srv._engine = _mock_engine(
            _output("First answer"),
            _output("Second answer"),
            _output("Third answer"),
        )

        first = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "First prompt"},
        )
        second = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "Second prompt"},
        )
        third = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "Third prompt"},
        )

        assert first.status_code == 200
        assert second.status_code == 200
        assert third.status_code == 200
        assert list(srv._responses_store) == [second.json()["id"], third.json()["id"]]
        assert first.json()["id"] not in srv._responses_store

    @pytest.mark.parametrize("stream", [False, True])
    def test_responses_store_is_bounded_by_size(self, client, monkeypatch, stream):
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_RESPONSES_STORE_MAX_BYTES", 10_000)
        engine = _mock_engine(*[_output("Ok") for _ in range(4)])
        engine._stream_outputs = [_stream_output("Ok", finish_reason="stop")]
        srv._engine = engine

        def post(size, **kwargs):
            url = "data:image/png;base64," + "A" * size
            resp = client.post(
                "/v1/responses",
                json={
                    "model": "test-model",
                    "stream": stream,
                    "input": [
                        {
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": url}],
                        }
                    ],
                    **kwargs,
                },
            )
            if not stream:
                return resp.status_code, resp.json()
            event_type, payload = _parse_sse_events(resp.text)[-1]
            assert event_type == "response.completed"
            return resp.status_code, payload["response"]

        ids = []
        for size in (4_000, 4_000, 4_000, 20_000):
            status, body = post(size)
            assert status == 200
            assert body["status"] == "completed"
            assert body["output_text"] == "Ok"
            ids.append(body["id"])

        # The third evicts the first. The last does not fit, so it evicts nothing.
        assert list(srv._responses_store) == ids[1:3]
        missing = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "And?",
                "stream": stream,
                "previous_response_id": ids[3],
            },
        )
        assert missing.status_code == 404
        assert missing.json()["detail"] == f"Previous response `{ids[3]}` not found"

    @pytest.mark.parametrize("stream", [False, True])
    def test_history_evicted_during_generation_is_still_stored(self, client, stream):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("First"))
        srv._engine = engine
        first = client.post(
            "/v1/responses", json={"model": "test-model", "input": "One"}
        ).json()["id"]

        async def chat(**_kwargs):
            srv._responses_store.clear()
            return _output("Second")

        async def stream_chat(**_kwargs):
            srv._responses_store.clear()
            yield _stream_output("Second", finish_reason="stop")

        engine.chat = chat
        engine.stream_chat = stream_chat
        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Two",
                "stream": stream,
                "previous_response_id": first,
            },
        )

        assert resp.status_code == 200
        if stream:
            assert _parse_sse_events(resp.text)[-1][0] == "response.completed"
        (stored,) = srv._responses_store.values()
        assert [message["content"] for message in stored["messages"]] == [
            "One",
            "First",
            "Two",
            "Second",
        ]

    @pytest.mark.parametrize("stream", [False, True])
    def test_unknown_model_returns_404(self, client, stream):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hi"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={"model": "missing", "input": "Hello", "stream": stream},
        )

        assert resp.status_code == 404
        assert "`missing` does not exist" in resp.json()["detail"]
        assert not engine.chat.called and not engine._stream_calls

    def test_streaming_response_returns_sse_events(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("unused"))
        engine.chat = AsyncMock(
            side_effect=AssertionError("stream path should not call chat")
        )
        engine._stream_outputs = [
            _stream_output("Hello ", completion_tokens=1),
            _stream_output("stream", completion_tokens=2, finish_reason="stop"),
        ]
        srv._engine = engine

        with client.stream(
            "POST",
            "/v1/responses",
            json={"model": "test-model", "input": "Hello", "stream": True},
        ) as resp:
            body = "".join(resp.iter_text())

        assert resp.status_code == 200
        assert "event: response.created" in body
        assert "event: response.output_text.delta" in body
        assert "Hello stream" in body
        assert "event: response.completed" in body
        assert len(engine._stream_calls) == 1
        engine.chat.assert_not_awaited()

    def test_streaming_reasoning_flushes_partial_marker(self, client, monkeypatch):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("unused"))
        engine.chat = AsyncMock(
            side_effect=AssertionError("stream path should not call chat")
        )
        engine._stream_outputs = [
            _stream_output("thinking</thi", completion_tokens=2, finish_reason="stop")
        ]
        srv._engine = engine
        monkeypatch.setattr(srv, "_reasoning_parser_name", "qwen3")
        monkeypatch.setattr(srv, "_reasoning_parser", None)

        with client.stream(
            "POST",
            "/v1/responses",
            json={"model": "test-model", "input": "Think", "stream": True},
        ) as resp:
            body = "".join(resp.iter_text())

        assert resp.status_code == 200
        events = _parse_sse_events(body)
        reasoning = "".join(
            payload["delta"]
            for event_type, payload in events
            if event_type == "response.reasoning_text.delta"
        )
        event_types = [event_type for event_type, _ in events]

        assert reasoning == "thinking</thi"
        assert event_types.index("response.reasoning_text.delta") < event_types.index(
            "response.completed"
        )

    @pytest.mark.parametrize("with_tools", [False, True], ids=["plain", "tools"])
    @pytest.mark.parametrize(
        "parser_name, chunks",
        [
            ("qwen3", ["<think>", "Private thought"]),
            ("deepseek_r1", ["<think>", "Private thought"]),
            ("gemma4", ["<|channel>thought\n", "Private thought"]),
        ],
    )
    def test_streaming_reasoning_cut_by_token_limit_is_not_the_reply(
        self, client, monkeypatch, parser_name, chunks, with_tools
    ):
        """Reasoning that never finished stays out of the output text."""
        import vllm_mlx.server as srv
        from vllm_mlx.reasoning import get_parser

        monkeypatch.setattr(srv, "_reasoning_parser", get_parser(parser_name)())
        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [
            _stream_output(chunks[0], completion_tokens=1),
            _stream_output(chunks[1], completion_tokens=2, finish_reason="length"),
        ]
        srv._engine = engine
        request = {"model": "test-model", "input": "Hello", "stream": True}
        if with_tools:
            request["tools"] = [
                {"type": "function", "name": "f", "parameters": {"type": "object"}}
            ]

        with client.stream("POST", "/v1/responses", json=request) as resp:
            events = _parse_sse_events("".join(resp.iter_text()))

        reasoning = "".join(
            payload["delta"]
            for event_type, payload in events
            if event_type == "response.reasoning_text.delta"
        )
        completed = next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )
        assert "Private thought" in reasoning
        assert completed["output_text"] == ""

    @staticmethod
    def _stream_cut_response(client, monkeypatch, parser_name, chunks, tools=None):
        """Stream ``chunks``, cut by the token limit, and return the response."""
        import vllm_mlx.server as srv
        from vllm_mlx.reasoning import get_parser

        monkeypatch.setattr(srv, "_reasoning_parser", get_parser(parser_name)())
        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [
            _stream_output(chunk, completion_tokens=index)
            for index, chunk in enumerate(chunks[:-1], start=1)
        ] + [
            _stream_output(
                chunks[-1], completion_tokens=len(chunks), finish_reason="length"
            )
        ]
        srv._engine = engine
        request = {"model": "test-model", "input": "Hello", "stream": True}
        if tools:
            request["tools"] = tools
        with client.stream("POST", "/v1/responses", json=request) as resp:
            events = _parse_sse_events("".join(resp.iter_text()))
        return next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )

    def test_streaming_reasoning_opened_by_the_template_is_not_the_reply(
        self, client, monkeypatch
    ):
        """The template can open <think>, so a cut thought has no tag at all."""
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_detect_implicit_thinking", lambda *_args: True)
        completed = self._stream_cut_response(
            client, monkeypatch, "qwen3", ["Private ", "thought"]
        )

        assert completed["output_text"] == ""

    @pytest.mark.parametrize("header", ["final", "final <|constrain|>JSON"])
    def test_streaming_harmony_reply_without_terminator_is_kept(
        self, client, monkeypatch, header
    ):
        completed = self._stream_cut_response(
            client,
            monkeypatch,
            "harmony",
            [
                "<|channel|>analysis<|message|>Private thought<|end|>",
                f'<|start|>assistant<|channel|>{header}<|message|>{{"answer": 4}}',
            ],
        )

        assert completed["output_text"] == '{"answer": 4}'

    @pytest.mark.parametrize("parser_name", ["harmony", "gpt_oss"])
    def test_streaming_harmony_reply_that_shows_a_call_is_text(
        self, client, monkeypatch, parser_name
    ):
        import vllm_mlx.server as srv

        reply = '[{"name":"f","arguments":{"text":"<div>{"}}]'
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "harmony")
        monkeypatch.setattr(srv, "_tool_parser_instance", None)
        completed = self._stream_cut_response(
            client,
            monkeypatch,
            parser_name,
            [
                "<|channel|>analysis<|message|>Private thought<|end|>",
                f"<|start|>assistant<|channel|>final<|message|>{reply}<|return|>",
            ],
            tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}],
        )

        assert completed["output_text"] == reply
        assert "function_call" not in [item["type"] for item in completed["output"]]

    def test_streaming_reply_can_mention_the_reasoning_tag(self, client, monkeypatch):
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_detect_implicit_thinking", lambda *_args: False)
        reply = "Use the <think> tag please"
        completed = self._stream_cut_response(client, monkeypatch, "qwen3", [reply])

        assert completed["output_text"] == reply

    def test_streaming_step3p5_reasoning_opened_by_the_template_is_not_the_reply(
        self, client, monkeypatch
    ):
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_detect_implicit_thinking", lambda *_args: True)
        completed = self._stream_cut_response(
            client, monkeypatch, "step3p5", ["\nPrivate ", "thought"]
        )

        assert completed["output_text"] == ""

    def test_streaming_gemma4_unfinished_tool_call_is_returned_as_text(
        self, client, monkeypatch
    ):
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_detect_implicit_thinking", lambda *_args: False)
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "auto")
        completed = self._stream_cut_response(
            client,
            monkeypatch,
            "gemma4",
            ["<|tool_call>", "call:f{a:"],
            tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}],
        )

        assert "call:f{a:" in completed["output_text"]

    @pytest.mark.parametrize("name", ["Alice", "f"])
    def test_streaming_json_reply_is_not_a_tool_call(self, client, monkeypatch, name):
        """Not even when a value matches a declared tool."""
        import vllm_mlx.server as srv

        reply = '[{"name":"%s","template":"<div>{"}]' % name
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "auto")
        completed = self._stream_cut_response(
            client,
            monkeypatch,
            "qwen3",
            ["<think>Private thought</think>", reply],
            tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}],
        )

        assert completed["output_text"] == reply
        assert [item["type"] for item in completed["output"]] == [
            "reasoning",
            "message",
        ]

    def test_streaming_tool_call_found_after_reasoning_is_returned(
        self, client, monkeypatch
    ):
        """A call found once the reasoning is removed must not be dropped."""
        import vllm_mlx.server as srv

        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "auto")
        completed = self._stream_cut_response(
            client,
            monkeypatch,
            "qwen3",
            [
                "<think>Private thought</think>",
                '[{"name":"f","arguments":{"template":"<div>{"}}]',
            ],
            tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}],
        )

        assert completed["output_text"] == ""
        assert [item["type"] for item in completed["output"]] == [
            "reasoning",
            "function_call",
        ]

    @pytest.mark.parametrize("parser_name", ["qwen3", "deepseek_r1", "gpt_oss"])
    def test_streaming_answer_without_reasoning_tags_is_still_the_reply(
        self, client, monkeypatch, parser_name
    ):
        """A model may answer directly, as in a non-streaming response."""
        import vllm_mlx.server as srv
        from vllm_mlx.reasoning import get_parser

        monkeypatch.setattr(srv, "_reasoning_parser", get_parser(parser_name)())
        monkeypatch.setattr(srv, "_detect_implicit_thinking", lambda *_args: False)
        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [
            _stream_output("The answer ", completion_tokens=1),
            _stream_output("is 4", completion_tokens=2, finish_reason="stop"),
        ]
        srv._engine = engine

        with client.stream(
            "POST",
            "/v1/responses",
            json={"model": "test-model", "input": "2+2?", "stream": True},
        ) as resp:
            events = _parse_sse_events("".join(resp.iter_text()))

        completed = next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )
        assert completed["output_text"] == "The answer is 4"

    def test_streaming_unfinished_tool_markup_keeps_text_without_reasoning(
        self, client, monkeypatch
    ):
        """Text a tool parser withheld is still returned, minus the reasoning."""
        import vllm_mlx.server as srv
        from vllm_mlx.reasoning import get_parser

        monkeypatch.setattr(srv, "_reasoning_parser", get_parser("qwen3")())
        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [
            _stream_output("<think>Private thought</think>", completion_tokens=1),
            _stream_output(
                "[Calling tool: f(", completion_tokens=2, finish_reason="length"
            ),
        ]
        srv._engine = engine

        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Hello",
                "stream": True,
                "tools": [
                    {"type": "function", "name": "f", "parameters": {"type": "object"}}
                ],
            },
        ) as resp:
            events = _parse_sse_events("".join(resp.iter_text()))

        completed = next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )
        assert completed["output_text"] == "[Calling tool: f("

    def test_streaming_response_sequence_metadata_is_monotonic(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("unused"))
        engine.chat = AsyncMock(
            side_effect=AssertionError("stream path should not call chat")
        )
        engine._stream_outputs = [
            _stream_output("Hello ", completion_tokens=1),
            _stream_output("stream", completion_tokens=2, finish_reason="stop"),
        ]
        srv._engine = engine

        with client.stream(
            "POST",
            "/v1/responses",
            json={"model": "test-model", "input": "Hello", "stream": True},
        ) as resp:
            body = "".join(resp.iter_text())

        assert resp.status_code == 200
        events = _parse_sse_events(body)
        assert [event_type for event_type, _ in events[:2]] == [
            "response.created",
            "response.in_progress",
        ]
        sequence_numbers = [payload["sequence_number"] for _, payload in events]
        assert sequence_numbers == sorted(sequence_numbers)
        created_payload = events[0][1]
        completed_payload = next(
            payload
            for event_type, payload in events
            if event_type == "response.completed"
        )
        assert created_payload["response"]["id"] == completed_payload["response"]["id"]
        assert completed_payload["response"]["output_text"] == "Hello stream"

    def test_streaming_response_bracket_tool_call_does_not_leak_text(
        self, client, monkeypatch
    ):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("unused"))
        engine.chat = AsyncMock(
            side_effect=AssertionError("stream path should not call chat")
        )
        engine._stream_outputs = [
            _stream_output('[Calling tool: add({"a": 1, "b": 2})'),
            _stream_output("]", completion_tokens=2, finish_reason="stop"),
        ]
        srv._engine = engine
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "qwen3")
        monkeypatch.setattr(srv, "_tool_parser_instance", None)
        monkeypatch.setattr(srv, "_reasoning_parser", None)

        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Add two numbers",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "add",
                        "description": "Add two numbers",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    }
                ],
            },
        ) as resp:
            body = "".join(resp.iter_text())

        assert resp.status_code == 200
        events = _parse_sse_events(body)
        output_text_deltas = [
            payload["delta"]
            for event_type, payload in events
            if event_type == "response.output_text.delta"
        ]
        function_call_deltas = [
            payload
            for event_type, payload in events
            if event_type == "response.function_call_arguments.delta"
        ]

        assert not any("[Calling tool:" in delta for delta in output_text_deltas)
        assert len(function_call_deltas) == 1
        assert function_call_deltas[0]["delta"] == '{"a": 1, "b": 2}'

    def test_deepseek_v4_reasoning_routes_dsml_through_tool_parser(
        self, client, monkeypatch
    ):
        import vllm_mlx.server as srv

        d = "｜DSML｜"
        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [
            _stream_output("thinking</think>Checking.\n\n"),
            _stream_output("<"),
            _stream_output(d),
            _stream_output("tool_calls>\n"),
            _stream_output(f'<{d}invoke name="get_weather">\n'),
            _stream_output(
                f'<{d}parameter name="city" string="true">Prague' f"</{d}parameter>\n"
            ),
            _stream_output(f"</{d}invoke>\n"),
            _stream_output(f"</{d}tool_calls>", finish_reason="stop"),
        ]
        srv._engine = engine
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "deepseek_v4")
        monkeypatch.setattr(srv, "_tool_parser_instance", None)
        monkeypatch.setattr(srv, "_reasoning_parser_name", "deepseek_v4")
        monkeypatch.setattr(srv, "_reasoning_parser", None)

        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Check the weather",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    }
                ],
            },
        ) as resp:
            body = "".join(resp.iter_text())

        events = _parse_sse_events(body)
        text_deltas = [
            payload["delta"]
            for event_type, payload in events
            if event_type == "response.output_text.delta"
        ]
        function_items = [
            payload["item"]
            for event_type, payload in events
            if event_type == "response.output_item.added"
            and payload["item"]["type"] == "function_call"
        ]
        completed = next(
            payload["response"]
            for event_type, payload in events
            if event_type == "response.completed"
        )

        assert resp.status_code == 200
        assert "".join(text_deltas).strip() == "Checking."
        assert d not in "".join(text_deltas)
        assert d not in completed["output_text"]
        assert len(function_items) == 1
        assert function_items[0]["name"] == "get_weather"

    def test_streaming_response_without_tools_keeps_llama_shaped_json(
        self, client, monkeypatch
    ):
        """Configured parsing must not suppress JSON when no tools are declared."""
        import vllm_mlx.server as srv

        text = '{"name":"Alice","parameters":{"age":42}}'
        engine = _mock_engine(_output("unused"))
        engine._stream_outputs = [_stream_output(text, finish_reason="stop")]
        srv._engine = engine
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "llama")
        monkeypatch.setattr(srv, "_tool_parser_instance", None)
        monkeypatch.setattr(srv, "_reasoning_parser", None)

        with client.stream(
            "POST",
            "/v1/responses",
            json={"model": "test-model", "input": "Describe Alice", "stream": True},
        ) as resp:
            body = "".join(resp.iter_text())

        events = _parse_sse_events(body)
        text_deltas = [
            payload["delta"]
            for event_type, payload in events
            if event_type == "response.output_text.delta"
        ]

        assert resp.status_code == 200
        assert text_deltas == [text]
        assert not any(
            event_type.startswith("response.function_call") for event_type, _ in events
        )

    def test_json_object_response_format_is_rejected(self, client):
        import vllm_mlx.server as srv

        srv._engine = _mock_engine(_output("Hello"))

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Hello",
                "text": {"format": {"type": "json_object"}},
            },
        )

        assert resp.status_code == 400
        assert "json_object" in resp.json()["detail"]

    def test_reasoning_configuration_is_ignored(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hello"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Hello",
                "reasoning": {"effort": "xhigh"},
            },
        )

        assert resp.status_code == 200
        assert engine.chat.await_count == 1

    def test_reasoning_input_item_is_accepted(self, client):
        import vllm_mlx.server as srv

        engine = _mock_engine(_output("Hello"))
        srv._engine = engine

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": [
                    {"type": "message", "role": "user", "content": "Hello"},
                    {
                        "type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": "x"}],
                    },
                ],
            },
        )

        assert resp.status_code == 200
        messages = engine.chat.call_args.kwargs["messages"]
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "x"

    def test_length_finish_reason_marks_response_incomplete(self, client):
        import vllm_mlx.server as srv

        output = _output("Cut off", completion_tokens=5)
        output.finish_reason = "length"
        srv._engine = _mock_engine(output)

        resp = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "Hello", "max_output_tokens": 5},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "incomplete"
        assert body["incomplete_details"] == {"reason": "max_output_tokens"}
