# SPDX-License-Identifier: Apache-2.0
"""End-to-end streaming coverage for text arriving alongside tool calls.

The unit tests next door only exercise ``_parse_streaming_tool_content``. That
helper backs the two Anthropic call sites; the Responses path and the OpenAI
path each carry their own copy of the same decision, so all three have to be
driven for real or two of them can regress while the suite stays green.

Each test drives the actual streaming generator with a parser that returns
content and tool calls in one delta — the shape a buffering parser produces
when a whole tool-call block arrives at once.
"""

import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import vllm_mlx.server as srv

# The streaming paths only consult the parser when the delta looks like it
# could contain tool markup, so the fake output has to trip that gate.
MARKER = "<tool_call>"
TEXT = "Checking the weather."
CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Prague"}'},
}

# What the model actually emitted by the time a buffering parser hands back
# `TEXT` alongside the completed call: the prose is in the accumulated deltas,
# ahead of the markup. Feeding only the marker would ask the streaming path to
# emit text that appears nowhere in the model output.
BUFFERED_OUTPUT = TEXT + MARKER


class _BothInOneDelta:
    """Emits the buffered text together with the completed calls, once."""

    def __init__(self):
        self.done = False

    def reset(self):
        self.done = False

    def extract_tool_calls_streaming(self, *args, **kwargs):
        if self.done:
            return None
        self.done = True
        return {"content": TEXT, "tool_calls": [CALL]}


def _stream_output(new_text, finish_reason=None):
    return SimpleNamespace(
        new_text=new_text,
        text=new_text,
        prompt_tokens=7,
        completion_tokens=1,
        finish_reason=finish_reason,
        finished=finish_reason is not None,
    )


def _engine(*outputs):
    engine = MagicMock()
    engine.model_name = "test-model"
    engine.preserve_native_tool_format = False

    async def _stream_chat(**kwargs):
        for output in outputs:
            yield output

    engine.stream_chat = _stream_chat
    return engine


def _tool_call_object():
    """Shape the terminal re-parse hands back, as a real parser would."""
    return SimpleNamespace(
        id=CALL["id"],
        type="function",
        function=SimpleNamespace(
            name=CALL["function"]["name"], arguments=CALL["function"]["arguments"]
        ),
    )


@pytest.fixture()
def both_in_one_delta(monkeypatch):
    parser = _BothInOneDelta()
    monkeypatch.setattr(
        srv, "_get_streaming_tool_parser", lambda *a, **k: parser, raising=False
    )
    monkeypatch.setattr(srv, "_reasoning_parser", None, raising=False)
    # The Anthropic and Responses paths do not emit tool calls from the
    # streaming deltas; they re-parse the accumulated text once at the end.
    # A real parser answers both, so the stub has to as well or those paths
    # look like they emit no calls at all.
    monkeypatch.setattr(
        srv,
        "_parse_tool_calls_with_parser",
        lambda text, *a, **k: (TEXT, [_tool_call_object()]),
        raising=False,
    )
    return parser


def _engine_for_deltas(deltas):
    """Engine whose stream_chat yields real GenerationOutputs for ``deltas``."""
    from vllm_mlx.engine.base import GenerationOutput

    async def stream_chat(**kwargs):
        text = ""
        for delta in deltas:
            text += delta
            yield GenerationOutput(
                text=text,
                new_text=delta,
                finished=False,
                finish_reason=None,
                prompt_tokens=7,
                completion_tokens=1,
            )
        yield GenerationOutput(
            text=text, prompt_tokens=7, completion_tokens=len(deltas)
        )

    return SimpleNamespace(
        model_name="test-model",
        preserve_native_tool_format=False,
        stream_chat=stream_chat,
    )


async def _collect(generator):
    return [chunk async for chunk in generator]


def _data_payloads(chunks):
    out = []
    for raw in chunks:
        for line in raw.splitlines():
            if line.startswith("data: "):
                body = line.removeprefix("data: ").strip()
                if body and body != "[DONE]":
                    out.append(json.loads(body))
    return out


class TestOpenAIStream:
    @pytest.mark.anyio
    async def test_text_precedes_the_call_and_each_appears_once(
        self, both_in_one_delta
    ):
        from vllm_mlx.api.models import ChatCompletionRequest

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
            tools=[
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {}},
                }
            ],
        )
        engine = _engine(_stream_output(BUFFERED_OUTPUT), _stream_output("", "stop"))

        chunks = await _collect(
            srv.stream_chat_completion(engine, request.messages, request)
        )
        payloads = _data_payloads(chunks)

        texts = [
            d["choices"][0]["delta"]["content"]
            for d in payloads
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content")
        ]
        calls = [
            tc
            for d in payloads
            if d.get("choices")
            for tc in (d["choices"][0].get("delta", {}).get("tool_calls") or [])
        ]

        assert texts == [TEXT], f"text emitted {len(texts)} times: {texts}"
        assert len(calls) == 1, f"tool call emitted {len(calls)} times"

        first_text = next(
            i
            for i, d in enumerate(payloads)
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content")
        )
        first_call = next(
            i
            for i, d in enumerate(payloads)
            if d.get("choices") and d["choices"][0].get("delta", {}).get("tool_calls")
        )
        assert first_text < first_call, "text must be emitted before the tool call"

        assert any(
            d.get("choices") and d["choices"][0].get("finish_reason") for d in payloads
        ), "stream ended without a finish_reason"
        assert any("[DONE]" in raw for raw in chunks), "stream ended without [DONE]"

    @pytest.mark.anyio
    async def test_reasoning_parser_active_does_not_lose_the_text(
        self, both_in_one_delta, monkeypatch
    ):
        """The reasoning path reaches the same tool branch by another route."""
        from vllm_mlx.api.models import ChatCompletionRequest

        class _Reasoning:
            def extract_reasoning_streaming(self, previous, current, delta):
                return SimpleNamespace(reasoning=None, content=delta)

            def reset(self):
                pass

            def reset_state(self, *args, **kwargs):
                pass

        monkeypatch.setattr(srv, "_reasoning_parser", _Reasoning(), raising=False)

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
        )
        engine = _engine(_stream_output(BUFFERED_OUTPUT), _stream_output("", "stop"))

        payloads = _data_payloads(
            await _collect(
                srv.stream_chat_completion(engine, request.messages, request)
            )
        )
        texts = [
            d["choices"][0]["delta"]["content"]
            for d in payloads
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content")
        ]
        assert TEXT in "".join(texts)
        calls = [
            tc
            for d in payloads
            if d.get("choices")
            for tc in (d["choices"][0].get("delta", {}).get("tool_calls") or [])
        ]
        assert len(calls) == 1, f"tool call emitted {len(calls)} times"
        assert any(
            d.get("choices") and d["choices"][0].get("finish_reason") for d in payloads
        ), "stream ended without a finish_reason"


class TestAnthropicStream:
    @pytest.mark.anyio
    async def test_text_block_is_emitted_before_the_call(self, both_in_one_delta):
        from vllm_mlx.api.models import ChatCompletionRequest

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
        )
        engine = _engine(_stream_output(BUFFERED_OUTPUT), _stream_output("", "stop"))
        prepared = SimpleNamespace(
            messages=request.messages, tools=None, chat_kwargs={}
        )
        anthropic_request = SimpleNamespace(
            model="test-model", max_tokens=64, stream=True
        )

        chunks = await _collect(
            srv._stream_anthropic_messages(engine, request, anthropic_request, prepared)
        )
        body = "".join(chunks)

        assert TEXT in body, "assistant text never reached the Anthropic stream"
        assert body.count(TEXT) == 1, "text emitted more than once"
        assert body.count(CALL["function"]["name"]) == 1, "tool call not emitted once"
        assert body.index(TEXT) < body.index(
            CALL["function"]["name"]
        ), "text must precede the tool call"
        assert "message_stop" in body, "stream ended without message_stop"


class TestResponsesStream:
    @pytest.mark.anyio
    async def test_text_survives_the_responses_path(
        self, both_in_one_delta, monkeypatch
    ):
        from vllm_mlx.api.models import ChatCompletionRequest

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
        )
        engine = _engine(_stream_output(BUFFERED_OUTPUT), _stream_output("", "stop"))
        monkeypatch.setattr(
            srv,
            "_prepare_streaming_responses_request",
            lambda req: (engine, request, request.messages, {}),
            raising=False,
        )

        from vllm_mlx.api.responses_models import ResponsesRequest

        responses_request = ResponsesRequest(
            model="test-model", input="weather?", stream=True
        )
        chunks = await _collect(srv._stream_responses_request(responses_request))
        body = "".join(chunks)

        assert TEXT in body, "assistant text never reached the Responses stream"

        # The Responses protocol repeats the final text in its done/completed
        # events by design, so count the incremental deltas rather than the
        # whole body.
        deltas = [
            payload["delta"]
            for payload in _data_payloads(chunks)
            if payload.get("type") == "response.output_text.delta"
        ]
        assert deltas == [TEXT], f"text streamed as {deltas!r}"

        # Like the text, the call is repeated across added/done/completed by
        # design, so count the item-added events rather than substring hits.
        payloads = _data_payloads(chunks)
        added = [
            d
            for d in payloads
            if d.get("type") == "response.output_item.added"
            and (d.get("item") or {}).get("type") == "function_call"
        ]
        assert len(added) == 1, f"tool call announced {len(added)} times"
        assert body.index(TEXT) < body.index(
            CALL["function"]["name"]
        ), "text must precede the tool call"
        assert "response.completed" in body, "stream ended without response.completed"

    @pytest.mark.anyio
    async def test_reasoning_content_is_routed_through_the_tool_parser(
        self, both_in_one_delta, monkeypatch
    ):
        """The reasoning branch used to emit and `continue`, skipping the parser.

        Tool markup then left the reasoning parser as ordinary text and went
        out as visible output with no tool calls parsed at all — a worse
        failure than the one this PR started from, and invisible to every test
        that runs without a reasoning parser.
        """
        from vllm_mlx.api.models import ChatCompletionRequest
        from vllm_mlx.api.responses_models import ResponsesRequest

        class _Reasoning:
            def extract_reasoning_streaming(self, previous, current, delta):
                return SimpleNamespace(reasoning=None, content=delta)

            def reset_state(self, *args, **kwargs):
                pass

        monkeypatch.setattr(
            srv, "_build_reasoning_parser", lambda *a, **k: _Reasoning(), raising=False
        )
        monkeypatch.setattr(srv, "_thinking_disabled", lambda *a, **k: False)

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
        )
        engine = _engine(_stream_output(BUFFERED_OUTPUT), _stream_output("", "stop"))
        monkeypatch.setattr(
            srv,
            "_prepare_streaming_responses_request",
            lambda req: (engine, request, request.messages, {}),
            raising=False,
        )

        chunks = await _collect(
            srv._stream_responses_request(
                ResponsesRequest(model="test-model", input="weather?", stream=True)
            )
        )
        payloads = _data_payloads(chunks)
        deltas = [
            d["delta"]
            for d in payloads
            if d.get("type") == "response.output_text.delta"
        ]

        assert MARKER not in "".join(
            deltas
        ), "raw tool markup leaked to the client as output text"
        assert deltas == [TEXT], f"text streamed as {deltas!r}"

        added = [
            d
            for d in payloads
            if d.get("type") == "response.output_item.added"
            and (d.get("item") or {}).get("type") == "function_call"
        ]
        assert len(added) == 1, f"tool call announced {len(added)} times"
        assert "response.completed" in "".join(chunks)


class TestAutoXmlParameters:
    PREFIX = (
        "<tool_call><function=search>"
        "<parameter=zip>10001</parameter>"
        "<parameter=exponent>1e5</parameter>"
        '<parameter=options>{"limit": Infinity}</parameter>'
    )
    END_TAGS = "</function></tool_call>"
    EXPECTED = {"zip": "10001", "exponent": "1e5", "options": '{"limit": Infinity}'}

    @pytest.fixture
    def request_with_tools(self):
        from vllm_mlx.api.models import ChatCompletionRequest

        return ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "search"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "zip": {"type": "string"},
                                "exponent": {"type": "string"},
                                "options": {"type": "object"},
                            },
                        },
                    },
                }
            ],
        )

    @pytest.mark.parametrize("parser_name", [None, "auto", "mistral"])
    def test_non_streaming_request_schema(
        self, monkeypatch, request_with_tools, parser_name
    ):
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", parser_name is not None)
        monkeypatch.setattr(srv, "_tool_call_parser", parser_name)
        monkeypatch.setattr(srv, "_tool_parser_instance", None)

        _, calls = srv._parse_tool_calls_with_parser(
            self.PREFIX + self.END_TAGS, request_with_tools, _engine()
        )

        assert len(calls) == 1
        assert calls[0].function.name == "search"
        assert json.loads(calls[0].function.arguments) == self.EXPECTED

    @pytest.mark.parametrize("parser_name", [None, "auto"])
    @pytest.mark.parametrize(
        "closing_chunks",
        [
            pytest.param([END_TAGS], id="complete"),
            pytest.param(
                ["</fun", "ction></tool_", "call>"], id="end-of-stream-fallback"
            ),
        ],
    )
    @pytest.mark.anyio
    async def test_streaming_request_schema(
        self, monkeypatch, request_with_tools, parser_name, closing_chunks
    ):
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", parser_name is not None)
        monkeypatch.setattr(srv, "_tool_call_parser", parser_name)
        monkeypatch.setattr(srv, "_reasoning_parser", None)
        monkeypatch.setattr(srv, "_reasoning_parser_name", None)
        request_with_tools.stream = True
        engine = _engine(
            *[_stream_output(chunk) for chunk in [self.PREFIX, *closing_chunks]],
            _stream_output("", "stop"),
        )

        payloads = _data_payloads(
            await _collect(
                srv.stream_chat_completion(
                    engine, request_with_tools.messages, request_with_tools
                )
            )
        )
        calls = [
            call["function"]
            for payload in payloads
            for choice in payload.get("choices", [])
            for call in choice["delta"].get("tool_calls") or []
        ]
        assert [call["name"] for call in calls if call.get("name")] == ["search"]
        assert (
            json.loads("".join(call.get("arguments") or "" for call in calls))
            == self.EXPECTED
        )


class TestRealPoolsideParserParity:
    """Streaming must answer the same assistant text as non-streaming.

    The canned parser above cannot settle this: it is asked for one delta and
    returns whatever the fixture says. The real PoolsideV1ToolParser buffers
    prose and, when the whole block lands at once, hands back the text from
    *both* sides of the call concatenated. Non-streaming keeps only the prefix
    (``cleaned_text[:cleaned_text.find("<tool_call>")]``), so streaming that
    forwarded the parser's content verbatim would answer "BeforeAfter" where
    non-streaming answers "Before".
    """

    OUTPUT = (
        "Before"
        "<tool_call>write_file"
        "<arg_key>path</arg_key><arg_value>/tmp/a.py</arg_value>"
        "</tool_call>"
        "After"
    )
    REQUEST_TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            },
        }
    ]

    def _parser(self):
        from vllm_mlx.tool_parsers import ToolParserManager

        return ToolParserManager.get_tool_parser("poolside_v1")()

    def test_non_streaming_keeps_only_the_prefix(self):
        """Pin the contract streaming has to match, straight from the parser."""
        result = self._parser().extract_tool_calls(
            self.OUTPUT, {"tools": self.REQUEST_TOOLS}
        )
        assert result.tools_called is True
        assert result.content == "Before"
        assert result.tool_calls[0]["name"] == "write_file"

    @pytest.mark.parametrize(
        "deltas",
        [
            pytest.param(None, id="single-delta"),
            pytest.param(
                [
                    "Before"
                    "<tool_call>write_file"
                    "<arg_key>path</arg_key><arg_value>/tmp/a.py</arg_value>"
                    "</tool_call>",
                    "After",
                ],
                id="text-after-call-in-a-later-delta",
            ),
            pytest.param(
                [
                    "Before",
                    "<tool_call>write_file"
                    "<arg_key>path</arg_key><arg_value>/tmp/a.py</arg_value>"
                    "</tool_call>",
                    "After",
                ],
                id="prefix-call-and-suffix-each-in-their-own-delta",
            ),
        ],
    )
    @pytest.mark.anyio
    async def test_streamed_text_matches_non_streaming(self, monkeypatch, deltas):
        from vllm_mlx.api.models import ChatCompletionRequest

        parser = self._parser()
        monkeypatch.setattr(
            srv, "_get_streaming_tool_parser", lambda *a, **k: parser, raising=False
        )
        monkeypatch.setattr(srv, "_reasoning_parser", None, raising=False)

        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "write it"}],
            stream=True,
            tools=self.REQUEST_TOOLS,
        )
        chunks_in = deltas if deltas is not None else [self.OUTPUT]
        engine = _engine(
            *[_stream_output(c) for c in chunks_in], _stream_output("", "stop")
        )

        payloads = _data_payloads(
            await _collect(
                srv.stream_chat_completion(engine, request.messages, request)
            )
        )
        texts = [
            d["choices"][0]["delta"]["content"]
            for d in payloads
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content")
        ]

        expected = self._parser().extract_tool_calls(
            self.OUTPUT, {"tools": self.REQUEST_TOOLS}
        )
        assert (
            "".join(texts) == expected.content
        ), f"streamed {texts!r}, non-streaming returned {expected.content!r}"
        assert "After" not in "".join(texts), "text following the call must be dropped"

    def _configure_parsers(self, monkeypatch, reasoning):
        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "poolside_v1")
        monkeypatch.setattr(srv, "_tool_parser_instance", self._parser())
        monkeypatch.setattr(srv, "_reasoning_parser", None)
        monkeypatch.setattr(
            srv, "_reasoning_parser_name", "poolside_v1" if reasoning else None
        )

    @pytest.mark.parametrize("reasoning", [False, True])
    @pytest.mark.parametrize("separator", [" ", "\n\n", "\n    "])
    @pytest.mark.anyio
    async def test_openai_preserves_whitespace_between_text_deltas(
        self, monkeypatch, reasoning, separator
    ):
        from vllm_mlx.api.models import ChatCompletionRequest

        self._configure_parsers(monkeypatch, reasoning)
        call = self.OUTPUT.removeprefix("Before").removesuffix("After")
        prefix = "<think>Plan</think>" if reasoning else ""
        engine = _engine_for_deltas([prefix + "Hello", separator + "world" + call])
        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "write it"}],
            stream=True,
            tools=self.REQUEST_TOOLS,
        )

        chunks = await _collect(
            srv.stream_chat_completion(engine, request.messages, request)
        )
        payloads = _data_payloads(chunks)
        deltas = [p["choices"][0]["delta"] for p in payloads if p.get("choices")]
        assert (
            "".join(d.get("content") or "" for d in deltas)
            == "Hello" + separator + "world"
        )
        calls = [call for d in deltas for call in (d.get("tool_calls") or [])]
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "write_file"
        assert json.loads(calls[0]["function"]["arguments"]) == {"path": "/tmp/a.py"}
        assert any(
            p["choices"][0].get("finish_reason") == "tool_calls"
            for p in payloads
            if p.get("choices")
        )
        assert any("[DONE]" in chunk for chunk in chunks)
        if reasoning:
            assert "".join(d.get("reasoning_content") or "" for d in deltas) == "Plan"

    @pytest.mark.parametrize("reasoning", [False, True])
    @pytest.mark.parametrize("chunking", ["whole", "suffix-separate", "all-separate"])
    @pytest.mark.anyio
    async def test_responses_keeps_only_text_before_the_tool_call(
        self, monkeypatch, reasoning, chunking
    ):
        from vllm_mlx.api.models import ChatCompletionRequest
        from vllm_mlx.api.responses_models import ResponsesRequest

        self._configure_parsers(monkeypatch, reasoning)
        call = self.OUTPUT.removeprefix("Before").removesuffix("After")
        chunks_in = {
            "whole": [self.OUTPUT],
            "suffix-separate": ["Before" + call, "After"],
            "all-separate": ["Before", call, "After"],
        }[chunking]
        if reasoning:
            chunks_in[0] = "<think>Plan</think>" + chunks_in[0]
        engine = _engine_for_deltas(chunks_in)
        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "write it"}],
            stream=True,
            tools=self.REQUEST_TOOLS,
        )
        monkeypatch.setattr(
            srv,
            "_prepare_streaming_responses_request",
            lambda req: (engine, request, request.messages, {}),
        )

        payloads = _data_payloads(
            await _collect(
                srv._stream_responses_request(
                    ResponsesRequest(
                        model="test-model", input="write it", stream=True, store=False
                    )
                )
            )
        )
        text_events = [p for p in payloads if p["type"] == "response.output_text.delta"]
        assert "".join(p["delta"] for p in text_events) == "Before"
        calls = [
            p
            for p in payloads
            if p["type"] == "response.output_item.added"
            and p["item"]["type"] == "function_call"
        ]
        assert len(calls) == 1
        assert text_events[-1]["sequence_number"] < calls[0]["sequence_number"]
        completed = next(
            p["response"] for p in payloads if p["type"] == "response.completed"
        )
        assert completed["status"] == "completed"
        messages = [item for item in completed["output"] if item["type"] == "message"]
        assert [part["text"] for item in messages for part in item["content"]] == [
            "Before"
        ]
        final_calls = [
            item for item in completed["output"] if item["type"] == "function_call"
        ]
        assert len(final_calls) == 1
        assert final_calls[0]["name"] == "write_file"
        assert json.loads(final_calls[0]["arguments"]) == {"path": "/tmp/a.py"}
        if reasoning:
            assert (
                "".join(
                    p["delta"]
                    for p in payloads
                    if p["type"] == "response.reasoning_text.delta"
                )
                == "Plan"
            )


class TestRealMuseGlimmerParsers:
    """Muse Glimmer's ATEM framing must never reach streamed content.

    The tool-call marker is plain text spread over several tokens, so it arrives
    split; the channel header ahead of it is split too.
    """

    ANSWER = [
        " to=self",
        "<|message|>",
        "Greet",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=user",
        "<|message|>",
        "Hel",
        "lo",
    ]
    CALL = [
        " to=self",
        "<|message|>",
        "Look it up.",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to=get",
        "_weather",
        "<|message|>",
        "<atem:",
        "function",
        '_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">',
        "Paris</atem:parameter>\n</atem:invoke>\n</atem:",
        "function_calls>",
    ]
    REQUEST_TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    def _configure_muse_glimmer(self, monkeypatch):
        from vllm_mlx.reasoning import get_parser
        from vllm_mlx.tool_parsers import ToolParserManager

        monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
        monkeypatch.setattr(srv, "_tool_call_parser", "muse_glimmer")
        monkeypatch.setattr(
            srv,
            "_tool_parser_instance",
            ToolParserManager.get_tool_parser("muse_glimmer")(),
        )
        monkeypatch.setattr(srv, "_reasoning_parser", get_parser("muse_glimmer")())
        monkeypatch.setattr(srv, "_reasoning_parser_name", "muse_glimmer")

    def _request(self):
        from vllm_mlx.api.models import ChatCompletionRequest

        return ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
            tools=self.REQUEST_TOOLS,
        )

    async def _stream(self, monkeypatch, deltas):
        self._configure_muse_glimmer(monkeypatch)
        engine = _engine_for_deltas(deltas)
        request = self._request()
        payloads = _data_payloads(
            await _collect(
                srv.stream_chat_completion(engine, request.messages, request)
            )
        )
        return [p["choices"][0]["delta"] for p in payloads if p.get("choices")]

    async def _stream_channels(self, monkeypatch, endpoint, deltas):
        if endpoint == "chat":
            payloads = await self._stream(monkeypatch, deltas)
            return (
                "".join(p.get("reasoning_content") or "" for p in payloads),
                "".join(p.get("content") or "" for p in payloads),
                [call for p in payloads for call in p.get("tool_calls") or []],
            )

        self._configure_muse_glimmer(monkeypatch)
        engine = _engine_for_deltas(deltas)
        request = self._request()
        if endpoint == "anthropic":
            prepared = SimpleNamespace(
                messages=request.messages, tools=None, chat_kwargs={}
            )
            anthropic = SimpleNamespace(model="test-model", max_tokens=64, stream=True)
            payloads = _data_payloads(
                await _collect(
                    srv._stream_anthropic_messages(engine, request, anthropic, prepared)
                )
            )
            return (
                "".join(
                    p["delta"]["thinking"]
                    for p in payloads
                    if p.get("delta", {}).get("type") == "thinking_delta"
                ),
                "".join(
                    p["delta"]["text"]
                    for p in payloads
                    if p.get("delta", {}).get("type") == "text_delta"
                ),
                [
                    p
                    for p in payloads
                    if p.get("content_block", {}).get("type") == "tool_use"
                ],
            )

        from vllm_mlx.api.responses_models import ResponsesRequest

        monkeypatch.setattr(
            srv,
            "_prepare_streaming_responses_request",
            lambda req: (engine, request, request.messages, {}),
        )
        payloads = _data_payloads(
            await _collect(
                srv._stream_responses_request(
                    ResponsesRequest(
                        model="test-model", input="weather?", stream=True, store=False
                    )
                )
            )
        )
        return (
            "".join(
                p["delta"]
                for p in payloads
                if p["type"] == "response.reasoning_text.delta"
            ),
            "".join(
                p["delta"]
                for p in payloads
                if p["type"] == "response.output_text.delta"
            ),
            [p for p in payloads if p.get("item", {}).get("type") == "function_call"],
        )

    @pytest.mark.parametrize("endpoint", ["chat", "responses", "anthropic"])
    @pytest.mark.anyio
    async def test_reasoning_channel_with_leading_space(self, monkeypatch, endpoint):
        reasoning, content, calls = await self._stream_channels(
            monkeypatch,
            endpoint,
            [
                "to=self<|message|>",
                " Check the weather.",
                "<|eom|>",
                "assistant to=user<|message|>Hello",
            ],
        )
        assert reasoning.strip() == "Check the weather."
        assert content == "Hello"
        assert calls == []

    @pytest.mark.parametrize("endpoint", ["chat", "responses", "anthropic"])
    @pytest.mark.parametrize("example", ["Example: ", "Example "])
    @pytest.mark.anyio
    async def test_user_channel_call_example_is_text(
        self, monkeypatch, endpoint, example
    ):
        block = '<atem:function_calls><atem:invoke name="get_weather"></atem:invoke></atem:function_calls>'
        reasoning, content, calls = await self._stream_channels(
            monkeypatch,
            endpoint,
            [
                "to=self<|message|>Plan.<|eom|>",
                "assistant to=user<|message|>",
                example + block,
            ],
        )
        assert calls == []
        assert reasoning == "Plan."
        assert content == example + block

    @pytest.mark.parametrize("size", [1, 3, 100])
    @pytest.mark.parametrize("endpoint", ["chat", "responses", "anthropic"])
    @pytest.mark.parametrize(
        "output, expected",
        [
            (
                " to=self<|message|>Example\nCALL<|eom|><|start|>assistant"
                " to=user<|message|>No call needed.",
                "No call needed.",
            ),
            (
                " to=self<|message|>Look it up.<|eom|><|start|>assistant"
                " to=get_weather<|message|>",
                "",
            ),
            (
                " to=self<|message|>Look it up.<|eom|><|start|>assistant"
                " to=user_lookup<|message|>",
                "",
            ),
            (
                " to=self<|message|>Look it up.<|eom|><|start|>assistant"
                " to=userLookup<|message|>",
                "",
            ),
        ],
        ids=[
            "example-in-a-thought",
            "cut-after-the-tool-header",
            "cut-after-a-user-tool",
            "cut-after-a-camel-case-tool",
        ],
    )
    @pytest.mark.anyio
    async def test_only_the_reply_is_visible(
        self, monkeypatch, endpoint, size, output, expected
    ):
        call = (
            '<atem:function_calls><atem:invoke name="get_weather">'
            '<atem:parameter name="city">Paris</atem:parameter>'
            "</atem:invoke></atem:function_calls>"
        )
        tokens = re.findall(
            r"<\|\w+\|>|\s*\w+|\s*[^\w\s]", output.replace("CALL", call)
        )
        chunks = ["".join(tokens[i : i + size]) for i in range(0, len(tokens), size)]
        _, content, calls = await self._stream_channels(monkeypatch, endpoint, chunks)

        assert (content, calls) == (expected, [])

    @pytest.mark.parametrize("cleaned", [False, True])
    @pytest.mark.parametrize("before", ["Example: ", "Example ", "Example", "- "])
    def test_complete_user_channel_call_example_is_text(
        self, monkeypatch, before, cleaned
    ):
        from vllm_mlx.api.utils import clean_output_text

        self._configure_muse_glimmer(monkeypatch)
        reply = (
            before
            + '<atem:function_calls><atem:invoke name="get_weather"></atem:invoke></atem:function_calls>'
        )
        output = "to=user<|message|>" + reply
        if cleaned:
            # Engines return a complete output without its special tokens.
            output = clean_output_text(output)
        reasoning, content, calls = srv._extract_reasoning_and_tool_calls(
            output, self._request()
        )
        assert reasoning is None
        assert not calls
        assert content == reply

    @pytest.mark.parametrize("cleaned", [False, True])
    @pytest.mark.parametrize("space", ["", "\n"])
    @pytest.mark.parametrize("separator", [" ", "\n "])
    @pytest.mark.parametrize("name", ["userLookup", "user_lookup", "selfCheck"])
    def test_complete_call_to_a_tool_named_like_a_channel(
        self, monkeypatch, name, separator, space, cleaned
    ):
        from vllm_mlx.api.models import ChatCompletionRequest
        from vllm_mlx.api.utils import clean_output_text

        self._configure_muse_glimmer(monkeypatch)
        output = (
            f"to={name}<|message|>{space}<atem:function_calls>"
            f'<atem:invoke{separator}name="{name}"></atem:invoke>'
            "</atem:function_calls>"
        )
        if cleaned:
            output = clean_output_text(output)
        request = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "look"}],
            tools=[{"type": "function", "function": {"name": name}}],
        )

        reasoning, content, calls = srv._extract_reasoning_and_tool_calls(
            output, request
        )

        assert not reasoning
        assert not content
        assert [call.function.name for call in calls] == [name]

    @pytest.mark.parametrize("reply", [".gitignore", "-1", "main.c", "Lookup"])
    def test_complete_one_word_reply_is_kept(self, monkeypatch, reply):
        from vllm_mlx.api.utils import clean_output_text

        self._configure_muse_glimmer(monkeypatch)
        output = clean_output_text(
            "to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>"
            + reply
        )

        _, content, calls = srv._extract_reasoning_and_tool_calls(
            output, self._request()
        )

        assert (content, calls) == (reply, None)

    @pytest.mark.anyio
    async def test_responses_stream_rejects_reserved_tool_before_sse(self, monkeypatch):
        from fastapi import HTTPException

        from vllm_mlx.api.responses_models import ResponsesRequest

        self._configure_muse_glimmer(monkeypatch)
        request = ResponsesRequest(
            model="test-model",
            input="weather?",
            stream=True,
            tools=[{"type": "function", "name": "self"}],
        )
        with pytest.raises(HTTPException, match="reserved") as exc:
            await srv.create_response(request, None)
        assert exc.value.status_code == 400

    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "web_search", "name": "self"},
            {"type": "function", "name": ["self"]},
        ],
    )
    def test_reserved_tool_validation_skips_other_names(self, monkeypatch, tool):
        self._configure_muse_glimmer(monkeypatch)
        srv._validate_muse_glimmer_tool_names([tool])

    @pytest.mark.anyio
    async def test_answer_channel(self, monkeypatch):
        deltas = await self._stream(monkeypatch, self.ANSWER)
        assert "".join(d.get("content") or "" for d in deltas) == "Hello"
        assert "".join(d.get("reasoning_content") or "" for d in deltas) == "Greet."

    @pytest.mark.anyio
    async def test_tool_channel(self, monkeypatch):
        deltas = await self._stream(monkeypatch, self.CALL)
        assert "".join(d.get("content") or "" for d in deltas) == ""
        assert (
            "".join(d.get("reasoning_content") or "" for d in deltas) == "Look it up."
        )
        calls = [call for d in deltas for call in (d.get("tool_calls") or [])]
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}

    # A self-prefixed tool recipient split across deltas: the ``to=self``
    # prefix must stay ambiguous until ``_check`` rules out reasoning.
    SELF_CHECK_CALL = [
        " to=self",
        "<|message|>",
        "Check",
        ".",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to=self_",
        "check",
        "<|message|>",
        "<atem:",
        "function_calls>",
        '<atem:invoke name="self_check">',
        '<atem:parameter name="x">1</atem:parameter>',
        "</atem:invoke>",
        "</atem:function_calls>",
    ]

    @pytest.mark.anyio
    async def test_self_prefixed_tool_recipient_split_deltas(self, monkeypatch):
        deltas = await self._stream(monkeypatch, self.SELF_CHECK_CALL)
        assert "".join(d.get("content") or "" for d in deltas) == ""
        assert "".join(d.get("reasoning_content") or "" for d in deltas) == "Check."
        calls = [call for d in deltas for call in (d.get("tool_calls") or [])]
        assert [(c["function"]["name"], c["function"]["arguments"]) for c in calls] == [
            ("self_check", '{"x": 1}')
        ]

    # Call markup quoted in reasoning prose must not become a call: with
    # TOOL_MARKUP_IN_REASONING=False the server never redirects reasoning
    # into the tool stream, so the example stays reasoning.
    CALL_EXAMPLE_IN_REASONING = [
        "to=selfI could call <atem:function_calls>",
        '<atem:invoke name="get_weather">',
        '<atem:parameter name="city">Paris</atem:parameter>',
        "</atem:invoke></atem:function_calls>, but no call is needed.<|eom|>",
        "assistant to=userNo action needed.",
    ]

    @pytest.mark.anyio
    async def test_tool_example_in_reasoning_never_becomes_a_call(self, monkeypatch):
        deltas = await self._stream(monkeypatch, self.CALL_EXAMPLE_IN_REASONING)
        reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
        assert "I could call" in reasoning
        assert '<atem:invoke name="get_weather">' in reasoning
        calls = [call for d in deltas for call in (d.get("tool_calls") or [])]
        assert calls == []
        assert "".join(d.get("content") or "" for d in deltas) == "No action needed."
