# SPDX-License-Identifier: Apache-2.0
"""Gemma 4: a thought channel without its opening ``<|channel>`` must not leak.

With thinking disabled the chat template ends the generation prompt with an empty
``<|channel>thought\\n<channel|>``. Gemma 4 sometimes writes that empty channel
again **without** the opening special token: ``thought`` + ``\\n`` + ``<channel|>``
(token ids 45518, 107, 101), at the start of the answer or after a sentence of
content. With mlx-community/gemma-4-26B-A4B-it-qat-4bit and a tool-calling
conversation, 14 of 20 replays of the same request did this.

The server used to re-enable the reasoning parser only when ``<|channel>`` was
present, so these fragments reached ``content``, and a tool call after them
arrived after streamed text. vLLM's Gemma 4 parser always runs (also with
thinking off) and treats output that starts with ``thought\\n`` or meets a bare
``<channel|>`` as reasoning (vllm/parser/gemma4.py ``_preprocess_feed``). These
tests pin the same behaviour, plus the label echoed after a sentence of content.
"""

import json

import httpx
import pytest

import vllm_mlx.server as srv
from vllm_mlx.engine.base import GenerationOutput
from vllm_mlx.reasoning.gemma4_parser import Gemma4ReasoningParser


def _stream(pieces):
    parser = Gemma4ReasoningParser()
    parser.reset_state(implicit_mode=False)
    accumulated = ""
    reasoning, content = [], []
    for piece in pieces:
        prev = accumulated
        accumulated += piece
        msg = parser.extract_reasoning_streaming(prev, accumulated, piece)
        if msg is not None:
            reasoning.append(msg.reasoning or "")
            content.append(msg.content or "")
    final = parser.finalize_stream()
    if final is not None:
        reasoning.append(final.reasoning or "")
        content.append(final.content or "")
    return "".join(reasoning), "".join(content)


# Token-by-token shapes observed from the model (answer text replaced).
LEAK_CASES = {
    "orphan_empty_thought_at_start": (
        ["thought", "\n", "<channel|>", "The", " knowledge", " base was searched."],
        "The knowledge base was searched.",
    ),
    "bare_end_marker_at_start": (
        ["<channel|>", "Hi", " there, ", "nothing found."],
        "Hi there, nothing found.",
    ),
    "newline_then_bare_end_marker": (
        ["\n", "<channel|>", "The", " know", "ledge"],
        "\nThe knowledge",
    ),
    "orphan_thought_after_content": (
        [
            "The knowledge base",
            " is checked.",
            "\n\n",
            "thought",
            "\n",
            "<channel|>",
            "Hi there, ",
            "the report …",
        ],
        "The knowledge base is checked.\n\nHi there, the report …",
    ),
    "label_glued_to_junk": (
        [" enough", "thought", "\n", "<channel|>", "Hi there, ", " was searched."],
        " enoughHi there,  was searched.",
    ),
    "label_after_url_like_junk": (
        ["://", "thought", "\n", "<channel|>", "Hi there, "],
        "://Hi there, ",
    ),
    "split_echo_label": (
        ["Ready. ", "thou", "ght", "\n", "<channel|>", "Next."],
        "Ready. Next.",
    ),
    "whitespace_after_echo_label": (
        ["Ready. ", "thought", " \t", "\n", "<channel|>", "Next."],
        "Ready. Next.",
    ),
    "second_newline_after_echo_label": (
        ["Ready. ", "thought", "\n", "\n", "<channel|>", "Next."],
        "Ready. \nNext.",
    ),
    "split_end_after_echo_label": (
        ["Ready. ", "thought", "\n", "<chan", "nel|>", "Next."],
        "Ready. Next.",
    ),
    "literal_end_before_echo": (
        ["Before <channel|> then thought\n<channel|>after."],
        "Before <channel|> then after.",
    ),
    "orphan_thought_with_body_at_start": (
        [
            "thought",
            "\n",
            "Use ",
            "the last ",
            "timestamp.",
            "<channel|>",
            "the report ",
            "says…",
        ],
        "the report says…",
    ),
}


@pytest.mark.parametrize("name", sorted(LEAK_CASES))
def test_streaming_orphan_thought_does_not_reach_content(name):
    pieces, expected_content = LEAK_CASES[name]
    _, content = _stream(pieces)
    assert content == expected_content
    assert "thought" not in content


def test_streaming_orphan_thought_body_goes_to_reasoning():
    reasoning, _ = _stream(LEAK_CASES["orphan_thought_with_body_at_start"][0])
    assert reasoning == "Use the last timestamp."


def test_streaming_orphan_close_before_literal_end_marker_in_same_delta():
    reasoning, content = _stream(
        ["thought\nReasoning<channel|>Before <channel|> after"]
    )
    assert reasoning == "Reasoning"
    assert content == "Before <channel|> after"


@pytest.mark.parametrize(
    "pieces, expected_reasoning",
    [
        ([" draft<|channel>response", "\nAnswer."], "First draft"),
        (
            [" draft", "<|channel>thought\n", " then revise", "<channel|>", "Answer."],
            "First draft then revise",
        ),
    ],
)
def test_streaming_explicit_transition_confirms_provisional_orphan(
    pieces, expected_reasoning
):
    reasoning, content = _stream(["thought\nFirst", *pieces])
    assert reasoning == expected_reasoning
    assert content == "Answer."


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (["No ", "stock left."], "No stock left."),
        # The English word stays content once the next token shows it is not a channel label
        (["I ", "thought", " about", " it."], "I thought about it."),
        (["afterthought", "s matter"], "afterthoughts matter"),
        # Stream ends right after the word: flushed as content, not lost
        (["My ", "thought"], "My thought"),
    ],
)
def test_streaming_plain_text_unchanged(pieces, expected):
    reasoning, content = _stream(pieces)
    assert reasoning == ""
    assert content == expected


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (["thought", "\n", "No ", "stock left."], "thought\nNo stock left."),
        (["thought\nI thought", " again."], "thought\nI thought again."),
        ([" \n", "thought\nNo stock left."], " \nthought\nNo stock left."),
    ],
)
def test_streaming_orphan_thought_never_closed_is_flushed_as_content(pieces, expected):
    reasoning, content = _stream(pieces)
    assert reasoning == ""
    assert content == expected


def test_streaming_thought_suffix_after_channel_close_is_emitted_once():
    reasoning, content = _stream(
        ["thought\nReasoning", "<channel|>An afterthought", " follows."]
    )
    assert reasoning == "Reasoning"
    assert content == "An afterthought follows."


@pytest.mark.parametrize(
    "prefix, expected_reasoning",
    [
        ([], ""),
        (["thought\nReasoning"], "Reasoning"),
        (["<|channel>thought\n", "Reasoning"], "Reasoning"),
    ],
)
@pytest.mark.parametrize(
    "after_close, expected_content",
    [
        (["thoughtful answer"], "thoughtful answer"),
        (["", "th", "oughtful answer"], "thoughtful answer"),
        (["thought", "ful answer"], "thoughtful answer"),
        (["responseful answer"], "responseful answer"),
        (["", "response", "ful answer"], "responseful answer"),
        (["", "response", "-time improved."], "response-time improved."),
        (["thought", "-provoking answer"], "thought-provoking answer"),
        (["response", "'s wording"], "response's wording"),
        (["thought\nanswer"], "answer"),
        (["thought", "\n", "answer"], "answer"),
        (["", "resp", "onse", "\n", "answer"], "answer"),
        (["", "thought", "\n"], ""),
        (["", "response"], ""),
        (["th"], "th"),
    ],
)
def test_streaming_leading_content_channel_label_boundary(
    prefix, expected_reasoning, after_close, expected_content
):
    reasoning, content = _stream(
        prefix + ["<channel|>" + after_close[0], *after_close[1:]]
    )
    assert reasoning == expected_reasoning
    assert content == expected_content


@pytest.mark.parametrize(
    "transition",
    [
        ["<channel|>"],
        ["<|channel>response"],
        ["<|channel>thought\n", "<channel|>"],
    ],
)
@pytest.mark.parametrize(
    "prefix, expected_content",
    [("th", "thAnswer."), ("resp", "respAnswer."), ("response", "Answer.")],
)
def test_streaming_explicit_transition_flushes_held_content_prefix(
    transition, prefix, expected_content
):
    reasoning, content = _stream(
        [
            "<|channel>thought\n",
            "Reasoning",
            "<channel|>",
            prefix,
            *transition,
            "Answer.",
        ]
    )
    assert reasoning == "Reasoning"
    assert content == expected_content


@pytest.mark.parametrize(
    "transition, expected_reasoning",
    [
        (["<|channel>response"], ""),
        (["<|chan", "nel>", "resp", "onse"], ""),
        (["<|channel>thought\n", "Reasoning", "<channel|>"], "Reasoning"),
        (
            ["<|chan", "nel>th", "ought\n", "Reasoning", "<channel|>"],
            "Reasoning",
        ),
    ],
)
@pytest.mark.parametrize(
    "prefix",
    [
        "A cat",
        "I thought ",
        "Type <chan",
        "Type <|chan",
    ],
)
def test_streaming_explicit_transition_releases_ordinary_held_suffix(
    prefix, transition, expected_reasoning
):
    reasoning, content = _stream([prefix, *transition, "Answer."])
    assert reasoning == expected_reasoning
    assert content == prefix + "Answer."


@pytest.mark.parametrize(
    "transition, expected_reasoning",
    [
        (["<|channel>response"], ""),
        (["<|channel>thought\n", "Reasoning", "<channel|>"], "Reasoning"),
    ],
)
@pytest.mark.parametrize(
    "prefix, before_transition",
    [
        (["thought", "\n"], ""),
        (["<chan"], "nel|>"),
    ],
)
def test_streaming_explicit_transition_consumes_pending_protocol_bytes(
    prefix, before_transition, transition, expected_reasoning
):
    pieces = [*prefix, before_transition + transition[0], *transition[1:], "Answer."]
    reasoning, content = _stream(pieces)
    assert reasoning == expected_reasoning
    assert content == "Answer."


def test_streaming_explicit_close_then_echo_label():
    reasoning, content = _stream(
        [
            "<|channel>thought\n",
            "Reasoning",
            "<channel|>Answer ",
            "thought",
            "\n",
            "<channel|>",
            "next.",
        ]
    )
    assert reasoning == "Reasoning"
    assert content == "Answer next."


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (["Before <channel|> after"], "Before <channel|> after"),
        (["Before <chan", "nel|> after"], "Before <channel|> after"),
        (
            ["Before ", "<channel|>", "\nresponse follows"],
            "Before <channel|>\nresponse follows",
        ),
        (
            ["Before <channel|> between <channel|> after"],
            "Before <channel|> between <channel|> after",
        ),
    ],
)
def test_streaming_literal_end_markers_stay_in_content(pieces, expected):
    reasoning, content = _stream(pieces)
    assert reasoning == ""
    assert content == expected


def test_streaming_standard_thought_channel_unchanged():
    reasoning, content = _stream(
        ["<|channel>", "thought", "\n", "thinking", "<channel|>", "The answer."]
    )
    assert reasoning == "thinking"
    assert content == "The answer."


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "thought\n<channel|>The knowledge base was searched.",
            "The knowledge base was searched.",
        ),
        ("<channel|>Hi there, nothing found.", "Hi there, nothing found."),
        (
            " is checked.\n\nthought\n<channel|>Hi there, the report …",
            " is checked.\n\nHi there, the report …",
        ),
        (
            "thought\nUse the last timestamp.<channel|>the report says…",
            "the report says…",
        ),
        ("Ready. thought\n\n<channel|>Next.", "Ready. Next."),
        (
            "thought\n<channel|>A. thought\n\n<channel|>B. thought\n<channel|>C.",
            "A. B. C.",
        ),
        ("No stock left.", "No stock left."),
    ],
)
def test_non_streaming_orphan_thought(monkeypatch, text, expected):
    monkeypatch.setattr(srv, "_reasoning_parser", Gemma4ReasoningParser())
    _, cleaned, _ = srv._extract_reasoning_and_tool_calls(
        text, None, allow_reasoning=False
    )
    assert cleaned.strip() == expected.strip()


_ENDPOINTS = ["chat/completions", "responses", "messages"]


async def _post_non_streaming(monkeypatch, endpoint, text, *, tools=False, **options):
    class FakeEngine:
        model_name = "test-model"
        is_mllm = False
        preserve_native_tool_format = False
        tokenizer = object()

        async def chat(self, messages, **kwargs):
            return GenerationOutput(text=text, prompt_tokens=4, completion_tokens=8)

    monkeypatch.setattr(srv, "_engine", FakeEngine())
    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_reasoning_parser", Gemma4ReasoningParser())
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
    monkeypatch.setattr(srv, "_tool_call_parser", "gemma4")
    monkeypatch.setattr(srv, "_tool_parser_instance", None)

    body = {
        "model": "test-model",
        "chat_template_kwargs": {"enable_thinking": False},
        **options,
    }
    if endpoint == "responses":
        body.update(input="Hi", store=False)
    else:
        body.update(messages=[{"role": "user", "content": "Hi"}], max_tokens=32)
    if tools:
        schema = {"type": "object", "properties": {"city": {"type": "string"}}}
        if endpoint == "chat/completions":
            tool = {
                "type": "function",
                "function": {"name": "lookup", "parameters": schema},
            }
        elif endpoint == "responses":
            tool = {"type": "function", "name": "lookup", "parameters": schema}
        else:
            tool = {"name": "lookup", "input_schema": schema}
        body["tools"] = [tool]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=srv.app), base_url="http://testserver"
    ) as client:
        return await client.post(f"/v1/{endpoint}", json=body)


@pytest.mark.parametrize("endpoint", _ENDPOINTS)
@pytest.mark.anyio
@pytest.mark.parametrize("tools", [False, True], ids=["no-tools", "tools"])
@pytest.mark.parametrize(
    "text, answer",
    [
        ("thought\n<channel|>", ""),
        ("thought\nprivate note<channel|> \n", ""),
        ("<channel|>", ""),
        ("thought \n<channel|>", ""),
        ("thought \nprivate note<channel|>Answer.", "Answer."),
        ("thought\nprivate note<|tool_call>incomplete<channel|>", ""),
        ("thought\nprivate note<channel|>Answer.", "Answer."),
        ("thought\n<channel|>Done.\n\nthought\n<channel|>Hi.", "Done.\n\nHi."),
        ("thought\nprivate<channel|>thought\nnote<channel|>Answer.", "Answer."),
    ],
    ids=[
        "empty-thought",
        "private-thought",
        "bare-close",
        "echo",
        "space-in-header",
        "incomplete-tool",
        "answer",
        "echo-after-text",
        "two-thoughts",
    ],
)
async def test_non_streaming_thinking_off_hides_orphan(
    monkeypatch, endpoint, tools, text, answer
):
    response = await _post_non_streaming(monkeypatch, endpoint, text, tools=tools)
    assert response.status_code == 200, response.text
    body = response.json()
    if endpoint == "chat/completions":
        message = body["choices"][0]["message"]
        assert message.get("reasoning") is None
        assert message.get("tool_calls") is None
        assert message["content"] == (answer or None)
    elif endpoint == "responses":
        assert body["output_text"] == answer
        assert [item["type"] for item in body["output"]] == (
            ["message"] if answer else []
        )
    else:
        assert body["content"] == [{"type": "text", "text": answer}]


@pytest.mark.parametrize("endpoint", _ENDPOINTS)
@pytest.mark.anyio
@pytest.mark.parametrize(
    "close_before_call", [True, False], ids=["closed", "late-close"]
)
async def test_non_streaming_tool_call_after_orphan(
    monkeypatch, endpoint, close_before_call
):
    tool_call = '<|tool_call>call:lookup{city:<|"|>Paris<|"|>}<tool_call|>'
    text = "thought\nprivate note" + (
        "<channel|>" + tool_call if close_before_call else tool_call + "<channel|>"
    )
    response = await _post_non_streaming(monkeypatch, endpoint, text, tools=True)
    assert response.status_code == 200, response.text
    body = response.json()
    if endpoint == "chat/completions":
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        message = choice["message"]
        assert message.get("reasoning") is None
        assert message["content"] is None
        (tool,) = message["tool_calls"]
        name, arguments = tool["function"]["name"], json.loads(
            tool["function"]["arguments"]
        )
    elif endpoint == "responses":
        (tool,) = body["output"]
        assert tool["type"] == "function_call"
        name, arguments = tool["name"], json.loads(tool["arguments"])
    else:
        assert body["stop_reason"] == "tool_use"
        (tool,) = body["content"]
        assert tool["type"] == "tool_use"
        name, arguments = tool["name"], tool["input"]
    assert name == "lookup"
    assert arguments == {"city": "Paris"}


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses", "messages"])
@pytest.mark.anyio
async def test_tool_call_before_late_close_is_kept_when_an_answer_follows(
    monkeypatch, endpoint
):
    response = await _post_non_streaming(
        monkeypatch,
        endpoint,
        "thought\nprivate note<|tool_call>call:lookup{}<tool_call|><channel|>Answer.",
        tools=True,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    if endpoint == "chat/completions":
        message = body["choices"][0]["message"]
        assert message["content"] is None
        assert [tool["function"]["name"] for tool in message["tool_calls"]] == [
            "lookup"
        ]
    elif endpoint == "responses":
        assert [item["type"] for item in body["output"]] == ["function_call"]
    else:
        assert [block["type"] for block in body["content"]] == ["tool_use"]


@pytest.mark.parametrize("endpoint", ["chat/completions", "messages"])
@pytest.mark.anyio
async def test_draft_call_in_an_orphan_does_not_replace_the_answer(
    monkeypatch, endpoint
):
    response = await _post_non_streaming(
        monkeypatch,
        endpoint,
        'thought\nI would call:lookup(city="Paris")<|tool_call>cut<channel|>Answer.',
        tools=True,
    )

    assert response.status_code == 200, response.text
    assert '"Answer."' in response.text
    assert '"lookup"' not in response.text


@pytest.mark.parametrize("endpoint", ["chat/completions", "messages"])
@pytest.mark.anyio
async def test_non_streaming_response_format_does_not_use_orphan_json(
    monkeypatch, endpoint
):
    # Stub constrained generation. The server still validates the raw engine output.
    monkeypatch.setattr(srv, "build_json_logits_processor", lambda *args: None)
    response = await _post_non_streaming(
        monkeypatch,
        endpoint,
        'thought\n{"private": true}<channel|>',
        response_format={"type": "json_object"},
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["error"] == "invalid_response_format_output"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("thought", True),
        ("thought\n", True),
        ("<channel|>Hi there", True),
        ("\n<channel|>The", True),
        (" is checked.\n\nthought", True),
        (" is checked.\n\nthought\n<channel|>Hi there", True),
        # Always on for Gemma 4; plain text is protected by the parser itself
        ("No ", True),
        ("I thought about it.", True),
    ],
)
def test_thinking_off_latch_for_gemma4(text, expected):
    # The server re-enables the parser with thinking off via this check.
    parser = Gemma4ReasoningParser()
    assert srv._explicit_reasoning_markers_present(text, parser) is expected


def _server_stream(pieces):
    """Mimic the chat streaming loop with thinking off (server.py latch + parser).

    The stream ends with an empty finished chunk, as the engine sends it, so the
    parser's buffer is flushed through srv._extract_streaming_reasoning_delta.
    Reasoning is dropped, as the server does with thinking off.
    """
    parser = Gemma4ReasoningParser()
    parser.reset_state(implicit_mode=False)
    raw, accumulated, latched = "", "", False
    content = []
    chunks = [(piece, False) for piece in pieces] + [("", True)]
    for piece, finished in chunks:
        if piece:
            raw += piece
            if not latched and srv._explicit_reasoning_markers_present(raw, parser):
                latched = True
        if not latched:
            content.append(piece)
            continue
        prev = accumulated
        accumulated += piece
        msg = srv._extract_streaming_reasoning_delta(
            parser, prev, accumulated, piece, finished=finished
        )
        if msg is not None and msg.content:
            content.append(msg.content)
    return "".join(content)


@pytest.mark.parametrize("name", sorted(LEAK_CASES))
def test_server_loop_thinking_off_does_not_leak(name):
    pieces, expected = LEAK_CASES[name]
    assert _server_stream(pieces) == expected


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (["No ", "stock left."], "No stock left."),
        (["I ", "thought", " about", " it."], "I thought about it."),
        (["Before ", "<channel|>", " after"], "Before <channel|> after"),
        (["My ", "thought"], "My thought"),
        (["afterthought", "s matter"], "afterthoughts matter"),
        # Held back as a possible marker prefix, then the stream ends: still content
        (["The comparison is 2 ", "<"], "The comparison is 2 <"),
        (["Use ", "<chan"], "Use <chan"),
        (["Use ", "<|chan"], "Use <|chan"),
        (["a ", "<", " b"], "a < b"),
    ],
)
def test_server_loop_thinking_off_plain_text_unchanged(pieces, expected):
    assert _server_stream(pieces) == expected


@pytest.mark.parametrize("terminal_text", ["", "</s>"])
@pytest.mark.anyio
async def test_anthropic_thinking_off_flushes_held_content(monkeypatch, terminal_text):
    class FakeEngine:
        model_name = "test-model"
        is_mllm = False
        preserve_native_tool_format = False
        tokenizer = None

        async def stream_chat(self, messages, **kwargs):
            yield GenerationOutput(text="My ", new_text="My ", finished=False)
            yield GenerationOutput(
                text="My thought", new_text="thought", finished=False
            )
            yield GenerationOutput(text="My thought", new_text=terminal_text)

    monkeypatch.setattr(srv, "_engine", FakeEngine())
    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_reasoning_parser", Gemma4ReasoningParser())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=srv.app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "stream": True,
            },
        )
    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    deltas = [
        event["delta"] for event in events if event["type"] == "content_block_delta"
    ]
    assert all(delta["type"] == "text_delta" for delta in deltas)
    assert "".join(delta["text"] for delta in deltas) == "My thought"
    assert events[-1]["type"] == "message_stop"


@pytest.mark.parametrize(
    "tail, content",
    [
        ("<|channel>thought\nSecond", None),
        ("Answer<|channel>thought\nSecond", "Answer"),
        ("<|channel>thought\nSecond<|channel>response\nAnswer", "Answer"),
    ],
)
def test_second_thought_is_not_returned_as_the_reply(tail, content):
    """The same holds for both ways of ending the first thought."""
    parser = Gemma4ReasoningParser()
    reasoning, reply = parser.extract_reasoning(
        "<|channel>thought\nFirst<channel|>" + tail
    )

    assert (reasoning, reply) == ("First\nSecond", content)

    if content:
        reasoning, reply = parser.extract_reasoning(
            "<|channel>thought\nFirst<|channel>response\n" + tail
        )
        assert (reasoning, reply) == ("First\nSecond", content)


async def _post_streaming(monkeypatch, endpoint, pieces, *, thinking, tools=True):
    """Stream fixed pieces and return the visible text, reasoning and tool names."""

    class FakeEngine:
        model_name = "test-model"
        is_mllm = False
        preserve_native_tool_format = False
        tokenizer = object()

        async def stream_chat(self, messages, **kwargs):
            for index, piece in enumerate(pieces):
                done = index == len(pieces) - 1
                yield GenerationOutput(
                    text="".join(pieces[: index + 1]),
                    new_text=piece,
                    finished=done,
                    finish_reason="stop" if done else None,
                    prompt_tokens=4,
                    completion_tokens=index + 1,
                )

    monkeypatch.setattr(srv, "_engine", FakeEngine())
    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_reasoning_parser", Gemma4ReasoningParser())
    monkeypatch.setattr(srv, "_reasoning_parser_name", "gemma4")
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", True)
    monkeypatch.setattr(srv, "_tool_call_parser", "gemma4")
    monkeypatch.setattr(srv, "_tool_parser_instance", None)

    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    body = {
        "model": "test-model",
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if endpoint == "responses":
        body.update(input="Hi", store=False)
        tool = {"type": "function", "name": "lookup", "parameters": schema}
    else:
        body.update(messages=[{"role": "user", "content": "Hi"}], max_tokens=32)
        tool = {"name": "lookup", "input_schema": schema}
    if endpoint == "chat/completions":
        function = {"name": "lookup", "parameters": schema}
        tool = {"type": "function", "function": function}
    if tools:
        body["tools"] = [tool]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=srv.app), base_url="http://testserver"
    ) as client:
        response = await client.post(f"/v1/{endpoint}", json=body)
    assert response.status_code == 200, response.text
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text, reasoning, names = "", "", []
    for event in events:
        if endpoint == "chat/completions":
            delta = event["choices"][0]["delta"] if event["choices"] else {}
            text += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            calls = delta.get("tool_calls") or []
            names += [c["function"]["name"] for c in calls if c["function"].get("name")]
        elif endpoint == "responses":
            if event["type"] == "response.output_text.delta":
                text += event["delta"]
            elif event["type"] == "response.reasoning_text.delta":
                reasoning += event["delta"]
            elif event["type"] == "response.completed":
                output = event["response"]["output"]
                names += [i["name"] for i in output if i["type"] == "function_call"]
        elif event["type"] == "content_block_delta":
            text += event["delta"].get("text", "")
            reasoning += event["delta"].get("thinking", "")
        elif event["type"] == "content_block_start":
            if event["content_block"]["type"] == "tool_use":
                names.append(event["content_block"]["name"])
    return text, reasoning, names


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize(
    "before", ["Let me check that", "I'll look up it", "I thought"]
)
@pytest.mark.anyio
async def test_streamed_text_before_a_tool_call_is_complete(
    monkeypatch, endpoint, thinking, before
):
    pieces = [before, "<|tool_call>", "call:lookup{}", "<tool_call|>"]
    text, _, names = await _post_streaming(
        monkeypatch, endpoint, pieces, thinking=thinking
    )

    assert (text, names) == (before, ["lookup"])


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize(
    "last",
    [[], [""], ["<|channel>", "thought", "\n", "Check"]],
    ids=["same-chunk", "empty-chunk", "cut-thought"],
)
@pytest.mark.parametrize("word", ["main.c", "make the call", "use a tool", "a `"])
@pytest.mark.anyio
async def test_streamed_reply_keeps_an_ending_that_could_start_a_call(
    monkeypatch, endpoint, thinking, last, word
):
    pieces = ["Save it as ", word[:-1], word[-1], *last]
    text, _, names = await _post_streaming(
        monkeypatch, endpoint, pieces, thinking=thinking
    )

    assert (text, names) == ("Save it as " + word, [])


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
@pytest.mark.anyio
async def test_streamed_text_stays_clean_with_thinking_off(monkeypatch, endpoint):
    pieces = ["A ```tool_code block ", "holds Python.", "<pad>"]
    text, _, names = await _post_streaming(
        monkeypatch, endpoint, pieces, thinking=False
    )

    assert (text, names) == ("A ```tool_code block holds Python.", [])


_CALL = "<|tool_call>call:lookup{}<tool_call|>"
_FENCE = ["```", "tool", "_", "code", "\nlookup()", "\n```"]


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize(
    "pieces, expected",
    [
        (["private note", _CALL, "<channel|>"], ("", ["lookup"])),
        (["private note", _CALL, "<channel|>Answer."], ("", ["lookup"])),
        (["private note" + _CALL + "<channel|>Answer."], ("", ["lookup"])),
        (["private note\n", *_FENCE, "<channel|>"], ("", ["lookup"])),
        (["private\n", *_FENCE, "<channel|>", "Answer."], ("Answer.", [])),
        (["private note", "<|tool_call>", "cut", "<channel|>", "Hi"], ("Hi", [])),
    ],
    ids=["call", "answer", "one-chunk", "fence", "fence-draft", "cut-call"],
)
@pytest.mark.anyio
async def test_streamed_orphan_hands_over_its_call_but_not_its_text(
    monkeypatch, endpoint, thinking, pieces, expected
):
    if endpoint == "responses" and expected == ("Answer.", []):
        pytest.skip("Responses reads calls from the complete output")
    text, reasoning, names = await _post_streaming(
        monkeypatch, endpoint, ["thought\n", *pieces, ""], thinking=thinking
    )

    assert (text, names) == expected
    assert ("private" in reasoning) is thinking
    assert "<|tool_call>" not in reasoning


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize(
    "pieces",
    [["I ", "thought", _CALL], ["I thought" + _CALL], ["I thought", *_FENCE]],
    ids=["held-text", "one-chunk", "fence"],
)
@pytest.mark.anyio
async def test_streamed_text_and_call_both_arrive(
    monkeypatch, endpoint, thinking, pieces
):
    text, _, names = await _post_streaming(
        monkeypatch, endpoint, pieces, thinking=thinking
    )

    assert (text, names) == ("I thought", ["lookup"])


@pytest.mark.parametrize("endpoint", _ENDPOINTS)
@pytest.mark.anyio
async def test_non_streaming_fenced_call_in_an_orphan_is_kept(monkeypatch, endpoint):
    response = await _post_non_streaming(
        monkeypatch,
        endpoint,
        "thought\nprivate note\n" + "".join(_FENCE) + "<channel|>",
        tools=True,
    )

    assert response.status_code == 200, response.text
    assert '"lookup"' in response.text
    assert "private" not in response.text


@pytest.mark.anyio
async def test_responses_hides_a_marked_thought_with_thinking_off(monkeypatch):
    response = await _post_non_streaming(
        monkeypatch, "responses", "<|channel>thought\nprivate note<channel|>Answer."
    )

    assert [item["type"] for item in response.json()["output"]] == ["message"]


def test_streamed_second_thought_does_not_show_its_label():
    reasoning, content = _stream(
        ["<|channel>", "thought", "\nFirst.", "<channel|>"]
        + ["<|channel>", "thought", "\nSecond.", "<channel|>", "Answer"]
    )

    assert (reasoning, content) == ("First.\nSecond.", "Answer")


_FULL_OUTPUT = "<|channel>thought\nPrivate note<channel|>Answer"


@pytest.mark.parametrize("first", range(1, len(_FULL_OUTPUT)))
def test_streamed_result_does_not_depend_on_where_the_text_is_split(first):
    """Merged tokens can put several markers in one delta."""
    for second in range(first, len(_FULL_OUTPUT) + 1):
        pieces = [_FULL_OUTPUT[:first], _FULL_OUTPUT[first:second]]
        pieces.append(_FULL_OUTPUT[second:])
        assert _stream([piece for piece in pieces if piece]) == (
            "Private note",
            "Answer",
        )


@pytest.mark.parametrize(
    "pieces",
    [["<|channel>", "Private ", "note"], ["<|channel>Private ", "note"]],
)
def test_streamed_thought_without_its_label_is_complete(pieces):
    assert _stream([*pieces, "<channel|>", "Answer"]) == ("Private note", "Answer")


def test_response_channel_without_a_thought_is_the_reply():
    text = "<|channel>response\nAnswer"

    assert Gemma4ReasoningParser().extract_reasoning(text) == (None, "Answer")
    assert _stream([text]) == ("", "Answer")


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.anyio
async def test_tool_call_inside_a_second_thought_is_kept(
    monkeypatch, endpoint, thinking
):
    response = await _post_non_streaming(
        monkeypatch,
        endpoint,
        "<|channel>thought\nFirst.<channel|>Ok. <|channel>thought\nSecond."
        "<|tool_call>call:lookup{}<tool_call|>",
        tools=True,
        chat_template_kwargs={"enable_thinking": thinking},
    )

    assert response.status_code == 200, response.text
    assert '"lookup"' in response.text
    assert "<|tool_call>" not in response.text
