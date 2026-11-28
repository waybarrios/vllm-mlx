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

import pytest
from fastapi.testclient import TestClient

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
        ("No stock left.", "No stock left."),
    ],
)
def test_non_streaming_orphan_thought(monkeypatch, text, expected):
    monkeypatch.setattr(srv, "_reasoning_parser", Gemma4ReasoningParser())
    _, cleaned, _ = srv._extract_reasoning_and_tool_calls(
        text, None, allow_reasoning=False
    )
    assert cleaned.strip() == expected.strip()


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
def test_anthropic_thinking_off_flushes_held_content(monkeypatch, terminal_text):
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

    response = TestClient(srv.app).post(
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
