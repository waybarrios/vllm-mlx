# SPDX-License-Identifier: Apache-2.0
"""Tests for Gemma 4 tool call parser."""

import json

import pytest

from vllm_mlx.tool_parsers.auto_tool_parser import AutoToolParser
from vllm_mlx.tool_parsers.gemma4_tool_parser import Gemma4ToolParser


class TestGemma4ToolParserExtract:
    """Test extract_tool_calls on complete model output."""

    def setup_method(self):
        self.parser = Gemma4ToolParser()

    def test_single_tool_call_string_arg(self):
        output = '<|tool_call>call:read_file{path:<|"|>/tmp/foo.py<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc["name"] == "read_file"
        args = json.loads(tc["arguments"])
        assert args == {"path": "/tmp/foo.py"}
        assert result.content is None

    def test_single_tool_call_numeric_arg(self):
        output = "<|tool_call>call:search{limit:10,verbose:false}<tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"limit": 10, "verbose": False}

    def test_mixed_types(self):
        output = '<|tool_call>call:search{query:<|"|>hello world<|"|>,limit:10,verbose:false}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"query": "hello world", "limit": 10, "verbose": False}

    def test_nested_object(self):
        output = '<|tool_call>call:configure{settings:{enabled:true,name:<|"|>test<|"|>}}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"settings": {"enabled": True, "name": "test"}}

    def test_array_argument(self):
        output = '<|tool_call>call:tag{items:[<|"|>foo<|"|>,<|"|>bar<|"|>]}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"items": ["foo", "bar"]}

    def test_multiple_tool_calls_in_one_block(self):
        output = (
            "<|tool_call>"
            'call:glob{pattern:<|"|>README*.md<|"|>}'
            'call:glob{pattern:<|"|>CONTRIBUTING.md<|"|>}'
            "<tool_call|>"
        )
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 2
        args0 = json.loads(result.tool_calls[0]["arguments"])
        args1 = json.loads(result.tool_calls[1]["arguments"])
        assert args0 == {"pattern": "README*.md"}
        assert args1 == {"pattern": "CONTRIBUTING.md"}

    def test_multiple_tool_call_blocks(self):
        """The chat template writes every call in its own block."""
        output = (
            "Two things.\n"
            "<|tool_call>call:first{a:1}<tool_call|>"
            '<|tool_call>call:second{text:<|"|>a <|tool_call> tag<|"|>}<tool_call|>'
        )
        result = self.parser.extract_tool_calls(output)
        assert [
            (tc["name"], json.loads(tc["arguments"])) for tc in result.tool_calls
        ] == [("first", {"a": 1}), ("second", {"text": "a <|tool_call> tag"})]
        assert result.content == "Two things."

    def test_one_block_per_parallel_call(self):
        output = (
            '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
            '<|tool_call>call:get-time{zone:<|"|>UTC<|"|>}<tool_call|>'
        )
        result = self.parser.extract_tool_calls(output)
        assert [
            (tc["name"], json.loads(tc["arguments"])) for tc in result.tool_calls
        ] == [
            ("get_weather", {"city": "Paris"}),
            ("get-time", {"zone": "UTC"}),
        ]

    @pytest.mark.parametrize(
        "deltas",
        [
            ["<|tool_call>", "call:a{x:1}", "<tool_call|>"]
            + ["<|tool_call>", "call:b{y:2}", "<tool_call|>"],
            ["<|tool_call>call:a{x:1}", "<tool_call|><|tool_call>call:b{y:2}"]
            + ["<tool_call|>"],
        ],
        ids=["one-token-deltas", "multi-token-deltas"],
    )
    def test_streaming_sends_each_parallel_call_once(self, deltas):
        text, sent = "", []
        for delta in deltas:
            previous, text = text, text + delta
            result = self.parser.extract_tool_calls_streaming(previous, text, delta)
            for tc in (result or {}).get("tool_calls", []):
                sent.append((tc["index"], tc["function"]["name"]))
        assert sent == [(0, "a"), (1, "b")]

    def test_content_before_tool_call(self):
        output = 'Let me read that file for you.\n<|tool_call>call:read_file{path:<|"|>/tmp/foo<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert result.content == "Let me read that file for you."
        assert len(result.tool_calls) == 1

    def test_no_tool_calls(self):
        output = "Hello, how can I help you today?"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is False
        assert result.tool_calls == []
        assert result.content == output

    def test_empty_tool_call_block(self):
        output = "<|tool_call><tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is False
        assert result.tool_calls == []

    def test_tool_call_id_generated(self):
        output = '<|tool_call>call:read_file{path:<|"|>/tmp/a<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        tc = result.tool_calls[0]
        assert "id" in tc
        assert tc["id"].startswith("call_")

    def test_string_with_special_chars(self):
        output = '<|tool_call>call:write{content:<|"|>line1\\nline2<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["content"] == "line1\\nline2"

    def test_deeply_nested_objects(self):
        output = "<|tool_call>call:update{a:{b:{c:1,d:true}}}<tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"a": {"b": {"c": 1, "d": True}}}

    def test_null_value(self):
        output = "<|tool_call>call:clear{target:null}<tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"target": None}

    def test_unicode_emoji_in_args(self):
        output = '<|tool_call>call:search{query:<|"|>hello world \U0001f30d \u4f60\u597d<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"query": "hello world \U0001f30d \u4f60\u597d"}

    def test_braces_inside_string_value(self):
        output = '<|tool_call>call:run{code:<|"|>if (x) { return y; }<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"code": "if (x) { return y; }"}

    def test_quoted_keys(self):
        output = '<|tool_call>call:read{<|"|>path<|"|>:<|"|>/tmp/foo<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"path": "/tmp/foo"}

    def test_think_tags_stripped(self):
        output = '<think>Let me think about this...</think><|tool_call>call:search{query:<|"|>test<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1

    def test_missing_end_delimiter(self):
        """Unclosed tool call block still parses (server fallback path)."""
        output = '<|tool_call>call:read_file{path:<|"|>/tmp/foo<|"|>}'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"path": "/tmp/foo"}

    def test_string_with_colon(self):
        """String containing colon pattern must not be corrupted by bare-key quoting."""
        output = '<|tool_call>call:connect{url:<|"|>host:8080<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"url": "host:8080"}

    def test_string_with_newline_and_quote(self):
        """Real newline and double quote inside string values are JSON-escaped."""
        output = '<|tool_call>call:write{text:<|"|>line1\nline2 said "hello"<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"text": 'line1\nline2 said "hello"'}

    def test_bare_string_value_without_delimiters(self):
        """Nullable type (e.g. ["string", "null"]) makes the template skip the
        <|"|> wrap around string values. The parser must still produce valid
        JSON with the value as a string.
        Reference: llama.cpp PR #21327.
        """
        output = "<|tool_call>call:set_state{domain:light}<tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"domain": "light"}

    def test_bare_string_mixed_with_number_and_bool(self):
        """Bare string value must not interfere with numeric/bool parsing."""
        output = "<|tool_call>call:update{name:alice,count:5,active:true}<tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"name": "alice", "count": 5, "active": True}

    def test_bare_string_preserves_null_and_bool_literals(self):
        """null/true/false must NOT be treated as bare strings."""
        output = (
            "<|tool_call>call:cfg{flag:null,ready:true,done:false,name:bob}<tool_call|>"
        )
        result = self.parser.extract_tool_calls(output)
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"flag": None, "ready": True, "done": False, "name": "bob"}

    def test_bare_string_in_array(self):
        """Enum-without-type: array of bare strings should be quoted per element."""
        output = "<|tool_call>call:filter{tags:[alpha,beta,gamma]}<tool_call|>"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"tags": ["alpha", "beta", "gamma"]}


class TestGemma4ToolParserFallbackForms:
    """Fallback Python-style forms Gemma 4 emits under load (issue #80).

    Under a long system prompt + multi-turn + several tools, Gemma 4 stops using
    the canonical <|"|>-brace form and leaks its call as plain content using
    Python call syntax. These must still parse into tool_calls.
    """

    def setup_method(self):
        self.parser = Gemma4ToolParser()

    def test_e4b_paren_form_with_tool_call_marker(self):
        """e4b: <|tool_call>call:fn(kwargs) — parens instead of braces, no end."""
        output = '<|tool_call>call:radarr_get_movies(search="Dune")'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc["name"] == "radarr_get_movies"
        assert json.loads(tc["arguments"]) == {"search": "Dune"}
        assert result.content is None

    def test_e2b_tool_code_block(self):
        """e2b: ```tool_code\\nfn(kwargs)\\n``` — bare call in a code fence."""
        output = '```tool_code\nradarr_get_movies(search="Dune")\n```'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc["name"] == "radarr_get_movies"
        assert json.loads(tc["arguments"]) == {"search": "Dune"}
        assert result.content is None

    def test_paren_form_mixed_arg_types(self):
        output = '<|tool_call>call:search(query="hello world", limit=10, verbose=False)'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"query": "hello world", "limit": 10, "verbose": False}

    def test_paren_form_paren_inside_string(self):
        """A ) inside a string value must not end the arg list early."""
        output = '<|tool_call>call:run(code="f(x) + g(y)")'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"code": "f(x) + g(y)"}

    def test_tool_code_block_with_content_before(self):
        output = "Let me look that up.\n" '```tool_code\nget_weather(city="Paris")\n```'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert result.content == "Let me look that up."
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"city": "Paris"}

    def test_tool_code_block_multiple_calls(self):
        output = (
            "```tool_code\n"
            'radarr_get_movies(search="Dune")\n'
            'radarr_get_movies(search="Arrival")\n'
            "```"
        )
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 2
        assert json.loads(result.tool_calls[0]["arguments"]) == {"search": "Dune"}
        assert json.loads(result.tool_calls[1]["arguments"]) == {"search": "Arrival"}

    def test_canonical_still_preferred_over_fallback(self):
        """A well-formed brace call must not be double-counted by the fallback."""
        output = '<|tool_call>call:read_file{path:<|"|>/tmp/foo<|"|>}<tool_call|>'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "read_file"

    def test_prose_with_function_mention_is_not_a_call(self):
        """Ordinary prose mentioning a function must stay content."""
        output = "You can call foo() to do that, or use bar(x)."
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is False
        assert result.content == output

    def test_paren_form_id_generated(self):
        output = '<|tool_call>call:ping(host="a")'
        tc = self.parser.extract_tool_calls(output).tool_calls[0]
        assert tc["id"].startswith("call_")

    def test_e2b_unfenced_tool_code_assignment(self):
        """e2b: `tool_code = fn(...)\nprint(tool_code)` — no fence, assignment form.

        Exact output shape observed in live trajectories (2026-06-13).  The parser
        must dispatch the call and leave content=None (the print line is noise).
        """
        output = 'tool_code = radarr_get_movies(search="Dune")\nprint(tool_code)'
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc["name"] == "radarr_get_movies"
        assert json.loads(tc["arguments"]) == {"search": "Dune"}
        assert result.content is None

    def test_e2b_unfenced_tool_code_assignment_mixed_args(self):
        """Unfenced assignment with multiple kwargs of mixed types."""
        output = (
            'tool_code = search_movies(query="Interstellar", limit=5)\nprint(tool_code)'
        )
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert result.tool_calls[0]["name"] == "search_movies"
        assert json.loads(result.tool_calls[0]["arguments"]) == {
            "query": "Interstellar",
            "limit": 5,
        }
        assert result.content is None

    def test_plain_assignment_is_not_a_tool_call(self):
        """An ordinary assignment like `x = foo(y=1)` must NOT be dispatched.

        The `tool_code =` literal is the required anchor; bare variable names
        without it must remain content to avoid false positives in prose.
        """
        output = "x = foo(y=1)"
        result = self.parser.extract_tool_calls(output)
        assert result.tools_called is False
        assert result.content == output


class TestGemma4ToolParserStreaming:
    """Test streaming tool call extraction."""

    def setup_method(self):
        self.parser = Gemma4ToolParser()
        self.parser.reset()

    def test_streaming_no_tool_call(self):
        """Normal text passes through as content."""
        result = self.parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Hello",
            delta_text="Hello",
        )
        assert result == {"content": "Hello"}

    def test_streaming_suppresses_during_tool_call(self):
        """Returns None while inside tool call block (buffering)."""
        r1 = self.parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Sure. ",
            delta_text="Sure. ",
        )
        assert r1 == {"content": "Sure. "}

        r2 = self.parser.extract_tool_calls_streaming(
            previous_text="Sure. ",
            current_text="Sure. <|tool_call>call:read",
            delta_text="<|tool_call>call:read",
        )
        assert r2 is None

        r3 = self.parser.extract_tool_calls_streaming(
            previous_text="Sure. <|tool_call>call:read",
            current_text='Sure. <|tool_call>call:read_file{path:<|"|>/tmp/foo<|"|>}',
            delta_text='_file{path:<|"|>/tmp/foo<|"|>}',
        )
        assert r3 is None

    def test_streaming_emits_on_close(self):
        """Emits structured tool_calls when end delimiter arrives."""
        full_text = (
            'Sure. <|tool_call>call:read_file{path:<|"|>/tmp/foo<|"|>}<tool_call|>'
        )
        result = self.parser.extract_tool_calls_streaming(
            previous_text='Sure. <|tool_call>call:read_file{path:<|"|>/tmp/foo<|"|>}',
            current_text=full_text,
            delta_text="<tool_call|>",
        )
        assert result is not None
        assert "tool_calls" in result
        assert len(result["tool_calls"]) == 1
        tc = result["tool_calls"][0]
        assert tc["function"]["name"] == "read_file"
        assert tc["type"] == "function"
        assert tc["index"] == 0

    @pytest.mark.parametrize("parser_cls", [Gemma4ToolParser, AutoToolParser])
    @pytest.mark.parametrize("separator", ["", "\n"])
    @pytest.mark.parametrize(
        "calls",
        [
            ("call:f{a:1}", "call:f{a:1}", "call:g{a:2}"),
            ("call:f(a=1)", "call:f(a=1)", "call:g(a=2)"),
        ],
        ids=["braces", "parentheses"],
    )
    def test_streaming_sends_each_call_once_under_its_own_index(
        self, parser_cls, separator, calls
    ):
        parser = parser_cls()
        parser.reset()
        deltas = []
        for call in calls:
            deltas += ["<|tool_call>", call[:-2], call[-2:], "<tool_call|>", separator]

        sent = []
        text = ""
        for delta in filter(None, deltas):
            result = parser.extract_tool_calls_streaming(text, text + delta, delta)
            text += delta
            sent += (result or {}).get("tool_calls", [])

        assert [
            (
                tc["index"],
                tc["function"]["name"],
                json.loads(tc["function"]["arguments"]),
            )
            for tc in sent
        ] == [(0, "f", {"a": 1}), (1, "f", {"a": 1}), (2, "g", {"a": 2})]
        assert len({tc["id"] for tc in sent}) == 3

    def test_streaming_paren_form_emits_when_complete(self):
        """e4b paren form has no end delimiter — emit when parens balance."""
        # Partial: parens not yet closed -> suppress.
        r1 = self.parser.extract_tool_calls_streaming(
            previous_text="<|tool_call>call:search",
            current_text='<|tool_call>call:search(query="Du',
            delta_text='(query="Du',
        )
        assert r1 is None

        # Completing delta closes the call -> emit tool_calls.
        r2 = self.parser.extract_tool_calls_streaming(
            previous_text='<|tool_call>call:search(query="Du',
            current_text='<|tool_call>call:search(query="Dune")',
            delta_text='ne")',
        )
        assert r2 is not None
        assert r2["tool_calls"][0]["function"]["name"] == "search"
        assert json.loads(r2["tool_calls"][0]["function"]["arguments"]) == {
            "query": "Dune"
        }

    def test_streaming_paren_form_emits_once(self):
        """Once emitted, later deltas must not re-emit the same call."""
        prev = '<|tool_call>call:search(query="Dune")'
        r = self.parser.extract_tool_calls_streaming(
            previous_text=prev,
            current_text=prev + " ",
            delta_text=" ",
        )
        assert r is None

    def test_streaming_tool_code_block_emits_on_close(self):
        """e2b code-fence form: emit when the fenced call first parses."""
        prev = "```tool_code\nget_weather(city="
        cur = '```tool_code\nget_weather(city="Paris")\n```'
        r = self.parser.extract_tool_calls_streaming(
            previous_text=prev,
            current_text=cur,
            delta_text='"Paris")\n```',
        )
        assert r is not None
        assert r["tool_calls"][0]["function"]["name"] == "get_weather"


class TestGemma4Registration:
    """Test parser registration and flags."""

    def test_registered_in_manager(self):
        from vllm_mlx.tool_parsers import ToolParserManager

        parser_cls = ToolParserManager.get_tool_parser("gemma4")
        assert parser_cls is Gemma4ToolParser

    def test_native_format_false(self):
        assert Gemma4ToolParser.SUPPORTS_NATIVE_TOOL_FORMAT is False

    def test_extra_stop_tokens_declares_tool_response(self):
        """Gemma 4 treats <|tool_response> (id 50) as end-of-generation
        after a tool call. The parser exposes it so the server can merge it
        into the request's stop sequences.
        Reference: llama.cpp PR #21418.
        """
        parser = Gemma4ToolParser()
        assert "<|tool_response>" in parser.extra_stop_tokens

    def test_abstract_parser_default_empty_stop_tokens(self):
        """Other parsers that don't override keep an empty default."""
        from vllm_mlx.tool_parsers.abstract_tool_parser import ToolParser

        assert ToolParser.extra_stop_tokens == []

    def test_merge_helper_adds_parser_extras(self):
        """get_parser_stop_tokens adds the parser's EOG tokens on top of user stops."""
        from vllm_mlx.tool_parsers import get_parser_stop_tokens

        merged = get_parser_stop_tokens("gemma4", ["END"])
        assert "END" in merged
        assert "<|tool_response>" in merged

    def test_merge_helper_dedupes(self):
        """Parser extra tokens already present in user stops aren't duplicated."""
        from vllm_mlx.tool_parsers import get_parser_stop_tokens

        merged = get_parser_stop_tokens("gemma4", ["<|tool_response>"])
        assert merged.count("<|tool_response>") == 1

    def test_merge_helper_unknown_parser_is_passthrough(self):
        """Unknown parser name leaves user stops untouched."""
        from vllm_mlx.tool_parsers import get_parser_stop_tokens

        assert get_parser_stop_tokens("nonexistent_parser_xyz", ["A"]) == ["A"]

    def test_merge_helper_none_parser_is_passthrough(self):
        """No parser name returns user stops as-is."""
        from vllm_mlx.tool_parsers import get_parser_stop_tokens

        assert get_parser_stop_tokens(None, ["A"]) == ["A"]
        assert get_parser_stop_tokens(None, None) == []
        assert Gemma4ToolParser.supports_native_format() is False


def _stream_tool_text(pieces):
    parser = Gemma4ToolParser()
    text, names, previous = "", [], ""
    for piece in pieces:
        current = previous + piece
        result = parser.extract_tool_calls_streaming(previous, current, piece) or {}
        text += result.get("content", "")
        names += [call["function"]["name"] for call in result.get("tool_calls", [])]
        previous = current
    text += (parser.finalize_streaming(previous) or {}).get("content", "")
    return text, names


@pytest.mark.parametrize(
    "output, expected",
    [
        ("Hi <|tool_call>call:f{a:1}<tool_call|>", ("Hi ", ["f"])),
        ("Use ```tool_code\nf(a=1)\n```", ("Use ", ["f"])),
        ("tool_code = f(a=1)\nprint(tool_code)", ("", ["f"])),
        ("<|tool_call>call:f(a=1)<tool_call|>", ("", ["f"])),
        (
            "Hi <|tool_call>call:f{a:1}<tool_call|>\n<|tool_call>call:g{a:2}<tool_call|>",
            ("Hi ", ["f", "g"]),
        ),
        (
            "<|tool_call>call:f(a=1)<tool_call|><|tool_call>call:g(a=2)<tool_call|>",
            ("", ["f", "g"]),
        ),
        ("Hi call:f(a=1)\ncall:g(a=2) bye", ("Hi ", ["f", "g"])),
        ("call:f(a=1) call:g(a=x) call:f(a=1)", ("", ["f", "f"])),
        ("call:f(a=1)\n```tool_code\ng(a=2)\nh()\n```", ("", ["f", "g", "h"])),
        ("call:f(a=1) then call:g(a=", ("", ["f"])),
        ("A ```tool_code block. Done", ("A ```tool_code block. Done", [])),
        ("```py\nprint(1)\n``` call: me", ("```py\nprint(1)\n``` call: me", [])),
    ],
)
def test_streaming_result_does_not_depend_on_the_chunks(output, expected):
    for size in range(1, len(output) + 1):
        pieces = [output[i : i + size] for i in range(0, len(output), size)]
        assert _stream_tool_text(pieces) == expected


@pytest.mark.parametrize(
    "output, expected",
    [
        ("<think>Maybe call:f()</think>Answer", []),
        ("call:lookup() Example: tool_code = book()", ["lookup"]),
        (
            "<|tool_call>call:f()<tool_call|>"
            "<|tool_call>```tool_code\ng()\n```<tool_call|>",
            ["f", "g"],
        ),
        (
            'call:f() <|tool_call>call:get-time{zone:<|"|>call:no()<|"|>}<tool_call|>'
            "\n  tool_code = g()\ncall:f()",
            ["f", "get-time", "g", "f"],
        ),
        ("<think>Maybe call:f()", []),
        ("call:broken(\n<|tool_call>call:get-time{}<tool_call|>", ["get-time"]),
        ('call:f(text="<|tool_call>call:fake{}<tool_call|>")', ["f"]),
        ('call:f(text="</think>")', ["f"]),
        ('call:f()\n```tool_code\ng(text="</think>")\n```', ["f", "g"]),
        ('call:f()<|tool_call>call:g{text:<|"|></think><|"|>}<tool_call|>', ["f", "g"]),
        ("<think><|tool_call>call:f{}<tool_call|></think>Answer", []),
        (
            "<|tool_call>call:f{x:1}<tool_call|>call:g()"
            "<|tool_call>call:f{x:1}<tool_call|>",
            ["f", "g", "f"],
        ),
        ("<|channel>thought\ncall:f()<channel|>call:g()", ["g"]),
        ("<|channel>thought\n</think>Maybe call:f()", []),
        ("<think>call:f()</think>call:f()", ["f"]),
    ],
)
def test_fallback_preserves_source_context(output, expected):
    complete = Gemma4ToolParser().extract_tool_calls(output)
    assert [call["name"] for call in complete.tool_calls] == expected
    for size in range(1, len(output) + 1):
        parser = Gemma4ToolParser()
        sent = []
        for i in range(0, len(output), size):
            delta = output[i : i + size]
            result = parser.extract_tool_calls_streaming(
                output[:i], output[: i + size], delta
            )
            sent.extend((result or {}).get("tool_calls", []))
        assert [
            (
                tc["index"],
                tc["function"]["name"],
                json.loads(tc["function"]["arguments"]),
            )
            for tc in sent
        ] == [
            (i, tc["name"], json.loads(tc["arguments"]))
            for i, tc in enumerate(complete.tool_calls)
        ]


def test_implicit_thought_close_after_plain_delta():
    pieces = ["Maybe ", "call:f()</think>Answer"]
    assert not Gemma4ToolParser().extract_tool_calls("".join(pieces)).tools_called
    assert _stream_tool_text(pieces)[1] == []


@pytest.mark.parametrize(
    "unfinished",
    ["```tool_code\n", "<|tool_call>call:g{", "call:g("],
)
def test_implicit_thought_close_after_incomplete_marker(unfinished):
    output = f"call:f()\n{unfinished}</think>Answer"
    assert not Gemma4ToolParser().extract_tool_calls(output).tools_called
    assert _stream_tool_text([output])[1] == []
    assert _stream_tool_text(["call:", output[5:]])[1] == []
