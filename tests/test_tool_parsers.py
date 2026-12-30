# SPDX-License-Identifier: Apache-2.0
"""Comprehensive tests for tool call parsers."""

import json
import re

import pytest

from vllm_mlx.tool_parsers import (
    AutoToolParser,
    DeepSeekToolParser,
    FunctionaryToolParser,
    Gemma4ToolParser,
    Glm47ToolParser,
    GraniteToolParser,
    HermesToolParser,
    KimiToolParser,
    LlamaToolParser,
    MistralToolParser,
    MuseGlimmerToolParser,
    NemotronToolParser,
    QwenToolParser,
    ToolParserManager,
    xLAMToolParser,
)
from vllm_mlx.tool_parsers.deepseek_v4_tool_parser import TOOL_CALLS_START


class TestToolParserManager:
    """Test the ToolParserManager registry."""

    @pytest.fixture
    def registry(self):
        class Registry(ToolParserManager):
            tool_parsers = {}
            lazy_parsers = {}

        return Registry

    @pytest.mark.parametrize("names", ["custom", ["custom", "alias"]])
    @pytest.mark.parametrize("decorator", [False, True])
    def test_registration_preserves_subclass_identity(self, registry, names, decorator):
        class CustomParser(QwenToolParser):
            pass

        if decorator:
            registered = registry.register_module(names)(CustomParser)
        else:
            registered = registry.register_module(names, CustomParser)

        assert registered is CustomParser
        for name in [names] if isinstance(names, str) else names:
            assert registry.get_tool_parser(name) is CustomParser
            assert type(registry.get_tool_parser(name)()) is CustomParser

    def test_explicit_none_returns_reusable_decorator(self, registry):
        decorator = registry.register_module("custom", None, False)
        assert decorator(QwenToolParser) is QwenToolParser
        with pytest.raises(KeyError, match="Parser 'custom' is already registered"):
            decorator(HermesToolParser)
        assert registry.get_tool_parser("custom") is QwenToolParser

    @pytest.mark.parametrize("decorator", [False, True])
    def test_force_false_collision_preserves_prior_alias_registrations(
        self, registry, decorator
    ):
        registry.register_module("taken", QwenToolParser)
        names = ["before", "taken", "after"]

        with pytest.raises(KeyError, match="Parser 'taken' is already registered"):
            if decorator:
                registry.register_module(names, force=False)(HermesToolParser)
            else:
                registry.register_module(names, HermesToolParser, False)

        assert registry.get_tool_parser("before") is HermesToolParser
        assert registry.get_tool_parser("taken") is QwenToolParser
        with pytest.raises(KeyError):
            registry.get_tool_parser("after")

    @pytest.mark.parametrize("decorator", [False, True])
    @pytest.mark.parametrize("force", [None, True])
    def test_registration_replaces_collisions_when_forced(
        self, registry, decorator, force
    ):
        registry.register_module("custom", QwenToolParser)
        kwargs = {} if force is None else {"force": force}
        if decorator:
            registered = registry.register_module("custom", **kwargs)(HermesToolParser)
        else:
            registered = registry.register_module("custom", HermesToolParser, **kwargs)
        assert registered is HermesToolParser
        assert registry.get_tool_parser("custom") is HermesToolParser

    def test_direct_registration_rejects_non_parser_class(self, registry):
        with pytest.raises(TypeError, match="module must be subclass of ToolParser"):
            registry.register_module("invalid", dict)
        assert registry.list_registered() == []

    def test_lazy_registration_caches_validated_class(self, registry):
        registry.register_lazy_module(
            "lazy", "vllm_mlx.tool_parsers.qwen_tool_parser", "QwenToolParser"
        )
        assert registry.list_registered() == ["lazy"]
        assert registry.tool_parsers == {}
        assert registry.get_tool_parser("lazy") is QwenToolParser
        assert registry.tool_parsers == {"lazy": QwenToolParser}

        registry.register_lazy_module("lazy", "nonexistent_parser_module", "Missing")
        assert registry.get_tool_parser("lazy") is QwenToolParser

    @pytest.mark.parametrize(
        "module_path, class_name, cause",
        [
            ("json", "JSONDecoder", TypeError),
            ("json", "loads", TypeError),
            ("json", "Missing", AttributeError),
            ("nonexistent_parser_module", "Missing", ModuleNotFoundError),
        ],
    )
    def test_lazy_registration_wraps_import_and_subclass_failures(
        self, registry, module_path, class_name, cause
    ):
        registry.register_lazy_module("invalid", module_path, class_name)
        with pytest.raises(
            ImportError, match="Failed to import tool parser 'invalid'"
        ) as exc:
            registry.get_tool_parser("invalid")
        assert isinstance(exc.value.__cause__, cause)
        assert registry.tool_parsers == {}

    def test_list_registered(self):
        """Test that all expected parsers are registered."""
        parsers = ToolParserManager.list_registered()
        expected = [
            "auto",
            "mistral",
            "qwen",
            "llama",
            "hermes",
            "deepseek",
            "kimi",
            "granite",
            "nemotron",
            "xlam",
            "functionary",
            "gemma4",
        ]
        for p in expected:
            assert p in parsers, f"Parser '{p}' not found"

    def test_get_tool_parser_by_name(self):
        """Test getting parsers by name."""
        test_cases = [
            ("mistral", MistralToolParser),
            ("qwen", QwenToolParser),
            ("qwen3", QwenToolParser),
            ("llama", LlamaToolParser),
            ("llama3", LlamaToolParser),
            ("llama4", LlamaToolParser),
            ("auto", AutoToolParser),
            ("deepseek", DeepSeekToolParser),
            ("deepseek_v3", DeepSeekToolParser),
            ("deepseek_r1", DeepSeekToolParser),
            ("kimi", KimiToolParser),
            ("kimi_k2", KimiToolParser),
            ("moonshot", KimiToolParser),
            ("granite", GraniteToolParser),
            ("granite3", GraniteToolParser),
            ("nemotron", NemotronToolParser),
            ("nemotron3", NemotronToolParser),
            ("xlam", xLAMToolParser),
            ("functionary", FunctionaryToolParser),
            ("meetkai", FunctionaryToolParser),
            ("hermes", HermesToolParser),
            ("nous", HermesToolParser),
            ("gemma4", Gemma4ToolParser),
        ]
        for name, expected_cls in test_cases:
            parser_cls = ToolParserManager.get_tool_parser(name)
            assert parser_cls == expected_cls, f"Parser '{name}' returned wrong class"

    def test_get_unknown_parser_raises(self):
        """Test that unknown parser raises KeyError."""
        with pytest.raises(KeyError):
            ToolParserManager.get_tool_parser("unknown_parser")

    def test_parser_instantiation(self):
        """Test that all parsers can be instantiated without tokenizer."""
        for name in [
            "auto",
            "mistral",
            "qwen",
            "llama",
            "hermes",
            "deepseek",
            "kimi",
            "granite",
            "nemotron",
            "xlam",
            "functionary",
        ]:
            parser_cls = ToolParserManager.get_tool_parser(name)
            parser = parser_cls()  # Should not raise
            assert parser is not None


class TestMistralToolParser:
    """Test the Mistral tool parser."""

    @pytest.fixture
    def parser(self):
        return MistralToolParser()

    def test_old_format_single(self, parser):
        """Test parsing old Mistral format with single tool call."""
        text = '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Paris"

    def test_old_format_multiple(self, parser):
        """Test parsing old Mistral format with multiple tool calls."""
        text = '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "get_time", "arguments": {"timezone": "UTC"}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "get_weather"
        assert result.tool_calls[1]["name"] == "get_time"

    def test_new_format(self, parser):
        """Test parsing new Mistral format."""
        text = '[TOOL_CALLS]get_weather{"city": "London"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_args_token_format(self, parser):
        """Test parsing the newest Mistral format with an explicit [ARGS]
        marker between the function name and its arguments, used by Ministral
        3 and Devstral Small 2 (Dec 2025) tokenizers — confirmed directly in
        their chat_template.jinja: '[TOOL_CALLS]' + name + '[ARGS]' + args.

        Regression test: without recognizing the marker, the name previously
        came back as "get_weather[ARGS]" instead of "get_weather".
        """
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Paris"

    def test_args_token_inside_json_arguments_uses_brace_boundary(self, parser):
        """The [ARGS] marker is only the name/arguments boundary when it
        comes before the first `{`. A legacy-format call whose JSON arguments
        contain the literal "[ARGS]" substring must keep the `{` boundary."""
        text = '[TOOL_CALLS]get_weather{"k": "[ARGS]"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["k"] == "[ARGS]"

    def test_marker_inside_json_string_does_not_forge_call(self, parser):
        """A [TOOL_CALLS] marker inside a quoted JSON string value is
        argument data, not a new call — it must never split into a second
        dispatchable tool call."""
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "[TOOL_CALLS]rm"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "[TOOL_CALLS]rm"

    def test_args_token_rejects_non_json_arguments(self, parser):
        """The [ARGS] format must not emit calls whose arguments do not
        parse as JSON — rejecting beats dispatching corrupted arguments."""
        text = "[TOOL_CALLS]get_weather[ARGS]not-json"
        result = parser.extract_tool_calls(text)

        assert not result.tools_called

    def test_no_tool_call(self, parser):
        """Test that regular text is not parsed as tool call."""
        text = "Hello, how can I help you today?"
        result = parser.extract_tool_calls(text)

        assert not result.tools_called
        assert result.content == text

    def test_content_with_tool_call(self, parser):
        """Test content before tool call is preserved."""
        text = 'Let me check the weather for you.[TOOL_CALLS] [{"name": "get_weather", "arguments": {}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.content == "Let me check the weather for you."

    def test_odd_quotes_in_prose_before_marker(self, parser):
        """Prose before the first [TOOL_CALLS] marker is not JSON. An odd
        number of double quotes in that prose must not leave the marker
        treated as inside a string (which would hide the call entirely)."""
        text = (
            'The column is called "id.[TOOL_CALLS]get_schema[ARGS]' '{"table":"users"}'
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_schema"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"table": "users"}

    def test_odd_quotes_in_prose_legacy_format(self, parser):
        """Same odd-quote prose guard for the legacy `{` boundary format."""
        text = 'The column is called "id.[TOOL_CALLS]get_schema' '{"table":"users"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_schema"


class TestQwenToolParser:
    """Test the Qwen tool parser."""

    @pytest.fixture
    def parser(self):
        return QwenToolParser()

    def test_xml_format(self, parser):
        """Test parsing Qwen XML format."""
        text = '<tool_call>{"name": "calculate", "arguments": {"x": 1, "y": 2}}</tool_call>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "calculate"

    def test_bracket_format(self, parser):
        """Test parsing Qwen bracket format (Qwen3 style)."""
        text = '[Calling tool: add({"a": 5, "b": 3})]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "add"

    def test_multiple_xml_calls(self, parser):
        """Test multiple XML tool calls."""
        text = '<tool_call>{"name": "func1", "arguments": {}}</tool_call><tool_call>{"name": "func2", "arguments": {}}</tool_call>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "I can help you with that question."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestQwenStreamingCallIdentity:
    @pytest.mark.parametrize(
        "call",
        [
            '<tool_call>{"name":"read","arguments":{"path":"input.txt"}}</tool_call>',
            '[Calling tool: read({"path":"input.txt"})]',
        ],
    )
    def test_completed_calls_are_emitted_once_across_trailing_chunks(self, call):
        parser = QwenToolParser()
        text = ""
        calls = []
        # Two identical calls are distinct invocations. Include a split closing
        # marker, trailing whitespace, and the engine's final empty delta.
        for chunk in [call[:-2], call[-2:], "\n", "", call, "\n", ""]:
            previous = text
            text += chunk
            delta = parser.extract_tool_calls_streaming(previous, text, chunk)
            calls.extend((delta or {}).get("tool_calls", []))
        assert [item["index"] for item in calls] == [0, 1]
        assert len({item["id"] for item in calls}) == 2
        for item in calls:
            assert item["function"]["name"] == "read"
            assert json.loads(item["function"]["arguments"]) == {"path": "input.txt"}

        parser.reset()
        delta = parser.extract_tool_calls_streaming("", call, call)
        assert [item["index"] for item in delta["tool_calls"]] == [0]


class TestLlamaToolParser:
    """Test the Llama tool parser."""

    @pytest.fixture
    def parser(self):
        return LlamaToolParser()

    def test_function_format(self, parser):
        """Test parsing Llama function format."""
        text = '<function=multiply>{"x": 3, "y": 4}</function>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "multiply"

    def test_multiple_functions(self, parser):
        """Test parsing multiple function calls."""
        text = '<function=add>{"a": 1}</function><function=multiply>{"x": 3}</function>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "add"
        assert result.tool_calls[1]["name"] == "multiply"

    def test_content_with_function(self, parser):
        """Test content before function call."""
        text = 'Computing result<function=calc>{"n": 5}</function>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.content == "Computing result"

    # ------------------------------------------------------------------
    # Tests for the python-tag and bare-JSON formats. The legacy
    # `<function=name>{...}</function>` format above still works; these
    # cover the additional shapes Llama 3.1+ / 3.3 / 4 actually emit at
    # inference time.
    # ------------------------------------------------------------------

    def test_python_tag_json_format(self, parser):
        """Llama 3.1+ / 4 canonical: <|python_tag|>{name, parameters}."""
        text = '<|python_tag|>{"name": "read_file", "parameters": {"path": "foo.py"}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "read_file"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"path": "foo.py"}

    def test_python_tag_arguments_alias(self, parser):
        """Same wire shape with `arguments` instead of `parameters`."""
        text = '<|python_tag|>{"name": "run_command", "arguments": {"cmd": "ls"}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "run_command"
        assert json.loads(result.tool_calls[0]["arguments"]) == {"cmd": "ls"}

    def test_python_tag_multiple_calls(self, parser):
        """Two python_tag calls in one response."""
        text = (
            '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}'
            '<|python_tag|>{"name": "read_file", "parameters": {"path": "b.py"}}'
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2

    def test_python_tag_semicolon_separated_calls(self, parser):
        """vLLM's Llama format separates multiple JSON calls with semicolons."""
        text = (
            '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}; '
            '{"name": "read_file", "parameters": {"path": "b.py"}}'
        )

        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert [call["name"] for call in result.tool_calls] == [
            "read_file",
            "read_file",
        ]
        assert result.content is None

    def test_bare_json_semicolon_separated_calls(self, parser):
        """Bare Llama JSON can contain semicolon-separated calls."""
        text = (
            '{"name": "first", "parameters": {}}; '
            '{"name": "second", "parameters": {}}'
        )

        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert [call["name"] for call in result.tool_calls] == ["first", "second"]
        assert result.content is None

    def test_mixed_formats_preserve_source_order(self, parser):
        """Legacy and tagged calls must stay in their original order."""
        text = (
            '<function=legacy>{"value": 1}</function>'
            '<|python_tag|>{"name": "modern", "parameters": {}}'
        )

        result = parser.extract_tool_calls(text)

        assert [call["name"] for call in result.tool_calls] == ["legacy", "modern"]

    @pytest.mark.parametrize("parameters", [None, True, "hello"])
    def test_python_tag_arguments_are_always_json(self, parser, parameters):
        """The OpenAI arguments field must contain valid JSON for any value."""
        text = "<|python_tag|>" + json.dumps(
            {"name": "inspect", "parameters": parameters}
        )

        result = parser.extract_tool_calls(text)

        assert json.loads(result.tool_calls[0]["arguments"]) == parameters

    def test_bare_json_format(self, parser):
        """Llama 3.3: bare {type, name, parameters} JSON envelope, no marker."""
        text = '{"type": "function", "name": "read_file", "parameters": {"path": "foo.py"}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "read_file"
        assert json.loads(result.tool_calls[0]["arguments"]) == {"path": "foo.py"}

    def test_bare_json_without_type(self, parser):
        """Bare JSON envelope without the `type` field still parses."""
        text = '{"name": "grep", "parameters": {"pattern": "TODO"}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "grep"

    def test_plain_text_is_not_a_tool_call(self, parser):
        """Plain text without any marker or JSON envelope must NOT be flagged."""
        text = "I cannot find the file you mentioned."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called
        assert result.tool_calls == []
        assert result.content == text

    def test_non_tool_json_is_not_a_tool_call(self, parser):
        """Bare JSON that lacks the `name`+`parameters` shape must NOT be flagged."""
        text = '{"value": 42, "summary": "computed"}'
        result = parser.extract_tool_calls(text)

        assert not result.tools_called

    def test_python_tag_takes_precedence_over_bare_json(self, parser):
        """When a python_tag call is present, the bare-JSON path is skipped to
        avoid double-counting."""
        text = '<|python_tag|>{"name": "read_file", "parameters": {"path": "foo.py"}}'
        result = parser.extract_tool_calls(text)

        assert len(result.tool_calls) == 1

    # ------------------------------------------------------------------
    # Streaming tests. Each test drives ``extract_tool_calls_streaming``
    # incrementally with the chunks the runtime would deliver and checks
    # that the parser buffers until the call(s) parse, then emits exactly
    # once. Plain assistant content must still stream per chunk.
    # ------------------------------------------------------------------

    def _stream(self, parser, chunks):
        """Drive the streaming parser with successive deltas; return the list
        of non-``None`` events it emits."""
        events = []
        prev = ""
        for delta in chunks:
            curr = prev + delta
            ev = parser.extract_tool_calls_streaming(prev, curr, delta)
            if ev is not None:
                events.append(ev)
            prev = curr
        return events

    def test_streaming_xml_format_still_works(self, parser):
        """Existing legacy XML behaviour must not regress."""
        chunks = [
            '<function=read_file>{"path": "',
            "foo.py",
            '"}</function>',
        ]
        events = self._stream(parser, chunks)
        # Only the final chunk (containing </function>) emits a tool_calls event;
        # the preceding chunks return None while we buffer.
        tool_events = [e for e in events if "tool_calls" in e]
        content_events = [e for e in events if "content" in e]
        assert len(tool_events) == 1
        assert tool_events[0]["tool_calls"][0]["function"]["name"] == "read_file"
        assert content_events == []

    def test_streaming_python_tag_emits_tool_call(self, parser):
        """Llama 3.1+/4 python_tag format streams through cleanly without
        leaking the JSON payload as assistant content."""
        chunks = [
            "<|python_tag|>",
            '{"name": "run_command", ',
            '"parameters": {"cmd": "',
            'ls"}}',
        ]
        events = self._stream(parser, chunks)
        tool_events = [e for e in events if "tool_calls" in e]
        content_events = [e for e in events if "content" in e]
        assert len(tool_events) == 1
        assert tool_events[0]["tool_calls"][0]["function"]["name"] == "run_command"
        # Critical: none of the JSON payload should have been streamed
        # back to the client as assistant content.
        assert content_events == []

    def test_streaming_bare_json_emits_tool_call(self, parser):
        """Llama 3.3 bare-JSON envelope must also be detected without a
        leading marker — the discriminator is the ``"name"`` field."""
        chunks = [
            '{"type": "function", ',
            '"name": "read_file", ',
            '"parameters": {"path": "foo.py"}}',
        ]
        events = self._stream(parser, chunks)
        tool_events = [e for e in events if "tool_calls" in e]
        content_events = [e for e in events if "content" in e]
        assert len(tool_events) == 1
        assert tool_events[0]["tool_calls"][0]["function"]["name"] == "read_file"
        assert content_events == []

    def test_streaming_multiple_python_tag_calls_emit_each_once(self, parser):
        """Sequential python-tag calls must not replay completed calls."""
        chunks = [
            '<|python_tag|>{"name": "first", "parameters": {}}',
            "<|python_tag|>",
            '{"name": "second", "parameters": {}}',
        ]

        events = self._stream(parser, chunks)
        calls = [call for event in events for call in event.get("tool_calls", [])]

        assert [call["index"] for call in calls] == [0, 1]
        assert [call["function"]["name"] for call in calls] == ["first", "second"]

    def test_streaming_semicolon_calls_emit_each_once(self, parser):
        """Single-tag semicolon calls must stream without leaking separators."""
        chunks = [
            '<|python_tag|>{"name": "first", "parameters": {}}',
            "; ",
            '{"name": "second", "parameters": {}}',
        ]

        events = self._stream(parser, chunks)
        calls = [call for event in events for call in event.get("tool_calls", [])]
        content = "".join(event.get("content", "") for event in events)

        assert [call["index"] for call in calls] == [0, 1]
        assert [call["function"]["name"] for call in calls] == ["first", "second"]
        assert content == ""

    def test_streaming_bare_semicolon_calls_emit_each_once(self, parser):
        """Bare semicolon calls must stream once and without separators."""
        chunks = [
            '{"name": "first", "parameters": {}}',
            "; ",
            '{"name": "second", "parameters": {}}',
        ]

        events = self._stream(parser, chunks)
        calls = [call for event in events for call in event.get("tool_calls", [])]

        assert [call["index"] for call in calls] == [0, 1]
        assert [call["function"]["name"] for call in calls] == ["first", "second"]
        assert "".join(event.get("content", "") for event in events) == ""

    def test_streaming_mixed_formats_emit_in_source_order(self, parser):
        """Adding a tagged call after XML must not replay the XML call."""
        chunks = [
            '<function=legacy>{"value": 1}</function>',
            '<|python_tag|>{"name": "modern", "parameters": {}}',
        ]

        events = self._stream(parser, chunks)
        calls = [call for event in events for call in event.get("tool_calls", [])]

        assert [call["index"] for call in calls] == [0, 1]
        assert [call["function"]["name"] for call in calls] == ["legacy", "modern"]

    def test_streaming_non_tool_json_flushes_buffered_content(self, parser):
        """A leading brace that becomes ordinary JSON must not lose content."""
        chunks = ["{", '"value": 42}']

        events = self._stream(parser, chunks)

        assert events == [{"content": '{"value": 42}'}]

    def test_streaming_non_tool_json_never_duplicates_content(self, parser):
        """Once ordinary JSON is flushed, later chunks emit only new bytes."""
        chunks = ["{", '"value":', " 42", "}"]

        events = self._stream(parser, chunks)

        assert "".join(event.get("content", "") for event in events) == (
            '{"value": 42}'
        )

    def test_streaming_type_first_non_tool_json_flushes_content(self, parser):
        """A complete type-first object without a tool payload remains content."""
        chunks = ['{"type": ', '"summary", ', '"value": 42}']

        events = self._stream(parser, chunks)

        assert events == [{"content": '{"type": "summary", "value": 42}'}]

    @pytest.mark.parametrize(
        "chunks",
        [
            ['{"name": "Alice"}', " is a person."],
            ['{"type": "summary"} trailing prose'],
        ],
    )
    def test_streaming_non_tool_json_keeps_trailing_content(self, parser, chunks):
        """A completed non-tool object must switch to content passthrough."""
        events = self._stream(parser, chunks)

        assert "".join(event.get("content", "") for event in events) == "".join(chunks)

    def test_streaming_keeps_content_around_completed_call(self, parser):
        """Content sharing a delta with a call must remain visible."""
        chunks = ['Before <|python_tag|>{"name": "read", "parameters": {}} After']

        events = self._stream(parser, chunks)

        assert len(events) == 1
        assert events[0]["content"] == "Before  After"
        assert events[0]["tool_calls"][0]["function"]["name"] == "read"

    def test_streaming_finalizer_restores_incomplete_bare_json(self, parser):
        """Ambiguous JSON at EOF must fall back to assistant content."""
        text = '{"name": "Alice"'

        assert parser.finalize_streaming(text) == {"content": text}

    def test_streaming_finalizer_hides_incomplete_tagged_call(self, parser):
        """Incomplete protocol markup must not leak when the stream ends."""
        text = '<|python_tag|>{"name": "read"'

        assert parser.finalize_streaming(text) == {"content": ""}

    def test_streaming_plain_text_streams_as_content(self, parser):
        """Plain assistant text without a tool marker must stream per chunk
        as ``{"content": delta_text}``."""
        chunks = ["I will ", "look at ", "foo.py for you."]
        events = self._stream(parser, chunks)
        assert all("content" in e for e in events)
        assert [e["content"] for e in events] == chunks


class TestHermesToolParser:
    """Test the Hermes tool parser."""

    @pytest.fixture
    def parser(self):
        return HermesToolParser()

    def test_tool_call_format(self, parser):
        """Test parsing Hermes format."""
        text = (
            '<tool_call>{"name": "search", "arguments": {"query": "test"}}</tool_call>'
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "search"

    def test_with_reasoning(self, parser):
        """Test with reasoning block."""
        text = '<tool_call_reasoning>I need to search for this</tool_call_reasoning><tool_call>{"name": "search", "arguments": {}}</tool_call>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert "Reasoning" in (result.content or "")


class TestDeepSeekToolParser:
    """Test the DeepSeek tool parser."""

    @pytest.fixture
    def parser(self):
        return DeepSeekToolParser()

    def test_deepseek_format(self, parser):
        """Test parsing DeepSeek V3 format."""
        text = """<｜tool▁calls▁begin｜>
<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Tokyo"}
```<｜tool▁call▁end｜>
<｜tool▁calls▁end｜>"""
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_multiple_calls(self, parser):
        """Test multiple DeepSeek tool calls."""
        text = """<｜tool▁calls▁begin｜>
<｜tool▁call▁begin｜>function<｜tool▁sep｜>func1
```json
{"a": 1}
```<｜tool▁call▁end｜>
<｜tool▁call▁begin｜>function<｜tool▁sep｜>func2
```json
{"b": 2}
```<｜tool▁call▁end｜>
<｜tool▁calls▁end｜>"""
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2

    def test_content_before_tools(self, parser):
        """Test content before tool calls is preserved."""
        text = """Let me help you with that.<｜tool▁calls▁begin｜>
<｜tool▁call▁begin｜>function<｜tool▁sep｜>search
```json
{}
```<｜tool▁call▁end｜>
<｜tool▁calls▁end｜>"""
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.content == "Let me help you with that."

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "Here is my response without any tool calls."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestKimiToolParser:
    """Test the Kimi tool parser."""

    @pytest.fixture
    def parser(self):
        return KimiToolParser()

    def test_kimi_format(self, parser):
        """Test parsing Kimi K2 format."""
        text = """<|tool_calls_section_begin|>
<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"city": "Beijing"}<|tool_call_end|>
<|tool_calls_section_end|>"""
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_simple_function_name(self, parser):
        """Test with simple function name (no functions. prefix)."""
        text = (
            "<|tool_call_begin|>search:0<|tool_call_argument_begin|>{}<|tool_call_end|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "I'll answer your question directly."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestGraniteToolParser:
    """Test the Granite tool parser."""

    @pytest.fixture
    def parser(self):
        return GraniteToolParser()

    def test_granite_30_format(self, parser):
        """Test parsing Granite 3.0 format."""
        text = (
            '<|tool_call|>[{"name": "calculate", "arguments": {"expression": "2+2"}}]'
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "calculate"

    def test_granite_31_format(self, parser):
        """Test parsing Granite 3.1 format."""
        text = '<tool_call>[{"name": "search", "arguments": {"query": "test"}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_multiple_calls(self, parser):
        """Test multiple tool calls."""
        text = '<|tool_call|>[{"name": "func1", "arguments": {}}, {"name": "func2", "arguments": {}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "The answer is 42."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestNemotronToolParser:
    """Test the Nemotron tool parser."""

    @pytest.fixture
    def parser(self):
        return NemotronToolParser()

    def test_parameter_format(self, parser):
        """Test parsing Nemotron parameter format."""
        text = "<tool_call><function=get_weather><parameter=city>Paris</parameter><parameter=units>celsius</parameter></function></tool_call>"
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Paris"
        assert args["units"] == "celsius"

    def test_json_format(self, parser):
        """Test parsing Nemotron with JSON arguments."""
        text = '<tool_call><function=calculate>{"expression": "2*3"}</function></tool_call>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "calculate"

    def test_multiple_calls(self, parser):
        """Test multiple Nemotron tool calls."""
        text = "<tool_call><function=func1><parameter=a>1</parameter></function></tool_call><tool_call><function=func2><parameter=b>2</parameter></function></tool_call>"
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "Here is the information you requested."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestXLAMToolParser:
    """Test the xLAM tool parser."""

    @pytest.fixture
    def parser(self):
        return xLAMToolParser()

    def test_json_array(self, parser):
        """Test parsing JSON array format."""
        text = '[{"name": "search", "arguments": {"query": "AI"}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_code_block(self, parser):
        """Test parsing markdown code block."""
        text = '```json\n[{"name": "calculate", "arguments": {"x": 5}}]\n```'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "calculate"

    def test_after_think(self, parser):
        """Test parsing after </think> tag."""
        text = (
            '<think>Let me search for this</think>[{"name": "search", "arguments": {}}]'
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_tool_calls_tag(self, parser):
        """Test [TOOL_CALLS] tag format."""
        text = '[TOOL_CALLS][{"name": "func", "arguments": {}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "I don't need to use any tools for this."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestFunctionaryToolParser:
    """Test the Functionary tool parser."""

    @pytest.fixture
    def parser(self):
        return FunctionaryToolParser()

    def test_recipient_format(self, parser):
        """Test parsing Functionary v3 recipient format."""
        text = '<|from|>assistant\n<|recipient|>get_weather\n<|content|>{"city": "NYC"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_function_format(self, parser):
        """Test parsing function format."""
        text = '<function=search>{"query": "test"}</function>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_json_array(self, parser):
        """Test parsing JSON array."""
        text = '[{"name": "func1", "arguments": {}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "Let me explain that to you."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called


class TestAutoToolParser:
    """Test the auto-detecting tool parser."""

    @pytest.fixture
    def parser(self):
        return AutoToolParser()

    def test_detects_mistral(self, parser):
        """Test auto detection of Mistral format."""
        text = '[TOOL_CALLS] [{"name": "search", "arguments": {}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_detects_qwen_xml(self, parser):
        """Test auto detection of Qwen XML format."""
        text = '<tool_call>{"name": "calculate", "arguments": {}}</tool_call>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "calculate"

    def test_detects_qwen_bracket(self, parser):
        """Test auto detection of Qwen bracket format."""
        text = '[Calling tool: add({"a": 1})]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "add"

    def test_detects_bare_bracket(self, parser):
        """Test auto detection of bare bracket format."""
        text = '[read({"file_path": "/tmp/test.py"})]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "read"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["file_path"] == "/tmp/test.py"

    def test_detects_glm47_with_args(self, parser):
        """GLM-4.7's native <tool_call>name\\n<arg_key> format (captured from
        a real GLM-4.7-Flash response) must be recognized via delegation to
        Glm47ToolParser."""
        text = (
            "I'll run the `ls` command in the current directory and count "
            "the files for you.\n<tool_call>Bash\n<arg_key>command</arg_key>"
            "<arg_value>ls</arg_value>\n</tool_call>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "Bash"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["command"] == "ls"

    def test_detects_glm47_zero_args(self, parser):
        """GLM-4.7 no-arg native form: <tool_call>name</tool_call>."""
        text = "<tool_call>get_current_time</tool_call>"
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_current_time"

    def test_qwen_xml_blob_not_misrouted_to_glm47(self, parser):
        """Regression: Qwen/Hermes's JSON-blob
        <tool_call>{...}</tool_call> format must NOT be swallowed by the
        GLM detour — it opens with '{', not a bare identifier, so the GLM
        native-pattern gate must not match it, and it must still resolve
        via the existing Qwen/Hermes XML pattern."""
        text = '<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "Bash"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["command"] == "ls"

    @pytest.mark.parametrize("streaming", [False, True])
    def test_qwen_argument_glm_markup_is_not_a_tool_call(self, parser, streaming):
        """Native markup inside a JSON argument must remain literal text."""
        arguments = {
            "path": "example.txt",
            "content": "<tool_call>Bash</tool_call>",
        }
        text = (
            "<tool_call>"
            + json.dumps({"name": "write_file", "arguments": arguments})
            + "</tool_call>"
        )
        request = {
            "tools": [
                {"type": "function", "function": {"name": name}}
                for name in ("write_file", "Bash")
            ]
        }

        if streaming:
            result = parser.extract_tool_calls_streaming(
                "", text, text, request=request
            )
            assert result is not None
            calls = [call["function"] for call in result["tool_calls"]]
        else:
            result = parser.extract_tool_calls(text, request)
            assert result.tools_called
            calls = result.tool_calls

        assert len(calls) == 1
        assert calls[0]["name"] == "write_file"
        assert json.loads(calls[0]["arguments"]) == arguments

    def test_detects_llama(self, parser):
        """Test auto detection of Llama format."""
        text = '<function=multiply>{"x": 2}</function>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "multiply"

    def test_detects_nemotron(self, parser):
        """Test auto detection of Nemotron format."""
        text = "<tool_call><function=search><parameter=q>test</parameter></function></tool_call>"
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "search"

    def test_nemotron_parameters_keep_json_types(self, parser):
        """Qwen3-Coder/Nemotron parameter values parse as JSON, as in the nemotron parser."""
        text = (
            "<tool_call>\n<function=search>\n"
            "<parameter=query>\nمرحبا\n</parameter>\n"
            "<parameter=limit>\n5\n</parameter>\n"
            "<parameter=exact>\ntrue\n</parameter>\n"
            '<parameter=filters>\n{"lang": "ar"}\n</parameter>\n'
            "</function>\n</tool_call>"
        )

        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert json.loads(result.tool_calls[0]["arguments"]) == {
            "query": "مرحبا",
            "limit": 5,
            "exact": True,
            "filters": {"lang": "ar"},
        }

    def test_streaming_nemotron_parameters_keep_json_types(self, parser):
        """The streaming fallback parser must not turn typed values into strings."""
        chunks = [
            "<tool_call>\n",
            "<function=search>\n",
            "<parameter=limit>\n5\n</parameter>\n",
            '<parameter=filters>\n{"lang": "ar"}\n</parameter>\n',
            "</function>\n",
            "</tool_call>",
        ]
        accumulated = ""
        arguments = None
        for chunk in chunks:
            previous = accumulated
            accumulated += chunk
            result = parser.extract_tool_calls_streaming(previous, accumulated, chunk)
            if result and "tool_calls" in result:
                arguments = result["tool_calls"][0]["function"]["arguments"]

        assert arguments is not None
        assert json.loads(arguments) == {"limit": 5, "filters": {"lang": "ar"}}

    @pytest.mark.parametrize("mode", ["complete", "streaming", "finalize"])
    def test_nemotron_declared_strings_preserve_parameter_text(self, parser, mode):
        strings = {
            "zip": "10001",
            "flag": "true",
            "code": "007",
            "decimal": "1.0",
            "exponent": "1e5",
            "literal": ' "text" ',
        }
        properties = {key: {"type": "string"} for key in strings}
        properties["count"] = {"type": "integer"}
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "parameters": {"properties": properties},
                    },
                }
            ]
        }
        prefix = (
            "<tool_call><function=search>"
            + "".join(
                f"<parameter={key}>\n{value}\n</parameter>"
                for key, value in strings.items()
            )
            + "<parameter=count>3</parameter><parameter=extra>"
        )
        # A literal DSML opener is held until finalization can release it.
        extra = TOOL_CALLS_START if mode == "finalize" else "[true, null]"
        suffix = f"{extra}</parameter></function></tool_call>"

        if mode == "complete":
            result = parser.extract_tool_calls(prefix + suffix, request)
            arguments = result.tool_calls[0]["arguments"]
        else:
            parser.extract_tool_calls_streaming("", prefix, prefix, request=request)
            result = parser.extract_tool_calls_streaming(
                prefix, prefix + suffix, suffix, request=request
            )
            if mode == "finalize":
                result = parser.finalize_streaming(prefix + suffix)
            arguments = result["tool_calls"][0]["function"]["arguments"]

        assert json.loads(arguments) == {
            **strings,
            "count": 3,
            "extra": extra if mode == "finalize" else [True, None],
        }

    @pytest.mark.parametrize(
        "schema",
        [
            {"type": ["string", "null"]},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"oneOf": [{"type": "null"}, {"type": "string"}]},
            {"anyOf": [{"$ref": "#/$defs/Zip"}, {"type": "null"}]},
            {"allOf": [{"type": ["string", "null"]}]},
        ],
    )
    @pytest.mark.parametrize(
        "text, expected", [("10001", "10001"), ("true", "true"), ("null", None)]
    )
    def test_nemotron_optional_string_keeps_its_text(
        self, parser, schema, text, expected
    ):
        """Optional strings stay text, and only a bare null means no value."""
        parameters = {
            "properties": {"zip": schema},
            "$defs": {"Zip": {"type": "string", "enum": ["10001", "true"]}},
        }
        function = {"name": "f", "parameters": parameters}
        result = parser.extract_tool_calls(
            f"<tool_call>\n<function=f>\n<parameter=zip>\n{text}\n</parameter>\n"
            "</function>\n</tool_call>",
            {"tools": [{"type": "function", "function": function}]},
        )

        assert json.loads(result.tool_calls[0]["arguments"]) == {"zip": expected}

    @pytest.mark.parametrize(
        "schema, text, expected",
        [
            ({"type": "string"}, "\n", "\n"),
            ({"type": "string"}, "\n\n", ""),
            ({"type": "string"}, "", ""),
            ({"enum": ["3.9", "3.10"]}, "3.10", "3.10"),
            ({"const": "007"}, "007", "007"),
            ({"enum": [1, 2]}, "2", 2),
            ({"type": "object"}, "\n  Infinity\n", "Infinity"),
            # A reference that points to itself must not loop forever.
            ({"$ref": "#/properties/p"}, "7", 7),
        ],
    )
    def test_nemotron_parameter_edge_values(self, parser, schema, text, expected):
        function = {"name": "f", "parameters": {"properties": {"p": schema}}}
        result = parser.extract_tool_calls(
            f"<tool_call><function=f><parameter=p>{text}</parameter>"
            "</function></tool_call>",
            {"tools": [{"type": "function", "function": function}]},
        )

        assert json.loads(result.tool_calls[0]["arguments"]) == {"p": expected}

    def test_nemotron_schema_behind_a_reference_keeps_strings(self, parser):
        parameters = {
            "$ref": "#/$defs/Args",
            "$defs": {"Args": {"properties": {"zip": {"type": "string"}}}},
        }
        function = {"name": "f", "parameters": parameters}
        result = parser.extract_tool_calls(
            "<tool_call><function=f><parameter=zip>10001</parameter>"
            "</function></tool_call>",
            {"tools": [{"type": "function", "function": function}]},
        )

        assert json.loads(result.tool_calls[0]["arguments"]) == {"zip": "10001"}

    @pytest.mark.parametrize(
        "value", ["NaN", "Infinity", "-Infinity", '{"a": [1, NaN]}', "[1e999]"]
    )
    def test_nemotron_keeps_nonfinite_parameter_as_text(self, parser, value):
        result = parser.extract_tool_calls(
            "<tool_call><function=search>"
            f"<parameter=options>{value}</parameter>"
            "</function></tool_call>"
        )

        assert json.loads(result.tool_calls[0]["arguments"]) == {"options": value}

    @staticmethod
    def _stream_calls(parser, chunks):
        """Return the calls sent mid-stream and those sent by finalize_streaming."""
        accumulated = ""
        streamed = []
        for chunk in chunks:
            previous = accumulated
            accumulated += chunk
            result = parser.extract_tool_calls_streaming(previous, accumulated, chunk)
            streamed.extend((result or {}).get("tool_calls", []))
        final = parser.finalize_streaming(accumulated)
        return streamed, (final or {}).get("tool_calls", [])

    @pytest.mark.parametrize(
        "chunks",
        [
            ["[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": ', '"النجف"}'],
            [
                "[TOOL_CALLS]",
                '[{"name": "get_weather", ',
                '"arguments": {"city": "النجف"}}]',
            ],
        ],
    )
    def test_finalize_leaves_first_mistral_call_to_server(self, parser, chunks):
        """The server's fallback parses it and applies the schema types."""
        streamed, finalized = self._stream_calls(parser, chunks)

        assert streamed == []
        assert finalized == []

    @pytest.mark.parametrize(
        "chunks",
        [
            [
                '[TOOL_CALLS]first[ARGS]{"q": "</function>"}',
                '[TOOL_CALLS]second[ARGS]{"q": ',
                '"النجف"}',
                '[TOOL_CALLS]third[ARGS]{"q": "c"}',
            ],
            [
                '[TOOL_CALLS][{"name": "first", "arguments": {"q": "</function>"}}]',
                '[TOOL_CALLS][{"name": "second", "arguments": {"q": "النجف"}}, ',
                '{"name": "third", "arguments": {"q": "c"}}]',
            ],
        ],
    )
    def test_finalize_recovers_mistral_calls_after_an_emitted_one(self, parser, chunks):
        """An end marker inside an argument sends the first call mid-stream."""
        streamed, finalized = self._stream_calls(parser, chunks)

        assert [call["function"]["name"] for call in streamed] == ["first"]
        assert [call["function"]["name"] for call in finalized] == ["second", "third"]
        assert [call["index"] for call in streamed + finalized] == [0, 1, 2]
        assert [
            json.loads(call["function"]["arguments"]) for call in streamed + finalized
        ] == [{"q": "</function>"}, {"q": "النجف"}, {"q": "c"}]

    def test_detects_raw_json(self, parser):
        """Test auto detection of raw JSON format."""
        text = '{"name": "test_func", "arguments": {"key": "value"}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "test_func"

    def test_detects_mistral_args_token(self, parser):
        """Mistral tokenizer v11+ splits name and args on [ARGS]."""
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Reykjavik"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"city": "Reykjavik"}

    def test_mistral_args_token_value_with_brace(self, parser):
        """A brace inside the arguments value must not move the boundary."""
        text = '[TOOL_CALLS]write[ARGS]{"text": "a{b"}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "write"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"text": "a{b"}

    def test_detects_raw_json_parameters(self, parser):
        """Llama 3.x raw JSON carries its args under "parameters"."""
        text = '{"name": "get_weather", "parameters": {"city": "Reykjavik"}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"city": "Reykjavik"}

    @pytest.mark.parametrize("as_array", [False, True], ids=["object", "array"])
    @pytest.mark.parametrize("parameters", [None, True, "hello", [False, "hello"]])
    def test_raw_json_parameters_are_serialized_as_json(
        self, parser, as_array, parameters
    ):
        call = {"name": "inspect", "parameters": parameters}
        result = parser.extract_tool_calls(json.dumps([call] if as_array else call))

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert json.loads(result.tool_calls[0]["arguments"]) == parameters

    def test_detects_python_tag_parameters(self, parser):
        """A <|python_tag|> prefix must not block the raw JSON fallback."""
        text = (
            '<|python_tag|>{"name": "get_weather", '
            '"parameters": {"city": "Reykjavik"}}'
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"city": "Reykjavik"}

    def test_raw_json_arguments_win_over_parameters(self, parser):
        """When both keys are present, "arguments" wins."""
        text = '{"name": "f", "arguments": {"a": 1}, "parameters": {"b": 2}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {"a": 1}

    @pytest.mark.parametrize("as_array", [False, True], ids=["object", "array"])
    @pytest.mark.parametrize("arguments", ['{ "a": 1 }', ""])
    def test_raw_json_explicit_argument_strings_are_preserved(
        self, parser, as_array, arguments
    ):
        call = {"name": "inspect", "arguments": arguments, "parameters": {"b": 2}}
        result = parser.extract_tool_calls(json.dumps([call] if as_array else call))

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["arguments"] == arguments

    def test_no_tool_call(self, parser):
        """Test text without tool calls."""
        text = "This is just a regular response."
        result = parser.extract_tool_calls(text)

        assert not result.tools_called

    @pytest.mark.parametrize(
        "text",
        [
            "Read [the docs](https://example.test) before changing this.",
            "The output array was [1, 2, 3], not a tool call.",
            'Here is JSON: [{"label": "alpha", "score": 0.7}]',
            "Use [square brackets] for optional text.",
            "This prose mentions [read(file_path)] without JSON arguments.",
        ],
    )
    def test_no_false_positive_for_ordinary_bracket_text(self, parser, text):
        """Ordinary bracket text should remain content, not auto tool calls."""
        result = parser.extract_tool_calls(text)

        assert not result.tools_called
        assert result.content == text


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_input(self):
        """Test with empty input."""
        parsers = [
            MistralToolParser(),
            QwenToolParser(),
            LlamaToolParser(),
            DeepSeekToolParser(),
            AutoToolParser(),
        ]
        for parser in parsers:
            result = parser.extract_tool_calls("")
            assert not result.tools_called

    def test_malformed_json(self):
        """Test with malformed JSON."""
        parser = MistralToolParser()
        text = '[TOOL_CALLS] [{"name": "func", "arguments": {invalid json}]'
        result = parser.extract_tool_calls(text)
        # Should not crash, may or may not parse

    def test_nested_arguments(self):
        """Test with deeply nested arguments."""
        parser = AutoToolParser()
        args = {"level1": {"level2": {"level3": [1, 2, 3]}}}
        text = f'{{"name": "complex", "arguments": {json.dumps(args)}}}'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        parsed_args = json.loads(result.tool_calls[0]["arguments"])
        assert parsed_args["level1"]["level2"]["level3"] == [1, 2, 3]

    def test_unicode_in_arguments(self):
        """Test with unicode characters in arguments."""
        parser = MistralToolParser()
        text = '[TOOL_CALLS] [{"name": "translate", "arguments": {"text": "日本語"}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["text"] == "日本語"

    def test_special_characters_in_name(self):
        """Test function names with special characters."""
        parser = LlamaToolParser()
        text = '<function=get_user_info>{"user_id": 123}</function>'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_user_info"

    def test_tool_call_id_uniqueness(self):
        """Test that each tool call gets a unique ID."""
        parser = MistralToolParser()
        text = '[TOOL_CALLS] [{"name": "func1", "arguments": {}}, {"name": "func2", "arguments": {}}]'
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        ids = [tc["id"] for tc in result.tool_calls]
        assert len(ids) == len(set(ids)), "Tool call IDs should be unique"


class TestBareBracketStreaming:
    """Test streaming for bare bracket tool calls."""

    def test_auto_streaming_bare_bracket(self):
        """Auto parser should emit structured tool calls for bare bracket streaming."""
        parser = AutoToolParser()

        chunks = [
            "[read(",
            '{"file_path": "/tmp/test.py"}',
            ")]",
        ]
        accumulated = ""
        tool_calls_found = False

        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                tool_calls_found = True
                assert r["tool_calls"][0]["function"]["name"] == "read"
                args = json.loads(r["tool_calls"][0]["function"]["arguments"])
                assert args["file_path"] == "/tmp/test.py"
                break

        assert tool_calls_found

    @pytest.mark.parametrize(
        "delta",
        [
            "See [the docs](https://example.test)",
            "Values: [1, 2, 3]",
            'JSON data: [{"label": "alpha"}]',
            "Literal [square brackets] in text",
        ],
    )
    def test_auto_streaming_ordinary_brackets_emit_content(self, delta):
        """Auto streaming should not suppress ordinary bracket text."""
        parser = AutoToolParser()

        result = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text=delta,
            delta_text=delta,
        )

        assert result == {"content": delta}


class TestStreamingParsing:
    """Test streaming tool call parsing."""

    def test_mistral_streaming(self):
        """Test Mistral streaming parsing."""
        parser = MistralToolParser()

        # Simulate streaming
        result1 = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Let me",
            delta_text="Let me",
        )
        assert result1 == {"content": "Let me"}

        result2 = parser.extract_tool_calls_streaming(
            previous_text="Let me",
            current_text="Let me[TOOL_CALLS]",
            delta_text="[TOOL_CALLS]",
        )
        # Should start tool call parsing

    def test_mistral_streaming_args_token(self):
        """Regression test: streaming reconstruction of the [ARGS]-marker
        format must never misclassify mid-argument JSON fragments as more
        of the function name.

        This replays the literal delta sequence captured from a live
        vllm-mlx server response for mlx-community/Ministral-3-14B-Instruct-2512-4bit
        (--tool-call-parser mistral), which previously reconstructed as
        name="get_weather[ARGS]city\":\"Paris\"}" / arguments='[ARGS]{"'
        instead of the correct name="get_weather" / arguments='{"city": "Paris"}'.
        """
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]get",
            "_",
            "weather",
            "[ARGS]",
            '{"',
            "city",
            '":',
            '"',
            "Paris",
            '"}',
        ]

        name_parts: list[str] = []
        args_parts: list[str] = []
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                func = tc.get("function", {})
                if "name" in func:
                    name_parts.append(func["name"])
                if "arguments" in func:
                    args_parts.append(func["arguments"])

        assert "".join(name_parts) == "get_weather"
        assert "".join(args_parts) == '{"city":"Paris"}'

    def test_mistral_streaming_args_token_split_across_deltas(self):
        """The [ARGS] marker itself may be split across two deltas
        (e.g. tokenizer boundaries don't align with the marker). The parser
        must still find it once both halves have arrived, rather than ever
        misclassifying the fragments."""
        parser = MistralToolParser()
        deltas = ["[TOOL_CALLS]get_weather[AR", 'GS]{"city": "Paris"}']

        name_parts: list[str] = []
        args_parts: list[str] = []
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                func = tc.get("function", {})
                if "name" in func:
                    name_parts.append(func["name"])
                if "arguments" in func:
                    args_parts.append(func["arguments"])

        assert "".join(name_parts) == "get_weather"
        assert "".join(args_parts) == '{"city": "Paris"}'

    def test_mistral_streaming_args_token_has_stable_id(self):
        """Regression test: the [ARGS] marker defers the name/arguments
        boundary past the delta containing BOT_TOKEN, so the tool-call id
        must not be tied to that specific delta — it needs to land on
        whichever delta is actually first to carry name/arguments, and only
        once, so accumulation on the client produces a single stable id
        rather than dropping it entirely."""
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]",
            "get",
            "_",
            "weather",
            "[ARGS]",
            '{"',
            "city",
            '":',
            '"',
            "Paris",
            '"}',
        ]

        ids_seen: list[str] = []
        id_function: list[dict] = []
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                if "id" in tc:
                    ids_seen.append(tc["id"])
                    id_function.append(tc.get("function", {}))

        assert len(ids_seen) == 1
        assert ids_seen[0]
        # The id must ride the first delta that carries real content (the
        # complete buffered name), never the empty BOT_TOKEN delta.
        assert id_function[0].get("name") == "get_weather"

    def test_mistral_streaming_legacy_brace_reconstruction(self):
        """The rewritten streaming parser also owns the legacy `{` boundary.
        Replaying the old format delta by delta must reconstruct the name and
        arguments correctly — removing "{" from the marker scan must fail
        this test."""
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]get",
            "_",
            "weather",
            '{"',
            "city",
            '": "',
            "London",
            '"}',
        ]

        name_parts: list[str] = []
        args_parts: list[str] = []
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                func = tc.get("function", {})
                if "name" in func:
                    name_parts.append(func["name"])
                if "arguments" in func:
                    args_parts.append(func["arguments"])

        assert "".join(name_parts) == "get_weather"
        assert "".join(args_parts) == '{"city": "London"}'

    def test_mistral_streaming_marker_in_arguments_does_not_reset(self):
        """Once the name/arguments boundary was passed, a [TOOL_CALLS] marker
        inside the arguments text is data, not a new call — it must never
        reset the streaming state or forge a second call."""
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]get",
            "_weather",
            "[ARGS]",
            '{"city": "',
            "[TOOL_CALLS]rm",
            '"}',
        ]

        name_parts: list[str] = []
        args_parts: list[str] = []
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                func = tc.get("function", {})
                if "name" in func:
                    name_parts.append(func["name"])
                if "arguments" in func:
                    args_parts.append(func["arguments"])

        assert "".join(name_parts) == "get_weather"
        assert "".join(args_parts) == '{"city": "[TOOL_CALLS]rm"}'

    def test_mistral_streaming_marker_never_arrives_emits_content(self):
        """If the boundary marker never arrives (truncation or the model
        deviating into prose after [TOOL_CALLS]), the withheld text must be
        flushed as content instead of silently lost, and the name buffer
        must stay bounded."""
        parser = MistralToolParser()
        deltas = ["[TOOL_CALLS]get", "_weather", " then", " prose"] + ["word"] * 80

        content_parts: list[str] = []
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if result and "content" in result:
                content_parts.append(result["content"])

        assert content_parts
        assert "".join(content_parts).startswith("get_weather then prose")
        assert parser._name_buffer == ""
        assert parser._name_buffer_overflow

    def test_mistral_streaming_parallel_args_calls(self):
        """Two consecutive [ARGS] tool calls in one streamed response must
        open separate indices instead of collapsing into a single call with
        malformed concatenated arguments. Regression: the `_args_started`
        early return used to swallow the second [TOOL_CALLS] delta."""
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]",
            "get_weather",
            "[ARGS]",
            '{"city":"Madrid"}',
            "[TOOL_CALLS]",
            "get_time",
            "[ARGS]",
            '{"tz":"CET"}',
        ]

        indices: list[int] = []
        args: dict[int, str] = {}
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                idx = tc["index"]
                indices.append(idx)
                args[idx] = args.get(idx, "") + tc.get("function", {}).get(
                    "arguments", ""
                )

        assert sorted(set(indices)) == [0, 1]
        assert json.loads(args[0]) == {"city": "Madrid"}
        assert json.loads(args[1]) == {"tz": "CET"}

    def test_mistral_streaming_parallel_legacy_calls(self):
        """Same regression check for the legacy `{` boundary format, which
        main already streamed as separate indices."""
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]get_weather",
            '{"city":"Madrid"}',
            "[TOOL_CALLS]get_time",
            '{"tz":"CET"}',
        ]

        indices: list[int] = []
        args: dict[int, str] = {}
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                idx = tc["index"]
                indices.append(idx)
                args[idx] = args.get(idx, "") + tc.get("function", {}).get(
                    "arguments", ""
                )

        assert sorted(set(indices)) == [0, 1]
        assert json.loads(args[0]) == {"city": "Madrid"}
        assert json.loads(args[1]) == {"tz": "CET"}

    def test_mistral_streaming_second_call_in_same_delta(self):
        """A new call may begin inside an argument delta (the marker is not
        its own token). The pre-marker text closes the current call and the
        remainder opens the next index."""
        parser = MistralToolParser()
        deltas = [
            "[TOOL_CALLS]get_weather[ARGS]",
            '{"city":"Madrid"}[TOOL_CALLS]get_time[ARGS]{"tz":"CET"}',
        ]

        indices: list[int] = []
        args: dict[int, str] = {}
        current = ""
        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=current,
                delta_text=delta,
            )
            if not result:
                continue
            for tc in result.get("tool_calls", []):
                idx = tc["index"]
                indices.append(idx)
                args[idx] = args.get(idx, "") + tc.get("function", {}).get(
                    "arguments", ""
                )

        assert sorted(set(indices)) == [0, 1]
        assert json.loads(args[0]) == {"city": "Madrid"}
        assert json.loads(args[1]) == {"tz": "CET"}

    def test_auto_streaming(self):
        """Test auto parser streaming."""
        parser = AutoToolParser()

        result = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Hello world",
            delta_text="Hello world",
        )
        assert result == {"content": "Hello world"}


class TestThinkTagStripping:
    """Test <think> tag stripping in tool parsers (Issue #26)."""

    def test_strip_think_tags_utility(self):
        """Test the strip_think_tags static method."""
        from vllm_mlx.tool_parsers.abstract_tool_parser import ToolParser

        # Basic stripping
        text = "<think>Let me analyze this</think>The answer is 42"
        assert ToolParser.strip_think_tags(text) == "The answer is 42"

        # Multi-line thinking
        text = "<think>Step 1\nStep 2\nStep 3</think>Result"
        assert ToolParser.strip_think_tags(text) == "Result"

        # No think tags
        text = "Just regular text"
        assert ToolParser.strip_think_tags(text) == "Just regular text"

        # Empty think tags
        text = "<think></think>Content"
        assert ToolParser.strip_think_tags(text) == "Content"

    def test_hermes_with_think_tags(self):
        """Test Hermes parser strips think tags before parsing tool calls."""
        parser = HermesToolParser()

        # Model output with think tags AND tool call (Ring-Mini-Linear-2.0 style)
        output = """<think>Let me search for that information.</think>
<tool_call>{"name": "search", "arguments": {"query": "weather"}}</tool_call>"""

        result = parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "search"

    def test_qwen_with_think_tags(self):
        """Test Qwen parser strips think tags before parsing tool calls."""
        parser = QwenToolParser()

        # Model output with think tags AND tool call
        output = """<think>I need to get the weather data.</think>
[Calling tool: get_weather({"city": "Tokyo"})]"""

        result = parser.extract_tool_calls(output)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_think_tags_with_no_tool_call(self):
        """Test that think tags are stripped even when no tool call is present."""
        parser = HermesToolParser()

        output = "<think>Let me think about this</think>The answer is 42."
        result = parser.extract_tool_calls(output)

        assert result.tools_called is False
        assert result.content == "The answer is 42."


class TestQwen3CoderParser:
    """Test Qwen3-Coder tool call parsing (Issue #47)."""

    def test_qwen3_coder_alias_registered(self):
        """Test that qwen3_coder is registered as an alias for Qwen3XMLToolParser."""
        from vllm_mlx.tool_parsers.qwen3_xml_tool_parser import Qwen3XMLToolParser

        parser_cls = ToolParserManager.get_tool_parser("qwen3_coder")
        assert parser_cls == Qwen3XMLToolParser

    def test_qwen3_coder_xml_format(self):
        """Test parsing Qwen3-Coder XML format (Nemotron-style)."""
        parser = HermesToolParser()
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Paris</parameter>\n"
            "<parameter=units>celsius</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Paris"
        assert args["units"] == "celsius"

    def test_qwen3_coder_with_think_tags(self):
        """Test Qwen3-Coder XML format with think tags."""
        parser = HermesToolParser()
        text = (
            "<think>I need to read this file.</think>\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>/src/main.py</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "read_file"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["path"] == "/src/main.py"

    def test_qwen3_coder_multiline_parameter(self):
        """Test Qwen3-Coder with multi-line parameter values (code)."""
        parser = HermesToolParser()
        text = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>/src/hello.py</parameter>\n"
            "<parameter=content>def hello():\n"
            "    print('hello')\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert result.tool_calls[0]["name"] == "write_file"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["path"] == "/src/hello.py"
        assert "def hello():" in args["content"]

    def test_bare_function_without_tool_call_wrapper(self):
        """Test bare <function=...> blocks without <tool_call> wrapper."""
        parser = HermesToolParser()
        text = "<function=get_weather><parameter=city>Berlin</parameter></function>"
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Berlin"

    def test_bare_multi_function_without_wrapper(self):
        """Test multiple bare <function=...> blocks without <tool_call> wrapper."""
        parser = HermesToolParser()
        text = (
            "<function=read_file>"
            "<parameter=path>/a.py</parameter>"
            "</function>\n"
            "<function=write_file>"
            "<parameter=path>/b.py</parameter>"
            "<parameter=content>hello</parameter>"
            "</function>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "read_file"
        assert result.tool_calls[1]["name"] == "write_file"

    def test_qwen3_coder_multiple_tool_calls(self):
        """Test multiple Nemotron XML tool calls (multi-tool scenario)."""
        parser = HermesToolParser()
        text = (
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>/src/main.py</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=list_files>\n"
            "<parameter=directory>/src</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "read_file"
        assert result.tool_calls[1]["name"] == "list_files"


class TestHermesStreamingFixes:
    """Test streaming fixes for Hermes parser (Issue #47)."""

    def test_streaming_complete_tool_call(self):
        """Test streaming with complete tool call in accumulated text."""
        parser = HermesToolParser()

        # Simulate token-by-token streaming
        # Token 1: regular content
        r = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Sure, let me check.",
            delta_text="Sure, let me check.",
        )
        assert r == {"content": "Sure, let me check."}

        # Token 2: opening tag
        r = parser.extract_tool_calls_streaming(
            previous_text="Sure, let me check.",
            current_text='Sure, let me check.<tool_call>{"name":',
            delta_text='<tool_call>{"name":',
        )
        assert r is None  # Inside tool call, suppress

        # Token 3: more JSON
        r = parser.extract_tool_calls_streaming(
            previous_text='Sure, let me check.<tool_call>{"name":',
            current_text='Sure, let me check.<tool_call>{"name": "search", "arguments": {"q": "test"}}',
            delta_text=' "search", "arguments": {"q": "test"}}',
        )
        assert r is None  # Still inside, no closing tag yet

        # Token 4: closing tag
        r = parser.extract_tool_calls_streaming(
            previous_text='Sure, let me check.<tool_call>{"name": "search", "arguments": {"q": "test"}}',
            current_text='Sure, let me check.<tool_call>{"name": "search", "arguments": {"q": "test"}}</tool_call>',
            delta_text="</tool_call>",
        )
        assert r is not None
        assert "tool_calls" in r
        assert r["tool_calls"][0]["function"]["name"] == "search"

    def test_streaming_split_closing_tag(self):
        """Test that </tool_call> split across deltas is detected via current_text."""
        parser = HermesToolParser()

        # Accumulated text has <tool_call> but </tool_call is split
        r = parser.extract_tool_calls_streaming(
            previous_text='<tool_call>{"name": "func", "arguments": {}}',
            current_text='<tool_call>{"name": "func", "arguments": {}}</tool_call',
            delta_text="</tool_call",
        )
        # Not yet complete (missing >)
        assert r is None

        # Now the > arrives, completing </tool_call>
        r = parser.extract_tool_calls_streaming(
            previous_text='<tool_call>{"name": "func", "arguments": {}}</tool_call',
            current_text='<tool_call>{"name": "func", "arguments": {}}</tool_call>',
            delta_text=">",
        )
        assert r is not None
        assert "tool_calls" in r
        assert r["tool_calls"][0]["function"]["name"] == "func"

    def test_streaming_content_after_tool_call(self):
        """Test that content after </tool_call> is not suppressed."""
        parser = HermesToolParser()

        # Complete tool call already in text
        full = '<tool_call>{"name": "func", "arguments": {}}</tool_call>'
        r = parser.extract_tool_calls_streaming(
            previous_text=full[:-1],  # everything except last >
            current_text=full,
            delta_text=">",
        )
        assert "tool_calls" in r

        # Now content comes after the tool call
        r = parser.extract_tool_calls_streaming(
            previous_text=full,
            current_text=full + "\nHere is the result.",
            delta_text="\nHere is the result.",
        )
        # Should NOT be suppressed
        assert r is not None
        assert r.get("content") == "\nHere is the result."

    def test_streaming_nemotron_xml_format(self):
        """Test streaming with Qwen3-Coder/Nemotron XML format."""
        parser = HermesToolParser()

        chunks = [
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>London</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        accumulated = ""
        tool_calls_found = False
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                tool_calls_found = True
                assert r["tool_calls"][0]["function"]["name"] == "get_weather"
                break

        assert tool_calls_found, "Tool call should have been detected"

    def test_streaming_no_false_positives(self):
        """Test that regular text with < doesn't trigger false positives."""
        parser = HermesToolParser()

        r = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Use x < 10 and y > 5",
            delta_text="Use x < 10 and y > 5",
        )
        assert r == {"content": "Use x < 10 and y > 5"}

    def test_streaming_multi_tool_calls(self):
        """Test streaming with two sequential tool calls (Issue #47)."""
        parser = HermesToolParser()

        # First tool call arrives token by token
        chunks = [
            '<tool_call>{"name": "read_file", "arguments": {"path": "/a.py"}}',
            "</tool_call>",
            "\n",
            '<tool_call>{"name": "list_dir", "arguments": {"dir": "/src"}}',
            "</tool_call>",
        ]

        accumulated = ""
        emitted_calls = []
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                emitted_calls.extend(r["tool_calls"])

        assert len(emitted_calls) == 2
        assert emitted_calls[0]["function"]["name"] == "read_file"
        assert emitted_calls[1]["function"]["name"] == "list_dir"
        # Verify indexes are correct
        assert emitted_calls[0]["index"] == 0
        assert emitted_calls[1]["index"] == 1

    def test_streaming_multi_tool_no_duplicates(self):
        """Test that completed tool calls are not re-emitted on second completion."""
        parser = HermesToolParser()

        first_complete = '<tool_call>{"name": "func1", "arguments": {}}</tool_call>'
        # After first tool call is emitted, content between calls passes through
        between = "\n"
        second_start = '<tool_call>{"name": "func2", "arguments": {}}'
        second_end = "</tool_call>"

        # First tool call completed
        r1 = parser.extract_tool_calls_streaming(
            previous_text=first_complete[:-1],
            current_text=first_complete,
            delta_text=">",
        )
        assert r1 is not None and "tool_calls" in r1
        assert len(r1["tool_calls"]) == 1
        assert r1["tool_calls"][0]["function"]["name"] == "func1"

        # Whitespace between
        r2 = parser.extract_tool_calls_streaming(
            previous_text=first_complete,
            current_text=first_complete + between,
            delta_text=between,
        )
        assert r2 == {"content": between}

        # Second tool call building (inside block, suppress)
        r3 = parser.extract_tool_calls_streaming(
            previous_text=first_complete + between,
            current_text=first_complete + between + second_start,
            delta_text=second_start,
        )
        assert r3 is None  # Inside incomplete second tool call

        # Second tool call completed
        r4 = parser.extract_tool_calls_streaming(
            previous_text=first_complete + between + second_start,
            current_text=first_complete + between + second_start + second_end,
            delta_text=second_end,
        )
        assert r4 is not None and "tool_calls" in r4
        assert len(r4["tool_calls"]) == 1  # Only the NEW tool call
        assert r4["tool_calls"][0]["function"]["name"] == "func2"
        assert r4["tool_calls"][0]["index"] == 1  # Second index

    def test_streaming_multi_nemotron_xml(self):
        """Test streaming with multiple Nemotron XML tool calls."""
        parser = HermesToolParser()

        chunks = [
            "<tool_call>\n<function=read_file>\n",
            "<parameter=path>/a.py</parameter>\n",
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=write_file>\n",
            "<parameter=path>/b.py</parameter>\n",
            "<parameter=content>hello</parameter>\n",
            "</function>\n</tool_call>",
        ]

        accumulated = ""
        emitted_calls = []
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                emitted_calls.extend(r["tool_calls"])

        assert len(emitted_calls) == 2
        assert emitted_calls[0]["function"]["name"] == "read_file"
        assert emitted_calls[1]["function"]["name"] == "write_file"

    def test_streaming_bare_function_blocks(self):
        """Test streaming with bare <function= blocks without <tool_call> wrapper."""
        parser = HermesToolParser()

        chunks = [
            "<function=read_file>",
            "<parameter=path>/src/main.py</parameter>",
            "</function>",
        ]

        accumulated = ""
        tool_calls_found = False
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                tool_calls_found = True
                assert r["tool_calls"][0]["function"]["name"] == "read_file"
                args = json.loads(r["tool_calls"][0]["function"]["arguments"])
                assert args["path"] == "/src/main.py"
                break

        assert tool_calls_found, "Bare function block should have been detected"

    def test_streaming_bare_multi_function_blocks(self):
        """Test streaming with multiple bare <function= blocks."""
        parser = HermesToolParser()

        chunks = [
            "<function=func1><parameter=a>1</parameter></function>",
            "\n",
            "<function=func2>",
            "<parameter=b>2</parameter>",
            "</function>",
        ]

        accumulated = ""
        emitted_calls = []
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                emitted_calls.extend(r["tool_calls"])

        assert len(emitted_calls) == 2
        assert emitted_calls[0]["function"]["name"] == "func1"
        assert emitted_calls[1]["function"]["name"] == "func2"


class TestQwenFunctionFormat:
    """Test Qwen parser's <function=name> format support."""

    @pytest.fixture
    def parser(self):
        return QwenToolParser()

    def test_function_format_with_parameters(self, parser):
        """Test <function=name><parameter=key>value</parameter></function>."""
        text = "<function=get_weather><parameter=city>Prague</parameter></function>"
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Prague"

    def test_function_format_with_json(self, parser):
        """Test <function=name>{"key": "val"}</function>."""
        text = '<function=get_weather>{"city": "Prague"}</function>'
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Prague"

    def test_function_format_multiple(self, parser):
        """Test multiple <function=...> blocks."""
        text = (
            '<function=read_file>{"path": "/a.py"}</function>'
            '<function=write_file>{"path": "/b.py", "content": "hello"}</function>'
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "read_file"
        assert result.tool_calls[1]["name"] == "write_file"

    def test_function_format_with_think_tags(self, parser):
        """Test <function=...> with think tags."""
        text = (
            "<think>I need to check the weather.</think>\n"
            '<function=get_weather>{"city": "Prague"}</function>'
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"

    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [
            ("DIRECT_OK\n", "DIRECT_OK\n"),
            ("  padded  ", "  padded  "),
            ("a\nb", "a\nb"),
            ("\nDIRECT_OK\n\n", "DIRECT_OK\n"),
            ("\n  padded  \n", "  padded  "),
            ("", ""),
            ("\n", "\n"),
            ("\n\n", ""),
            ("\n\n\n", "\n"),
            ("\nDIRECT_OK", "\nDIRECT_OK"),
            ("\t padded\t", "\t padded\t"),
        ],
    )
    def test_parameter_preserves_significant_whitespace(
        self, parser, raw_value, expected
    ):
        """Function-style argument bytes survive except paired framing newlines (#808)."""
        output = (
            f"<function=write><parameter=content>{raw_value}</parameter></function>"
        )

        result = parser.extract_tool_calls(output)

        assert result.tools_called
        assert json.loads(result.tool_calls[0]["arguments"]) == {"content": expected}

    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [("\n42\n", 42), ("\ntrue\n", True), ("\nnull\n", None)],
    )
    def test_parameter_keeps_json_literals(self, parser, raw_value, expected):
        """Removing framing newlines retains scalar JSON argument types."""
        output = f"<function=write><parameter=value>{raw_value}</parameter></function>"

        result = parser.extract_tool_calls(output)

        assert result.tools_called
        assert json.loads(result.tool_calls[0]["arguments"]) == {"value": expected}

    def test_streaming_parameter_preserves_trailing_newline(self, parser):
        """Chunking a function call must not discard the final value newline."""
        chunks = [
            "<function=write>",
            "<parameter=content>DIRECT_OK",
            "\n</parameter>",
            "</function>",
        ]
        text = ""
        calls = []
        for chunk in chunks:
            previous = text
            text += chunk
            event = parser.extract_tool_calls_streaming(previous, text, chunk)
            calls.extend((event or {}).get("tool_calls", []))

        assert len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "content": "DIRECT_OK\n"
        }

    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [("\n", "\n"), ("\n\n", ""), ("\n\n\n", "\n"), ("", "")],
    )
    @pytest.mark.parametrize("chunk_size", [1, 7])
    @pytest.mark.parametrize("wrapped", [False, True])
    def test_streaming_parameter_preserves_newline_only_value(
        self, parser, raw_value, expected, chunk_size, wrapped
    ):
        """A single newline cannot serve as both framing delimiters (#808)."""
        output = (
            f"<function=write><parameter=content>{raw_value}</parameter></function>"
        )
        if wrapped:
            output = f"<tool_call>\n{output}\n</tool_call>"

        text = ""
        calls = []
        for offset in range(0, len(output), chunk_size):
            chunk = output[offset : offset + chunk_size]
            previous = text
            text += chunk
            event = parser.extract_tool_calls_streaming(previous, text, chunk)
            calls.extend((event or {}).get("tool_calls", []))

        assert len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {"content": expected}


class TestQwenMixedFormatAndTruncation:
    """Regression tests for multi-format extraction and truncated output.

    Bug 1: previously the function-style pass was guarded by ``if not tool_calls``,
    so an XML tool call followed by a ``<function=...>`` tool call only yielded the
    XML one — the function markup leaked into ``content``.

    Bug 2: when generation hit ``max_tokens`` mid tool call (Qwen3.6 emits nested
    ``<tool_call>\n<function=name>...</function>\n</tool_call>``), the truncated
    second call's raw markup was returned in ``content``.
    """

    @pytest.fixture
    def parser(self):
        return QwenToolParser()

    def test_xml_then_function_mixed(self, parser):
        """XML call followed by function-style call — both should be extracted."""
        text = (
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Prague"}}'
            "\n</tool_call>\n"
            "<function=convert_currency>\n"
            "<parameter=amount>100</parameter>\n"
            "<parameter=from_currency>EUR</parameter>\n"
            "<parameter=to_currency>CZK</parameter>\n"
            "</function>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "get_weather"
        assert result.tool_calls[1]["name"] == "convert_currency"
        args = json.loads(result.tool_calls[1]["arguments"])
        assert args == {
            "amount": 100,
            "from_currency": "EUR",
            "to_currency": "CZK",
        }
        # No raw markup left in content
        assert result.content in (None, "")

    def test_nested_function_in_tool_call_wrappers(self, parser):
        """Qwen3.6 nests <function=...> inside <tool_call>...</tool_call>."""
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Prague</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=convert_currency>\n"
            "<parameter=amount>100</parameter>\n"
            "<parameter=from_currency>EUR</parameter>\n"
            "<parameter=to_currency>CZK</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "get_weather"
        assert result.tool_calls[1]["name"] == "convert_currency"
        assert result.content in (None, "")

    def test_truncated_second_tool_call_no_leak(self, parser):
        """One complete + one truncated <tool_call> — only the first call,
        no raw markup in content."""
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Prague</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=convert_currency>\n"
            "<parameter=amount>\n1"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        # The truncated second call must NOT leak into content
        content = result.content or ""
        assert "<tool_call>" not in content
        assert "<function=" not in content
        assert "<parameter=" not in content

    def test_truncated_only_no_complete_tool_call(self, parser):
        """No complete tool call — pure plain-text prefix is preserved, but the
        partial ``<tool_call>`` markup at end is stripped."""
        text = "Let me check the weather. <tool_call>"
        result = parser.extract_tool_calls(text)
        assert not result.tools_called
        assert len(result.tool_calls) == 0
        content = result.content or ""
        assert "<tool_call>" not in content
        assert content.startswith("Let me check the weather.")

    def test_truncated_function_only(self, parser):
        """Plain text with truncated <function= and no closing tag."""
        text = "I'll call: <function=get_weather>"
        result = parser.extract_tool_calls(text)
        assert not result.tools_called
        content = result.content or ""
        assert "<function=" not in content
        assert content.startswith("I'll call:")

    def test_truncated_bracket_call(self, parser):
        """Partial ``[Calling tool: ...`` without closing ``)]`` is stripped."""
        text = 'Let me check. [Calling tool: get_weather({"city":"Prague"'
        result = parser.extract_tool_calls(text)
        assert not result.tools_called
        content = result.content or ""
        assert "[Calling tool:" not in content
        assert content.startswith("Let me check.")

    def test_complete_function_then_truncated_function(self, parser):
        """Two ``<function=...>`` blocks where the second is truncated."""
        text = (
            '<function=get_weather>{"city": "Prague"}</function>\n'
            "<function=convert_currency><parameter=amount>10"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        content = result.content or ""
        assert "<function=" not in content
        assert "<parameter=" not in content

    def test_no_tool_calls_returns_string_not_none(self, parser):
        """When the parser strips truncated markup to empty, it must return
        an empty string (not ``None``) so downstream code can tell the parser
        actually processed the input.

        Without this, the server's fallback path would receive ``content=None``
        and resurface the raw markup it just stripped (regression observed
        against Qwen3.6-35B with ``max_tokens`` truncation in the chat handler).
        """
        # Fully stripped → empty string
        result = parser.extract_tool_calls("<tool_call>\n<function=calculate")
        assert not result.tools_called
        assert result.content == ""
        # Partially stripped → non-empty string
        result = parser.extract_tool_calls("Some text. <tool_call>")
        assert not result.tools_called
        assert isinstance(result.content, str)
        assert result.content == "Some text."
        # Plain text untouched → original string
        result = parser.extract_tool_calls("Hello world.")
        assert not result.tools_called
        assert result.content == "Hello world."


class TestQwenStreamingBuffering:
    """Test Qwen parser streaming with partial-marker buffering."""

    @pytest.fixture
    def parser(self):
        return QwenToolParser()

    def test_streaming_function_format_complete(self, parser):
        """Test streaming with <function=name>...</function> format."""
        chunks = [
            "<function=get_weather>",
            "<parameter=city>Prague</parameter>",
            "</function>",
        ]
        accumulated = ""
        tool_calls_found = False
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                tool_calls_found = True
                assert r["tool_calls"][0]["function"]["name"] == "get_weather"
                break
        assert tool_calls_found

    def test_streaming_bracket_call_closing_marker_split(self, parser):
        """Qwen bracket calls should complete when ')' and ']' split chunks."""
        chunks = [
            '[Calling tool: add({"a": 1, "b": 2})',
            "]",
        ]

        accumulated = ""
        emitted = None
        for chunk in chunks:
            previous = accumulated
            accumulated += chunk
            emitted = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=accumulated,
                delta_text=chunk,
            )

        assert emitted is not None
        assert "tool_calls" in emitted
        assert emitted["tool_calls"][0]["function"]["name"] == "add"
        assert emitted["tool_calls"][0]["function"]["arguments"] == ('{"a": 1, "b": 2}')

    def test_streaming_partial_marker_buffered(self, parser):
        """Test that partial '<function' is buffered (not leaked as content)."""
        r = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Sure.",
            delta_text="Sure.",
        )
        assert r == {"content": "Sure."}

        # Partial marker "<function" — should be buffered
        r = parser.extract_tool_calls_streaming(
            previous_text="Sure.",
            current_text="Sure.<function",
            delta_text="<function",
        )
        assert r is None  # Buffered, not emitted

        # "=" confirms tool call marker
        r = parser.extract_tool_calls_streaming(
            previous_text="Sure.<function",
            current_text="Sure.<function=get_weather>",
            delta_text="=get_weather>",
        )
        assert r is None  # Inside incomplete function block

    def test_streaming_false_positive_functional(self, parser):
        """Regression: '<functional' across chunk boundary must NOT be suppressed.

        When a delta contains 'Look at <function', the content before the
        partial marker ('Look at ') must be emitted immediately. Only the
        marker suffix is buffered. On recovery, the marker prefix is
        re-emitted with the next delta so no text is lost.
        """
        # Token 1: "Look at <function" — emit "Look at ", buffer "<function"
        r = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="Look at <function",
            delta_text="Look at <function",
        )
        assert r == {"content": "Look at "}

        # Token 2: "al interface" — confirms it's NOT a tool call
        r = parser.extract_tool_calls_streaming(
            previous_text="Look at <function",
            current_text="Look at <functional interface",
            delta_text="al interface",
        )
        assert r == {"content": "<functional interface"}

    def test_streaming_false_positive_single_angle_bracket(self, parser):
        """Test that a single '<' followed by non-marker text is recovered."""
        # "<" alone — partial marker
        r = parser.extract_tool_calls_streaming(
            previous_text="Hello",
            current_text="Hello<",
            delta_text="<",
        )
        assert r is None  # Buffered

        # "div>" — not a tool marker
        r = parser.extract_tool_calls_streaming(
            previous_text="Hello<",
            current_text="Hello<div>",
            delta_text="div>",
        )
        assert r is not None
        assert "content" in r
        assert "<" in r["content"]
        assert "div>" in r["content"]

    def test_streaming_multiple_function_blocks(self, parser):
        """Test streaming with multiple <function= blocks."""
        chunks = [
            '<function=func1>{"a": 1}</function>',
            "\n",
            "<function=func2>",
            "<parameter=b>2</parameter>",
            "</function>",
        ]
        accumulated = ""
        emitted_calls = []
        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                emitted_calls.extend(r["tool_calls"])
        assert len(emitted_calls) == 2
        assert emitted_calls[0]["function"]["name"] == "func1"
        assert emitted_calls[1]["function"]["name"] == "func2"


class TestGLM47ToolParser:
    """Tests for GLM47 tool parser."""

    def test_zero_arguments_tool_call(self):
        """Test Fix 2: Handle zero-argument tool calls without crashing."""
        parser = Glm47ToolParser()

        output = "<tool_call>get_current_time</tool_call>"

        result = parser.extract_tool_calls(output)

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_current_time"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args == {}

    def test_with_arguments(self):
        """Test tool call with arguments."""
        parser = Glm47ToolParser()

        output = "<tool_call>search\n<arg_key>query</arg_key><arg_value>Python</arg_value></tool_call>"

        result = parser.extract_tool_calls(output)

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "search"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["query"] == "Python"

    def test_streaming_zero_args(self):
        """Test Fix 2: Streaming with zero-argument tool call."""
        parser = Glm47ToolParser()

        chunks = ["<tool_call>", "get_status", "</tool_call>"]
        accumulated = ""
        tool_calls_found = False

        for chunk in chunks:
            prev = accumulated
            accumulated += chunk
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=chunk,
            )
            if r is not None and "tool_calls" in r:
                tool_calls_found = True
                assert r["tool_calls"][0]["function"]["name"] == "get_status"
                args = json.loads(r["tool_calls"][0]["function"]["arguments"])
                assert args == {}

        assert tool_calls_found, "Zero-argument tool call should have been detected"


def _fail_on_constant(name: str) -> None:
    """``json.loads`` hook that rejects non-standard ``NaN``/``Infinity``."""
    raise AssertionError(f"non-finite JSON constant: {name}")


class TestMuseGlimmerToolParser:
    """Tests for the Muse Glimmer ATEM tool parser (content after the reasoning parser)."""

    SINGLE = (
        '<atem:function_calls>\n<atem:invoke name="weather.get">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="units">celsius</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )

    def test_single_call(self):
        result = MuseGlimmerToolParser().extract_tool_calls(self.SINGLE)
        assert result.tools_called is True
        assert result.content is None
        [call] = result.tool_calls
        assert call["name"] == "weather.get"
        assert json.loads(call["arguments"]) == {"city": "Paris", "units": "celsius"}

    def test_json_values_and_string_fallback(self):
        output = (
            '<atem:function_calls><atem:invoke name="f">'
            '<atem:parameter name="payload">{"nested": [1, 2, 3]}</atem:parameter>'
            '<atem:parameter name="flag">true</atem:parameter>'
            '<atem:parameter name="word">bare</atem:parameter>'
            "</atem:invoke></atem:function_calls>"
        )
        [call] = MuseGlimmerToolParser().extract_tool_calls(output).tool_calls
        assert json.loads(call["arguments"]) == {
            "payload": {"nested": [1, 2, 3]},
            "flag": True,
            "word": "bare",
        }

    @pytest.mark.parametrize("chunk", [1, 7])
    def test_streaming_emits_the_call_once_when_its_block_closes(self, chunk):
        parser = MuseGlimmerToolParser()
        accumulated, calls = "", []
        for i in range(0, len(self.SINGLE), chunk):
            delta = self.SINGLE[i : i + chunk]
            previous, accumulated = accumulated, accumulated + delta
            result = parser.extract_tool_calls_streaming(previous, accumulated, delta)
            if result is not None:
                assert "content" not in result
                calls.extend(result["tool_calls"])
        [call] = calls
        assert call["index"] == 0
        assert json.loads(call["function"]["arguments"]) == {
            "city": "Paris",
            "units": "celsius",
        }

    @pytest.mark.parametrize("one_delta", [False, True])
    def test_streaming_withholds_split_marker(self, one_delta):
        """Text before the block is content; no fragment of the marker leaks."""
        parser = MuseGlimmerToolParser()
        text = "Sure. " + self.SINGLE
        accumulated, content, calls = "", "", []
        for delta in [text] if one_delta else text:
            previous, accumulated = accumulated, accumulated + delta
            result = parser.extract_tool_calls_streaming(previous, accumulated, delta)
            if result is not None:
                content += result.get("content", "")
                calls.extend(result.get("tool_calls", []))
        assert content == "Sure. "
        assert [c["function"]["name"] for c in calls] == ["weather.get"]

    def test_channel_header_and_parallel_separator_removed_with_block(self):
        """Complete output keeps nothing of the non-reply channels in content."""
        channel = "assistant to=user_lookup" + self.SINGLE.replace(
            "weather.get", "user_lookup"
        )
        output = "to=selfR<|eom|>" + channel + "<|eom|>" + channel
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert [c["name"] for c in result.tool_calls] == ["user_lookup"] * 2
        # The reasoning channel is parsed separately (reasoning parser /
        # reasoning_text in _run_responses_request), so tool-parser content
        # carries only reply text -- none here.
        assert result.content is None

    def test_call_example_opening_the_self_channel_is_not_a_call(self):
        """``to=self`` is the reasoning channel whatever follows it.

        The tool parser runs before the reasoning parser in ``/v1/responses``
        (``_run_responses_request``), so an ``<atem:function_calls>`` example
        that opens the ``to=self`` channel must not be returned as a call.
        """
        output = (
            "to=self<|message|><atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls> but no call is needed."
            "<|eom|>assistant to=user<|message|>No action needed."
        )
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert result.tools_called is False
        assert result.tool_calls == []

    def test_self_prefixed_tool_channel_is_still_a_call(self):
        """``to=self_check`` continues the name: a real tool channel."""
        output = "to=self_check<|message|>" + self.SINGLE.replace(
            "weather.get", "self_check"
        )
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert result.tools_called is True
        [call] = result.tool_calls
        assert call["name"] == "self_check"

    @pytest.mark.parametrize(
        "header,is_reasoning_channel",
        [
            ("to=self<|message|>", True),
            ("to=self<|message|>I could call ", True),
            ("to=self_check<|message|>", False),
            ("to=user_lookup<|message|>", False),
            ("to=user<|message|>", False),
        ],
    )
    def test_tool_and_reasoning_parsers_agree_on_the_channel(
        self, header, is_reasoning_channel
    ):
        """Both parsers must read a channel header the same way.

        Which one runs first depends on the endpoint, so a header one of them
        takes for a tool channel while the other takes it for reasoning turns
        an example into a call -- or loses a real call.
        """
        from vllm_mlx.reasoning import get_parser as get_reasoning_parser

        text = (
            header + '<atem:function_calls><atem:invoke name="f"></atem:invoke>'
            "</atem:function_calls>"
        )
        tool_result = MuseGlimmerToolParser().extract_tool_calls(text)
        reasoning, content = get_reasoning_parser("muse_glimmer")().extract_reasoning(
            text
        )
        if is_reasoning_channel:
            assert tool_result.tools_called is False
            assert reasoning is not None
        elif header.startswith("to=user<|message|>"):
            assert not tool_result.tools_called
            assert tool_result.content == content
            assert content.startswith("<atem:function_calls>")
        else:
            assert [call["name"] for call in tool_result.tool_calls] == ["f"]
            assert content.startswith("<atem:function_calls>")

    def test_bare_invoke_outside_a_block_is_not_a_call(self):
        """An ``<atem:invoke>`` outside ``<atem:function_calls>`` is prose.

        Complete extraction is scoped to recognized call blocks, matching
        streaming, which only ever waits for the ``<atem:function_calls>``
        wrapper. A quoted XML example must not become a call.
        """
        example = (
            "to=user<|message|>Call it like "
            '<atem:invoke name="ghost"><atem:parameter name="x">1</atem:parameter>'
            "</atem:invoke>"
        )
        result = MuseGlimmerToolParser().extract_tool_calls(example)
        assert result.tools_called is False
        assert result.tool_calls == []
        assert '<atem:invoke name="ghost">' in result.content

    def test_bare_invoke_after_a_real_block_is_ignored(self):
        """Only the wrapped block is a call; a trailing example is not."""
        output = (
            "to=weather.get<|message|>" + self.SINGLE + " example "
            '<atem:invoke name="ghost"><atem:parameter name="x">1</atem:parameter>'
            "</atem:invoke>"
        )
        [call] = MuseGlimmerToolParser().extract_tool_calls(output).tool_calls
        assert call["name"] == "weather.get"

    @pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
    def test_nonfinite_literals_are_kept_as_strings(self, literal):
        """``NaN``/``Infinity`` never reach ``arguments`` as non-finite floats.

        ``json.dumps`` would emit them as bare ``NaN``/``Infinity``, which is
        not valid JSON; the raw text is preserved as a string instead.
        """
        output = (
            '<atem:function_calls><atem:invoke name="f">'
            f'<atem:parameter name="n">{literal}</atem:parameter>'
            "</atem:invoke></atem:function_calls>"
        )
        [call] = MuseGlimmerToolParser().extract_tool_calls(output).tool_calls
        assert json.loads(call["arguments"], parse_constant=_fail_on_constant) == {
            "n": literal
        }

    def test_overflow_to_infinity_is_kept_as_string(self):
        """``1e400`` parses to ``inf``; it is kept as the raw string too."""
        output = (
            '<atem:function_calls><atem:invoke name="f">'
            '<atem:parameter name="n">1e400</atem:parameter>'
            "</atem:invoke></atem:function_calls>"
        )
        [call] = MuseGlimmerToolParser().extract_tool_calls(output).tool_calls
        assert json.loads(call["arguments"]) == {"n": "1e400"}

    @pytest.mark.parametrize("leaf", ["1", "1e400"])
    def test_deeply_nested_parameter(self, leaf):
        value = "[" * 600 + leaf + "]" * 600
        output = (
            '<atem:function_calls><atem:invoke name="lookup">'
            f'<atem:parameter name="n">{value}</atem:parameter>'
            "</atem:invoke></atem:function_calls>"
        )
        [call] = MuseGlimmerToolParser().extract_tool_calls(output).tool_calls
        actual = json.loads(call["arguments"])["n"]
        if leaf == "1e400":
            assert actual == value
        else:
            for _ in range(600):
                [actual] = actual
            assert actual == 1

    def test_reply_channel_keeps_call_example(self):
        reply = "Example: " + self.SINGLE
        output = "to=user<|message|>" + reply
        parser = MuseGlimmerToolParser()
        result = parser.extract_tool_calls(output)
        assert not result.tools_called
        assert result.content == reply

        accumulated, content = "", ""
        for delta in ("to=us", "er", "<|message|>", "Example: ", self.SINGLE):
            previous, accumulated = accumulated, accumulated + delta
            result = parser.extract_tool_calls_streaming(previous, accumulated, delta)
            if result:
                assert not result.get("tool_calls")
                content += result["content"]
        assert parser.finalize_streaming(accumulated) is None
        assert content == reply

    @pytest.mark.parametrize("reasoning", ["", "to=self<|message|>Plan.<|eom|>"])
    @pytest.mark.parametrize("cut", [None, "<atem:function_", "</atem:invoke>"])
    def test_reply_then_tool_channel_at_every_split(self, reasoning, cut):
        header = "assistant " if reasoning else ""
        output = (
            reasoning
            + header
            + "to=user<|message|>Sure.<|eom|><|start|>assistant to=weather.get"
            + (self.SINGLE.split(cut)[0] if cut else self.SINGLE)
        )
        expected_calls = [] if cut else ["weather.get"]
        for deltas in (
            [output],
            list(output),
            *([output[:i], output[i:]] for i in range(1, len(output))),
        ):
            parser = MuseGlimmerToolParser()
            accumulated, content, calls = "", "", []
            for delta in deltas:
                previous, accumulated = accumulated, accumulated + delta
                result = (
                    parser.extract_tool_calls_streaming(previous, accumulated, delta)
                    or {}
                )
                content += result.get("content", "")
                calls.extend(result.get("tool_calls", []))
            final = parser.finalize_streaming(accumulated) or {}
            assert content + final.get("content", "") == "Sure."
            calls.extend(final.get("tool_calls", []))
            assert [c["function"]["name"] for c in calls] == expected_calls

        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert result.content == "Sure."
        assert [c["name"] for c in result.tool_calls] == expected_calls

    def test_tool_channel_cut_in_opening_marker(self):
        output = "to=lookup<|message|><atem:function_"
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert not result.tools_called
        assert result.content == ""

    @pytest.mark.parametrize("split", [False, True])
    def test_streaming_tool_channel_cut_in_opening_marker(self, split):
        deltas = ["to=lookup", "<|message|>", "<atem:function_"]
        parser = MuseGlimmerToolParser()
        accumulated = ""
        for delta in deltas if split else ["".join(deltas)]:
            previous, accumulated = accumulated, accumulated + delta
            assert (
                parser.extract_tool_calls_streaming(previous, accumulated, delta)
                is None
            )
        assert parser.finalize_streaming(accumulated) is None

    def test_truncated_invoke_keeps_visible_prefix(self):
        output = 'Sure. <atem:function_calls><atem:invoke name="lookup">'
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert not result.tools_called
        assert result.content == "Sure."

    def test_finalize_releases_partial_marker(self):
        parser = MuseGlimmerToolParser()
        assert parser.extract_tool_calls_streaming("", "a <atem", "a <atem") == {
            "content": "a "
        }
        assert parser.finalize_streaming("a <atem") == {"content": "<atem"}

    @pytest.mark.parametrize(
        "output",
        [
            "to=lookup<|message|><atem:function_calls>"
            '<atem:invoke name="lookup"><atem:parameter name="city">Par',
            " to=selfCheck.<|eom|>assistant to=lookup<|message|>"
            "<atem:function_calls>"
            '<atem:invoke name="lookup"><atem:parameter name="city">Par',
        ],
    )
    def test_truncated_call_block_content_is_empty_not_none(self, output):
        """A block cut before its invoke closes reports "" as its content.

        Returning None makes the server treat the result as "nothing
        extracted" and fall back to the raw output, leaking the reasoning and
        ATEM framing the parser deliberately suppressed.
        """
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        assert result.tools_called is False
        assert result.tool_calls == []
        assert result.content == ""


class TestStreamingTwoToolCalls:
    """Two tool calls in one streamed response come out as two calls (#833)."""

    CALLS = [("get_weather", "city", "Paris"), ("Bash", "command", "ls")]

    # (prefix, per-call template, suffix); the template gets name, key, value, index.
    FORMATS = {
        "auto": (
            AutoToolParser,
            "",
            '<tool_call>{{"name": "{0}", "arguments": {{"{1}": "{2}"}}}}</tool_call>',
            "",
        ),
        "hermes": (
            HermesToolParser,
            "",
            '<tool_call>{{"name": "{0}", "arguments": {{"{1}": "{2}"}}}}</tool_call>',
            "",
        ),
        "glm47": (
            Glm47ToolParser,
            "",
            "<tool_call>{0}\n<arg_key>{1}</arg_key><arg_value>{2}</arg_value>\n</tool_call>",
            "",
        ),
        "nemotron": (
            NemotronToolParser,
            "",
            "<tool_call><function={0}><parameter={1}>{2}</parameter></function></tool_call>",
            "",
        ),
        "functionary": (
            FunctionaryToolParser,
            "",
            '<function={0}>{{"{1}": "{2}"}}</function>',
            "",
        ),
        "kimi": (
            KimiToolParser,
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.{0}:{3}<|tool_call_argument_begin|>"
            '{{"{1}": "{2}"}}<|tool_call_end|>',
            "<|tool_calls_section_end|>",
        ),
        "deepseek": (
            DeepSeekToolParser,
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>{0}\n```json\n"
            '{{"{1}": "{2}"}}\n```<｜tool▁call▁end｜>',
            "<｜tool▁calls▁end｜>",
        ),
    }

    @pytest.mark.parametrize("name", list(FORMATS))
    def test_each_call_streamed_once(self, name):
        parser_cls, prefix, template, suffix = self.FORMATS[name]
        parser = parser_cls()
        text = (
            prefix
            + "".join(template.format(*call, i) for i, call in enumerate(self.CALLS))
            + suffix
        )

        # Tags are special tokens, so each arrives as one whole delta.
        streamed = []
        accumulated = ""
        for delta in filter(None, re.split(r"(<[^>]*>)", text)):
            prev = accumulated
            accumulated += delta
            r = parser.extract_tool_calls_streaming(
                previous_text=prev,
                current_text=accumulated,
                delta_text=delta,
            )
            if r is not None:
                streamed.extend(r.get("tool_calls") or [])

        assert [tc["index"] for tc in streamed] == [0, 1]
        assert [tc["function"]["name"] for tc in streamed] == ["get_weather", "Bash"]
        assert [json.loads(tc["function"]["arguments"]) for tc in streamed] == [
            {"city": "Paris"},
            {"command": "ls"},
        ]
