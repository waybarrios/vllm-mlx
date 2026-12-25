# SPDX-License-Identifier: Apache-2.0
"""
Tests for Harmony format parsers (GPT-OSS models).

Tests cover:
- HarmonyToolParser: tool call extraction from commentary channel
- HarmonyReasoningParser: reasoning extraction from analysis channel
- convert_tools_to_typescript: OpenAI JSON Schema to TypeScript conversion

Usage:
    pytest tests/test_harmony_parsers.py -v
"""

import json

import pytest

from vllm_mlx.api.harmony_tools import convert_tools_to_typescript
from vllm_mlx.reasoning import get_parser
from vllm_mlx.reasoning.harmony_parser import HarmonyReasoningParser
from vllm_mlx.tool_parsers import ToolParserManager
from vllm_mlx.tool_parsers.harmony_tool_parser import HarmonyToolParser


@pytest.mark.parametrize("parser_name", ["harmony", "gpt_oss"])
@pytest.mark.parametrize("fragmented", [False, True])
def test_harmony_projection_keeps_each_body_at_eos(parser_name, fragmented):
    """Header order and chunk boundaries must not change public channel bodies."""
    raw = (
        "<|channel|>analysis<|message|>Need weather.<|end|>"
        "<|channel|>commentary<|message|>Checking now.<|end|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary"
        '<|message|>{"city":"Paris"}<|call|>'
        "<|start|>assistant<|channel|>final<|message|>Safe answer."
    )
    parser = get_parser(parser_name)()
    assert parser.extract_reasoning(raw) == (
        "Need weather.",
        "Checking now.Safe answer.",
    )
    previous = ""
    thoughts, contents = [], []
    for chunk in list(raw) if fragmented else [raw]:
        current = previous + chunk
        delta = parser.extract_reasoning_streaming(previous, current, chunk)
        if delta:
            thoughts.append(delta.reasoning or "")
            contents.append(delta.content or "")
        previous = current
    final = parser.finalize_stream()
    if final:
        thoughts.append(final.reasoning or "")
        contents.append(final.content or "")
    assert "".join(thoughts) == "Need weather."
    assert "".join(contents) == "Checking now.Safe answer."


@pytest.mark.parametrize("parser_name", ["harmony", "gpt_oss"])
@pytest.mark.parametrize("fragmented", [False, True])
def test_harmony_projection_holds_public_control_fragments(parser_name, fragmented):
    raw = (
        "<|channel|>analysis<|message|>Thinking.<|im_end|>"
        "<|channel|>final<|message|>Safe.<|im_end|><|return|>"
    )
    parser = get_parser(parser_name)()
    previous = ""
    thoughts, contents = [], []
    for chunk in list(raw) if fragmented else [raw]:
        current = previous + chunk
        delta = parser.extract_reasoning_streaming(previous, current, chunk)
        if delta:
            thoughts.append(delta.reasoning or "")
            contents.append(delta.content or "")
        previous = current
    assert "".join(thoughts) == "Thinking."
    assert "".join(contents) == "Safe."


@pytest.mark.parametrize(
    "header",
    [
        "<|start|>assistant to=functions.get-weather<|channel|>commentary",
        "<|channel|>commentary to=functions.get-weather",
    ],
)
def test_harmony_tool_recipient_order_and_hyphenated_name(header):
    result = HarmonyToolParser().extract_tool_calls(
        header + '<|message|>{"city":"Paris"}'
    )
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "get-weather"
    assert json.loads(result.tool_calls[0]["arguments"]) == {"city": "Paris"}
    assert not result.content


def _feed(parser, chunks):
    """Stream ``chunks`` and return the reasoning and the content."""
    text, thoughts, contents = "", [], []
    for chunk in chunks:
        previous, text = text, text + chunk
        delta = parser.extract_reasoning_streaming(previous, text, chunk)
        if delta:
            thoughts.append(delta.reasoning or "")
            contents.append(delta.content or "")
    delta = parser.finalize_stream()
    if delta:
        thoughts.append(delta.reasoning or "")
        contents.append(delta.content or "")
    return "".join(thoughts), "".join(contents)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 1000])
@pytest.mark.parametrize("parser_name", ["harmony", "gpt_oss"])
def test_harmony_stream_is_the_same_for_any_chunk_size(parser_name, size):
    raw = (
        "<|channel|>analysis<|message|>Is 1 < 2?<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.f "
        '<|constrain|>json<|message|>{"a": "<|unknown|>"}<|call|>'
        "<|start|>assistant<|channel|>final <|constrain|>JSON<|message|>"
        '{"b": "<div>"}<|return|>'
    )
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    parser = get_parser(parser_name)()
    assert _feed(parser, chunks) == ("Is 1 < 2?", '{"b": "<div>"}')


@pytest.mark.parametrize("size", [1, 3, 1000])
def test_lone_marker_text_is_the_same_for_any_chunk_size(size):
    raw = "Write <|channel|>|> before <|start|>analysis |> here"
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    content = "Write |> before analysis |> here"
    assert _feed(HarmonyReasoningParser(), chunks) == ("", content)


def test_harmony_stream_does_not_scan_earlier_text_again(monkeypatch):
    """Scanning the whole reply for every chunk makes long replies quadratic."""
    from vllm_mlx.reasoning import harmony_parser

    scanned = 0

    class CountingPattern:
        def __init__(self, pattern):
            self._pattern = pattern

        def __getattr__(self, name):
            method = getattr(self._pattern, name)

            def call(text, *args):
                nonlocal scanned
                scanned += len(text)
                return method(text, *args)

            return call

    for name in ("_CHANNEL_HEADER_PATTERN", "_STRUCTURAL_PATTERN"):
        monkeypatch.setattr(
            harmony_parser, name, CountingPattern(getattr(harmony_parser, name))
        )
    body = ["word "] * 2000
    chunks = ["<|channel|>", "final", "<|message|>", *body]
    assert _feed(HarmonyReasoningParser(), chunks) == ("", "".join(body))
    assert scanned < 10 * sum(map(len, chunks))


class _NoFullScan(str):
    """Accumulated text that a streaming parser may only slice."""

    def _refuse(self, *_args):
        raise AssertionError("scanned the whole reply for one chunk")

    __contains__ = find = rfind = replace = split = _refuse


@pytest.mark.parametrize("header", ["", "<|channel|>final<|message|>"])
def test_harmony_tool_stream_does_not_scan_earlier_text_again(header):
    parser = HarmonyToolParser()
    parser.extract_tool_calls_streaming("", header, header)
    text = header + "word "
    parser.extract_tool_calls_streaming(header, text, "word ")
    result = parser.extract_tool_calls_streaming(
        _NoFullScan(text), _NoFullScan(text + "more"), "more"
    )
    assert result == {"content": "more"}


def test_harmony_tool_stream_finds_a_split_call_terminator():
    parser = HarmonyToolParser()
    text, results = "", []
    for chunk in [
        "<|channel|>commentary to=functions.f<|message|>",
        '{"a": 1}',
        "<|ca",
        "ll|>",
    ]:
        previous, text = text, text + chunk
        results.append(parser.extract_tool_calls_streaming(previous, text, chunk))
    assert results[:-1] == [None, None, None]
    assert results[-1]["tool_calls"][0]["function"]["name"] == "f"


# ============================================================================
# Tool Parser Tests
# ============================================================================


class TestHarmonyToolParser:
    """Tests for HarmonyToolParser."""

    @pytest.fixture()
    def parser(self):
        return HarmonyToolParser()

    def test_registration(self):
        """Parser is registered under harmony and gpt-oss names."""
        assert ToolParserManager.get_tool_parser("harmony") is HarmonyToolParser
        assert ToolParserManager.get_tool_parser("gpt-oss") is HarmonyToolParser

    def test_single_tool_call(self, parser):
        """Parse a single tool call from commentary channel."""
        text = (
            "<|start|>\n"
            "<|channel|>commentary to=functions.get_weather\n"
            "<|constrain|>json\n"
            '<|message|>{"location": "San Francisco", "unit": "celsius"}\n'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["location"] == "San Francisco"
        assert args["unit"] == "celsius"

    def test_tool_call_with_analysis_and_final(self, parser):
        """Parse tool call when analysis and final channels are present."""
        text = (
            "<|start|>\n"
            "<|channel|>analysis\n"
            "<|message|>The user wants weather. I should call get_weather.\n"
            "<|end|>\n"
            "<|channel|>commentary to=functions.get_weather\n"
            "<|constrain|>json\n"
            '<|message|>{"location": "SF"}\n'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_final_response_only(self, parser):
        """Parse response with no tool calls (final channel only)."""
        text = (
            "<|start|>\n"
            "<|channel|>final\n"
            "<|message|>The weather in San Francisco is 72F and sunny!\n"
            "<|return|>"
        )
        result = parser.extract_tool_calls(text)

        assert not result.tools_called
        assert result.tool_calls == []
        assert result.content == "The weather in San Francisco is 72F and sunny!"

    def test_multiple_tool_calls(self, parser):
        """Parse multiple tool calls from separate commentary blocks."""
        text = (
            "<|start|>\n"
            "<|channel|>commentary to=functions.get_weather\n"
            "<|constrain|>json\n"
            '<|message|>{"location": "SF"}\n'
            "<|call|>\n"
            "<|channel|>commentary to=functions.get_time\n"
            "<|constrain|>json\n"
            '<|message|>{"timezone": "PST"}\n'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "get_weather"
        assert result.tool_calls[1]["name"] == "get_time"

    def test_tool_call_without_constrain(self, parser):
        """Parse tool call without <|constrain|>json tag."""
        text = (
            "<|channel|>commentary to=functions.simple_func\n"
            '<|message|>{"arg": "value"}\n'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "simple_func"

    def test_malformed_json_arguments(self, parser):
        """Handle malformed JSON gracefully by keeping raw string."""
        text = (
            "<|channel|>commentary to=functions.broken_func\n"
            "<|constrain|>json\n"
            "<|message|>{invalid json here}\n"
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "broken_func"
        assert result.tool_calls[0]["arguments"] == "{invalid json here}"

    def test_tool_call_with_final_content(self, parser):
        """Tool calls coexist with final channel content."""
        text = (
            "<|channel|>commentary to=functions.search\n"
            "<|constrain|>json\n"
            '<|message|>{"query": "python"}\n'
            "<|call|>\n"
            "<|channel|>final\n"
            "<|message|>Here are the results.\n"
            "<|return|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.content == "Here are the results."

    def test_empty_input(self, parser):
        """Handle empty input."""
        result = parser.extract_tool_calls("")
        assert not result.tools_called
        assert result.tool_calls == []

    def test_plain_text_input(self, parser):
        """Handle plain text with no Harmony tokens."""
        result = parser.extract_tool_calls("Just a regular response.")
        assert not result.tools_called
        assert result.content == "Just a regular response."

    def test_unique_tool_ids(self, parser):
        """Each tool call gets a unique ID."""
        text = (
            "<|channel|>commentary to=functions.func_a\n"
            "<|constrain|>json\n"
            "<|message|>{}\n"
            "<|call|>\n"
            "<|channel|>commentary to=functions.func_b\n"
            "<|constrain|>json\n"
            "<|message|>{}\n"
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        ids = [tc["id"] for tc in result.tool_calls]
        assert len(set(ids)) == 2
        assert all(id_.startswith("call_") for id_ in ids)

    def test_nested_json_arguments(self, parser):
        """Parse tool call with nested JSON arguments."""
        args = {"filter": {"type": "range", "min": 0, "max": 100}, "sort": "asc"}
        text = (
            "<|channel|>commentary to=functions.query\n"
            "<|constrain|>json\n"
            f"<|message|>{json.dumps(args)}\n"
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        parsed_args = json.loads(result.tool_calls[0]["arguments"])
        assert parsed_args["filter"]["type"] == "range"

    def test_streaming_no_tool_markers(self, parser):
        """Streaming: plain text passes through as content."""
        result = parser.extract_tool_calls_streaming("", "Hello", "Hello")
        assert result == {"content": "Hello"}

    def test_streaming_tool_call_complete(self, parser):
        """Streaming: emit tool calls when <|call|> appears."""
        current = (
            "<|channel|>commentary to=functions.func\n"
            "<|constrain|>json\n"
            '<|message|>{"a": 1}\n'
            "<|call|>"
        )
        result = parser.extract_tool_calls_streaming("", current, "<|call|>")

        assert result is not None
        assert "tool_calls" in result
        assert result["tool_calls"][0]["function"]["name"] == "func"

    def test_streaming_building_tool_call(self, parser):
        """Streaming: suppress output while building tool call."""
        current = (
            "<|channel|>commentary to=functions.func\n"
            "<|constrain|>json\n"
            '<|message|>{"a":'
        )
        result = parser.extract_tool_calls_streaming("", current, '{"a":')
        assert result is None

    def test_streaming_emits_tool_call_on_final_channel_transition(self, parser):
        """Streaming: a commentary block (valid JSON, no <|call|>) that the
        model closes by moving to the final channel emits the tool call."""
        previous = (
            "<|channel|>commentary to=functions.get_weather\n"
            '<|message|>{"loc": "SF"}'
        )
        current = previous + "\n<|channel|>final<|message|>Done<|return|>"
        result = parser.extract_tool_calls_streaming(
            previous, current, "<|channel|>final<|message|>Done<|return|>"
        )

        assert result is not None
        assert "tool_calls" in result
        assert result["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {
            "loc": "SF"
        }

    def test_streaming_does_not_reemit_same_call(self, parser):
        """Streaming: the same completed call is not emitted twice on later
        deltas (deduplicated by name + arguments)."""
        previous = (
            "<|channel|>commentary to=functions.get_weather\n"
            '<|message|>{"loc": "SF"}'
        )
        current = previous + "\n<|call|>"
        first = parser.extract_tool_calls_streaming(previous, current, "<|call|>")
        assert first is not None
        assert "tool_calls" in first

        # The same call is still present in the accumulated text on the next
        # delta (the final channel), but it must not be re-emitted.
        next_current = current + "\n<|channel|>final<|message|>ok"
        second = parser.extract_tool_calls_streaming(
            current, next_current, "\n<|channel|>final<|message|>ok"
        )
        assert second is None or "tool_calls" not in second

    def test_streaming_reset_clears_dedup_state(self, parser):
        """Streaming: reset() clears emitted-signature state for a new request."""
        previous = (
            "<|channel|>commentary to=functions.get_weather\n"
            '<|message|>{"loc": "SF"}'
        )
        current = previous + "\n<|call|>"
        parser.extract_tool_calls_streaming(previous, current, "<|call|>")
        parser.reset()
        again = parser.extract_tool_calls_streaming(previous, current, "<|call|>")
        assert again is not None
        assert "tool_calls" in again


# ============================================================================
# Reasoning Parser Tests
# ============================================================================


class TestHarmonyReasoningParser:
    """Tests for HarmonyReasoningParser."""

    @pytest.fixture()
    def parser(self):
        return HarmonyReasoningParser()

    def test_registration(self):
        """Parser is registered under the harmony name."""
        parser_cls = get_parser("harmony")
        assert parser_cls is HarmonyReasoningParser

    def test_extract_analysis_and_final(self, parser):
        """Extract reasoning from analysis and content from final."""
        output = (
            "<|channel|>analysis\n"
            "<|message|>Let me think step by step.\n"
            "<|end|>\n"
            "<|channel|>final\n"
            "<|message|>The answer is 42.\n"
            "<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)

        assert reasoning == "Let me think step by step."
        assert content == "The answer is 42."

    def test_multiple_analysis_blocks(self, parser):
        """Concatenate multiple analysis blocks."""
        output = (
            "<|channel|>analysis\n"
            "<|message|>First thought.\n"
            "<|end|>\n"
            "<|channel|>analysis\n"
            "<|message|>Second thought.\n"
            "<|end|>\n"
            "<|channel|>final\n"
            "<|message|>Result.\n"
            "<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)

        assert "First thought." in reasoning
        assert "Second thought." in reasoning
        assert content == "Result."

    def test_no_analysis_channel(self, parser):
        """Output with no analysis returns None reasoning."""
        output = "<|channel|>final\n" "<|message|>Direct answer.\n" "<|return|>"
        reasoning, content = parser.extract_reasoning(output)

        assert reasoning is None
        assert content == "Direct answer."

    def test_analysis_only_no_final(self, parser):
        """Output with only analysis returns None content."""
        output = "<|channel|>analysis\n" "<|message|>Just thinking...\n" "<|end|>"
        reasoning, content = parser.extract_reasoning(output)

        assert reasoning == "Just thinking..."
        assert content is None

    def test_empty_input(self, parser):
        """Handle empty input."""
        reasoning, content = parser.extract_reasoning("")
        assert reasoning is None
        assert content is None

    def test_analysis_with_commentary_and_final(self, parser):
        """Ignore commentary channel, extract analysis and final."""
        output = (
            "<|channel|>analysis\n"
            "<|message|>Need to call a tool.\n"
            "<|end|>\n"
            "<|channel|>commentary to=functions.search\n"
            "<|constrain|>json\n"
            '<|message|>{"q": "test"}\n'
            "<|call|>\n"
            "<|channel|>final\n"
            "<|message|>Found results.\n"
            "<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)

        assert reasoning == "Need to call a tool."
        assert content == "Found results."

    def test_streaming_analysis_to_final(self, parser):
        """Streaming: emit reasoning for analysis, content for final."""
        parser.reset_state()

        # Channel switch to analysis
        r1 = parser.extract_reasoning_streaming(
            "", "<|channel|>analysis\n", "<|channel|>analysis\n"
        )
        assert r1 is None  # channel switch, no content yet

        # Message start
        r2 = parser.extract_reasoning_streaming(
            "<|channel|>analysis\n",
            "<|channel|>analysis\n<|message|>",
            "<|message|>",
        )
        assert r2 is None  # message start token

        # Reasoning content
        r3 = parser.extract_reasoning_streaming(
            "<|channel|>analysis\n<|message|>",
            "<|channel|>analysis\n<|message|>Thinking",
            "Thinking",
        )
        assert r3 is not None
        assert r3.reasoning == "Thinking"
        assert r3.content is None

        # End of analysis
        r4 = parser.extract_reasoning_streaming(
            "<|channel|>analysis\n<|message|>Thinking",
            "<|channel|>analysis\n<|message|>Thinking<|end|>",
            "<|end|>",
        )
        assert r4 is None  # end token

        # Switch to final
        r5 = parser.extract_reasoning_streaming(
            "<|channel|>analysis\n<|message|>Thinking<|end|>",
            "<|channel|>analysis\n<|message|>Thinking<|end|>\n<|channel|>final\n",
            "\n<|channel|>final\n",
        )
        assert r5 is None  # channel switch

        # Final message content
        prev = "<|channel|>analysis\n<|message|>Thinking<|end|>\n<|channel|>final\n<|message|>"
        parser.extract_reasoning_streaming(
            "<|channel|>analysis\n<|message|>Thinking<|end|>\n<|channel|>final\n",
            prev,
            "<|message|>",
        )
        r6 = parser.extract_reasoning_streaming(
            prev,
            prev + "Answer",
            "Answer",
        )
        assert r6 is not None
        assert r6.content == "Answer"
        assert r6.reasoning is None

    def test_streaming_reset(self, parser):
        """Reset clears internal state."""
        parser._current_channel = "analysis"
        parser._in_message = True
        parser.reset_state()
        assert parser._current_channel is None
        assert parser._in_message is False

    def test_streaming_commentary_suppressed(self, parser):
        """Streaming: commentary channel output is suppressed."""
        parser.reset_state()

        parser.extract_reasoning_streaming(
            "",
            "<|channel|>commentary to=functions.f\n",
            "<|channel|>commentary to=functions.f\n",
        )
        parser.extract_reasoning_streaming(
            "<|channel|>commentary to=functions.f\n",
            "<|channel|>commentary to=functions.f\n<|message|>",
            "<|message|>",
        )
        r = parser.extract_reasoning_streaming(
            "<|channel|>commentary to=functions.f\n<|message|>",
            '<|channel|>commentary to=functions.f\n<|message|>{"a":1}',
            '{"a":1}',
        )
        assert r is None


# ============================================================================
# TypeScript Tool Converter Tests
# ============================================================================


class TestHarmonyToolDefinitionConverter:
    """Tests for convert_tools_to_typescript."""

    def test_simple_tool(self):
        """Convert a simple tool with required parameters."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                        },
                        "required": ["location"],
                    },
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert "namespace functions" in result
        assert "get_weather" in result
        assert "location: string," in result
        assert "// Get weather for a location" in result

    def test_optional_parameters(self):
        """Optional parameters get ? suffix."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "func",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "required_param": {"type": "string"},
                            "optional_param": {"type": "number"},
                        },
                        "required": ["required_param"],
                    },
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert "required_param: string," in result
        assert "optional_param?: number," in result

    def test_enum_type(self):
        """Enums become TypeScript union types."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "set_unit",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                    },
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert '"celsius" | "fahrenheit"' in result

    def test_multiple_tools(self):
        """Multiple tools in one namespace."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "func_a",
                    "description": "First function",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "func_b",
                    "description": "Second function",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

        result = convert_tools_to_typescript(tools)

        assert "func_a" in result
        assert "func_b" in result
        assert "// First function" in result
        assert "// Second function" in result

    def test_no_tools(self):
        """None input returns None."""
        assert convert_tools_to_typescript(None) is None
        assert convert_tools_to_typescript([]) is None

    def test_no_parameters(self):
        """Tool with no parameters uses empty signature."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert "type ping = () => any;" in result

    def test_array_type(self):
        """Array types convert to Array<type>."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "process",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "items": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                    },
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert "Array<string>" in result

    def test_boolean_and_integer_types(self):
        """Boolean and integer map correctly."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "config",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "enabled": {"type": "boolean"},
                            "count": {"type": "integer"},
                        },
                    },
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert "enabled?: boolean," in result
        assert "count?: number," in result

    def test_no_description(self):
        """Tool without description has no comment line."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "no_desc",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        result = convert_tools_to_typescript(tools)

        assert "//" not in result
        assert "no_desc" in result

    def test_skips_non_function_types(self):
        """Non-function tools are skipped."""
        tools = [
            {"type": "retrieval"},
            {
                "type": "function",
                "function": {
                    "name": "real_func",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

        result = convert_tools_to_typescript(tools)

        assert "real_func" in result
        assert "retrieval" not in result


# ============================================================================
# Edge Case Tests
# ============================================================================


class TestHarmonyEdgeCases:
    """Edge case tests for Harmony parsers."""

    def test_tool_parser_incomplete_call_with_valid_args(self):
        """Tool call without trailing <|call|> IS parsed when args are valid JSON."""
        import json as _json

        parser = HarmonyToolParser()
        text = "<|channel|>commentary to=functions.func\n" '<|message|>{"arg": "value"}'
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "func"
        assert _json.loads(result.tool_calls[0]["arguments"]) == {"arg": "value"}

    def test_tool_parser_truncated_at_eos_does_not_extract(self):
        """Truncated args at end-of-string MUST NOT become a tool call."""
        parser = HarmonyToolParser()
        # Missing trailing `}` — JSON is truncated mid-object, no terminator.
        text = (
            "<|channel|>commentary to=functions.read_file\n"
            '<|message|>{"path": "/etc/hosts"'
        )
        result = parser.extract_tool_calls(text)
        assert not result.tools_called
        assert result.tool_calls == []

    def test_tool_parser_explicit_terminator_with_invalid_json_keeps_raw(self):
        """Explicit terminator + invalid JSON: preserve raw-args fallback."""
        parser = HarmonyToolParser()
        text = (
            "<|channel|>commentary to=functions.read_file\n"
            '<|message|>{"path": "/etc/hosts",}'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "read_file"
        assert result.tool_calls[0]["arguments"] == '{"path": "/etc/hosts",}'

    def test_tool_parser_commentary_followed_by_final_extracts_clean_args(self):
        """Valid JSON args before a final channel (no <|call|>) become a tool call
        with CLEAN args - the final-answer text must not be glued on."""
        parser = HarmonyToolParser()
        text = (
            "<|channel|>commentary to=functions.get_weather"
            '<|message|>{"loc": "SF"}\n'
            "<|channel|>final<|message|>Done<|return|>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"
        assert json.loads(result.tool_calls[0]["arguments"]) == {"loc": "SF"}

    def test_tool_parser_truncated_commentary_followed_by_final_no_call(self):
        """Invalid/truncated args before a following channel must NOT become a
        raw-args tool call with later-channel text glued on (F2 regression)."""
        parser = HarmonyToolParser()
        text = (
            "<|channel|>commentary to=functions.read_file\n"
            '<|message|>{"path": "/etc/hosts"\n'
            "<|channel|>final<|message|>Done<|return|>"
        )
        result = parser.extract_tool_calls(text)
        assert not result.tools_called
        assert result.tool_calls == []

    def test_tool_parser_unicode_content(self):
        """Handle unicode in tool arguments."""
        parser = HarmonyToolParser()
        text = (
            "<|channel|>commentary to=functions.translate\n"
            "<|constrain|>json\n"
            '<|message|>{"text": "日本語テスト"}\n'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["text"] == "日本語テスト"

    def test_reasoning_parser_unicode_content(self):
        """Handle unicode in reasoning and content."""
        parser = HarmonyReasoningParser()
        output = (
            "<|channel|>analysis\n"
            "<|message|>让我想想...\n"
            "<|end|>\n"
            "<|channel|>final\n"
            "<|message|>答案是42。\n"
            "<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)

        assert reasoning == "让我想想..."
        assert content == "答案是42。"

    def test_mixed_channels_full_flow(self):
        """Full flow: analysis -> commentary -> analysis -> final."""
        text = (
            "<|start|>\n"
            "<|channel|>analysis\n"
            "<|message|>Think 1.\n"
            "<|end|>\n"
            "<|channel|>commentary to=functions.search\n"
            "<|constrain|>json\n"
            '<|message|>{"q": "test"}\n'
            "<|call|>\n"
            "<|channel|>analysis\n"
            "<|message|>Think 2.\n"
            "<|end|>\n"
            "<|channel|>final\n"
            "<|message|>Done.\n"
            "<|return|>"
        )

        # Tool parser finds tool calls
        tool_parser = HarmonyToolParser()
        tool_result = tool_parser.extract_tool_calls(text)
        assert tool_result.tools_called
        assert len(tool_result.tool_calls) == 1
        assert tool_result.tool_calls[0]["name"] == "search"
        assert tool_result.content == "Done."

        # Reasoning parser finds both analysis blocks
        reasoning_parser = HarmonyReasoningParser()
        reasoning, content = reasoning_parser.extract_reasoning(text)
        assert "Think 1." in reasoning
        assert "Think 2." in reasoning
        assert content == "Done."

    def test_tool_parser_empty_arguments(self):
        """Tool call with empty JSON arguments."""
        parser = HarmonyToolParser()
        text = (
            "<|channel|>commentary to=functions.ping\n"
            "<|constrain|>json\n"
            "<|message|>{}\n"
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        assert json.loads(result.tool_calls[0]["arguments"]) == {}

    def test_tool_parser_whitespace_handling(self):
        """Handle extra whitespace in Harmony format."""
        parser = HarmonyToolParser()
        text = (
            "<|channel|>commentary to=functions.func\n"
            "<|constrain|>json\n"
            '<|message|>  {"key": "value"}  \n'
            "<|call|>"
        )
        result = parser.extract_tool_calls(text)

        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["key"] == "value"
