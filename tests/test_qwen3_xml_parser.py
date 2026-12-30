# SPDX-License-Identifier: Apache-2.0
"""Functional tests for Qwen3XMLToolParser parsing logic."""

import json

import pytest

pytest.importorskip("transformers")

from vllm_mlx.tool_parsers.qwen3_xml_tool_parser import (
    Qwen3XMLToolParser,
    StreamingXMLToolCallParser,
)


@pytest.fixture
def parser():
    return Qwen3XMLToolParser(None)


@pytest.fixture
def streaming_parser():
    return StreamingXMLToolCallParser()


class TestNonStreamingExtraction:
    """Non-streaming extract_tool_calls on complete text."""

    def test_single_tool_call(self, parser):
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["city"] == "Tokyo"

    def test_multiple_tool_calls(self, parser):
        text = (
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>/a.py</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>/b.py</parameter>\n"
            "<parameter=content>hello</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0]["name"] == "read_file"
        assert result.tool_calls[1]["name"] == "write_file"

    def test_type_coercion_int(self, parser):
        text = (
            "<tool_call>\n"
            "<function=set_temp>\n"
            "<parameter=value>42</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "set_temp",
                        "parameters": {
                            "type": "object",
                            "properties": {"value": {"type": "integer"}},
                        },
                    },
                }
            ]
        }
        result = parser.extract_tool_calls(text, request=request)
        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["value"] == 42
        assert isinstance(args["value"], int)

    def test_type_coercion_bool(self, parser):
        text = (
            "<tool_call>\n"
            "<function=toggle>\n"
            "<parameter=enabled>true</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "toggle",
                        "parameters": {
                            "type": "object",
                            "properties": {"enabled": {"type": "boolean"}},
                        },
                    },
                }
            ]
        }
        result = parser.extract_tool_calls(text, request=request)
        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert args["enabled"] is True

    def test_think_tags_stripped(self, parser):
        text = (
            "<think>I should check the weather.</think>\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Paris</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "get_weather"

    def test_no_tool_calls(self, parser):
        text = "Just a normal response with no tool calls."
        result = parser.extract_tool_calls(text)
        assert not result.tools_called

    def test_multiline_parameter(self, parser):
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
        args = json.loads(result.tool_calls[0]["arguments"])
        assert "def hello():" in args["content"]

    def test_special_characters_in_value(self, parser):
        text = (
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>x > 5 & y < 10</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        args = json.loads(result.tool_calls[0]["arguments"])
        assert ">" in args["query"]
        assert "&" in args["query"]


class TestStreamingParser:
    """Streaming incremental parsing via Qwen3XMLToolParser wrapper."""

    def test_streaming_produces_deltas(self, parser):
        """Streaming extract produces tool call deltas."""
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        deltas = []
        accumulated = ""
        for i in range(0, len(text), 10):
            prev = accumulated
            chunk = text[i : i + 10]
            accumulated += chunk
            result = parser.extract_tool_calls_streaming(prev, accumulated, chunk)
            if result is not None:
                deltas.append(result)
        assert len(deltas) > 0


class TestMalformedXML:
    """Edge cases with malformed model output."""

    def test_unclosed_tool_call(self, parser):
        text = (
            "<tool_call>\n"
            "<function=f>\n"
            "<parameter=x>1</parameter>\n"
            "</function>\n"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called
        assert result.tool_calls[0]["name"] == "f"

    def test_missing_function_close(self, parser):
        text = (
            "<tool_call>\n"
            "<function=f>\n"
            "<parameter=x>1</parameter>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text)
        assert result.tools_called


_NULLABLE = [
    {"type": ["string", "null"]},
    {"anyOf": [{"type": "string"}, {"type": "null"}]},
    {"type": "string", "nullable": True},
]


def _reject_constant(name):
    raise ValueError(f"{name} is not valid JSON")


class TestTypedParameterText:
    """Parameter text becomes valid JSON of its declared type when it can."""

    @staticmethod
    def _arguments(parser, schema, value, size):
        """Parse a call whose ``x`` is ``value``, in chunks of ``size`` if set."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {
                            "type": "object",
                            "properties": {"x": schema, "y": {"type": "integer"}},
                        },
                    },
                }
            ]
        }
        text = (
            f"<tool_call>\n<function=f>\n<parameter=x>\n{value}\n</parameter>\n"
            "<parameter=y>\n7\n</parameter>\n</function>\n</tool_call>"
        )
        if size is None:
            (call,) = parser.extract_tool_calls(text, request).tool_calls
            return json.loads(call["arguments"], parse_constant=_reject_constant)

        arguments = ""
        for start in range(0, len(text), size):
            result = parser.extract_tool_calls_streaming(
                text[:start],
                text[: start + size],
                text[start : start + size],
                request=request,
            )
            for call in (result or {}).get("tool_calls", []):
                arguments += call.get("function", {}).get("arguments") or ""
        return json.loads(arguments, parse_constant=_reject_constant)

    @pytest.mark.parametrize("size", [None, 1, 3, 1000])
    @pytest.mark.parametrize(
        "schema, value, expected",
        [
            ({"type": "string"}, "null", "null"),
            ({"type": "string"}, "nullable", "nullable"),
            *[(schema, "null", None) for schema in _NULLABLE],
            *[(schema, "nullable", "nullable") for schema in _NULLABLE],
            *[(schema, "nu", "nu") for schema in _NULLABLE],
            ({"type": "integer"}, "null", None),
            ({"type": "object"}, "null", None),
            ({}, "null", None),
        ],
    )
    def test_null_text(self, parser, schema, value, expected, size):
        assert self._arguments(parser, schema, value, size) == {"x": expected, "y": 7}

    @pytest.mark.parametrize("size", [None, 1, 4, 1000])
    @pytest.mark.parametrize(
        "kind, value, expected",
        [
            ("integer", "12", 12),
            ("integer", "", ""),
            ("integer", "12 apples", "12 apples"),
            ("integer", 'say "hi"', 'say "hi"'),
            ("integer", "line1\nline2", "line1\nline2"),
            ("integer", "1.5", 1.5),
            ("number", "", ""),
            ("number", "about 3", "about 3"),
            ("number", "NaN", "NaN"),
            ("number", "Infinity", "Infinity"),
            ("number", "1e5", 100000),
            ("boolean", "", ""),
            ("boolean", "true", True),
            ("boolean", "false", False),
            ("object", "", ""),
            ("object", "none needed", "none needed"),
            ("object", '{"a": [true, null]}', {"a": [True, None]}),
            ("object", "{'a': True}", {"a": True}),
            ("object", '{"a": ', '{"a": '),
            ("object", '{"a": NaN}', '{"a": NaN}'),
        ],
    )
    def test_non_string_text(self, parser, kind, value, expected, size):
        arguments = self._arguments(parser, {"type": kind}, value, size)

        assert arguments == {"x": expected, "y": 7}
        assert type(arguments["x"]) is type(expected)
