# SPDX-License-Identifier: Apache-2.0
"""A streaming delta may carry assistant text *and* tool calls.

The streaming paths treated ``tool_calls in result`` as "suppress everything",
so a parser that had buffered prose and then saw the whole tool-call block
arrive in one delta lost that prose. It has nowhere else to put it: the block
is complete, so there is no later delta to flush into, and the non-streaming
path returns the same text happily. The result is an assistant message whose
text silently disappears depending only on how the model's output happened to
be chunked.
"""

import pytest

from vllm_mlx.server import _extract_streaming_tool_delta, _parse_streaming_tool_content
from vllm_mlx.tool_parsers import ToolParserManager


class _StubParser:
    """Returns one canned streaming result, like a parser mid-block."""

    def __init__(self, result):
        self._result = result
        self.calls = 0

    def extract_tool_calls_streaming(self, *args, **kwargs):
        self.calls += 1
        return self._result


def _suppressed(result) -> bool:
    _, _, suppress = _parse_streaming_tool_content(
        _StubParser(result), "accumulated", "delta", {}
    )
    return suppress


class TestSuppressionKeepsText:
    def test_text_alongside_tool_calls_is_not_suppressed(self):
        """The regression: both present, and the text used to be dropped."""
        assert (
            _suppressed({"content": "Checking.", "tool_calls": [{"id": "1"}]}) is False
        )

    def test_tool_calls_alone_are_still_suppressed(self):
        """Nothing to show — the calls go out through their own path."""
        assert _suppressed({"tool_calls": [{"id": "1"}]}) is True

    def test_empty_text_alongside_tool_calls_is_suppressed(self):
        """An empty string must not open a text block."""
        assert _suppressed({"content": "", "tool_calls": [{"id": "1"}]}) is True

    def test_plain_text_is_unaffected(self):
        assert _suppressed({"content": "hello"}) is False

    def test_none_is_still_suppressed(self):
        """None means "inside markup, hold everything"."""
        assert _suppressed(None) is True

    def test_accumulated_text_still_advances(self):
        accumulated, result, _ = _parse_streaming_tool_content(
            _StubParser({"content": "x", "tool_calls": [{"id": "1"}]}),
            "abc",
            "def",
            {},
        )
        assert accumulated == "abcdef"
        assert result["content"] == "x"


_JSON_CALL = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
_XML_CALL = (
    "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
)

# One engine step can deliver several tokens in a single delta (a stream
# interval above 1, or a consumer that fell behind the engine), so the prose
# and the opener of a tool block may arrive together. Each case is the same
# model output as a one-token-per-delta stream would have delivered it.
_PROSE_AND_OPENER = [
    pytest.param(
        "hermes",
        ["Let me check.\n<tool_call>\n", _JSON_CALL, "\n</tool_call>"],
        id="hermes",
    ),
    pytest.param(
        "qwen",
        ["Let me check.\n<tool_call>\n", _JSON_CALL, "\n</tool_call>"],
        id="qwen",
    ),
    pytest.param(
        "qwen3_xml",
        ["Let me check.\n<tool_call>\n", _XML_CALL, "</tool_call>"],
        id="qwen3_xml",
    ),
    pytest.param(
        "nemotron",
        ["Let me check.\n<tool_call>\n", _XML_CALL, "</tool_call>"],
        id="nemotron",
    ),
    pytest.param(
        "minimax",
        [
            "Let me check.\n<minimax:tool_call>\n",
            '<invoke name="get_weather">\n<parameter name="city">Paris</parameter>\n',
            "</invoke>\n</minimax:tool_call>",
        ],
        id="minimax",
    ),
    pytest.param(
        "gemma4",
        [
            "Let me check.\n<|tool_call>",
            'call:get_weather{city:<|"|>Paris<|"|>}',
            "<tool_call|>",
        ],
        id="gemma4",
    ),
]


def _stream(parser, deltas):
    accumulated = ""
    content = ""
    names = []
    for delta in deltas:
        accumulated, result = _extract_streaming_tool_delta(
            parser, accumulated, delta, {}
        )
        content += (result or {}).get("content") or ""
        for call in (result or {}).get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            if name:
                names.append(name)
    return content, names


class TestProseInFrontOfAToolBlock:
    @pytest.mark.parametrize("parser_name, deltas", _PROSE_AND_OPENER)
    def test_prose_sharing_a_delta_with_the_opener_is_kept(self, parser_name, deltas):
        """The regression: the parser answered None for the whole delta."""
        parser = ToolParserManager.get_tool_parser(parser_name)(None)

        content, names = _stream(parser, deltas)

        assert content == "Let me check.\n"
        assert names == ["get_weather"]

    @pytest.mark.parametrize("parser_name, deltas", _PROSE_AND_OPENER)
    def test_same_result_as_one_token_per_delta(self, parser_name, deltas):
        """Splitting at the opener must not change what a fine stream yields."""
        prose = "Let me check.\n"
        fine = [prose, deltas[0][len(prose) :], *deltas[1:]]
        coarse_parser = ToolParserManager.get_tool_parser(parser_name)(None)
        fine_parser = ToolParserManager.get_tool_parser(parser_name)(None)

        assert _stream(coarse_parser, deltas) == _stream(fine_parser, fine)

    def test_a_delta_that_starts_with_the_opener_is_not_split(self):
        """No prose in front: the parser sees the delta untouched."""

        class _Recorder:
            def __init__(self):
                self.seen = []

            def extract_tool_calls_streaming(self, previous, current, delta, **kwargs):
                self.seen.append((previous, current, delta))
                return None

        recorder = _Recorder()
        _extract_streaming_tool_delta(recorder, "Hi ", "<tool_call>\n{", {})

        assert recorder.seen == [("Hi ", "Hi <tool_call>\n{", "<tool_call>\n{")]

    def test_a_block_that_is_already_open_is_not_split(self):
        """An opener inside the call (or an argument) never cuts the delta."""

        class _Recorder:
            def __init__(self):
                self.seen = 0

            def extract_tool_calls_streaming(self, previous, current, delta, **kwargs):
                self.seen += 1
                return None

        recorder = _Recorder()
        _extract_streaming_tool_delta(recorder, "<tool_call>\n", 'x "<function=" y', {})

        assert recorder.seen == 1
