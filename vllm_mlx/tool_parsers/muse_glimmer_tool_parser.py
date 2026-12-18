# SPDX-License-Identifier: Apache-2.0
"""
ATEM tool call parser for Muse Glimmer models.

A call is a channel addressed to the tool:

    <|start|>assistant to=get_weather<|message|><atem:function_calls>
    <atem:invoke name="get_weather">
    <atem:parameter name="city">Paris</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

Live generation is constrained to one call per turn, but the chat template
also renders whatever ``tool_calls`` a replayed history entry carries as
separate channels joined by ``<|eom|>``, so multiple channels are handled
defensively either way.

Pair with the ``muse_glimmer`` reasoning parser, which removes the reasoning
channel and the first channel header. Parameters declared ``"string"`` in the
request's tool schema are kept verbatim (whitespace included); undeclared
parameters are JSON when they parse as JSON and plain strings otherwise,
matching mlx-vlm's ATEM parser. A value that would serialize to a non-finite
float -- ``NaN``/``Infinity`` literals, or an overflow such as ``1e400`` --
keeps its raw text as a string instead, so ``arguments`` is always strict JSON
(a nested container with a non-finite leaf is kept whole, as its raw text).

Only an ``<atem:invoke>`` inside a recognized ``<atem:function_calls>`` block
is a call -- a bare tag elsewhere in the turn (an XML example in the reply) is
prose, matching streaming, which only ever waits for the block wrapper.

An explicit user channel is reply text, even when it quotes a call block.
Elsewhere an unfinished call block is suppressed, preserving any visible
prefix in streaming and non-streaming alike.
"""

import json
import math
import re
import uuid
from collections.abc import Iterator, Sequence
from typing import Any

from ..atem import (
    BARE_HEADER,
    CHANNEL_HEADER_AT_START_RE as _CHANNEL_HEADER_AT_START_RE,
    EOM as _EOM,
    FRAMING_RE as _FRAMING_RE,
    HEADER,
    TOOL_CALLS_END as _TOOL_CALLS_END,
    TOOL_CALLS_START as _TOOL_CALLS_START,
    drop_empty_tool_channel,
    drop_reasoning_channel,
    partial_marker_length,
    split_at_unfinished_call,
    split_user_reply,
    strip_streaming_framing,
)
from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
)

_INVOKE_RE = re.compile(
    r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">(?P<body>.*?)</atem:invoke>',
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*?>'
    r"(?P<value>.*?)</atem:parameter>",
    re.DOTALL,
)


_STREAMING_HEADER_RE = re.compile(r"\s*(?:assistant\s+)?to=[\w.\-]*\s*")


def _generate_tool_id() -> str:
    """Generate a unique tool call ID."""
    return f"call_{uuid.uuid4().hex[:8]}"


def _visible_end(text: str) -> int:
    """Withhold a possible leading channel header or trailing marker."""
    end = len(text) - partial_marker_length(text, (_TOOL_CALLS_START,))
    if _STREAMING_HEADER_RE.fullmatch(text, 0, end):
        return 0
    if end < len(HEADER):
        head = text[:end].lstrip()
        if BARE_HEADER.startswith(head) or HEADER.startswith(head):
            return 0
    return end


def _iter_call_regions(text: str) -> Iterator[str]:
    """Yield the body of each recognized call block, in order.

    A region runs from an ``<atem:function_calls>`` opening to its close, or to
    the end of ``text`` when the block was cut off (max_tokens) -- matching the
    unit streaming waits for. An ``<atem:invoke>`` outside every region is an
    XML example in prose, never a call.
    """
    pos = 0
    while (start := text.find(_TOOL_CALLS_START, pos)) != -1:
        body_start = start + len(_TOOL_CALLS_START)
        end = text.find(_TOOL_CALLS_END, body_start)
        if end == -1:
            yield text[body_start:]
            return
        yield text[body_start:end]
        pos = end + len(_TOOL_CALLS_END)


def _reject_constant(name: str) -> Any:
    """Refuse JSON's non-standard ``NaN``/``Infinity``/``-Infinity`` literals."""
    raise ValueError(f"non-finite JSON constant: {name}")


def _has_nonfinite(value: Any) -> bool:
    """True when ``value`` holds a non-finite float, at any depth."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, float) and not math.isfinite(item):
            return True
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return False


def _parse_value(value: str, *, is_string: bool = False) -> Any:
    if is_string:
        # Declared string parameter: keep raw, whitespace included.
        return value
    try:
        # ``parse_constant`` rejects bare NaN/Infinity; the nonfinite sweep
        # also catches overflow (``1e400`` -> inf). Either way the raw text is
        # kept as a string so the emitted arguments stay strict JSON.
        parsed = json.loads(value, parse_constant=_reject_constant)
    except (json.JSONDecodeError, TypeError, ValueError):
        return value
    return value if _has_nonfinite(parsed) else parsed


@ToolParserManager.register_module(["muse_glimmer"])
class MuseGlimmerToolParser(ToolParser):
    """Tool call parser for Muse Glimmer's ATEM function calls."""

    STREAMING_MARKERS = (_TOOL_CALLS_START,)
    # <atem:function_calls> spans several tokens, so the routing layer cannot
    # wait for the complete marker before handing deltas to this parser.
    REQUIRES_EAGER_STREAMING = True
    # Every call is its own to=<tool> channel: an <atem:function_calls>
    # example inside a to=self reasoning channel is prose, never a call, so
    # the server must not redirect reasoning into the tool stream.
    TOOL_MARKUP_IN_REASONING = False
    # The chat template renders role="tool" messages and tool_calls channels
    # natively, so replayed history needs no text conversion.
    SUPPORTS_NATIVE_TOOL_FORMAT = True

    @staticmethod
    def _string_argument_names(
        request: dict[str, Any] | None, tool_name: str
    ) -> set[str]:
        if request is None:
            return set()
        for tool in request.get("tools", []):
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if not isinstance(function, dict) or function.get("name") != tool_name:
                continue
            parameters = function.get("parameters")
            properties = (
                parameters.get("properties", {}) if isinstance(parameters, dict) else {}
            )
            return {
                name
                for name, schema in properties.items()
                if isinstance(schema, dict) and schema.get("type") == "string"
            }
        return set()

    def __init__(self, tokenizer=None):
        super().__init__(tokenizer)
        # Whether the first block has opened; reset per request via reset().
        self._in_calls = False
        # Stashed by extract_tool_calls_streaming so finalize_streaming
        # (whose signature has no request) can keep schema-aware parsing.
        self._request: dict[str, Any] | None = None

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        model_output = drop_empty_tool_channel(model_output)
        reply, text = split_user_reply(drop_reasoning_channel(model_output))
        text = _FRAMING_RE.sub("", text)
        marker = text.find(_TOOL_CALLS_START)
        # Without calls, report suppressed text as "" and not None: the server
        # treats None as "nothing extracted" and falls back to the raw output,
        # which would leak the reasoning and framing removed here.
        if marker == -1:
            visible, _ = split_at_unfinished_call(text)
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=(reply if reply is not None else visible).strip(),
            )
        # Scan only inside recognized ``<atem:function_calls>`` regions, the
        # same unit streaming waits for: a bare ``<atem:invoke>`` elsewhere in
        # the turn (e.g. an XML example in the reply) is prose, not a call.
        tool_calls = []
        for region in _iter_call_regions(text):
            for invoke in _INVOKE_RE.finditer(region):
                # Schema lookup once per call, not once per parameter.
                string_args = self._string_argument_names(request, invoke.group("name"))
                arguments = {
                    param.group("name"): _parse_value(
                        param.group("value"),
                        is_string=param.group("name") in string_args,
                    )
                    for param in _PARAMETER_RE.finditer(invoke.group("body"))
                }
                tool_calls.append(
                    {
                        "id": _generate_tool_id(),
                        "name": invoke.group("name"),
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    }
                )
        content = reply
        if content is None:
            content = text[:marker].strip()
            if _CHANNEL_HEADER_AT_START_RE.fullmatch(content) or _EOM in content:
                content = ""
        content = content.strip()
        return ExtractedToolCallInformation(
            tools_called=bool(tool_calls),
            tool_calls=tool_calls,
            content=(content or None) if tool_calls else content,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int] | None = None,
        current_token_ids: Sequence[int] | None = None,
        delta_token_ids: Sequence[int] | None = None,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Stream text before the first ``<atem:function_calls>`` as content,
        withholding a trailing partial marker, then buffer each block and emit
        its calls once it closes.
        """
        self._request = request
        result: dict[str, Any] = {}
        reply, current_text = split_user_reply(
            drop_reasoning_channel(current_text, final=False), final=False
        )
        previous_reply, previous_text = split_user_reply(
            drop_reasoning_channel(previous_text, final=False), final=False
        )
        if reply is not None:
            piece = reply[len(previous_reply or "") :]
            if piece:
                result["content"] = piece
        elif not self._in_calls:
            visible = strip_streaming_framing(current_text)
            sent = _visible_end(strip_streaming_framing(previous_text))
            overlap = max(0, len(previous_text) - len(_TOOL_CALLS_START) + 1)
            start = current_text.find(_TOOL_CALLS_START, overlap)
            if start == -1:
                piece = visible[sent : _visible_end(visible)]
                # A marker appearing anywhere in this turn means everything
                # before it is channel/redirect text, not reply (the reply is
                # its own to=user channel); never stream it as content.
                if _TOOL_CALLS_START in current_text:
                    return None
                return {"content": piece} if piece else None
            self._in_calls = True
            prefix = _FRAMING_RE.sub("", current_text[:start])
            if prefix.strip() and not _CHANNEL_HEADER_AT_START_RE.fullmatch(
                prefix.strip()
            ):
                piece = prefix[sent:].rsplit(_EOM, 1)[-1]
                if piece:
                    result["content"] = piece
        overlap = max(0, len(previous_text) - len(_TOOL_CALLS_END) + 1)
        if current_text.find(_TOOL_CALLS_END, overlap) != -1:
            tool_calls = self.extract_tool_calls(current_text, request).tool_calls
            if emitted := self._new_streaming_tool_calls(tool_calls):
                result["tool_calls"] = emitted["tool_calls"]
        return result or None

    def reset(self) -> None:
        """Reset parser state for a new request."""
        super().reset()
        self._in_calls = False
        self._request = None

    def finalize_streaming(self, current_text: str) -> dict[str, Any] | None:
        """Resolve streaming state at end of generation.

        Flush held reply text or recover calls whose invoke closed before the
        block wrapper arrived. Drop a partial marker in a tool channel.
        """
        text = drop_reasoning_channel(current_text)
        reply, tail = split_user_reply(text)
        if _TOOL_CALLS_START in tail:
            final = self.extract_tool_calls(tail, self._request)
            return self._new_streaming_tool_calls(final.tool_calls)
        streamed = drop_reasoning_channel(current_text, final=False)
        if reply is not None:
            previous_reply, _ = split_user_reply(streamed, final=False)
            piece = reply[len(previous_reply or "") :]
        else:
            text = _FRAMING_RE.sub("", drop_empty_tool_channel(text))
            if split_at_unfinished_call(text)[1]:
                return None
            piece = text[_visible_end(strip_streaming_framing(streamed)) :]
        return {"content": piece} if piece else None
