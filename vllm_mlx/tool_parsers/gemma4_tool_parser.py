# SPDX-License-Identifier: Apache-2.0
"""
Gemma 4 tool call parser for vllm-mlx.

Handles Gemma 4's native tool call format:
  <|tool_call>call:func_name{<|"|>key<|"|>: <|"|>value<|"|>, num: 42}<tool_call|>

Gemma 4 uses special tokens instead of JSON:
- <|tool_call> / <tool_call|> delimit tool call blocks
- <|"|> replaces " for string values
- Keys are unquoted bare identifiers
- Multiple call:name{...} can appear in a single block

Fallback forms (issue #80): under long system prompts + multi-turn + several
tools, Gemma 4 frequently abandons the canonical brace form and instead emits
its call as plain text in `content`, using Python-style call syntax:

  e4b: <|tool_call>call:radarr_get_movies(search="Dune")
  e2b: ```tool_code
       radarr_get_movies(search="Dune")
       ```
  e2b: tool_code = radarr_get_movies(search="Dune")
       print(tool_code)

Python forms use the AST parser and may appear alongside native calls.

Reference: mlx-lm PR #1105, vllm PR #38837
"""

import ast
import json
import logging
import re
import textwrap
import uuid
from collections.abc import Sequence
from typing import Any

from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
)

logger = logging.getLogger(__name__)

# Delimiters
TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"

# Placeholder token used during <|"|> extraction. Matches \x00 + digits + \x00.
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")

# Pattern to extract <|"|>-delimited strings (non-greedy, supports multiline)
_STRING_DELIM_RE = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)

# Pattern to match call:name followed by a { (we extract balanced braces manually)
_CALL_PREFIX = re.compile(r"call:([\w-]+)\s*\{")

# Pattern to quote bare keys: word followed by : at start or after , or {
_BARE_KEY = re.compile(r"(?<=[{,])\s*(\w+)\s*:")

# Pattern to quote bare string VALUES that the template omitted <|"|> around.
# This fires when a schema uses a nullable type like ["string","null"] or an
# enum field without explicit "type": the template takes the non-STRING branch
# and emits the value raw. Preceded by a value-position separator (: [ ,), a
# word starting with a letter, followed by ,/}/]. JSON literals true/false/null
# are filtered out inside the substitution. Ref: llama.cpp PR #21327.
_BARE_VALUE = re.compile(r"(?<=[:\[,])(\s*)([A-Za-z_][\w\-]*)(?=\s*[,}\]])")
_JSON_LITERALS = frozenset({"true", "false", "null"})

# Max arg block length to prevent runaway parsing on malformed input (1 MB)
_MAX_ARG_BLOCK_LEN = 1_048_576

# --- Fallback forms (issue #80) ---------------------------------------------
_TOOL_CODE_FENCE_RE = re.compile(r"```tool_code\b[^\n]*\n(.*?)```", re.DOTALL)
# Match on the original text so that only a line-leading assignment qualifies.
_FALLBACK_MARKER_RE = re.compile(
    r"```tool_code\b|(?:call:|^[ \t]*tool_code\s*=\s*)(\w+)\s*\(", re.MULTILINE
)
_MARKER_RE = re.compile(
    r"<think>|</think>|<\|channel>thought|<\|tool_call>|<tool_call\|>|"
    + _FALLBACK_MARKER_RE.pattern
    + "|"
    + _CALL_PREFIX.pattern,
    re.MULTILINE,
)
# Gemma also switches directly from a thought channel to a native tool block.
_CHANNEL_END = re.compile(r"<channel\|>|<\|channel>response|(?=<\|tool_call>)")
_THINK_END = re.compile("</think>")


# The same forms, and the start delimiter, cut at the end of the text so far.
_PARTIAL_CALL_RE = re.compile(
    r"(?:"
    + "|".join(
        boundary + re.escape(marker[:size])
        for boundary, marker in (
            ("", TOOL_CALL_START),
            ("", TOOL_CALL_END),
            ("", "<think>"),
            ("", "</think>"),
            ("", "<|channel>thought"),
            ("(?<!`)", "```tool_code"),
            (r"\b", "tool_code"),
            ("", "call:"),
        )
        for size in range(1, len(marker) + 1)
    )
    + r"|\btool_code\s*=\s*\w*\s*|\btool_code\s+|call:[\w-]+\s*)\Z"
)
_CANONICAL_BLOCK_RE = re.compile(
    re.escape(TOOL_CALL_START) + ".*?" + re.escape(TOOL_CALL_END), re.DOTALL
)


def split_tool_call_text(text: str) -> tuple[str, str, bool]:
    """Separate the tool calls written inside a thought from the thought.

    Returns the thought, the call text, and whether the calls use the native
    delimiters instead of one of the fallback forms.
    """
    blocks = _CANONICAL_BLOCK_RE.findall(text)
    if blocks:
        return _CANONICAL_BLOCK_RE.sub("", text), "".join(blocks), True
    marker = _FALLBACK_MARKER_RE.search(text)
    if marker and Gemma4ToolParser().extract_tool_calls(text).tools_called:
        return text[: marker.start()], text[marker.start() :], False
    return text, "", False


def _find_balanced_brace(text: str, start: int) -> int:
    """Find the index of the closing } that balances the { at `start`.

    Before counting braces, <|"|>-delimited strings are conceptually opaque --
    we skip over <|"|>...<|"|> regions so that braces inside string values
    (e.g. code snippets) don't affect depth counting.

    Args:
        text: The string to search (may contain <|"|> tokens)
        start: Index of the opening {

    Returns:
        Index of the matching } in the ORIGINAL text, or -1 if not found
    """
    if len(text) - start > _MAX_ARG_BLOCK_LEN:
        return -1

    depth = 0
    i = start
    in_string = False
    while i < len(text):
        if text.startswith('<|"|>', i):
            in_string = not in_string
            i += 5
            continue
        if not in_string:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _paren_boundary(text: str, start: int) -> tuple[int, bool]:
    """Find the index of the closing ) that balances the ( at `start`.

    Python string literals ('...'/"...") are treated as opaque so that parens
    inside string argument values don't affect depth counting.

    Return the exclusive end and whether the call is complete. An unquoted
    protocol boundary interrupts a malformed call. Zero means more text is needed.
    """
    if len(text) - start > _MAX_ARG_BLOCK_LEN:
        return 0, False

    depth = 0
    i = start
    quote: str | None = None
    while i < len(text):
        c = text[i]
        if quote is not None:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in ("'", '"'):
            quote = c
        elif c == "<" and text.startswith((TOOL_CALL_START, "</think>"), i):
            return i, False
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1, True
        i += 1
    return 0, False


def _quote_bare_value(m: re.Match[str]) -> str:
    """Substitution callback for _BARE_VALUE — quotes bare identifiers that
    are not JSON literals (true/false/null)."""
    ws, word = m.group(1), m.group(2)
    if word in _JSON_LITERALS:
        return m.group(0)
    return f'{ws}"{word}"'


def _gemma4_args_to_json(text: str) -> str:
    """Convert Gemma 4 tool call args to valid JSON.

    Four-step conversion (ORDER MATTERS):
    1. Extract <|"|>-delimited strings into numbered \\x00N\\x00 placeholders.
       This protects string contents from step 2's bare-key quoting -- without
       this, a string value like "key: value" would be corrupted.
    2. Quote bare keys (word: -> "word":) now that strings are safe.
    3. Quote bare string VALUES that the template emitted without <|"|>
       wrappers. Happens with nullable/enum schemas where the STRING branch
       of the template isn't taken.
    4. Restore placeholders as properly JSON-escaped strings via json.dumps().
       Uses a single re.sub pass (O(len(text))) instead of per-placeholder replace.
    """
    strings: list[str] = []

    def _capture(m: re.Match) -> str:
        strings.append(m.group(1))
        return f"\x00{len(strings) - 1}\x00"

    # Step 1: Extract <|"|>-delimited strings
    text = _STRING_DELIM_RE.sub(_capture, text)

    # Step 2: Quote bare keys
    text = _BARE_KEY.sub(r'"\1":', text)

    # Step 3: Quote bare string values (nullable / enum-without-type schemas)
    text = _BARE_VALUE.sub(_quote_bare_value, text)

    # Step 4: Restore captured strings as properly escaped JSON strings
    def _restore(m: re.Match) -> str:
        idx = int(m.group(1))
        return json.dumps(strings[idx]) if idx < len(strings) else m.group(0)

    text = _PLACEHOLDER_RE.sub(_restore, text)

    return text


def _call_node_to_tool(call: ast.Call) -> tuple[str, dict[str, Any]] | None:
    """Map a Python `ast.Call` node to (function_name, kwargs_dict).

    Only keyword arguments are mapped (Gemma emits its tool calls as kwargs);
    positional args are ignored because the parameter names aren't recoverable.
    Returns None if the name or any argument value isn't a plain literal.
    """
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr  # e.g. module.fn -> fn
    else:
        return None

    args: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is None:  # **kwargs splat — can't represent
            continue
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError):
            return None
    return name, args


def _parse_python_call(src: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a single `fn(...)` Python call expression into (name, kwargs)."""
    try:
        node = ast.parse(src.strip(), mode="eval")
    except SyntaxError:
        return None
    if not isinstance(node.body, ast.Call):
        return None
    return _call_node_to_tool(node.body)


def _parse_calls_from_code(code: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse every top-level `fn(...)` call statement in a code-fence body."""
    results: list[tuple[str, dict[str, Any]]] = []
    try:
        module = ast.parse(textwrap.dedent(code).strip(), mode="exec")
    except SyntaxError:
        return results
    for stmt in module.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            parsed = _call_node_to_tool(stmt.value)
            if parsed is not None:
                results.append(parsed)
    return results


def _strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Remove the given [start, end) spans from `text` (handles overlaps)."""
    if not spans:
        return text
    out: list[str] = []
    last = 0
    for start, end in sorted(spans):
        if start < last:  # overlapping / contained — extend the cut
            last = max(last, end)
            continue
        out.append(text[last:start])
        last = end
    out.append(text[last:])
    return "".join(out)


def generate_tool_id() -> str:
    """Generate a unique tool call ID."""
    return f"call_{uuid.uuid4().hex[:8]}"


def _pending_thought_end(text: str, start: int) -> int:
    """Locate a closing tag beyond a stalled marker, outside quoted arguments."""
    if text.find("</think>", start) < 0:
        return -1
    quote = None
    i = start
    while i < len(text):
        if quote:
            if text.startswith(quote, i):
                i += len(quote)
                quote = None
                continue
            if text[i] == "\\" and len(quote) == 1:
                i += 2
                continue
        elif text.startswith("</think>", i):
            return i
        elif text.startswith('<|"|>', i):
            quote = '<|"|>'
            i += len(quote)
            continue
        elif text[i] in ("'", '"'):
            quote = text[i]
        i += 1
    return -1


class _CallScanner:
    """Consume complete forms in source order, resuming at incomplete markers."""

    def __init__(self) -> None:
        self.pos = 0
        self.native = False
        self.has_brace_call = False
        self.content_end: int | None = None
        self.spans: list[tuple[int, int]] = []

    def scan(self, text: str, *, final: bool = False) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        while self._consume(text, calls, final):
            # An unfinished form can hide an implicit thought boundary.
            # Resume at the tag so it clears pending calls before dispatch.
            close = _pending_thought_end(text, self.pos)
            if close < 0:
                break
            self.pos = close
        return calls

    def _consume(self, text: str, calls: list[dict[str, Any]], final: bool) -> bool:
        """Return True only when an unfinished tool form blocked the scan."""
        while marker := _MARKER_RE.search(text, self.pos):
            start = self.pos = marker.start()
            token = marker.group()
            if token == "</think>":
                # The prompt may have opened a thought. Discard pending calls
                # before dispatch, even if earlier deltas contained plain text.
                calls.clear()
                self.native = self.has_brace_call = False
                self.content_end = None
                self.pos = marker.end()
                self.spans = [(0, self.pos)]
                continue
            if token in ("<think>", "<|channel>thought"):
                close = _THINK_END if token == "<think>" else _CHANNEL_END
                match = close.search(text, marker.end())
                if not match:
                    return False
                self.pos = match.end()
                self.spans.append((start, self.pos))
                continue

            if token in (TOOL_CALL_START, TOOL_CALL_END):
                self.native = token == TOOL_CALL_START
                if self.native and self.content_end is None:
                    self.content_end = start
                self.pos = marker.end()
                continue

            if token.endswith("{"):
                if not self.native:
                    self.pos = marker.end()
                    continue
                # Brace calls are dispatched only once the native block closes.
                if not final and text.find(TOOL_CALL_END, marker.end()) < 0:
                    break
                opening = marker.end() - 1
                end = _find_balanced_brace(text, opening) + 1
                if not end:
                    break
                self.pos = end
                name = marker.group(2)
                try:
                    arguments = _gemma4_args_to_json(text[opening:end])
                    json.loads(arguments)
                except ValueError as error:
                    logger.warning("Invalid Gemma 4 arguments for %s: %s", name, error)
                    continue
                self.has_brace_call = True
                parsed = [(name, arguments)]
            elif token.startswith("```"):
                fence = _TOOL_CODE_FENCE_RE.match(text, start)
                if not fence:
                    break
                self.pos = fence.end()
                parsed = [
                    (name, json.dumps(args))
                    for name, args in _parse_calls_from_code(fence.group(1))
                ]
            else:
                opening = marker.end() - 1
                end, complete = _paren_boundary(text, opening)
                if not end:
                    break
                self.pos = end
                if not complete:
                    continue
                call = _parse_python_call(marker.group(1) + text[opening:end])
                if not call:
                    continue
                parsed = [(call[0], json.dumps(call[1]))]

            if parsed:
                if self.content_end is None:
                    self.content_end = start
                self.spans.append((start, self.pos))
                for name, arguments in parsed:
                    calls.append(
                        dict(id=generate_tool_id(), name=name, arguments=arguments)
                    )
        else:
            partial = _PARTIAL_CALL_RE.search(text, self.pos)
            self.pos = partial.start() if partial else len(text)
            # A split assignment can begin with indentation in an earlier delta.
            if self.pos and text[self.pos - 1] in " \t":
                line = text.rfind("\n", 0, self.pos) + 1
                if not text[line : self.pos].strip(" \t"):
                    self.pos = line
            return False
        return True


@ToolParserManager.register_module("gemma4")
class Gemma4ToolParser(ToolParser):
    """
    Tool call parser for Gemma 4 models.

    Parses: <|tool_call>call:func{<|"|>key<|"|>: <|"|>val<|"|>}<tool_call|>

    Used when --enable-auto-tool-choice --tool-call-parser gemma4 are set.
    """

    # The chat template renders <|tool_response> (token 50) when the assistant
    # emits a tool call without its own tool_responses block — it's the signal
    # that it's the runtime's turn, not the model's. Treat it as EOG so the
    # model doesn't keep generating past the tool call.
    # Ref: llama.cpp PR #21418.
    extra_stop_tokens = ["<|tool_response>"]

    # The fallback forms have no special token, so the server must be told to
    # send the text here when one of them starts.
    STREAMING_MARKERS = ("```", "tool", "call")
    # Text that may start a call is held, so the parser must see every delta and
    # the end of the stream to give it back.
    REQUIRES_EAGER_STREAMING = True

    def __init__(self, tokenizer=None):
        super().__init__(tokenizer)
        self._reset_position()

    def reset(self) -> None:
        super().reset()
        self._reset_position()

    def _reset_position(self) -> None:
        self._sent: int | None = None  # Characters already returned as content.
        self._scanner = _CallScanner()

    def _release(self, text: str, end: int) -> str:
        """Return the text up to ``end`` that has not been sent yet."""
        assert self._sent is not None
        released = text[self._sent : end]
        self._sent = max(self._sent, end)
        return released

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        """Extract tool calls from a complete Gemma 4 model response."""
        scanner = _CallScanner()
        tool_calls = scanner.scan(model_output, final=True)
        if not tool_calls:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        if scanner.has_brace_call:
            model_output = model_output[: scanner.content_end]
        content = _strip_spans(model_output, scanner.spans)
        # Drop any stray Gemma tool-call markers left in the surrounding text.
        content = content.replace(TOOL_CALL_START, "").replace(TOOL_CALL_END, "")
        # Drop residual `print(tool_code)` lines left by the unfenced assignment
        # convention — they are bookkeeping noise, not reply content.
        content = re.sub(r"(?m)^[ \t]*print\([^\n]*\)[ \t]*$", "", content)
        final_content = content.strip() or None

        return ExtractedToolCallInformation(
            tools_called=True, tool_calls=tool_calls, content=final_content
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
        """Extract tool calls from streaming Gemma 4 model output.

        Text that may turn into a call is held back, and returned as content if
        it does not.
        """
        if self._sent is None:
            self._sent = len(previous_text)
            if previous_text:
                self.prev_tool_call_arr.extend(self._scanner.scan(previous_text))

        calls = self._scanner.scan(current_text)
        result = {}
        if calls:
            result = (
                self._new_streaming_tool_calls([*self.prev_tool_call_arr, *calls]) or {}
            )
        end = self._scanner.content_end
        content = self._release(current_text, self._scanner.pos if end is None else end)
        if content:
            result["content"] = content
        return result or None

    def finalize_streaming(self, current_text: str) -> dict[str, Any] | None:
        """Return text held for a fallback call that never completed."""
        if self._sent is None or self._scanner.content_end is not None:
            return None
        content = self._release(current_text, len(current_text))
        return {"content": content} if content else None
