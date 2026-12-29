# SPDX-License-Identifier: Apache-2.0
"""
Harmony tool call parser for GPT-OSS models.

Harmony uses control tokens and channels for tool calling:

    <|channel|>commentary to=functions.get_weather
    <|constrain|>json
    <|message|>{"location": "San Francisco"}
    <|call|>

The final response is in the 'final' channel:

    <|channel|>final
    <|message|>The weather is 72F.
    <|return|>
"""

import json
import re
import uuid
from collections.abc import Sequence
from typing import Any

from ..reasoning.harmony_parser import HarmonyReasoningParser, public_harmony_text
from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
    ToolParserTokenizer,
)


def _generate_tool_id() -> str:
    """Generate a unique tool call ID."""
    return f"call_{uuid.uuid4().hex[:8]}"


# Terminator captured as named group: \Z (end-of-string) and a following
# <|channel|> are treated more strictly than explicit terminators — truncated
# mid-block output, or args that would span into a later channel, must not
# become a structured tool call with malformed/glued args.
_COMMENTARY_BLOCK_PATTERN = re.compile(
    r"(?:<\|start\|>assistant(?P<role_metadata>[^<]*))?"
    r"<\|channel\|>commentary\b(?P<channel_metadata>[^<]*)"
    r"(?:\s*<\|constrain\|>\w+)?"
    r"\s*<\|message\|>(?P<arguments>(?:(?!<\|channel\|>).)*?)"
    r"(?P<terminator><\|call\|>|<\|end\|>|<\|return\|>|<\|start\|>|<\|channel\|>|\Z)",
    re.DOTALL,
)

# Tokens that can end a commentary block.
_BLOCK_END_PATTERN = re.compile(r"<\|(?:call|end|return|start)\|>|<\|channel\|>final")
_MAX_BLOCK_END_LENGTH = len("<|channel|>final")

_TOOL_RECIPIENT_PATTERN = re.compile(r"(?:^|\s)to=functions\.([A-Za-z0-9_-]+)(?=\s|$)")


@ToolParserManager.register_module(["harmony", "gpt-oss"])
class HarmonyToolParser(ToolParser):
    """
    Tool call parser for GPT-OSS models using Harmony format.

    Harmony uses control tokens and 3 channels:
    - analysis: internal reasoning (handled by reasoning parser)
    - commentary: tool calls addressed with to=functions.{name}
    - final: user-facing response

    Used when --enable-auto-tool-choice --tool-call-parser harmony are set.
    """

    SUPPORTS_NATIVE_TOOL_FORMAT = False

    def __init__(self, tokenizer: ToolParserTokenizer | None = None):
        super().__init__(tokenizer)
        self._channels = HarmonyReasoningParser()
        # (position, name, arguments) of every call already streamed.
        self._emitted_calls: set[tuple[int, str, str]] = set()

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        """
        Extract tool calls from a complete Harmony model response.

        Parses commentary channel blocks for tool calls and the final
        channel for the user-facing content.
        """
        tool_calls = []

        # Extract tool calls from commentary channel blocks
        for match in _COMMENTARY_BLOCK_PATTERN.finditer(model_output):
            metadata = (
                (match.group("role_metadata") or "")
                + " "
                + match.group("channel_metadata")
            )
            recipient = _TOOL_RECIPIENT_PATTERN.search(metadata)
            if recipient is None:
                continue
            tool_name = recipient.group(1)
            args_str = match.group("arguments").strip()
            terminator = match.group("terminator")
            # End-of-string and a following channel boundary mean the args
            # did not stop at an explicit call terminator: truncated or moved
            # on to another channel, never a call.
            strict = terminator in ("", "<|channel|>")

            try:
                arguments = json.loads(args_str)
                tool_calls.append(
                    {
                        "id": _generate_tool_id(),
                        "name": tool_name,
                        "arguments": (
                            json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments)
                        ),
                    }
                )
            except json.JSONDecodeError:
                if strict:
                    # No explicit terminator + invalid JSON: treat as
                    # truncated, not a tool call.
                    continue
                # Explicit terminator + invalid JSON: keep raw-args fallback.
                tool_calls.append(
                    {
                        "id": _generate_tool_id(),
                        "name": tool_name,
                        "arguments": args_str,
                    }
                )

        # Streaming reads public text with the same parser, so both agree.
        content = public_harmony_text(model_output)

        if tool_calls:
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=content or None,
            )

        return ExtractedToolCallInformation(
            tools_called=False,
            tool_calls=[],
            content=content,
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
        Extract tool calls from streaming Harmony model output.

        A commentary block completes when an explicit terminator arrives
        (<|call|>, <|end|>, <|return|>, <|start|>) or when the model moves on
        to the <|channel|>final block; the completed call is emitted once
        (deduplicated by block index, name and arguments). Final-channel content
        is emitted as regular content deltas and plain text passes unchanged.
        """
        result: dict[str, Any] = {}
        delta = self._channels.extract_reasoning_streaming(
            previous_text, current_text, delta_text
        )
        if delta and delta.content:
            result["content"] = delta.content

        # Look only at the end of the text, with enough of the previous chunks
        # to see a token that was split between them.
        tail = current_text[-(len(delta_text) + _MAX_BLOCK_END_LENGTH - 1) :]
        seen = len(tail) - len(delta_text)
        if any(match.end() > seen for match in _BLOCK_END_PATTERN.finditer(tail)):
            result.update(self._extract_unemitted_tool_calls(current_text) or {})
        return result or None

    def _extract_unemitted_tool_calls(self, current_text: str) -> dict[str, Any] | None:
        result = self.extract_tool_calls(current_text)
        emitted = []
        for i, tc in enumerate(result.tool_calls):
            signature = (i, tc["name"], tc["arguments"])
            if signature not in self._emitted_calls:
                self._emitted_calls.add(signature)
                emitted.append(
                    {
                        "index": i,
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                )
        return {"tool_calls": emitted} if emitted else None

    def finalize_streaming(self, current_text: str) -> dict[str, Any] | None:
        """Release held text and emit a valid call that ended with the stream."""
        result: dict[str, Any] = {}
        delta = self._channels.finalize_stream()
        if delta and delta.content:
            result["content"] = delta.content
        result.update(self._extract_unemitted_tool_calls(current_text) or {})
        return result or None

    def reset(self) -> None:
        """Reset parser state for a new request."""
        super().reset()
        self._channels.reset_state()
        self._emitted_calls = set()
