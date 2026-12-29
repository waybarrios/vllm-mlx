# SPDX-License-Identifier: Apache-2.0
"""
Reasoning parser for GPT-OSS models using Harmony format.

Harmony uses channels for reasoning vs final content:

    <|channel|>analysis
    <|message|>Let me think about this...
    <|end|>
    <|channel|>final
    <|message|>The answer is 42.
    <|return|>

The analysis channel contains reasoning, and the final channel
contains the user-facing response.
"""

import re

from .base import DeltaMessage, ReasoningParser

_CHANNEL_HEADER_PATTERN = re.compile(
    r"(?:<\|start\|>assistant(?P<role_metadata>[^<]*))?"
    r"<\|channel\|>(?P<channel>analysis|final|commentary)\b"
    r"(?P<channel_metadata>[^<]*)"
    r"(?:<\|constrain\|>[^<]*)?<\|message\|>"
)
_RECIPIENT_PATTERN = re.compile(r"(?:^|\s)to=\S+")

_STRUCTURAL_TOKENS = (
    "<|channel|>",
    "<|message|>",
    "<|start|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|constrain|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
)
_STRUCTURAL_PATTERN = re.compile(
    "(" + "|".join(map(re.escape, _STRUCTURAL_TOKENS)) + ")"
)


def has_harmony_framing(text: str) -> bool:
    """True when ``text`` has a complete channel header.

    A lone ``<|channel|>`` is not enough. Any model can write one in a reply.
    """
    return _CHANNEL_HEADER_PATTERN.search(text) is not None


def _partial_token_length(text: str) -> int:
    """Length of a structural token that starts at the end of ``text``."""
    start = text.rfind("<", -max(map(len, _STRUCTURAL_TOKENS)))
    if start < 0:
        return 0
    suffix = text[start:]
    if any(
        token != suffix and token.startswith(suffix) for token in _STRUCTURAL_TOKENS
    ):
        return len(suffix)
    return 0


def _may_become_header(text: str) -> bool:
    """False once ``text`` can only be ordinary text after a lone marker."""
    *_, token, rest = _STRUCTURAL_PATTERN.split(text)
    if token == "<|constrain|>":
        return True
    if len(rest.split()) > 3:
        return False
    names = (
        ("assistant",) if token == "<|start|>" else ("analysis", "final", "commentary")
    )
    name = re.match(r"\w*", rest)
    assert name is not None
    if name.end() == len(rest):
        return any(known.startswith(rest) for known in names)
    return name.group() in names


class HarmonyReasoningParser(ReasoningParser):
    """
    Reasoning parser for GPT-OSS models using Harmony format.

    Extracts reasoning from the 'analysis' channel and content from
    the 'final' channel. Unaddressed commentary is public content; addressed
    messages are handled by the tool parser. Text before the first channel is
    content, so a reply without channels passes through.

    Example:
        Input: "<|channel|>analysis<|message|>Thinking...<|end|>
                <|channel|>final<|message|>Result.<|return|>"
        Output: reasoning="Thinking...", content="Result."
    """

    def __init__(self, tokenizer=None, *, include_reasoning: bool = True):
        super().__init__(tokenizer)
        self._include_reasoning = include_reasoning
        self.reset_state()

    def reset_state(self, implicit_mode: bool = False):  # noqa: ARG002
        """Reset streaming state for a new request."""
        # Channel of the open message; None hides its body.
        self._current_channel: str | None = None
        self._in_message: bool = False
        self._framed = False
        self._header: str | None = None
        self._held = ""
        self._seen_length = 0

    def extract_reasoning(
        self,
        model_output: str,
    ) -> tuple[str | None, str | None]:
        """
        Extract reasoning from complete Harmony output.

        Collects all analysis channel blocks as reasoning and the
        final and unaddressed commentary channel blocks as content.

        Args:
            model_output: Complete model output text.

        Returns:
            (reasoning, content) tuple. Either may be None.
        """
        if not has_harmony_framing(model_output):
            # A reply without channels is all content.
            return None, model_output or None
        bodies = HarmonyReasoningParser()._read(model_output, finished=True)
        reasoning = "\n".join(
            body.strip()
            for channel, body in bodies
            if channel == "analysis" and body.strip()
        )
        content = "".join(body for channel, body in bodies if channel == "final")
        return reasoning or None, content.strip() or None

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> DeltaMessage | None:
        """
        Extract reasoning from streaming Harmony output.

        Tracks the current channel and emits reasoning deltas for
        analysis channel content and content deltas for final channel.
        Only the new text is read, so the cost does not grow with the reply.

        Args:
            previous_text: Accumulated text before this delta.
            current_text: Accumulated text including this delta.
            delta_text: The new text in this streaming chunk.

        Returns:
            DeltaMessage with reasoning and/or content, or None.
        """
        start = len(current_text) - len(delta_text)
        if start != self._seen_length:
            # The caller started in the middle of a reply.
            self.reset_state()
            self._read(current_text[:start])
        self._seen_length = len(current_text)
        return self._delta(self._read(delta_text))

    def finalize_stream(self) -> DeltaMessage | None:
        """Release text held as a possible token at the end of the stream."""
        return self._delta(self._read("", finished=True))

    def _delta(self, bodies: list[tuple[str, str]]) -> DeltaMessage | None:
        reasoning = "".join(body for channel, body in bodies if channel == "analysis")
        content = "".join(body for channel, body in bodies if channel == "final")
        if not self._include_reasoning:
            reasoning = ""
        if not reasoning and not content:
            return None
        return DeltaMessage(reasoning=reasoning or None, content=content or None)

    def _read(self, text: str, *, finished: bool = False) -> list[tuple[str, str]]:
        """Consume new text and return its visible (channel, body) pieces."""
        text = self._held + text
        # Hold only a real token prefix. A disproved one (e.g. <div> or
        # <|unknown|>) is ordinary body text.
        end = len(text) if finished else len(text) - _partial_token_length(text)
        self._held = text[end:]
        bodies: list[tuple[str, str]] = []
        for index, piece in enumerate(_STRUCTURAL_PATTERN.split(text[:end])):
            if not piece:
                continue
            if index % 2:
                self._read_token(piece, bodies)
            elif self._header is not None:
                self._header += piece
                if not self._framed and not _may_become_header(self._header):
                    self._release_header(bodies)
            elif self._in_message:
                if self._current_channel is not None:
                    bodies.append((self._current_channel, piece))
            elif not self._framed:
                bodies.append(("final", piece))
        return bodies

    def _read_token(self, token: str, bodies: list[tuple[str, str]]) -> None:
        self._in_message = False
        self._current_channel = None
        header = self._header
        if header is not None and token == "<|message|>":
            match = _CHANNEL_HEADER_PATTERN.fullmatch(header + token)
            if match is None:
                self._release_header(bodies)
                return
            self._header = None
            self._framed = self._in_message = True
            recipient = f"{match['role_metadata'] or ''} {match['channel_metadata']}"
            if not _RECIPIENT_PATTERN.search(recipient):
                # Unaddressed commentary is a public assistant preamble.
                self._current_channel = (
                    "analysis" if match["channel"] == "analysis" else "final"
                )
        elif header is not None and (
            (token == "<|channel|>" and "<|channel|>" not in header)
            or (token == "<|constrain|>" and "<|channel|>" in header)
        ):
            self._header = header + token
        else:
            self._release_header(bodies)
            if token in ("<|start|>", "<|channel|>"):
                self._header = token

    def _release_header(self, bodies: list[tuple[str, str]]) -> None:
        """Return the text after a lone marker in a reply without channels."""
        text = _STRUCTURAL_PATTERN.sub("", self._header or "")
        self._header = None
        if text and not self._framed:
            bodies.append(("final", text))


def public_harmony_text(model_output: str) -> str:
    """Return what the user may see of a complete output, with or without channels."""
    bodies = HarmonyReasoningParser()._read(model_output, finished=True)
    return "".join(body for channel, body in bodies if channel == "final").strip()
