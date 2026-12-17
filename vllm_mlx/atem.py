# SPDX-License-Identifier: Apache-2.0
"""
ATEM channel framing shared by the Muse Glimmer parsers.

Muse Glimmer addresses each assistant message to a recipient:

    <|start|>assistant to=self<|message|>[reasoning]<|eom|>
    <|start|>assistant to=user<|message|>[content]<|eot|>
    <|start|>assistant to=get_weather<|message|><atem:function_calls>...

``self`` is the reasoning channel, ``user`` is the reply channel, and any other
recipient is a tool. The reasoning parser
(``vllm_mlx.reasoning.muse_glimmer_parser``) and the tool parser
(``vllm_mlx.tool_parsers.muse_glimmer_tool_parser``) must classify a header the
same way -- which of them runs first depends on the endpoint -- so the rules
live here instead of being duplicated in each parser. ``self`` and ``user`` are
reserved recipients and cannot be tool names; the server rejects those names at
request-validation time (``_validate_muse_glimmer_tool_names``).
"""

import re

MESSAGE = "<|message|>"
FRAMING = ("<|start|>", MESSAGE)
FRAMING_RE = re.compile("|".join(map(re.escape, FRAMING)))
TOOL_CALLS_START = "<atem:function_calls>"
TOOL_CALLS_END = "</atem:function_calls>"
INVOKE_START = "<atem:invoke"
INVOKE_END = "</atem:invoke>"
EOM = "<|eom|>"

# A later channel carries the ``assistant`` prefix; a turn's first channel has
# none (the generation prompt already ended in ``<|start|>assistant``), so a
# header opening straight into content or a tool call -- skipping ``to=self``
# -- is bare, not ``assistant``-prefixed.
HEADER = "assistant to="
BARE_HEADER = "to="

_RECIPIENT_RE = re.compile(r"[\w.\-]*")


# The engine removes the message marker from a complete output, so the reply
# ``to=user<|message|>Example`` reads ``to=userExample``, like a tool name.
# No reply starts like ``to=user_lookup``.
_MAYBE_REPLY_RE = re.compile(r"(?:self|user)(?!_[^\W_]).")
_INVOKE_TAG_RE = re.compile(r"<atem:invoke\b[^>]*?\bname=\"([^\"]+)\"[^>]*>")

# With the marker still there, the reasoning channel is not ambiguous.
_REASONING_OPEN_RE = re.compile(
    r"\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to=self\s*<\|message\|>"
)

# A tool channel cut before its call started. A complete output has no message
# marker, because the engine removed it.
_EMPTY_TOOL_CHANNEL_RE = re.compile(
    r"(?:\A|(?<=<\|eom\|>))\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to="
    r"(?:(?!(?:self|user)\s*<)[\w.\-]+\s*<\|message\|>"
    r"|(?:(?!self|user)|(?=(?:self|user)_[^\W_]))[\w.\-]+)\s*\Z"
)


def opens_reasoning(text: str) -> bool:
    """Whether ``text`` starts with a complete reasoning channel header."""
    return _REASONING_OPEN_RE.match(text) is not None


def drop_empty_tool_channel(text: str) -> str:
    """Drop a tool header with no call after it from the end of the output."""
    return _EMPTY_TOOL_CHANNEL_RE.sub("", text)


def _is_tool_call(name: str, after: str) -> bool | None:
    """Whether the text after a recipient makes it a tool channel.

    None means that more text is needed to know.
    """
    block = after.lstrip()
    if not block.startswith(TOOL_CALLS_START):
        return None if TOOL_CALLS_START.startswith(block) else False
    if not _MAYBE_REPLY_RE.match(name):
        return True
    # A reply can quote a call, but not one named like its own first word.
    call = block[len(TOOL_CALLS_START) :].lstrip()
    if tag := _INVOKE_TAG_RE.match(call):
        return tag.group(1) == name
    unfinished = INVOKE_START.startswith(call) or (
        call.startswith(INVOKE_START) and ">" not in call
    )
    return None if unfinished else False


def _header_end(text: str, prefix: str) -> int:
    """Return where a leading tool or user header ends, or 0 without one."""
    if not text.startswith(prefix):
        return 0
    start = len(prefix)
    end = _RECIPIENT_RE.match(text, start).end()
    if end > start and _is_tool_call(text[start:end], text[end:]):
        return end
    return start + len("user") if text.startswith("user", start) else 0


# Any channel header at the start of a turn, whatever the recipient.
CHANNEL_HEADER_AT_START_RE = re.compile(r"(?:assistant\s+)?to=[\w.\-]+")
_REPLY_HEADER_RE = re.compile(r"\s*(?:<\|start\|>\s*)?(?:assistant\s+)?to=user")


def user_reply_start(text: str, *, final: bool = True) -> int | None:
    """Return the body offset of a leading user channel, if resolved."""
    match = _REPLY_HEADER_RE.match(text)
    if not match:
        return None
    end = match.end()
    recipient_end = _RECIPIENT_RE.match(text, end).end()
    rest = text[recipient_end:].lstrip()
    if rest.startswith(MESSAGE):
        return len(text) - len(rest) + len(MESSAGE) if recipient_end == end else None
    if recipient_end != end:
        name = text[end - len("user") : recipient_end]
        tool = _is_tool_call(name, text[recipient_end:])
        if tool is None and final:
            # The output was cut inside a block. It is a call if it touches the name.
            touches = recipient_end == len(text) - len(rest)
            tool = rest.startswith("<atem:") and (touches or name.startswith("user_"))
        if tool is not False:
            return None
    if not final and (
        MESSAGE.startswith(rest)
        or (TOOL_CALLS_START.startswith(rest) and rest != TOOL_CALLS_START)
    ):
        return None
    return end


def partial_marker_length(text: str, markers: tuple[str, ...]) -> int:
    """Count characters in a trailing partial marker."""
    limit = min(len(text), max(map(len, markers)) - 1)
    return next(
        (
            size
            for size in range(limit, 0, -1)
            if any(marker.startswith(text[-size:]) for marker in markers)
        ),
        0,
    )


def strip_streaming_framing(text: str) -> str:
    end = len(text) - partial_marker_length(text, FRAMING)
    return FRAMING_RE.sub("", text[:end])


def split_user_reply(text: str, *, final: bool = True) -> tuple[str | None, str]:
    """Extract the leading user reply and the channels after its end marker."""
    start = user_reply_start(text, final=final)
    if start is None:
        return None, text
    reply, eom, remainder = text[start:].partition(EOM)
    if not final and not eom:
        end = len(reply) - partial_marker_length(reply, (EOM,))
        return strip_streaming_framing(reply[:end]).lstrip(), remainder
    return FRAMING_RE.sub("", reply).lstrip(), remainder


# Where an unfinished tool-call block starts: the whole tail from the block
# marker on is dropped (non-streaming) or withheld (streaming) whenever no
# ``</atem:function_calls>`` follows, so a max_tokens cut inside a block can
# never leak markup as visible content. A block whose invoke already closed
# is recoverable and is released for the tool parser instead.
CALLS_OPEN_RE = re.compile(
    r"<atem:function_calls>(?!.*</atem:function_calls>)", re.DOTALL
)

# A channel header directly in front of an unfinished block belongs to the
# tool channel, so it is held/dropped with the block instead of leaking as
# reply text.
PRE_HEADER_RE = re.compile(
    r"(?:<\|message\|>\s*)?(?:assistant\s+)?to=[\w.\-]+\s*(?:<\|message\|>\s*)?$"
)


def split_at_unfinished_call(text: str) -> tuple[str, str]:
    """Split ``text`` at the start of an unfinished tool-call block.

    Returns ``(visible, tail)`` for an unclosed block or a partial opening
    marker after a leading tool header. Any channel header directly in front
    of the unfinished block stays with the tail.

    A block whose ``</atem:invoke>`` closed is not unfinished: the call is
    already extractable, so it stays visible for the tool parser, matching
    streaming, which releases it.
    """
    match = CALLS_OPEN_RE.search(text)
    if not match:
        start = text.rfind("<atem:")
        if start != -1 and TOOL_CALLS_START.startswith(text[start:]):
            leading = len(text) - len(text.lstrip())
            if (
                PRE_HEADER_RE.fullmatch(text, leading, start)
                and user_reply_start(text) is None
            ):
                return "", text
        return text, ""
    if INVOKE_END in text[match.start() :]:
        return text, ""
    start = match.start()
    header = PRE_HEADER_RE.search(text, 0, start)
    if header and header.group().strip():
        start = header.start()
    return text[:start], text[start:]


def strip_header(content: str, prefix: str = HEADER) -> str:
    content = content.lstrip()
    return content[_header_end(content, prefix) :]


def header_incomplete(text: str, prefix: str = HEADER) -> bool:
    """True while ``text`` could still grow into a channel header."""
    if prefix.startswith(text):
        return True
    if not text.startswith(prefix):
        return False
    recipient = text[len(prefix) :]
    # Until the text after the name rules out <atem:function_calls>, a
    # ``user``-prefixed name may still be a tool (``user_lookup``).
    end = _RECIPIENT_RE.match(recipient).end()
    return _is_tool_call(recipient[:end], recipient[end:]) is None


def classify_self_channel(text: str, *, final: bool = True) -> bool | None:
    """Classify whether ``text`` opens the reasoning channel.

    Returns True (genuine ``to=self``), False (a tool/user channel header), or
    None while the text can still grow into a tool channel -- withhold, don't
    commit. In a complete output (``final=True``) nothing can grow anymore, so
    None is only returned for a bare ``to=`` prefix.

    ``to=self`` is a prefix of the legal tool recipient ``self_check``, so a
    substring test cannot distinguish them; this routes through the same
    complete-marker machinery used for every other recipient. Once ``to=self``
    is complete it commits to the reasoning channel even if a call marker
    follows -- that marker is then an example inside reasoning. In a complete
    output a markerless ``to=self_check`` resolves True too; per ATEM a tool
    channel's body is its marker, so such a channel is malformed either way and
    misreading it as reasoning is harmless.

    ``final=False`` (streaming) also treats a text that ends exactly on
    ``to=self`` as still ambiguous: the next delta may continue the name into
    ``to=self_check``. The same holds for any header whose call marker has not
    arrived yet, including a markerless ``to=self_check`` -- it stays None
    until the stream ends.
    """
    stripped = text.lstrip()
    if not stripped.startswith(BARE_HEADER):
        return False
    after = stripped[len(BARE_HEADER) :]
    if after == "":
        return None
    m = _RECIPIENT_RE.match(after)
    name = after[: m.end()] if m else ""
    tail = after[m.end() :] if m else after
    if name == "self":
        # Whitespace ends the recipient name even after framing was stripped.
        if not tail.strip() and not final:
            return None
        return True
    # Only a growing (streaming) text can still turn into a tool channel; a
    # complete output that didn't get the marker is no tool channel, so let
    # the header patterns decide (``to=userHi`` is the user channel + "Hi").
    if not final and header_incomplete(stripped, BARE_HEADER):
        return None
    if _header_end(stripped, BARE_HEADER):
        return False
    # No marker followed: ``to=self`` with content run straight onto it
    # (``to=selfThe plan…``) is still the reasoning channel.
    return stripped.startswith("to=self")


def drop_reasoning_channel(text: str, *, final: bool = True) -> str:
    """Skip a leading reasoning channel while retaining the next channel's framing."""
    head, eom, remainder = text.partition(EOM)
    if opens_reasoning(text):
        return remainder
    head = head + eom
    head = FRAMING_RE.sub("", head) if final else strip_streaming_framing(head)
    head = head.lstrip().removeprefix("assistant ")
    if classify_self_channel(head, final=final) is False:
        return text
    return remainder
