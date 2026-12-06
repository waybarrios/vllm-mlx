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

FRAMING_RE = re.compile(r"<\|start\|>|<\|message\|>")
TOOL_CALLS_START = "<atem:function_calls>"
TOOL_CALLS_END = "</atem:function_calls>"
INVOKE_END = "</atem:invoke>"
EOM = "<|eom|>"

# A later channel carries the ``assistant`` prefix; a turn's first channel has
# none (the generation prompt already ended in ``<|start|>assistant``), so a
# header opening straight into content or a tool call -- skipping ``to=self``
# -- is bare, not ``assistant``-prefixed.
HEADER = "assistant to="
BARE_HEADER = "to="

_RECIPIENT_RE = re.compile(r"[\w.\-]*")
_RECIPIENT_WORD_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
)


def _header_pattern(prefix: str) -> re.Pattern[str]:
    # Tool recipient first, so ``to=user_lookup<atem:...>`` is not read as
    # the user channel followed by ``_lookup``.
    return re.compile(
        re.escape(prefix) + r"(?:[\w.\-]+(?=\s*<atem:function_calls>)|user)"
    )


HEADER_PATTERNS = {
    HEADER: _header_pattern(HEADER),
    BARE_HEADER: _header_pattern(BARE_HEADER),
}

# Any channel header at the start of a turn, whatever the recipient.
CHANNEL_HEADER_AT_START_RE = re.compile(r"(?:assistant\s+)?to=[\w.\-]+")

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

    Returns ``(visible, tail)`` where ``tail`` starts at an
    ``<atem:function_calls>`` with no later ``</atem:function_calls>``
    (empty when every opened block is closed). Any channel header directly
    in front of the unfinished block stays with the tail.

    A block whose ``</atem:invoke>`` closed is not unfinished: the call is
    already extractable, so it stays visible for the tool parser, matching
    streaming, which releases it.
    """
    match = CALLS_OPEN_RE.search(text)
    if not match:
        return text, ""
    if INVOKE_END in text[match.start() :]:
        return text, ""
    start = match.start()
    header = PRE_HEADER_RE.search(text, 0, start)
    if header and header.group().strip():
        start = header.start()
    return text[:start], text[start:]


def strip_header(content: str, prefix: str = HEADER) -> str:
    return HEADER_PATTERNS[prefix].sub("", content.lstrip(), count=1)


def header_incomplete(text: str, prefix: str = HEADER) -> bool:
    """True while ``text`` could still grow into a channel header."""
    if prefix.startswith(text):
        return True
    if not text.startswith(prefix):
        return False
    recipient = text[len(prefix) :]
    # Until the text after the name rules out <atem:function_calls>, a
    # ``user``-prefixed name may still be a tool (``user_lookup``).
    rest = recipient[_RECIPIENT_RE.match(recipient).end() :].lstrip()
    return TOOL_CALLS_START.startswith(rest) and rest != TOOL_CALLS_START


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
    tail = after[m.end() :].lstrip() if m else after
    if name == "self":
        # ``self_check`` continues the name, so ``to=self`` is still ambiguous.
        if tail and tail[:1] in _RECIPIENT_WORD_CHARS:
            return None
        if not tail and not final:
            return None
        return True
    # Only a growing (streaming) text can still turn into a tool channel; a
    # complete output that didn't get the marker is no tool channel, so let
    # the header patterns decide (``to=userHi`` is the user channel + "Hi").
    if not final and header_incomplete(stripped, BARE_HEADER):
        return None
    if HEADER_PATTERNS[BARE_HEADER].match(stripped):
        return False
    # No marker followed: ``to=self`` with content run straight onto it
    # (``to=selfThe plan…``) is still the reasoning channel.
    return stripped.startswith("to=self")
