# SPDX-License-Identifier: Apache-2.0
"""
Reasoning parser for Gemma 4 models.

Gemma 4 uses a channel-based protocol for reasoning:

    <|channel>thought
    ...thinking content...
    <channel|>
    ...response content...

Where:
    <|channel> = token 100 (channel switch marker)
    <channel|> = token 101 (end-of-channel marker)

The channel names "thought" and "response" appear as text after the
special tokens and should be stripped from the output.

Some model variants may use <|channel>response instead of <channel|>
to transition from thinking to response mode. This parser handles both.

When thinking is disabled or not triggered, output contains no tags.

Degenerate cycling:
    On long prompts with tools, Gemma 4 may oscillate between thought and
    response channels many times, producing garbage reasoning before finally
    emitting valid content/tool_calls. The parser handles this by splitting
    at the LAST <channel|> so all cycles go into reasoning_content and only
    the final response goes into content. Channel tokens are stripped from
    both sides.
"""

import re

from ..tool_parsers.gemma4_tool_parser import (
    TOOL_CALL_END,
    TOOL_CALL_START,
    split_tool_call_text,
)
from .base import DeltaMessage
from .think_parser import BaseThinkingReasoningParser

# Channel names that follow <|channel> — stripped from output
_THOUGHT_PREFIX = "thought"
_RESPONSE_MARKER = "<|channel>response"
# Full "open-thinking" marker. Kept as a buffering target so that partial
# prefixes arriving mid-stream (e.g. "<|channel>th", "<|channel>thoug") are
# held back until the label completes, instead of leaking 'th', 'tho', etc.
# into the reasoning output.
_THOUGHT_MARKER = "<|channel>thought"
_CHANNEL_MARKER_RE = re.compile(r"<\|channel>(?:thought|response)?|<channel\|>")
_CHANNEL_HEADERS_RE = re.compile(r"(?:\n?<\|channel>(?:thought|response)\b\n?)+")
# A thought channel written WITHOUT its opening <|channel>. With thinking
# off the template ends the prompt with an empty <|channel>thought\n<channel|>,
# and Gemma 4 sometimes writes it again as plain "thought" + "\n" + <channel|>.
_ORPHAN_HEAD_RE = re.compile(r"\s*thought(?:[ \t]*\n|$)")
# The label echoed before a bare <channel|>, possibly glued to junk the model
# wrote first (" enoughthought", "://thought").
_ORPHAN_TAIL_RE = re.compile(r"thought[ \t]*\n?$")
_ECHOED_LABEL_RE = re.compile(r"thought[ \t]*\n{0,2}<channel\|>")


def _strip_channel_tokens(text: str) -> str:
    """Remove all channel special tokens and bare channel names from text.

    Handles degenerate model output with multiple thought/response cycles
    by stripping all protocol tokens, leaving only the actual text content.
    """
    # Keep the text of separate channels on its own lines
    text = _CHANNEL_HEADERS_RE.sub("\n", text)
    # Remove special tokens
    text = text.replace("<channel|>", "")
    text = text.replace("<|channel>", "")
    # Remove channel names on standalone lines
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        s = line.strip()
        if s in ("thought", "response"):
            continue
        cleaned.append(line)
    text = "\n".join(cleaned)
    # Strip leading channel name
    text = text.strip()
    for name in ("thought", "response"):
        if text.startswith(name + "\n"):
            text = text[len(name) + 1 :]
            break
        if text.startswith(name) and (
            len(text) == len(name) or not text[len(name)].isalpha()
        ):
            text = text[len(name) :]
            break
    return text.strip()


class Gemma4ReasoningParser(BaseThinkingReasoningParser):
    """
    Reasoning parser for Gemma 4 models.

    Handles two transition formats:
    1. <|channel>thought...<channel|>response  (standard: token 100 + 101)
    2. <|channel>thought...<|channel>response   (alternative: token 100 + 100)

    Channel names ("thought", "response") are stripped from output.

    Example:
        Input:  "<|channel>thought\\nLet me think...<channel|>The answer is 42."
        Output: reasoning="Let me think...", content="The answer is 42."

    When no tags are present, the entire output is treated as content.

    Degenerate cycling (long prompts + tools):
        Uses rpartition to split at the LAST <channel|>, so all intermediate
        thought/response cycles go into reasoning and only the final response
        goes into content.

    Streaming buffering:
        Partial markers at a delta boundary (e.g. "<|channel>" without a
        following "response" yet) are buffered internally so they don't
        leak into reasoning/content. The buffer is either consumed when
        the marker completes in a later delta, or flushed as reasoning
        via finalize_stream() when the stream ends.
    """

    def thinking_off_markers_present(self, text: str) -> bool:  # noqa: ARG002
        """Run this parser although thinking is disabled.

        Gemma 4 writes thought channels without the <|channel> opener (output
        opening with ``thought\n`` or a bare ``<channel|>``, or the label echoed
        later before a bare ``<channel|>``), which a text check for the opener
        cannot see. vLLM, SGLang and llama.cpp all run their Gemma 4 parser
        regardless of the thinking switch. Plain content is not swallowed: text
        without markers stays content, and a bare ``<channel|>`` inside ordinary
        text (no ``thought`` label before it) is kept verbatim.
        """
        return True

    @property
    def start_token(self) -> str:
        return "<|channel>"

    @property
    def end_token(self) -> str:
        return "<channel|>"

    def __init__(self, tokenizer=None):
        super().__init__(tokenizer)
        # Trailing text withheld because it could complete into a marker
        # (e.g. "<|channel>" that might become "<|channel>response" next delta).
        self._pending: str = ""
        # Tracks whether we have emitted the first content delta past the
        # <|channel>response transition — used to strip the leading newline.
        self._content_seen: bool = False
        self._content_prefix_pending = ""
        # Hold a possible orphan at the start until a closing marker confirms
        # it. Without one, the heading and body are ordinary response text.
        self._orphan_head: str | None = None
        self._orphan_text: str = ""
        self._content_emitted: bool = False
        # Calls found in an orphan thought. Fallback forms can be a draft, so
        # they wait until the end and only count when no answer follows.
        self._recovered_call: str = ""
        self._possible_call: str = ""

    def reset_state(self, implicit_mode: bool = False):  # noqa: ARG002
        super().reset_state()
        self._pending = ""
        self._content_seen = False
        self._content_prefix_pending = ""
        self._orphan_head = None
        self._orphan_text = ""
        self._content_emitted = False
        self._recovered_call = ""
        self._possible_call = ""

    def _trailing_partial_marker_len(self, text: str) -> int:
        """
        Return length of trailing substring of `text` that is a proper prefix
        of any transition marker (<channel|>, <|channel>response, <|channel>).

        Only counts PROPER prefixes — if the marker is already complete in
        `text`, no buffering is needed. Returns 0 if no partial match.

        We must never buffer legitimate content. For <|channel>, only buffer
        when it appears AT THE END and is not followed by more text (i.e.,
        `response` or `thought` hasn't arrived yet).
        """
        markers = (_RESPONSE_MARKER, _THOUGHT_MARKER, self.end_token, self.start_token)
        max_len = 0
        for marker in markers:
            # Scan from longest proper prefix downwards
            for i in range(min(len(marker) - 1, len(text)), 0, -1):
                if text.endswith(marker[:i]):
                    # Proper prefix match; ensure we're not inside a completed
                    # marker (which would already be handled by other logic).
                    if not text.endswith(marker):
                        if i > max_len:
                            max_len = i
                        break
        # An orphan label can precede a split closing marker. Hold both until
        # the marker either completes or turns out to be ordinary text.
        if self._phase != "thinking":
            if max_len == 0 or self.end_token.startswith(text[-max_len:]):
                label_end = len(text) - max_len
                label_start = text.rfind(_THOUGHT_PREFIX, 0, label_end)
                if (
                    label_start >= 0
                    and not text.endswith(self.start_token, 0, label_start)
                    and _ORPHAN_TAIL_RE.match(text, label_start, label_end)
                ):
                    return len(text) - label_start
            if max_len == 0 and self.start_token not in text:
                for size in range(len(_THOUGHT_PREFIX) - 1, 0, -1):
                    if text.endswith(_THOUGHT_PREFIX[:size]):
                        return size
        return max_len

    def finalize_stream(self) -> DeltaMessage | None:
        """
        Flush any buffered partial marker at the end of stream.

        If the stream ends while we have a partial marker buffered (e.g.
        model emitted "<|channel>" as its last token and got truncated by
        max_tokens), emit it as reasoning so the client doesn't lose the
        text. Content phase flushes as content, and so does held-back text
        before any channel opened (a literal "<", a truncated "<chan", or
        "thought"): thinking-off clients drop reasoning, so it would be lost.
        """
        if self._orphan_head is not None:
            # Orphan thought never closed: it was the answer after all.
            text = self._orphan_head + self._orphan_text + self._pending
            self._orphan_head = None
            self._orphan_text = ""
            self._pending = ""
            return DeltaMessage(content=text) if text else None
        pending = self._pending
        self._pending = ""
        if self._phase == "content":
            if not self._content_seen:
                pending = self._strip_content_prefix(pending, complete=True)
            if not self._content_emitted and not pending.strip():
                pending = self._possible_call
            return DeltaMessage(content=pending) if pending else None
        if not pending:
            return None
        if self._phase == "pre_think" and self.start_token not in pending:
            # No channel opened: the held-back text was ordinary content
            return DeltaMessage(content=pending)
        return DeltaMessage(reasoning=pending)

    @staticmethod
    def _split_reopened_thought(content: str) -> tuple[str, str]:
        """Take a thought that opened after the reply had started out of it.

        It only ends at a response marker, or never when the output was cut.
        """
        before, marker, rest = content.rpartition(_THOUGHT_MARKER)
        if not marker:
            return "", content
        thought, _, reply = rest.partition(_RESPONSE_MARKER)
        call = thought.find(TOOL_CALL_START)
        if call >= 0:
            # The model called a tool without closing the thought.
            thought, reply = thought[:call], thought[call:] + reply
        return "\n" + marker + thought, before + reply

    def extract_reasoning(
        self,
        model_output: str,
    ) -> tuple[str | None, str | None]:
        """
        Extract reasoning from complete output.

        Uses rpartition (LAST <channel|>) to handle degenerate cycling:
        all intermediate thought/response cycles go into reasoning,
        only the final response goes into content. Channel tokens
        are stripped from both sides.
        """
        text = model_output

        # Standard format: <|channel>thought...<channel|>content
        # Use rpartition on LAST <channel|> to handle multiple cycles
        if self.start_token in text and self.end_token in text:
            _, _, after_start = text.partition(self.start_token)
            reasoning, _, content = after_start.rpartition(self.end_token)
            reopened, content = self._split_reopened_thought(content)
            reasoning = _strip_channel_tokens(reasoning + reopened)
            content = _strip_channel_tokens(content)
            return reasoning or None, content or None

        # Alternative format: <|channel>thought...<|channel>response...
        # Use rfind for the LAST <|channel>response marker
        if text.count(self.start_token) >= 2 and _RESPONSE_MARKER in text:
            _, _, after_start = text.partition(self.start_token)
            last_resp = after_start.rfind(_RESPONSE_MARKER)
            reasoning = after_start[:last_resp]
            content = after_start[last_resp + len(_RESPONSE_MARKER) :]
            reopened, content = self._split_reopened_thought(content)
            reasoning = _strip_channel_tokens(reasoning + reopened)
            content = _strip_channel_tokens(content)
            return reasoning or None, content or None

        # Orphan thought: "thought\n...<channel|>answer" without <|channel>
        if self.start_token not in text and self.end_token in text:
            # An empty string records that the parser consumed the raw text.
            head = _ORPHAN_HEAD_RE.match(text)
            before, _, after = text.rpartition(self.end_token)
            if head:
                # The first close ends the thought. Later ones are read like a
                # new output, as streaming does.
                thought, _, rest = text[head.end() :].partition(self.end_token)
                thought = _strip_channel_tokens(thought)
                if self.end_token not in rest:
                    return thought or None, _strip_channel_tokens(rest)
                later, content = self.extract_reasoning(rest)
                reasoning = "\n".join(part for part in (thought, later) if part)
                return reasoning or None, (content or "").strip()
            tail = _ORPHAN_TAIL_RE.search(before)
            if tail:
                # The label echoed after real content: keep the content.
                content = _ECHOED_LABEL_RE.sub("", before[: tail.start()]) + after
                return None, content.replace(self.end_token, "")
            if not before.strip():
                # Bare <channel|> at the very start of the answer
                return None, _strip_channel_tokens(after)
            # Bare <channel|> inside ordinary text: may be literal, keep verbatim
            return None, model_output

        # Only closing tag (think injected in prompt)
        if self.end_token in text:
            reasoning, _, content = text.rpartition(self.end_token)
            reasoning = _strip_channel_tokens(reasoning)
            content = _strip_channel_tokens(content)
            return reasoning or None, content or None

        # A response channel without any thought before it
        if _RESPONSE_MARKER in text:
            before, _, after = text.partition(_RESPONSE_MARKER)
            return None, _strip_channel_tokens(before + after) or None

        # Only start tag (incomplete reasoning, no end yet)
        if self.start_token in text:
            _, _, reasoning = text.partition(self.start_token)
            reasoning = _strip_channel_tokens(reasoning)
            return reasoning or None, None

        # No tags at all — pure content
        return None, model_output

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> DeltaMessage | None:
        """
        Extract reasoning from streaming delta.

        Handles:
        - No tags: treat as content (Gemma 4 doesn't inject tags in prompt)
        - <|channel>thought: enter reasoning mode, strip channel name
        - <channel|> or <|channel>response: transition to content mode
        - Re-entry into thought from content (degenerate cycling): back to reasoning

        Partial markers at delta boundaries are buffered internally to
        prevent leaking them as reasoning/content.

        One delta can hold several markers when tokens are merged, so it is
        processed marker by marker.
        """
        start = len(previous_text) - len(self._pending)
        cuts = {
            position
            for marker in _CHANNEL_MARKER_RE.finditer(current_text, start)
            for position in marker.span()
            if len(previous_text) < position < len(current_text)
        }
        reasoning = content = ""
        done = len(previous_text)
        for cut in (*sorted(cuts), len(current_text)):
            message = self._extract_piece(
                current_text[:done], current_text[:cut], current_text[done:cut]
            )
            done = cut
            content += self._recovered_call
            self._recovered_call = ""
            if message is not None:
                reasoning += message.reasoning or ""
                content += message.content or ""
        if not reasoning and not content:
            return None
        return DeltaMessage(reasoning=reasoning or None, content=content or None)

    def _extract_piece(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> DeltaMessage | None:
        """Process a delta that holds at most one channel marker."""
        # Buffer trailing partial marker so it doesn't leak into output.
        # Process only the "safe" portion (without the partial trailing bytes).
        # Use the suffix actually withheld. The preceding delta may have
        # switched phases after calculating its hold. Only withhold new text
        # or text already held by the preceding delta.
        previous_pending = self._pending
        safe_end = len(previous_text) - len(previous_pending)
        safe_previous = previous_text[:safe_end]
        trailing = self._trailing_partial_marker_len(current_text)
        safe_current = current_text[: max(safe_end, len(current_text) - trailing)]

        # Update buffered pending text for external flush (finalize_stream).
        self._pending = current_text[len(safe_current) :]

        # If no new safe text this delta, suppress emission — everything
        # new is buffered as a potential marker prefix.
        if len(safe_current) <= len(safe_previous):
            return None

        safe_delta = safe_current[len(safe_previous) :]

        return self._extract_from_safe_text(
            safe_previous, safe_current, safe_delta, held_length=len(previous_pending)
        )

    @staticmethod
    def _strip_channel_tokens_from_delta(
        msg: DeltaMessage | None,
    ) -> DeltaMessage | None:
        """Strip channel special tokens from content and reasoning in a delta."""
        if msg is None:
            return None
        c = msg.content
        r = msg.reasoning
        if c is not None:
            c = c.replace("<channel|>", "").replace("<|channel>", "")
        if r is not None:
            r = r.replace("<channel|>", "").replace("<|channel>", "")
        if not c and not r:
            return None
        if c == msg.content and r == msg.reasoning:
            return msg
        return DeltaMessage(reasoning=r or None, content=c or None)

    def _extract_from_safe_text(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        *,
        held_length: int,
    ) -> DeltaMessage | None:
        """Parse safe (non-buffered) text.

        Uses count-based detection for channel tokens so that multiple
        thought/response cycles (degenerate model behaviour) are handled
        correctly — each NEW <|channel> re-enters reasoning, each NEW
        <channel|> transitions to content.
        """
        # Orphan thought opened at the very start: reasoning until <channel|>
        if (
            self._phase == "pre_think"
            and not self._content_emitted
            and self.start_token not in current_text
        ):
            head = _ORPHAN_HEAD_RE.match(current_text)
            if head:
                self._phase = "thinking"
                # Keep the original header for EOF recovery. Leading
                # whitespace from earlier deltas may already be visible.
                self._orphan_head = current_text[len(previous_text) : head.end()]
                delta_text = current_text[head.end() :]

        # No explicit opener and no new closing token. Earlier literal end
        # markers do not change how plain content is handled.
        if self.start_token not in current_text and self.end_token not in delta_text:
            if self._orphan_head is not None:
                self._orphan_text += delta_text
                return None
            if self._phase == "pre_think":
                if delta_text.strip():
                    self._content_emitted = True
                return DeltaMessage(content=delta_text)

        # ── Alternative transition: <|channel>response ──
        # Check BEFORE generic <|channel> count — <|channel>response contains
        # <|channel> but is a content transition, not a re-entry to reasoning.
        if _RESPONSE_MARKER in current_text and _RESPONSE_MARKER not in previous_text:
            before_marker = delta_text.partition(self.start_token)[0]
            reasoning = self._close_orphan(before_marker)
            content = self._content_before_explicit_marker(before_marker, held_length)
            self._phase = "content"
            marker_pos = current_text.find(_RESPONSE_MARKER)
            after_marker = current_text[marker_pos + len(_RESPONSE_MARKER) :]
            after_marker = after_marker.lstrip("\n")
            self._content_seen = bool(after_marker)
            return self._strip_channel_tokens_from_delta(
                DeltaMessage(
                    reasoning=reasoning, content=(content + after_marker) or None
                )
            )

        cur_starts = current_text.count(self.start_token)
        prev_starts = previous_text.count(self.start_token)
        cur_ends = current_text.count(self.end_token)
        prev_ends = previous_text.count(self.end_token)

        # ── NEW <|channel> (enter / re-enter reasoning) ──
        if cur_starts > prev_starts:
            before_marker = delta_text.partition(self.start_token)[0]
            reasoning = self._close_orphan(before_marker)
            content = self._content_before_explicit_marker(before_marker, held_length)
            if self._phase != "thinking":
                self._phase = "thinking"
                self._content_seen = False
            # Text released together with the marker already belongs to the thought.
            after = delta_text.rpartition(self.start_token)[2]
            if after.startswith(_THOUGHT_PREFIX):
                after = after[len(_THOUGHT_PREFIX) :].lstrip("\n")
            if after:
                separator = "\n" if cur_starts > 1 else ""
                reasoning = (reasoning or "") + separator + after
            if reasoning or content:
                return DeltaMessage(reasoning=reasoning, content=content or None)
            return None

        # ── NEW <channel|> (transition to content) ──
        if cur_ends > prev_ends:
            if not cur_starts:
                return self._extract_bare_end_markers(delta_text)
            content = self._strip_content_prefix("", complete=True)
            self._phase = "content"
            self._content_seen = False
            # Text after the last <channel|> in this delta is content
            last_end = delta_text.rfind(self.end_token)
            if last_end >= 0:
                after = delta_text[last_end + len(self.end_token) :]
                after = self._strip_content_prefix(after)
                self._content_seen = bool(after)
                content += after
            if content:
                self._content_emitted = True
                return DeltaMessage(content=content)
            return None

        # ── Content phase ──
        if self._phase == "content":
            if not self._content_seen:
                stripped = self._strip_content_prefix(delta_text)
                self._content_seen = bool(stripped)
                if not stripped:
                    return None
                self._content_emitted = True
                return self._strip_channel_tokens_from_delta(
                    DeltaMessage(content=stripped)
                )
            return self._strip_channel_tokens_from_delta(
                DeltaMessage(content=delta_text)
            )

        # ── Thinking phase: emit as reasoning ──
        if self._phase == "thinking":
            # Strip the "thought" channel name from the start of each thought
            if cur_starts > 0:
                after_ch = current_text.rpartition(self.start_token)[2]
                if after_ch.startswith(_THOUGHT_PREFIX):
                    clean = after_ch[len(_THOUGHT_PREFIX) :].lstrip("\n")
                    prev_after = ""
                    if self.start_token in previous_text:
                        prev_after = previous_text.rpartition(self.start_token)[2]
                        if prev_after.startswith(_THOUGHT_PREFIX):
                            prev_after = prev_after[len(_THOUGHT_PREFIX) :].lstrip("\n")
                    r = clean[len(prev_after) :]
                    if r and not prev_after and cur_starts > 1:
                        r = "\n" + r  # Keep separate thoughts on their own lines.
                    return DeltaMessage(reasoning=r) if r else None
            return DeltaMessage(reasoning=delta_text) if delta_text else None

        # ── pre_think: first delta has no markers yet — emit as reasoning ──
        return DeltaMessage(reasoning=delta_text) if delta_text else None

    def _content_before_explicit_marker(self, text: str, held_length: int) -> str:
        """Recover only previously withheld text before a channel marker."""
        if self._phase == "thinking":
            return ""
        if (
            self._phase == "pre_think"
            and not self._content_emitted
            and _ORPHAN_HEAD_RE.match(text)
        ):
            return ""

        before_end, end, _ = text.partition(self.end_token)
        if end:
            text = _ORPHAN_TAIL_RE.sub("", before_end)
        held_content = text[:held_length]
        if self._phase == "content" and not self._content_seen:
            return self._strip_content_prefix(held_content, complete=True)
        return held_content

    def _strip_content_prefix(self, text: str, *, complete: bool = False) -> str:
        """Strip standalone labels, holding a prefix until its boundary is known."""
        text = (self._content_prefix_pending + text).lstrip("\n")
        self._content_prefix_pending = ""
        for label in (_THOUGHT_PREFIX, "response"):
            if not complete and text and label.startswith(text):
                self._content_prefix_pending = text
                return ""
            if text.startswith(label):
                suffix = text[len(label) :]
                if not suffix or suffix[0].isspace():
                    text = suffix.lstrip("\n")
        return text

    def _close_orphan(self, before_marker: str) -> str | None:
        if self._orphan_head is None:
            return None
        reasoning = self._orphan_text + before_marker
        self._orphan_head = None
        self._orphan_text = ""
        if self.recover_tool_calls:
            reasoning, call, native = split_tool_call_text(reasoning)
            if native:
                self._recovered_call = call
            else:
                self._possible_call = call
            # A call cut short stays in the thought, without its delimiters.
            reasoning = reasoning.replace(TOOL_CALL_START, "")
            reasoning = reasoning.replace(TOOL_CALL_END, "")
        return reasoning or None

    def _extract_bare_end_markers(self, delta_text: str) -> DeltaMessage | None:
        """Close an orphan thought and classify bare markers in order."""
        parts = delta_text.split(self.end_token)
        reasoning = None
        if self._orphan_head is not None:
            reasoning = self._close_orphan(parts[0])
            parts = parts[1:]
            self._phase = "content"
            self._content_seen = False

        content = []
        for before in parts[:-1]:
            stripped = _ORPHAN_TAIL_RE.sub("", before)
            echo = stripped != before
            if self._phase == "content" and not self._content_seen:
                stripped = self._strip_content_prefix(stripped, complete=True)
            visible_prefix = self._content_emitted or bool(stripped.strip())
            content.append(stripped)
            self._content_emitted = visible_prefix
            if not echo and visible_prefix:
                content.append(self.end_token)
                if self._phase == "content":
                    self._content_seen = True
            else:
                self._phase = "content"
                self._content_seen = False

        after = parts[-1]
        if self._phase == "content" and not self._content_seen:
            after = self._strip_content_prefix(after)
            self._content_seen = bool(after)
        if after.strip():
            self._content_emitted = True
        content.append(after)
        text = "".join(content) or None
        if reasoning or text:
            return DeltaMessage(reasoning=reasoning, content=text)
        return None
