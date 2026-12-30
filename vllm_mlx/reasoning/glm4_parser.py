# SPDX-License-Identifier: Apache-2.0
"""
Reasoning parser for GLM-4 models (GLM-4.5-Air, GLM-4.6V, GLM-4.7, etc.).

GLM-4 uses <think>...</think> tags for reasoning content, same as Qwen3.
The prompt format depends on the chat template. Some templates leave
an opening <think> at the end of the prompt when thinking is enabled.
The server detects an injected opening tag and enables implicit reasoning
for that request's streaming parser. Without that signal, untagged streaming
output remains normal content.

GLM-4.6V also wraps responses in <|begin_of_box|>...<|end_of_box|> container
tags which must be stripped before returning content.
"""

from .base import DeltaMessage
from .think_parser import BaseThinkingReasoningParser

_BOX_START = "<|begin_of_box|>"
_BOX_END = "<|end_of_box|>"


class Glm4ReasoningParser(BaseThinkingReasoningParser):
    """
    Reasoning parser for GLM-4 models.

    GLM-4 uses <think>...</think> tokens to denote reasoning text.
    Untagged streaming output is normal content by default. A template that
    injects an opening tag enables implicit reasoning for that stream.

    Supports three scenarios:
    1. Both tags in output: <think>reasoning</think>content
    2. Only closing tag (think in prompt): reasoning</think>content
    3. No tags: pure content in complete output and autonomous streams

    Example (with thinking):
        Input: "<think>Let me analyze...</think>The answer is 42."
        Output: reasoning="Let me analyze...", content="The answer is 42."

    Example (no thinking):
        Input: "The answer is 42."
        Output: reasoning=None, content="The answer is 42."
    """

    @property
    def start_token(self) -> str:
        return "<think>"

    @property
    def end_token(self) -> str:
        return "</think>"

    def extract_reasoning(
        self,
        model_output: str,
    ) -> tuple[str | None, str | None]:
        cleaned = model_output.replace(_BOX_START, "").replace(_BOX_END, "")
        return super().extract_reasoning(cleaned)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
    ) -> DeltaMessage | None:
        """
        Extract reasoning from streaming delta.

        When no tags have been seen, emit the delta as content unless the
        request's template injected an opening tag. With implicit reasoning
        enabled, delegate to the base parser until the closing tag arrives.

        Once <think> is seen, delegates to base class state machine.
        """
        # Strip GLM-4.6V box container tags (special tokens, always whole)
        delta_text = delta_text.replace(_BOX_START, "").replace(_BOX_END, "")
        if not delta_text:
            return None

        if self._phase == "pre_think" and not self._implicit_mode:
            # Autonomous streams default to content. Keep only a possible tag
            # suffix so the base parser sees the whole marker when it arrives.
            delta_text = self._merge_pending(delta_text)
            if self.start_token not in delta_text and self.end_token not in delta_text:
                content = self._hold(delta_text, (self.start_token, self.end_token))
                return DeltaMessage(content=content) if content else None

        return super().extract_reasoning_streaming(
            previous_text, current_text, delta_text
        )

    def finalize_stream(self) -> DeltaMessage | None:
        """An unfinished tag in autonomous output is literal content."""
        if self._phase == "pre_think" and not self._implicit_mode and self._pending:
            return DeltaMessage(content=self._merge_pending(""))
        return super().finalize_stream()
