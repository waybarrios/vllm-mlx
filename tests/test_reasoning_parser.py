# SPDX-License-Identifier: Apache-2.0
"""
Tests for reasoning content extraction parsers.

Tests cover:
- Parser registry (registration, lookup, listing)
- Qwen3 parser (non-streaming and streaming)
- DeepSeek-R1 parser (non-streaming and streaming)
- Gemma 4 parser (channel protocol, streaming, channel name stripping)
- Edge cases (no tags, partial tags, etc.)
"""

import re

import pytest

from vllm_mlx.reasoning import (
    DeltaMessage,
    ReasoningParser,
    get_parser,
    list_parsers,
    register_parser,
)


class TestParserRegistry:
    """Tests for the parser registry functions."""

    def test_list_parsers_includes_builtin(self):
        """Built-in parsers should be registered."""
        parsers = list_parsers()
        assert "qwen3" in parsers
        assert "deepseek_r1" in parsers
        assert "gemma4" in parsers
        assert "glm4" in parsers

    def test_get_parser_qwen3(self):
        """Should be able to get Qwen3 parser."""
        parser_cls = get_parser("qwen3")
        parser = parser_cls()
        assert isinstance(parser, ReasoningParser)

    def test_get_parser_deepseek(self):
        """Should be able to get DeepSeek-R1 parser."""
        parser_cls = get_parser("deepseek_r1")
        parser = parser_cls()
        assert isinstance(parser, ReasoningParser)

    def test_get_parser_glm4(self):
        """Should be able to get GLM4 parser."""
        parser_cls = get_parser("glm4")
        parser = parser_cls()
        assert isinstance(parser, ReasoningParser)

    def test_get_unknown_parser_raises(self):
        """Unknown parser name should raise KeyError."""
        with pytest.raises(KeyError) as exc_info:
            get_parser("unknown_parser")
        assert "unknown_parser" in str(exc_info.value)
        assert "Available parsers" in str(exc_info.value)

    def test_register_custom_parser(self):
        """Should be able to register custom parsers."""

        class CustomParser(ReasoningParser):
            def extract_reasoning(self, model_output):
                return None, model_output

            def extract_reasoning_streaming(self, prev, curr, delta):
                return DeltaMessage(content=delta)

        register_parser("custom_test", CustomParser)
        assert "custom_test" in list_parsers()

        parser = get_parser("custom_test")()
        assert isinstance(parser, CustomParser)


class TestQwen3Parser:
    """Tests for the Qwen3 reasoning parser."""

    @pytest.fixture
    def parser(self):
        """Create a fresh Qwen3 parser for each test."""
        return get_parser("qwen3")()

    # Non-streaming tests

    def test_extract_with_both_tags(self, parser):
        """Should extract reasoning when both tags present."""
        output = "<think>Let me analyze this problem</think>The answer is 42."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Let me analyze this problem"
        assert content == "The answer is 42."

    def test_extract_only_reasoning(self, parser):
        """Should handle case where only reasoning is present."""
        output = "<think>Just thinking out loud</think>"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Just thinking out loud"
        assert content is None

    def test_extract_multiline_reasoning(self, parser):
        """Should preserve newlines in reasoning content."""
        output = (
            "<think>Step 1: Analyze\nStep 2: Solve\nStep 3: Verify</think>Result: 42"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert "Step 1" in reasoning
        assert "Step 2" in reasoning
        assert "Step 3" in reasoning
        assert content == "Result: 42"

    def test_no_tags_returns_content_only(self, parser):
        """Qwen3 requires both tags - no tags means pure content."""
        output = "Just a regular response without thinking."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == output

    def test_only_start_tag_is_unfinished_reasoning(self, parser):
        """Output cut by the token limit inside the block is all reasoning."""
        output = "<think>Started thinking but never finished"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Started thinking but never finished"
        assert content is None

    def test_only_end_tag_implicit_mode(self, parser):
        """Qwen3 supports implicit mode - when <think> is in prompt, only </think> in output."""
        output = "Some text</think>more text"
        reasoning, content = parser.extract_reasoning(output)
        # Implicit mode: everything before </think> is reasoning
        assert reasoning == "Some text"
        assert content == "more text"

    # Streaming tests

    def test_streaming_simple_flow(self, parser):
        """Test basic streaming with reasoning then content."""
        parser.reset_state()

        # Simulate streaming tokens
        deltas = ["<think>", "think", "ing", "</think>", "answer"]
        accumulated = ""
        results = []

        for delta in deltas:
            prev = accumulated
            accumulated += delta
            result = parser.extract_reasoning_streaming(prev, accumulated, delta)
            if result:
                results.append(result)

        # Collect reasoning and content
        reasoning_parts = [r.reasoning for r in results if r.reasoning]
        content_parts = [r.content for r in results if r.content]

        assert "".join(reasoning_parts) == "thinking"
        assert "".join(content_parts) == "answer"

    def test_streaming_skip_tags(self, parser):
        """Special tokens themselves should be skipped."""
        parser.reset_state()

        # Just the start tag
        result = parser.extract_reasoning_streaming("", "<think>", "<think>")
        assert result is None

        # Just the end tag
        result = parser.extract_reasoning_streaming(
            "<think>reasoning", "<think>reasoning</think>", "</think>"
        )
        assert result is None

    def test_streaming_transition_chunk(self, parser):
        """Chunk containing end tag should split reasoning and content."""
        parser.reset_state()

        # Previous has start, delta contains end and content
        prev = "<think>reasoning"
        delta = " more</think>content here"
        curr = prev + delta

        result = parser.extract_reasoning_streaming(prev, curr, delta)

        assert result is not None
        assert result.reasoning == " more"
        assert result.content == "content here"


class TestDeepSeekR1Parser:
    """Tests for the DeepSeek-R1 reasoning parser."""

    @pytest.fixture
    def parser(self):
        """Create a fresh DeepSeek-R1 parser for each test."""
        return get_parser("deepseek_r1")()

    # Non-streaming tests

    def test_extract_with_both_tags(self, parser):
        """Should extract reasoning when both tags present."""
        output = "<think>Step by step analysis</think>Final answer: 42"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Step by step analysis"
        assert content == "Final answer: 42"

    def test_extract_implicit_start_tag(self, parser):
        """DeepSeek-R1 handles implicit start tag (missing <think>)."""
        output = "Implicit reasoning content</think>The answer"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Implicit reasoning content"
        assert content == "The answer"

    def test_extract_no_tags_pure_content(self, parser):
        """No tags should return pure content."""
        output = "Just a regular response."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == output

    def test_extract_multiline_reasoning(self, parser):
        """Should preserve newlines in reasoning content."""
        output = "<think>Line 1\nLine 2\nLine 3</think>Result"
        reasoning, content = parser.extract_reasoning(output)
        assert "Line 1" in reasoning
        assert "Line 2" in reasoning
        assert "Line 3" in reasoning
        assert content == "Result"

    # Streaming tests

    def test_streaming_simple_flow(self, parser):
        """Test basic streaming with reasoning then content."""
        parser.reset_state()

        deltas = ["<think>", "think", "ing", "</think>", "answer"]
        accumulated = ""
        results = []

        for delta in deltas:
            prev = accumulated
            accumulated += delta
            result = parser.extract_reasoning_streaming(prev, accumulated, delta)
            if result:
                results.append(result)

        reasoning_parts = [r.reasoning for r in results if r.reasoning]
        content_parts = [r.content for r in results if r.content]

        assert "".join(reasoning_parts) == "thinking"
        assert "".join(content_parts) == "answer"


class TestDeltaMessage:
    """Tests for the DeltaMessage dataclass."""

    def test_reasoning_content_alias(self):
        """reasoning_content should alias reasoning."""
        msg = DeltaMessage(reasoning="test reasoning")
        assert msg.reasoning == "test reasoning"
        assert msg.reasoning_content == "test reasoning"

    def test_content_only(self):
        """Should handle content-only messages."""
        msg = DeltaMessage(content="just content")
        assert msg.content == "just content"
        assert msg.reasoning is None
        assert msg.reasoning_content is None

    def test_both_fields(self):
        """Should handle transition messages with both."""
        msg = DeltaMessage(reasoning="ending", content="starting")
        assert msg.reasoning == "ending"
        assert msg.content == "starting"


class TestEdgeCases:
    """Test edge cases across parsers."""

    @pytest.fixture(params=["qwen3", "deepseek_r1"])
    def parser(self, request):
        """Parametrized fixture for both parsers."""
        return get_parser(request.param)()

    def test_empty_output(self, parser):
        """Empty output should return (None, '')."""
        reasoning, content = parser.extract_reasoning("")
        # Either both None or content is empty string
        assert reasoning is None or reasoning == ""

    def test_whitespace_only_reasoning(self, parser):
        """Whitespace-only reasoning should be treated as None."""
        output = "<think>   </think>content"
        reasoning, content = parser.extract_reasoning(output)
        # Whitespace-only should be stripped to None
        if reasoning is not None:
            assert reasoning.strip() == "" or reasoning is None

    def test_nested_tags_not_supported(self, parser):
        """Nested tags are not officially supported - behavior may vary."""
        output = "<think>outer<think>inner</think>still outer</think>content"
        # Just ensure it doesn't crash
        reasoning, content = parser.extract_reasoning(output)
        # Result may vary by parser implementation

    def test_repeated_leading_think_blocks_do_not_leak_to_content(self, parser):
        """Repeated leading think blocks are reasoning, not final content."""
        output = "reasoning</think>\n\n<think></think>\n\nanswer"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "reasoning"
        assert content == "answer"

    def test_streaming_reset_state(self, parser):
        """reset_state should allow reuse of parser."""
        # First stream
        parser.reset_state()
        parser.extract_reasoning_streaming("", "<think>", "<think>")

        # Reset for new stream
        parser.reset_state()

        # Should work fresh
        result = parser.extract_reasoning_streaming("", "content", "content")
        assert result is not None


class TestRealisticStreaming:
    """Tests for realistic streaming scenarios simulating actual model output."""

    @pytest.fixture(params=["qwen3", "deepseek_r1"])
    def parser(self, request):
        """Parametrized fixture for both parsers."""
        return get_parser(request.param)()

    def test_token_by_token_streaming(self, parser):
        """Simulate realistic token-by-token streaming."""
        # Typical model output broken into tokens
        tokens = [
            "<",
            "think",
            ">",  # Start tag split across tokens
            "Let",
            " me",
            " analyze",
            " this",
            ".",
            "\n",
            "Step",
            " 1",
            ":",
            " check",
            " input",
            "\n",
            "Step",
            " 2",
            ":",
            " compute",
            "</",
            "think",
            ">",  # End tag split across tokens
            "The",
            " answer",
            " is",
            " 42",
            ".",
        ]

        parser.reset_state()
        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)

        # Verify reasoning was captured
        assert "Let me analyze" in full_reasoning
        assert "Step 1" in full_reasoning
        assert "Step 2" in full_reasoning

        # Verify content was captured
        assert "The answer is 42" in full_content

    def test_long_reasoning_streaming(self, parser):
        """Test streaming with extended reasoning."""
        # Long reasoning content
        reasoning_text = """
        First, I need to understand the problem.
        The user is asking about quantum computing.

        Let me break this down:
        1. Quantum bits (qubits) can be in superposition
        2. Entanglement allows correlated states
        3. Quantum gates perform operations

        After careful analysis, I can provide an answer.
        """

        output = f"<think>{reasoning_text}</think>Quantum computing uses qubits."

        # Simulate character-by-character streaming
        parser.reset_state()
        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for char in output:
            prev = accumulated
            accumulated += char
            result = parser.extract_reasoning_streaming(prev, accumulated, char)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)

        assert "quantum computing" in full_reasoning.lower()
        assert "qubits" in full_reasoning.lower()
        assert "Quantum computing uses qubits" in full_content

    def test_streaming_no_content_after_reasoning(self, parser):
        """Test streaming when there's only reasoning, no content."""
        tokens = ["<think>", "just", " thinking", "</think>"]

        parser.reset_state()
        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        assert "just thinking" in "".join(reasoning_parts)
        assert len(content_parts) == 0 or "".join(content_parts).strip() == ""


class TestUnicodeAndSpecialCharacters:
    """Tests for Unicode and special characters in reasoning."""

    @pytest.fixture(params=["qwen3", "deepseek_r1"])
    def parser(self, request):
        """Parametrized fixture for both parsers."""
        return get_parser(request.param)()

    def test_unicode_reasoning(self, parser):
        """Test reasoning with Unicode characters."""
        output = "<think>分析这个问题：日本語テスト émojis: 🤔💭</think>答案是42"
        reasoning, content = parser.extract_reasoning(output)
        assert "分析" in reasoning
        assert "日本語" in reasoning
        assert "🤔" in reasoning
        assert "42" in content

    def test_code_in_reasoning(self, parser):
        """Test reasoning containing code snippets."""
        output = """<think>
Let me analyze the code:
```python
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n-1)
```
This is a recursive implementation.
</think>The factorial function uses recursion."""

        reasoning, content = parser.extract_reasoning(output)
        assert "def factorial" in reasoning
        assert "recursive" in reasoning
        assert "uses recursion" in content

    def test_html_like_content(self, parser):
        """Test that HTML-like content doesn't confuse the parser."""
        output = "<think>The user mentioned <div> and <span> tags</think>Use CSS for styling."
        reasoning, content = parser.extract_reasoning(output)
        assert "<div>" in reasoning
        assert "<span>" in reasoning
        assert "CSS" in content

    def test_math_expressions(self, parser):
        """Test reasoning with mathematical expressions."""
        output = "<think>Given: x² + 2x + 1 = 0, so (x+1)² = 0, x = -1</think>x = -1"
        reasoning, content = parser.extract_reasoning(output)
        assert "x²" in reasoning
        assert "(x+1)²" in reasoning
        assert "-1" in content


class TestAPIModelsIntegration:
    """Tests for integration with API models."""

    def test_assistant_message_with_reasoning(self):
        """Test that AssistantMessage can hold reasoning content."""
        from vllm_mlx.api.models import AssistantMessage

        msg = AssistantMessage(
            content="The answer is 42.", reasoning="Let me think step by step..."
        )
        assert msg.content == "The answer is 42."
        assert msg.reasoning == "Let me think step by step..."
        assert msg.role == "assistant"

    def test_assistant_message_reasoning_none(self):
        """Test AssistantMessage with no reasoning."""
        from vllm_mlx.api.models import AssistantMessage

        msg = AssistantMessage(content="Simple response without reasoning.")
        assert msg.content == "Simple response without reasoning."
        assert msg.reasoning is None

    def test_chat_completion_chunk_delta_with_reasoning(self):
        """Test that ChatCompletionChunkDelta can hold reasoning."""
        from vllm_mlx.api.models import ChatCompletionChunkDelta

        delta = ChatCompletionChunkDelta(reasoning="thinking...")
        assert delta.reasoning == "thinking..."
        assert delta.content is None

        delta2 = ChatCompletionChunkDelta(content="response text")
        assert delta2.content == "response text"
        assert delta2.reasoning is None

    def test_delta_transition(self):
        """Test delta during transition from reasoning to content."""
        from vllm_mlx.api.models import ChatCompletionChunkDelta

        # During transition, both might have values
        delta = ChatCompletionChunkDelta(
            reasoning="final thought", content="starting answer"
        )
        assert delta.reasoning == "final thought"
        assert delta.content == "starting answer"


class TestParserPerformance:
    """Basic performance tests for parsers."""

    @pytest.fixture(params=["qwen3", "deepseek_r1"])
    def parser(self, request):
        """Parametrized fixture for both parsers."""
        return get_parser(request.param)()

    def test_large_output_extraction(self, parser):
        """Test extraction from large output."""
        # Generate large reasoning content
        reasoning_lines = [f"Step {i}: processing data chunk {i}" for i in range(100)]
        reasoning_text = "\n".join(reasoning_lines)
        output = f"<think>{reasoning_text}</think>Processing complete."

        reasoning, content = parser.extract_reasoning(output)

        assert reasoning is not None
        assert "Step 0" in reasoning
        assert "Step 99" in reasoning
        assert content == "Processing complete."

    def test_streaming_many_chunks(self, parser):
        """Test streaming with many small chunks."""
        parser.reset_state()

        # Generate many small chunks
        base_output = "<think>A" * 100 + "</think>" + "B" * 50
        accumulated = ""
        chunk_count = 0

        for char in base_output:
            prev = accumulated
            accumulated += char
            result = parser.extract_reasoning_streaming(prev, accumulated, char)
            if result:
                chunk_count += 1

        # Should have processed all characters
        assert chunk_count > 0

    def test_repeated_parsing(self, parser):
        """Test parsing same output multiple times."""
        output = "<think>Quick thought</think>Quick answer"

        for _ in range(100):
            reasoning, content = parser.extract_reasoning(output)
            assert reasoning == "Quick thought"
            assert content == "Quick answer"


class TestDeepSeekSpecificCases:
    """Tests specific to DeepSeek-R1 parser behavior."""

    @pytest.fixture
    def parser(self):
        """Create DeepSeek-R1 parser."""
        return get_parser("deepseek_r1")()

    def test_implicit_reasoning_streaming(self, parser):
        """Test streaming when start tag is implicit (DeepSeek-R1 specific)."""
        # DeepSeek-R1 sometimes omits <think> but includes </think>
        tokens = ["reasoning", " text", " here", "</think>", "answer"]

        parser.reset_state()
        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        # For DeepSeek-R1, content before </think> without <think> is treated as content
        # until </think> appears in the delta
        all_parts = reasoning_parts + content_parts
        assert len(all_parts) > 0

    def test_deepseek_long_implicit_reasoning(self, parser):
        """Test long implicit reasoning without start tag."""
        output = """Let me think about this problem carefully.

First, I need to consider the constraints.
Then, I'll apply the algorithm.
Finally, I'll verify the result.</think>The answer is 42."""

        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is not None
        assert "think about this problem" in reasoning
        assert "42" in content


class TestQwen3SpecificCases:
    """Tests specific to Qwen3 parser behavior."""

    @pytest.fixture
    def parser(self):
        """Create Qwen3 parser."""
        return get_parser("qwen3")()

    def test_qwen3_implicit_mode_support(self, parser):
        """Qwen3 supports implicit mode for OpenCode compatibility."""
        # Only end tag - implicit mode (think injected in prompt)
        output1 = "some text</think>more text"
        reasoning, content = parser.extract_reasoning(output1)
        # Implicit mode: everything before </think> is reasoning
        assert reasoning == "some text"
        assert content == "more text"

        # Only start tag - the output was cut before </think>, so it has no answer
        output2 = "<think>incomplete reasoning"
        reasoning, content = parser.extract_reasoning(output2)
        assert reasoning == "incomplete reasoning"
        assert content is None

    def test_qwen3_empty_think_tags(self, parser):
        """Test empty think tags."""
        output = "<think></think>Just the answer."
        reasoning, content = parser.extract_reasoning(output)
        # Empty reasoning should be None
        assert reasoning is None or reasoning.strip() == ""
        assert content == "Just the answer."

    def test_qwen3_empty_think_tags_after_implicit_transition(self, parser):
        """Empty blocks after an implicit end tag must not leak to content."""
        output = (
            "brief reasoning</think>\n\n</think>\n\n<think></think>\n\nACK_THINK_READY"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "brief reasoning"
        assert content == "ACK_THINK_READY"

    def test_qwen3_whitespace_between_tags(self, parser):
        """Test various whitespace patterns."""
        test_cases = [
            ("<think> </think>answer", None, "answer"),
            ("<think>\n\n</think>answer", None, "answer"),
            ("<think>\t\t</think>answer", None, "answer"),
        ]

        for output, expected_reasoning, expected_content in test_cases:
            reasoning, content = parser.extract_reasoning(output)
            if expected_reasoning is None:
                assert reasoning is None or reasoning.strip() == ""
            assert expected_content in (content or "")

    def test_qwen3_streaming_empty_think_tags_after_transition(self, parser):
        """Streaming parser suppresses repeated leading think blocks in content."""
        parser.reset_state()
        deltas = [
            "brief reasoning",
            "</think>",
            "</think>",
            "\n\n<thi",
            "nk></think>\n\n",
            "ACK_THINK_READY",
        ]
        previous = ""
        current = ""
        reasoning_parts = []
        content_parts = []

        for delta in deltas:
            previous = current
            current += delta
            result = parser.extract_reasoning_streaming(previous, current, delta)
            if result is None:
                continue
            if result.reasoning:
                reasoning_parts.append(result.reasoning)
            if result.content:
                content_parts.append(result.content)

        assert "".join(reasoning_parts) == "brief reasoning"
        assert "".join(content_parts) == "ACK_THINK_READY"


class TestGptOssParser:
    """Tests for the GPT-OSS reasoning parser (channel-based format)."""

    @pytest.fixture
    def parser(self):
        """Create a fresh GPT-OSS parser for each test."""
        return get_parser("gpt_oss")()

    # Non-streaming tests

    def test_extract_both_channels(self, parser):
        """Should extract reasoning from analysis and content from final."""
        output = (
            "<|channel|>analysis<|message|>Let me think step by step"
            "<|start|>assistant<|channel|>final<|message|>The answer is 42<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Let me think step by step"
        assert content == "The answer is 42"

    def test_extract_only_final(self, parser):
        """Should handle output with only final channel."""
        output = "<|channel|>final<|message|>Just the answer<|return|>"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == "Just the answer"

    def test_extract_only_analysis(self, parser):
        """Should handle output with only analysis channel."""
        output = "<|channel|>analysis<|message|>Just thinking out loud"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Just thinking out loud"
        assert content is None

    def test_no_channel_tokens_fallback(self, parser):
        """No channel tokens should return pure content."""
        output = "Just a regular response."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == output

    def test_empty_analysis_channel(self, parser):
        """Empty analysis channel should return None reasoning."""
        output = (
            "<|channel|>analysis<|message|>"
            "<|start|>assistant<|channel|>final<|message|>Content here<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == "Content here"

    def test_multiline_analysis(self, parser):
        """Should preserve multiline reasoning content."""
        output = (
            "<|channel|>analysis<|message|>Step 1: Analyze\nStep 2: Solve\nStep 3: Verify"
            "<|start|>assistant<|channel|>final<|message|>Result: 42<|return|>"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert "Step 1" in reasoning
        assert "Step 2" in reasoning
        assert "Step 3" in reasoning
        assert content == "Result: 42"

    def test_no_return_token(self, parser):
        """Should handle missing <|return|> at end."""
        output = (
            "<|channel|>analysis<|message|>Thinking"
            "<|start|>assistant<|channel|>final<|message|>Answer"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Thinking"
        assert content == "Answer"

    # Streaming tests

    def test_streaming_full_flow(self, parser):
        """Test streaming through analysis -> transition -> final phases."""
        parser.reset_state()

        # Simulate token-by-token streaming
        tokens = [
            "<|channel|>",
            "analysis",
            "<|message|>",
            "Let me ",
            "think",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            "The answer",
            " is 42",
            "<|return|>",
        ]

        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)

        assert "Let me think" in full_reasoning
        assert "The answer is 42" in full_content

    def test_streaming_only_final(self, parser):
        """Test streaming with only final channel."""
        parser.reset_state()

        tokens = [
            "<|channel|>",
            "final",
            "<|message|>",
            "Direct ",
            "answer",
            "<|return|>",
        ]

        accumulated = ""
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result and result.content:
                content_parts.append(result.content)

        assert "Direct answer" in "".join(content_parts)

    def test_streaming_suppresses_structural_tokens(self, parser):
        """Structural tokens should not leak into reasoning or content."""
        parser.reset_state()

        tokens = [
            "<|channel|>analysis<|message|>",
            "thinking",
            "<|start|>",
            "assistant",
            "<|channel|>final<|message|>",
            "answer",
            "<|return|>",
        ]

        accumulated = ""
        all_output = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    all_output.append(result.reasoning)
                if result.content:
                    all_output.append(result.content)

        combined = "".join(all_output)
        assert "<|" not in combined

    def test_registry_includes_gpt_oss(self):
        """gpt_oss should be in the parser registry."""
        assert "gpt_oss" in list_parsers()

    def test_extract_constrain_format(self, parser):
        """Should handle extended format with <|constrain|> token."""
        output = (
            "<|channel|>analysis<|message|>We need to output JSON"
            "<|end|><|channel|>final <|constrain|>JSON<|message|>"
            '{"hello":"world"}<|return|>'
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "We need to output JSON"
        assert content == '{"hello":"world"}'

    def test_extract_constrain_no_analysis(self, parser):
        """Should handle constrain format with only final channel."""
        output = (
            '<|channel|>final <|constrain|>JSON<|message|>{"key":"value"}<|return|>'
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == '{"key":"value"}'

    def test_streaming_constrain_format(self, parser):
        """Streaming should handle <|constrain|> in channel marker."""
        parser.reset_state()

        tokens = [
            "<|channel|>analysis<|message|>",
            "Thinking...",
            "<|end|>",
            "<|channel|>final <|constrain|>JSON<|message|>",
            '{"result":',
            '"ok"}',
            "<|return|>",
        ]

        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)

        assert "Thinking" in full_reasoning
        assert '{"result":"ok"}' in full_content
        assert "<|constrain|>" not in full_content

    def test_constrain_tokens_stripped(self, parser):
        """<|constrain|> should not leak into output."""
        output = (
            '<|channel|>final <|constrain|>JSON<|message|>{"hello":"world"}<|return|>'
        )
        reasoning, content = parser.extract_reasoning(output)
        assert "<|constrain|>" not in (content or "")
        assert "<|channel|>" not in (content or "")


class TestGemma4Parser:
    """Tests for the Gemma 4 reasoning parser (channel-based protocol)."""

    @pytest.fixture
    def parser(self):
        """Create a fresh Gemma 4 parser for each test."""
        return get_parser("gemma4")()

    # --- Non-streaming tests ---

    def test_extract_standard_format(self, parser):
        """Standard format: <|channel>thought...<channel|>response."""
        output = (
            "<|channel>thought\nLet me think step by step.\n<channel|>The answer is 42."
        )
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Let me think step by step."
        assert content == "The answer is 42."

    def test_extract_alternative_format(self, parser):
        """Alternative format: <|channel>thought...<|channel>response..."""
        output = "<|channel>thought\nAnalyzing the problem.\n<|channel>response\nThe result is 7."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Analyzing the problem."
        assert content == "The result is 7."

    def test_extract_strips_thought_prefix(self, parser):
        """Channel name 'thought' should be stripped from reasoning."""
        output = "<|channel>thought\nActual reasoning here<channel|>Content"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Actual reasoning here"
        assert "thought" not in reasoning

    def test_extract_no_tags_pure_content(self, parser):
        """No channel tags at all should return pure content."""
        output = "Just a regular response without thinking."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == output

    def test_extract_only_start_tag(self, parser):
        """Only start tag means incomplete reasoning (no content yet)."""
        output = "<|channel>thought\nStill thinking..."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Still thinking..."
        assert content is None

    def test_extract_only_end_tag(self, parser):
        """Only end tag (think injected in prompt)."""
        output = "thought\nImplicit reasoning<channel|>The answer"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Implicit reasoning"
        assert content == "The answer"

    def test_extract_empty_reasoning(self, parser):
        """Empty reasoning should return None."""
        output = "<|channel>thought\n<channel|>Only content here."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == "Only content here."

    def test_extract_multiline_reasoning(self, parser):
        """Should preserve multiline reasoning content."""
        output = (
            "<|channel>thought\n"
            "Step 1: Understand the question.\n"
            "Step 2: Analyze the data.\n"
            "Step 3: Form conclusion.\n"
            "<channel|>The conclusion is clear."
        )
        reasoning, content = parser.extract_reasoning(output)
        assert "Step 1" in reasoning
        assert "Step 2" in reasoning
        assert "Step 3" in reasoning
        assert content == "The conclusion is clear."

    def test_extract_unicode_reasoning(self, parser):
        """Should handle Unicode in reasoning."""
        output = "<|channel>thought\n日本語テスト 🤔\n<channel|>答えは42"
        reasoning, content = parser.extract_reasoning(output)
        assert "日本語テスト" in reasoning
        assert "🤔" in reasoning
        assert "42" in content

    def test_registry_includes_gemma4(self):
        """gemma4 should be in the parser registry."""
        assert "gemma4" in list_parsers()

    # --- Streaming tests ---

    def test_streaming_no_tags_plain_content(self, parser):
        """Streaming without any channel tags should return content."""
        parser.reset_state()
        result = parser.extract_reasoning_streaming("", "Hello", "Hello")
        assert result is not None
        assert result.content == "Hello"
        assert result.reasoning is None

    def test_streaming_standard_format(self, parser):
        """Test streaming through <|channel>thought...<channel|>content flow."""
        parser.reset_state()

        tokens = [
            "<|channel>",
            "thought",
            "\n",
            "Let me ",
            "think.",
            "<channel|>",
            "The ",
            "answer.",
        ]

        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)

        # "thought\n" prefix should be stripped
        assert "thought" not in full_reasoning or "thought" in "Let me think."
        assert "Let me think." in full_reasoning
        assert "The answer." in full_content

    def test_streaming_alternative_format(self, parser):
        """Test streaming with <|channel>response transition."""
        parser.reset_state()

        tokens = [
            "<|channel>",
            "thought",
            "\n",
            "Analyzing.",
            "<|channel>response",
            "\n",
            "Result: ",
            "42",
        ]

        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_content = "".join(content_parts)
        assert "Result: 42" in full_content

    def test_streaming_suppresses_channel_names(self, parser):
        """Channel names 'thought' and 'response' should not appear in output."""
        parser.reset_state()

        # Simulate realistic Gemma 4 output
        tokens = [
            "<|channel>",
            "thought",
            "\n",
            "Real ",
            "reasoning.",
            "<channel|>",
            "Real ",
            "content.",
        ]

        accumulated = ""
        all_output = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    all_output.append(("r", result.reasoning))
                if result.content:
                    all_output.append(("c", result.content))

        # Verify no raw "thought" token leaked as reasoning
        reasoning_text = "".join(t for tag, t in all_output if tag == "r")
        content_text = "".join(t for tag, t in all_output if tag == "c")

        assert "Real reasoning." in reasoning_text
        assert "Real content." in content_text

    def test_streaming_token_by_token(self, parser):
        """Test character-by-character streaming (worst case)."""
        parser.reset_state()

        output = "<|channel>thought\nStep 1: Think\nStep 2: Analyze\n<channel|>Final answer: 42."

        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for char in output:
            prev = accumulated
            accumulated += char
            result = parser.extract_reasoning_streaming(prev, accumulated, char)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)

        assert "Step 1: Think" in full_reasoning
        assert "Step 2: Analyze" in full_reasoning
        assert "Final answer: 42." in full_content

    def test_streaming_long_thinking_no_end_tag(self, parser):
        """When model generates long thinking without end tag, all goes to reasoning."""
        parser.reset_state()

        # Simulate model that hits max_tokens before <channel|>
        tokens = [
            "<|channel>",
            "thought",
            "\n",
            "This is a very long ",
            "reasoning process ",
            "that continues ",
            "without ending.",
        ]

        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        full_reasoning = "".join(reasoning_parts)
        assert "very long reasoning process" in full_reasoning
        assert len(content_parts) == 0


@pytest.mark.parametrize(
    "name, tag",
    [("qwen3", "<think>"), ("poolside_v1", "<think>"), ("mistral", "[THINK]")],
)
class TestUnclosedReasoningBlock:
    """Complete output that opens a reasoning block and never closes it."""

    def test_block_cut_by_the_token_limit_is_reasoning(self, name, tag):
        parser = get_parser(name)()
        assert parser.extract_reasoning(f"\n{tag}Private thought") == (
            "Private thought",
            None,
        )

    @pytest.mark.parametrize(
        "answer", ["The answer is 4.", "Use the {tag} tag to open a block."]
    )
    def test_answer_outside_a_block_stays_content(self, name, tag, answer):
        parser = get_parser(name)()
        answer = answer.format(tag=tag)
        assert parser.extract_reasoning(answer) == (None, answer)


class TestGlm4Parser:
    """Tests for the GLM-4 reasoning parser."""

    @pytest.fixture
    def parser(self):
        """Create a fresh GLM-4 parser for each test."""
        return get_parser("glm4")()

    def test_registry_includes_glm4(self):
        """glm4 should be in the parser registry."""
        assert "glm4" in list_parsers()

    # Non-streaming tests

    def test_extract_with_both_tags(self, parser):
        """Should extract reasoning when both tags present."""
        output = "<think>Let me analyze this</think>The answer is 42."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "Let me analyze this"
        assert content == "The answer is 42."

    def test_no_tags_returns_content(self, parser):
        """GLM-4 without tags = normal content (not reasoning)."""
        output = "Just a regular response."
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == output

    def test_implicit_mode(self, parser):
        """Only closing tag (think injected by agent)."""
        output = "reasoning text</think>content text"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "reasoning text"
        assert content == "content text"

    def test_strips_box_tags(self, parser):
        """GLM-4.6V box container tags should be stripped."""
        output = "<|begin_of_box|>Paris<|end_of_box|>"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning is None
        assert content == "Paris"

    def test_strips_box_tags_with_thinking(self, parser):
        """Box tags should be stripped from reasoning output too."""
        output = "<think><|begin_of_box|>analysis</think><|begin_of_box|>answer<|end_of_box|>"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "analysis"
        assert content == "answer"

    # Streaming tests

    def test_streaming_no_tags_emits_content(self, parser):
        """Autonomous GLM output without tags stays in the content channel."""
        parser.reset_state()
        result = parser.extract_reasoning_streaming("", "Hello", "Hello")
        assert result is not None
        assert result.content == "Hello"
        assert result.reasoning is None

    def test_streaming_implicit_mode_no_tags_emits_reasoning(self, parser):
        """An injected opening tag puts initial output in the reasoning channel."""
        parser.reset_state(implicit_mode=True)
        result = parser.extract_reasoning_streaming("", "Hello", "Hello")
        assert result is not None
        assert result.reasoning == "Hello"
        assert result.content is None

    @pytest.mark.parametrize("chunk_size", [1, 5, 7])
    def test_streaming_implicit_close_splits_reasoning_and_content(
        self, parser, chunk_size
    ):
        """Prompt-seeded reasoning ends cleanly even when the closing tag splits."""
        parser.reset_state(implicit_mode=True)
        output = "thinking about it</think>the answer"
        tokens = [output[i : i + chunk_size] for i in range(0, len(output), chunk_size)]
        accumulated = ""
        reasoning_parts, content_parts = [], []
        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)
        assert "".join(reasoning_parts) == "thinking about it"
        assert "".join(content_parts) == "the answer"
        assert parser.extract_reasoning(output) == (
            "".join(reasoning_parts),
            "".join(content_parts),
        )

    def test_streaming_with_thinking(self, parser):
        """Test streaming with think tags."""
        parser.reset_state()

        tokens = ["<think>", "analyze", "</think>", "answer"]
        accumulated = ""
        reasoning_parts = []
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        assert "analyze" in "".join(reasoning_parts)
        assert "answer" in "".join(content_parts)

    def test_streaming_strips_box_tags(self, parser):
        """Box tags should be stripped from streaming deltas."""
        parser.reset_state()

        tokens = ["<|begin_of_box|>", "Paris", "<|end_of_box|>"]
        accumulated = ""
        content_parts = []

        for token in tokens:
            prev = accumulated
            accumulated += token
            result = parser.extract_reasoning_streaming(prev, accumulated, token)
            if result:
                assert result.reasoning is None
                if result.content:
                    content_parts.append(result.content)

        full = "".join(content_parts)
        assert full == "Paris"
        assert "<|begin_of_box|>" not in full
        assert "<|end_of_box|>" not in full

    def test_streaming_box_tag_returns_none(self, parser):
        """A delta that is purely a box tag should return None."""
        parser.reset_state()
        result = parser.extract_reasoning_streaming(
            "", "<|begin_of_box|>", "<|begin_of_box|>"
        )
        assert result is None

    # Streaming / complete-output parity

    @staticmethod
    def _stream(parser, deltas):
        """Feed deltas through the streaming parser; return the joined channels."""
        accumulated = ""
        reasoning_parts, content_parts = [], []
        for delta in deltas:
            prev = accumulated
            accumulated += delta
            result = parser.extract_reasoning_streaming(prev, accumulated, delta)
            if result:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)
        return ("".join(reasoning_parts) or None, "".join(content_parts) or None)

    @staticmethod
    def _chunk(output, size):
        """Split output into deltas of `size` chars.

        Keep box tags whole and split both thinking tags like plain text.
        """
        deltas = []
        pattern = r"(<\|begin_of_box\|>|<\|end_of_box\|>)"
        for segment in re.split(pattern, output):
            if segment in ("<|begin_of_box|>", "<|end_of_box|>"):
                deltas.append(segment)
            else:
                deltas.extend(
                    segment[i : i + size] for i in range(0, len(segment), size)
                )
        return deltas

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 1000])
    @pytest.mark.parametrize(
        "implicit_mode, output, expected",
        [
            pytest.param(
                True,
                "plan the reply</think>The answer is 42.",
                ("plan the reply", "The answer is 42."),
                id="glm47-thinking-enabled-prompt-injected-open-tag",
            ),
            pytest.param(
                False,
                "The answer is 42.",
                (None, "The answer is 42."),
                id="glm47-thinking-disabled-prompt-injected-closed-pair",
            ),
            pytest.param(
                False,
                "Just a regular response.",
                (None, "Just a regular response."),
                id="no-tag-fallback",
            ),
            pytest.param(
                False,
                "<think>Let me analyze</think>The answer is 42.",
                ("Let me analyze", "The answer is 42."),
                id="glm45-tagged",
            ),
            pytest.param(
                False,
                "<think>analysis</think><|begin_of_box|>Paris<|end_of_box|>",
                ("analysis", "Paris"),
                id="glm46v-tagged-box",
            ),
            pytest.param(
                False,
                "<|begin_of_box|>Paris<|end_of_box|>",
                (None, "Paris"),
                id="glm46v-untagged-box",
            ),
        ],
    )
    def test_streaming_matches_complete_output(
        self, parser, implicit_mode, output, expected, chunk_size
    ):
        """Streaming and complete-output parsing agree on the partition."""
        parser.reset_state(implicit_mode=implicit_mode)
        streamed = self._stream(parser, self._chunk(output, chunk_size))
        assert streamed == expected
        assert parser.extract_reasoning(output) == expected

    def test_streaming_close_marker_split_with_trailing_text(self, parser):
        """Every split of </think> keeps all reasoning and content bytes.

        The first delta ends inside </think>; the second completes it and
        carries the content.
        """
        output = "<think>abc</think>xyz"
        close_at = output.index("</think>")
        for j in range(1, len("</think>")):
            deltas = ["<think>", output[7 : close_at + j], output[close_at + j :]]
            parser.reset_state()
            assert self._stream(parser, deltas) == ("abc", "xyz"), deltas

    def test_streaming_both_markers_split_with_trailing_text(self, parser):
        """Every split of <think> and </think> across deltas keeps all text bytes.

        The second delta completes <think>, carries reasoning and ends inside
        </think>; the third completes </think> and carries content.
        """
        output = "<think>abc</think>xyz"
        close_at = output.index("</think>")
        for i in range(1, len("<think>")):
            for j in range(1, len("</think>")):
                deltas = [
                    output[:i],
                    output[i : close_at + j],
                    output[close_at + j :],
                ]
                parser.reset_state()
                streamed = self._stream(parser, deltas)
                assert streamed == ("abc", "xyz"), deltas

    def test_streaming_partial_tag_is_literal_when_it_diverges(self, parser):
        assert self._stream(parser, ["Use <thi", "s> or </th", "at>"]) == (
            None,
            "Use <this> or </that>",
        )

    @pytest.mark.parametrize("suffix", ["<", "<thi", "</thin"])
    def test_streaming_partial_tag_at_end_stays_content(self, parser, suffix):
        assert self._stream(parser, ["Literal " + suffix]) == (None, "Literal ")
        final = parser.finalize_stream()
        assert final is not None
        assert final.content == suffix
        assert final.reasoning is None
        assert parser.finalize_stream() is None

    @pytest.mark.parametrize("implicit_mode", [False, True])
    def test_streaming_partial_close_stays_in_reasoning(self, parser, implicit_mode):
        parser.reset_state(implicit_mode=implicit_mode)
        opening = "" if implicit_mode else "<think>"
        assert self._stream(parser, [opening + "plan</thi"]) == ("plan", None)
        final = parser.finalize_stream()
        assert final is not None
        assert final.reasoning == "</thi"
        assert final.content is None

    def test_streaming_reset_discards_partial_tag(self, parser):
        assert self._stream(parser, ["<thi"]) == (None, None)
        parser.reset_state()
        assert self._stream(parser, ["nk>answer"]) == (None, "nk>answer")


class TestDuplicateThinkEndTag:
    """Test duplicate </think> stripping in BaseThinkingReasoningParser."""

    @pytest.fixture(params=["qwen3", "deepseek_r1", "glm4"])
    def parser(self, request):
        return get_parser(request.param)()

    def test_duplicate_end_tag_stripped(self, parser):
        """Extra </think> after reasoning should be stripped from content."""
        output = "<think>reasoning</think></think>content"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "reasoning"
        assert content == "content"

    def test_triple_end_tag_stripped(self, parser):
        """Multiple extra </think> tags should all be stripped."""
        output = "<think>reasoning</think></think></think>content"
        reasoning, content = parser.extract_reasoning(output)
        assert reasoning == "reasoning"
        assert content == "content"


class TestReasoningStrippedFromToolCallContent:
    """
    Verify that extract_reasoning strips reasoning markers from text that
    already had tool call markup removed (simulating server.py tool_calls path).

    When tool calls are present, server.py first runs the tool parser (which
    strips tool markup but leaves reasoning markers), then runs
    extract_reasoning on the cleaned_text to strip reasoning markers.
    """

    def test_gemma4_channel_tokens_stripped_after_tool_parse(self):
        """Gemma 4 channel tokens should be stripped from post-tool-parse text."""
        parser = get_parser("gemma4")()
        # Simulate what tool parser leaves behind: reasoning markers + residual text
        # (tool markup like ```json...``` already removed by tool parser)
        post_tool_text = "<|channel>thought\nLet me find the weather.\n<channel|>"
        reasoning, content = parser.extract_reasoning(post_tool_text)
        assert reasoning == "Let me find the weather."
        # content should be None or empty (tool calls carry the actual response)
        assert content is None or content == ""

    def test_gemma4_alternative_format_stripped_after_tool_parse(self):
        """Alternative <|channel>response format should also be stripped."""
        parser = get_parser("gemma4")()
        post_tool_text = "<|channel>thought\nChecking parameters.\n<|channel>response\n"
        reasoning, content = parser.extract_reasoning(post_tool_text)
        assert reasoning == "Checking parameters."
        assert content is None or content.strip() == ""

    def test_gemma4_empty_input_after_tool_parse(self):
        """Empty string (all content was tool markup) should not crash."""
        parser = get_parser("gemma4")()
        reasoning, content = parser.extract_reasoning("")
        assert reasoning is None

    def test_qwen3_think_tags_stripped_after_tool_parse(self):
        """Qwen3 <think> tags should be stripped from post-tool-parse text."""
        parser = get_parser("qwen3")()
        post_tool_text = "<think>Let me call the function.</think>"
        reasoning, content = parser.extract_reasoning(post_tool_text)
        assert reasoning == "Let me call the function."
        assert content is None or content == ""

    def test_deepseek_think_tags_stripped_after_tool_parse(self):
        """DeepSeek-R1 <think> tags should be stripped from post-tool-parse text."""
        parser = get_parser("deepseek_r1")()
        post_tool_text = "<think>I need to call this API.</think>"
        reasoning, content = parser.extract_reasoning(post_tool_text)
        assert reasoning == "I need to call this API."
        assert content is None or content == ""

    def test_gemma4_residual_text_preserved(self):
        """Non-reasoning text after channel markers should be preserved as content."""
        parser = get_parser("gemma4")()
        post_tool_text = "<|channel>thought\nThinking...\n<channel|>Some residual text"
        reasoning, content = parser.extract_reasoning(post_tool_text)
        assert reasoning == "Thinking..."
        assert content == "Some residual text"

    @staticmethod
    def _muse_glimmer_responses_path(output):
        """Tool parser first, then reasoning parser (server.py /v1/responses)."""
        from vllm_mlx.tool_parsers import MuseGlimmerToolParser

        parser = get_parser("muse_glimmer")()
        result = MuseGlimmerToolParser().extract_tool_calls(output)
        reasoning, _ = parser.extract_reasoning(output)
        _, content = parser.extract_reasoning(result.content or "")
        return reasoning, content, [c["name"] for c in result.tool_calls]

    @staticmethod
    def _muse_glimmer_call(name):
        return (
            f"assistant to={name}<atem:function_calls>\n"
            f'<atem:invoke name="{name}">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>"
        )

    @pytest.mark.parametrize(
        "name", ["get_weather", "weather.get", "my-tool", "user_lookup", "self_check"]
    )
    def test_muse_glimmer_channel_header_stripped_after_tool_parse(self, name):
        """
        The tool channel header must not leak after the tool parser runs first.

        /v1/responses strips <atem:function_calls>...</atem:function_calls> with
        the tool parser, then runs the reasoning parser on the leftover text. A
        header left behind (e.g. "assistant to=get_weather", or "_lookup" from
        a misread "to=user_lookup") would reach the client as a message.
        """
        output = "to=selfCheck the weather.<|eom|>" + self._muse_glimmer_call(name)
        reasoning, content, calls = self._muse_glimmer_responses_path(output)
        assert reasoning == "Check the weather."
        assert not content
        assert calls == [name]

    def test_muse_glimmer_multiple_tool_channels_leave_nothing_after_tool_parse(self):
        """
        The chat template joins several tool_calls from one message with
        <|eom|>, e.g. when replaying a history entry; live generation is
        constrained to one call per turn, but the parser must handle both.
        """
        output = (
            "to=selfTwo cities.<|eom|>"
            + self._muse_glimmer_call("get_weather")
            + "<|eom|>"
            + self._muse_glimmer_call("get_weather")
        )
        reasoning, content, calls = self._muse_glimmer_responses_path(output)
        assert reasoning == "Two cities."
        assert not content
        assert calls == ["get_weather", "get_weather"]

    def test_muse_glimmer_plain_content_unaffected(self):
        """Plain content with no channel header at all passes through untouched."""
        parser = get_parser("muse_glimmer")()
        reasoning, content = parser.extract_reasoning("Hello there")
        assert reasoning is None
        assert content == "Hello there"


class TestGemma4DegenerateCycling:
    """
    Test handling of degenerate thought/response cycling in Gemma 4.

    On long prompts with tools, Gemma 4 may oscillate between thought and
    response channels many times before producing valid output. The parser
    must split at the LAST <channel|> so all cycles go into reasoning and
    only the final response goes into content.
    """

    def test_multiple_channel_end_tokens_in_content(self):
        """Multiple <channel|> tokens: rpartition splits at the LAST one."""
        parser = get_parser("gemma4")()
        output = (
            "<|channel>thought\nGarbage loop\n<channel|>thought\n<channel|>The answer"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert content == "The answer"
        assert "Garbage loop" in reasoning

    def test_residual_thought_channel_stripped_from_content(self):
        """thought\\n<channel|> residuals must not leak into content."""
        parser = get_parser("gemma4")()
        output = (
            "<|channel>thought\nLoop1\n<channel|>"
            "<|channel>thought\nLoop2\n<channel|>"
            "Final response here"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert content == "Final response here"
        assert "<channel|>" not in (content or "")
        assert "<|channel>" not in (content or "")

    def test_many_cycles_all_go_to_reasoning(self):
        """All intermediate thought/response cycles end up in reasoning."""
        parser = get_parser("gemma4")()
        output = (
            "<|channel>thought\nCycle1\n<channel|>"
            "<|channel>thought\nCycle2\n<channel|>"
            "<|channel>thought\nCycle3\n<channel|>"
            "Final content"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert content == "Final content"
        assert "Cycle1" in reasoning
        assert "Cycle2" in reasoning
        assert "Cycle3" in reasoning

    def test_channel_tokens_stripped_from_reasoning(self):
        """Channel special tokens should not appear in reasoning output."""
        parser = get_parser("gemma4")()
        output = (
            "<|channel>thought\nThink1\n<channel|>"
            "<|channel>thought\nThink2\n<channel|>"
            "Result"
        )
        reasoning, content = parser.extract_reasoning(output)
        assert "<channel|>" not in (reasoning or "")
        assert "<|channel>" not in (reasoning or "")

    def test_streaming_degenerate_cycling(self):
        """Streaming: re-entry into thinking after content transition."""
        parser = get_parser("gemma4")()
        deltas = [
            "<|channel>",
            "thought\n",
            "Thinking...",
            "\n<channel|>",
            "\nSome content",
            "\n<|channel>",
            "thought\n",
            "More thinking",
            "\n<channel|>",
            "\nFinal answer",
        ]
        reasoning_parts = []
        content_parts = []
        accumulated = ""
        for delta in deltas:
            prev = accumulated
            accumulated += delta
            result = parser.extract_reasoning_streaming(prev, accumulated, delta)
            if result is not None:
                if result.reasoning:
                    reasoning_parts.append(result.reasoning)
                if result.content:
                    content_parts.append(result.content)

        final = parser.finalize_stream()
        if final:
            if final.reasoning:
                reasoning_parts.append(final.reasoning)
            if final.content:
                content_parts.append(final.content)

        full_content = "".join(content_parts)
        # Final answer should be in content (after last <channel|>)
        assert "Final answer" in full_content
        # Channel tokens must not leak
        assert "<channel|>" not in full_content
        assert "<|channel>" not in full_content


class TestSplitTagStreaming:
    """Tags that arrive split across deltas must not leak or be lost.

    A model whose tokenizer has ``</think>`` as a single token never produces
    this, which is why it went unnoticed; one that spells the tag out in
    ordinary tokens produces it on every reasoning turn.
    """

    @staticmethod
    def _stream(parser, text, chunk):
        parser.reset_state()
        accumulated, reasoning, content = "", [], []
        for i in range(0, len(text), chunk):
            delta = text[i : i + chunk]
            previous, accumulated = accumulated, accumulated + delta
            message = parser.extract_reasoning_streaming(previous, accumulated, delta)
            if message is not None:
                if message.reasoning:
                    reasoning.append(message.reasoning)
                if message.content:
                    content.append(message.content)
        message = parser.finalize_stream()
        if message is not None:
            if message.reasoning:
                reasoning.append(message.reasoning)
            if message.content:
                content.append(message.content)
        return "".join(reasoning), "".join(content)

    @pytest.fixture(params=["qwen3", "deepseek_r1"])
    def parser(self, request):
        return get_parser(request.param)()

    @pytest.mark.parametrize("chunk", [1, 2, 3, 4, 5, 6, 7, 16])
    def test_split_end_tag_does_not_leak(self, parser, chunk):
        """No fragment of </think> may surface as reasoning."""
        reasoning, content = self._stream(parser, "weighing it</think>Answer.", chunk)
        assert reasoning.strip() == "weighing it"
        assert content.strip() == "Answer."
        for fragment in ("<", "/", "think", ">"):
            assert fragment not in reasoning

    @pytest.mark.parametrize("chunk", [1, 2, 3, 5])
    def test_split_start_tag_does_not_leak(self, parser, chunk):
        reasoning, content = self._stream(
            parser, "<think>weighing it</think>Answer.", chunk
        )
        assert reasoning.strip() == "weighing it"
        assert content.strip() == "Answer."
        assert "<think>" not in reasoning
        assert "<think>" not in content

    @pytest.mark.parametrize(
        "text", ["thinking<", "thinking</", "thinking</thi", "thinking</think"]
    )
    def test_truncated_tag_prefix_is_still_delivered(self, parser, text):
        """Withheld text must be flushed when the stream ends without the tag."""
        reasoning, content = self._stream(parser, text, 3)
        assert len(reasoning) + len(content) == len(text)

    @pytest.mark.parametrize("chunk", [1, 3, 7])
    def test_nothing_is_lost(self, parser, chunk):
        text = "weighing it</think>Answer."
        reasoning, content = self._stream(parser, text, chunk)
        # The tag itself is a delimiter, not content of either channel.
        assert len(reasoning) + len(content) == len(text) - len("</think>")


class TestStreamingCostIsFlat:
    """Per-token cost must not grow with output length.

    The parser used to search the whole accumulated text on every delta, which
    is O(N²) over a generation — invisible on short replies, dominant on long
    ones.
    """

    @staticmethod
    def _elapsed_ms(parser, n_tokens):
        import time

        parser.reset_state()
        tokens = (
            [f"step{i} " for i in range(n_tokens)]
            + ["</think>"]
            + [f"word{i} " for i in range(10)]
        )
        accumulated = ""
        start = time.perf_counter()
        for delta in tokens:
            previous, accumulated = accumulated, accumulated + delta
            parser.extract_reasoning_streaming(previous, accumulated, delta)
        return (time.perf_counter() - start) * 1000

    @pytest.fixture(params=["qwen3", "deepseek_r1"])
    def parser(self, request):
        return get_parser(request.param)()

    def test_scales_linearly(self, parser):
        """20x the tokens must cost well under 20x^2 the time."""
        small = self._elapsed_ms(parser, 250)
        large = self._elapsed_ms(parser, 5000)
        # Linear would be 20x. Allow generous headroom for timer noise on a
        # loaded CI machine while still failing loudly on quadratic growth,
        # which measured over 1000x before the fix.
        assert large < small * 200, (
            f"{small:.2f}ms at 250 tokens, {large:.2f}ms at 5000 — "
            "per-token cost is growing with output length"
        )


class TestForcedThinkingStreaming:
    """GLM-5.3's template injects an open <think>, so the model output begins
    INSIDE the reasoning block and only ever emits the closing </think>.

    The glm4 streaming parser assumed GLM-4.6-style autonomous thinking and
    defaulted pre-</think> output to content, so the whole chain-of-thought
    landed in ``content`` glued to the answer. Live capture on GLM-5.3:

        streaming:     content='84 * 3 = 252\\n252 / 2 = 126**126**'
                       reasoning_content=''
        non-streaming: content='**126**'
                       reasoning_content='84 * 3 / 2 = 252 / 2 = 126'
    """

    DELTAS = ["84 * 3 = 252\n", "252 / 2 = 126", "</think>", "**126**"]

    def _run(self, parser):
        reasoning, content = [], []
        prev = ""
        for d in self.DELTAS:
            cur = prev + d
            msg = parser.extract_reasoning_streaming(prev, cur, d)
            if msg is not None:
                if getattr(msg, "reasoning", None):
                    reasoning.append(msg.reasoning)
                if getattr(msg, "content", None):
                    content.append(msg.content)
            prev = cur
        return "".join(reasoning), "".join(content)

    def test_implicit_mode_routes_pre_close_text_to_reasoning(self):
        from vllm_mlx.reasoning import get_parser

        parser = get_parser("glm4")(None)
        parser.reset_state(implicit_mode=True)
        reasoning, content = self._run(parser)

        assert reasoning == "84 * 3 = 252\n252 / 2 = 126"
        assert content == "**126**"

    def test_autonomous_mode_still_defaults_to_content(self):
        """Without a forced <think>, GLM-4.6-style output is plain content."""
        from vllm_mlx.reasoning import get_parser

        parser = get_parser("glm4")(None)
        parser.reset_state()
        reasoning, content = self._run(parser)

        assert reasoning == ""
        assert content == "84 * 3 = 252\n252 / 2 = 126**126**"


class TestMuseGlimmerParser:
    """Tests for the Muse Glimmer (ATEM channel) reasoning parser.

    Streamed text keeps ``<|start|>``/``<|message|>``; complete MLLM output has
    them stripped by ``clean_output_text``. Both must split identically.
    """

    RAW = " to=self<|message|>Wants a greeting.<|eom|><|start|>assistant to=user<|message|>Hello"
    # Real engine output (clean_output_text applied), mlx-community/Muse-Glimmer-30B-OptiQ-4bit
    CLEANED = (
        " to=selfsay hello in one word\n\nOutput: Hello\n\nLet's do that."
        "<|eom|>assistant to=userHello"
    )
    TOOL = (
        " to=self<|message|>Check the weather.<|eom|><|start|>assistant to=weather.get"
        '<|message|><atem:function_calls>\n<atem:invoke name="weather.get">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
        "</atem:function_calls>"
    )
    # A ``self``-prefixed tool recipient (``to=self_check``) must not be
    # swallowed by the ``to=self`` reasoning-channel prefix.
    SELF_PREFIXED_TOOL_CALL = TOOL.replace("weather.get", "self_check")
    # The same call as the turn opener: no reasoning block in front of it, so
    # the stream starts on the ambiguous ``to=self`` prefix of the tool name.
    BARE_SELF_PREFIXED_TOOL_CALL = (
        "to=self_check<|message|><atem:function_calls>\n"
        '<atem:invoke name="self_check">\n'
        '<atem:parameter name="x">1</atem:parameter>\n</atem:invoke>\n'
        "</atem:function_calls>"
    )
    # A bare ``to=user`` with the reply run straight onto the header:
    # ``<|message|>`` is stripped before classification, so this reads as
    # ``to=userHi`` -- a complete output that can no longer grow into a
    # tool channel.
    BARE_USER_NO_SEPARATOR = "to=user<|message|>Hi"
    # Call markup quoted in reasoning prose stays reasoning; the reply follows.
    CALL_EXAMPLE_IN_REASONING = (
        "to=selfI could call <atem:function_calls>\n"
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
        "</atem:function_calls>, but no call is needed.<|eom|>assistant to=user"
        "No action needed."
    )
    # A direct tool frame cut off by max_tokens: the invoke never closed (cut
    # inside a parameter) / the invoke closed but the block wrapper was cut.
    TOOL_CUT_IN_INVOKE = (
        "to=lookup<|message|><atem:function_calls>"
        '<atem:invoke name="lookup"><atem:parameter name="city">Par'
    )
    TOOL_CLOSED_INVOKE = (
        "to=lookup<|message|><atem:function_calls>"
        '<atem:invoke name="lookup"><atem:parameter name="city">Paris</atem:parameter>'
        "</atem:invoke>"
    )

    @pytest.fixture
    def parser(self):
        return get_parser("muse_glimmer")()

    @staticmethod
    def _stream_deltas(parser, deltas):
        """Feed explicit deltas through the parser and collect its output."""
        parser.reset_state()
        accumulated, reasoning, content = "", [], []
        for delta in deltas:
            previous, accumulated = accumulated, accumulated + delta
            message = parser.extract_reasoning_streaming(previous, accumulated, delta)
            if message is not None:
                reasoning.append(message.reasoning or "")
                content.append(message.content or "")
        message = parser.finalize_stream()
        if message is not None:
            reasoning.append(message.reasoning or "")
            content.append(message.content or "")
        return "".join(reasoning).strip() or None, "".join(content).strip() or None

    @staticmethod
    def _stream(parser, text, chunk):
        """Stream ``text`` in chunks of ``chunk`` tokens; special tokens stay whole."""
        tokens = re.findall(r"<\|[a-z]+\|>|.", text, re.DOTALL)
        deltas = ["".join(tokens[i : i + chunk]) for i in range(0, len(tokens), chunk)]
        return TestMuseGlimmerParser._stream_deltas(parser, deltas)

    def test_registry_includes_muse_glimmer(self):
        assert "muse_glimmer" in list_parsers()

    # Non-streaming tests

    def test_raw_channels(self, parser):
        assert parser.extract_reasoning(self.RAW) == ("Wants a greeting.", "Hello")

    def test_cleaned_channels(self, parser):
        reasoning, content = parser.extract_reasoning(self.CLEANED)
        assert reasoning.startswith("say hello in one word")
        assert reasoning.endswith("Let's do that.")
        assert content == "Hello"

    @pytest.mark.parametrize("text", ["Send it to=user@example.com", "If x <"])
    def test_unframed_reply_is_preserved(self, parser, text):
        assert parser.extract_reasoning(text) == (None, text)
        assert self._stream_deltas(parser, list(text)) == (None, text)

    @pytest.mark.parametrize(
        "header", ["to=lookup", "to=selfR<|eom|>assistant to=lookup"]
    )
    def test_tool_channel_cut_in_opening_marker(self, parser, header):
        deltas = [header, "<|message|>", "<atem:function_"]
        assert parser.extract_reasoning("".join(deltas)) == (
            "R" if "<|eom|>" in header else None,
            "",
        )
        assert self._stream_deltas(parser, deltas) == (
            "R" if "<|eom|>" in header else None,
            None,
        )

    def test_tool_channel_is_left_for_tool_parser(self, parser):
        reasoning, content = parser.extract_reasoning(self.TOOL)
        assert reasoning == "Check the weather."
        assert content.startswith("<atem:function_calls>")
        assert "to=" not in content

    # Streaming tests

    @pytest.mark.parametrize("chunk", [1, 3])
    @pytest.mark.parametrize(
        "text",
        [
            RAW,
            CLEANED,
            TOOL,
            SELF_PREFIXED_TOOL_CALL,
            TOOL.replace("weather.get", "user_lookup"),
            TOOL.replace("<|message|><atem:", "<|message|>\n\n<atem:"),
            " to=selfR<|eom|>assistant to=userHello",
            " to=selfR<|eom|>assistant to=user_name is alice",
            " to=selfR<|eom|>assistant to=use",
            " to=selfR<|eom|>assistant to=get_weather",
            CALL_EXAMPLE_IN_REASONING,
            # ``to=self_check`` after a complete reasoning block.
            SELF_PREFIXED_TOOL_CALL.lstrip(),
            # ``to=self_check`` as the turn opener (bare header): the stream
            # begins on the ambiguous ``to=self`` prefix of the tool name.
            BARE_SELF_PREFIXED_TOOL_CALL,
            # A bare ``to=user`` with the reply run straight onto the header.
            BARE_USER_NO_SEPARATOR,
            # Tool frames cut off by max_tokens, bare and after a reasoning
            # block: an invoke that never closed is dropped, one that closed
            # is kept for the tool parser.
            TOOL_CUT_IN_INVOKE,
            TOOL_CLOSED_INVOKE,
            " to=selfCheck.<|eom|>assistant " + TOOL_CUT_IN_INVOKE,
            " to=selfCheck.<|eom|>assistant " + TOOL_CLOSED_INVOKE,
        ],
    )
    def test_streaming_matches_non_streaming(self, parser, text, chunk):
        """
        Every split of to=self, <|eom|> and the channel header must agree,
        including user-prefixed tools, whitespace, one-word replies and
        truncation.
        """
        expected = get_parser("muse_glimmer")().extract_reasoning(text)
        # Non-streaming reports an empty string when it consumed the whole
        # turn (so the server never falls back to the raw framing); streaming
        # reports nothing at all.
        assert self._stream(parser, text, chunk) == (expected[0], expected[1] or None)

    def test_user_prefixed_tool_is_not_the_user_channel(self, parser):
        """to=user_lookup<atem:...> is a tool channel, not to=user + "_lookup"."""
        text = self.TOOL.replace("weather.get", "user_lookup")
        reasoning, content = parser.extract_reasoning(text)
        assert reasoning == "Check the weather."
        assert content.startswith("<atem:function_calls>")

    def test_self_prefixed_tool_recipient_is_not_reasoning(self, parser):
        """A bare ``to=self_check`` tool channel must not leak into reasoning."""
        # SELF_PREFIXED_TOOL_CALL starts with a reasoning block; strip that so the parser sees
        # the bare tool-channel opener -- the case that actually regressed.
        bare = self.SELF_PREFIXED_TOOL_CALL.split("<|eom|>", 1)[1].lstrip()
        reasoning, content = parser.extract_reasoning(bare)
        assert reasoning is None
        assert "<atem:function_calls>" in content
        assert "_check" not in (reasoning or "") and "to=" not in content

    def test_self_prefixed_tool_recipient_after_reasoning(self, parser):
        """``to=self_check`` after a reasoning block is still a tool channel."""
        reasoning, content = parser.extract_reasoning(
            self.SELF_PREFIXED_TOOL_CALL.lstrip()
        )
        assert reasoning == "Check the weather."
        assert content.startswith("<atem:function_calls>")
        assert "_check" not in (reasoning or "") and "to=" not in content

    def test_ambiguous_prefix_holds_then_resolves(self, parser):
        """A stream that ends on a bare ``to=self`` resolves as no reasoning."""
        reasoning, content = self._stream(parser, " to=self", 1)
        assert reasoning is None
        assert content is None

    def test_streaming_bare_self_prefixed_tool_split_after_self(self, parser):
        """A delta ending on ``to=self`` must not commit to the reasoning channel."""
        reasoning, content = self._stream_deltas(
            parser,
            [
                " to=self",
                "_check",
                "<|message|>",
                "<atem:function_calls>",
                '<atem:invoke name="self_check">',
                '<atem:parameter name="x">1</atem:parameter>',
                "</atem:invoke>",
                "</atem:function_calls>",
            ],
        )
        assert reasoning is None
        assert content is not None
        assert content.startswith("<atem:function_calls>")
        assert "to=" not in content

    def test_tool_example_inside_reasoning_channel_is_kept(self, parser):
        """A call example immediately after ``to=self`` is reasoning prose."""
        reasoning, content = parser.extract_reasoning(
            "to=self"
            "<atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
            "</atem:function_calls>, but no call is needed."
            "<|eom|>assistant to=userNo action needed."
        )
        assert reasoning == (
            "<atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
            "</atem:function_calls>, but no call is needed."
        )
        assert content == "No action needed."

    def test_whitespace_before_tool_block(self, parser):
        """Whitespace after <|message|> does not stop the header being removed."""
        text = self.TOOL.replace("<|message|><atem:", "<|message|>\n\n<atem:")
        _, content = parser.extract_reasoning(text)
        assert content.startswith("<atem:function_calls>")

    @pytest.mark.parametrize(
        "tail, expected",
        [
            ("assistant to=use", None),
            ("assistant to=get_weather<|message|>", None),
            ("assistant to=x<atem", "assistant to=x<atem"),
        ],
    )
    def test_held_header_at_stream_end(self, parser, tail, expected):
        """A header with nothing after it is framing. Other held text is sent."""
        _, content = self._stream(parser, " to=selfR<|eom|>" + tail, 1)
        assert content == expected

    # Bare-header tests: the model sometimes skips the ``to=self`` reasoning
    # block entirely on 2nd+ turns and opens straight with a bare
    # ``to=user``/``to=<tool>`` header (no ``assistant `` prefix, since it's
    # the first channel of the turn). The literal header must not leak into
    # reasoning or content.

    BARE_USER = "to=user<|message|>Good morning"
    BARE_TOOL = (
        "to=some_tool<|message|><atem:function_calls>\n"
        '<atem:invoke name="some_tool">\n'
        '<atem:parameter name="x">1</atem:parameter>\n</atem:invoke>\n'
        "</atem:function_calls>"
    )

    @pytest.mark.parametrize("chunk", [1, 2, 3, 4, 5, 7, 16])
    def test_streaming_bare_user_header_split_across_deltas(self, parser, chunk):
        """The header must resolve correctly regardless of delta boundaries,
        including splits mid-header (e.g. ``to=us`` then ``er...``)."""
        reasoning, content = self._stream(parser, self.BARE_USER, chunk)
        assert not reasoning
        assert content == "Good morning"

    def test_streaming_bare_tool_header_without_self_block(self, parser):
        """A turn opening straight into a tool call, no reasoning block at all."""
        reasoning, content = self._stream(parser, self.BARE_TOOL, 1)
        assert not reasoning
        assert content.startswith("<atem:function_calls>")
        assert "to=" not in content

    def test_non_streaming_bare_user_header(self, parser):
        assert parser.extract_reasoning("to=userGood morning") == (None, "Good morning")

    def test_non_streaming_bare_user_header_without_separator(self, parser):
        """A complete ``to=user`` with content run onto it is still stripped.

        ``<|message|>`` is stripped before classification, so the text reads
        as ``to=userHi``; in a complete output no call marker can still
        arrive, so this is the user channel, not an ambiguous prefix.
        """
        assert parser.extract_reasoning("to=user<|message|>Hi") == (None, "Hi")
        assert parser.extract_reasoning(" to=user<|message|>") == (None, "")

    @pytest.mark.parametrize(
        "text",
        [
            TOOL_CUT_IN_INVOKE,
            " to=selfCheck.<|eom|>assistant " + TOOL_CUT_IN_INVOKE,
        ],
    )
    def test_tool_frame_cut_inside_invoke_is_dropped(self, parser, text):
        """A frame cut before its invoke closes never leaks markup as content."""
        reasoning, content = parser.extract_reasoning(text)
        assert "<atem:" not in (reasoning or "")
        # Exactly "" (never None): the server falls back to the raw output when
        # a parser reports no content at all.
        assert content == ""

    @pytest.mark.parametrize(
        "text",
        [
            TOOL_CLOSED_INVOKE,
            " to=selfCheck.<|eom|>assistant " + TOOL_CLOSED_INVOKE,
        ],
    )
    def test_tool_frame_with_closed_invoke_is_kept(self, parser, text):
        """A closed invoke is recoverable even without its block wrapper."""
        _, content = parser.extract_reasoning(text)
        assert content.startswith("<atem:function_calls>")
        assert "to=" not in content

    @pytest.mark.parametrize(
        "text,expected",
        [
            (" to=user<|message|>Hello", True),
            (" to=self<|message|>R<|eom|>assistant to=userHello", True),
            ("<|start|>assistant to=user<|message|>Hello", True),
            (" to=lookup<|message|><atem:function_calls>", True),
            # A streamed header can arrive split, so its prefix counts too.
            (" to", True),
            (" to=", True),
            ("assistant to=", True),
            # Prose is not framing, even when it starts with "to".
            ("Hello there", False),
            ("to be honest, no", False),
        ],
    )
    def test_has_explicit_markers(self, parser, text, expected):
        """Framing counts even without a reasoning channel; prose does not."""
        assert parser.has_explicit_markers(text) is expected

    def test_streaming_untagged_text_is_content(self, parser):
        """Untagged text is content, as non-streaming already reports it."""
        reasoning, content = self._stream(parser, "Hello there", 3)
        assert reasoning is None
        assert content == "Hello there"
