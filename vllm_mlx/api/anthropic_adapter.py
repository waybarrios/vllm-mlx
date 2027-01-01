# SPDX-License-Identifier: Apache-2.0
"""
Adapter for converting between Anthropic Messages API and OpenAI Chat Completions API.

Handles translation of:
- Requests: Anthropic → OpenAI format
- Responses: OpenAI → Anthropic format
- Messages: Content blocks, tool calls, tool results
"""

import json
import uuid

from .anthropic_models import (
    AnthropicMessage,
    AnthropicRequest,
    AnthropicResponse,
    AnthropicResponseContentBlock,
    AnthropicToolDef,
    AnthropicUsage,
)
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    ToolDefinition,
)
from .prompt_canonicalize import canonicalize_system_prompt


def _merge_system_messages(messages: list[Message]) -> list[Message]:
    """Collapse all system messages into one at index 0.

    Claude Code can send a top-level ``system`` field plus additional
    ``role="system"`` items inside ``messages``. Qwen, Llama, and Gemma
    templates require at most one leading system message and otherwise raise
    ``System message must be at the beginning.``
    """

    def _to_text(value) -> str:
        if isinstance(value, str):
            return value
        if hasattr(value, "model_dump"):
            value = value.model_dump(exclude_none=True)
        if isinstance(value, dict):
            return value.get("text") or ""
        if isinstance(value, list):
            return "\n".join(_to_text(item) for item in value)
        return ""

    if not any(message.role == "system" for message in messages):
        return messages

    system_texts = [
        text
        for text in (
            _to_text(message.content)
            for message in messages
            if message.role == "system"
        )
        if text
    ]
    non_system = [message for message in messages if message.role != "system"]

    # Preserve an explicit system message even if canonicalization emptied it.
    return [Message(role="system", content="\n\n".join(system_texts)), *non_system]


def anthropic_to_openai(request: AnthropicRequest) -> ChatCompletionRequest:
    """
    Convert an Anthropic Messages API request to OpenAI Chat Completions format.

    Handles:
    - system field → system message
    - Content blocks → OpenAI message format
    - tool_use/tool_result → OpenAI tool_calls/tool messages
    - Anthropic tools → OpenAI tools

    Args:
        request: Anthropic Messages API request

    Returns:
        OpenAI ChatCompletionRequest
    """
    messages = []

    # Convert system to system message
    if request.system:
        if isinstance(request.system, str):
            system_text = request.system
        elif isinstance(request.system, list):
            # System can be a list of content blocks
            parts = []
            for block in request.system:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    parts.append(block)
            system_text = "\n".join(parts)
        else:
            system_text = str(request.system)
        # Strip per-request billing/tracking headers injected by some
        # clients (e.g. Claude Code).  These contain a per-request hash
        # that prevents prefix-cache reuse across turn boundaries.
        #
        # Use the shared canonicalizer rather than an inline pattern. The
        # local one was unanchored, so it deleted the header text wherever
        # it appeared -- including mid-sentence in a user's own prompt --
        # and this pass runs before canonicalize_system_messages(), which
        # cannot restore what was already removed.
        system_text = canonicalize_system_prompt(system_text) or ""
        messages.append(Message(role="system", content=system_text))

    # Convert each message
    for msg in request.messages:
        converted = _convert_message(msg)
        messages.extend(converted)

    # Claude Code may inject system-role items after the initial user turn,
    # notably around agent metadata and compacted conversation continuations.
    # Normalize them before model chat templates enforce system-at-index-zero.
    messages = _merge_system_messages(messages)

    # Convert tools
    tools = None
    if request.tools:
        tools = [_convert_tool(t) for t in request.tools]

    # Convert tool_choice
    tool_choice = None
    if request.tool_choice:
        tool_choice = _convert_tool_choice(request.tool_choice)

    return ChatCompletionRequest(
        model=request.model,
        messages=messages,
        max_tokens=request.max_tokens,
        temperature=request.temperature if request.temperature is not None else 0.7,
        top_p=request.top_p if request.top_p is not None else 0.9,
        stream=request.stream,
        stop=request.stop_sequences,
        tools=tools,
        tool_choice=tool_choice,
        # Forward response_format as-is; ChatCompletionRequest coerces raw
        # dicts into the strict ResponseFormat model via pydantic.
        response_format=request.response_format,
        chat_template_kwargs=request.chat_template_kwargs,
    )


def openai_to_anthropic(
    response: ChatCompletionResponse,
    model: str,
) -> AnthropicResponse:
    """
    Convert an OpenAI Chat Completions response to Anthropic Messages API format.

    Args:
        response: OpenAI ChatCompletionResponse
        model: Model name for the response

    Returns:
        Anthropic Messages API response
    """
    content = []
    choice = response.choices[0] if response.choices else None

    if choice:
        # Add text content
        if choice.message.content:
            content.append(
                AnthropicResponseContentBlock(
                    type="text",
                    text=choice.message.content,
                )
            )

        # Add tool use blocks
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                try:
                    tool_input = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, AttributeError):
                    tool_input = {}

                content.append(
                    AnthropicResponseContentBlock(
                        type="tool_use",
                        id=tc.id,
                        name=tc.function.name,
                        input=tool_input,
                    )
                )

        stop_reason = _convert_stop_reason(choice.finish_reason)
    else:
        stop_reason = "end_turn"

    # If no content blocks, add empty text
    if not content:
        content.append(AnthropicResponseContentBlock(type="text", text=""))

    return AnthropicResponse(
        model=model,
        content=content,
        stop_reason=stop_reason,
        usage=AnthropicUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        ),
    )


def _convert_message(msg: AnthropicMessage) -> list[Message]:
    """
    Convert an Anthropic message to one or more OpenAI messages.

    Anthropic tool_result blocks (sent as user messages) need to be
    split into separate OpenAI tool messages. They keep their place among
    the other blocks, so text that follows a result stays after it.

    Args:
        msg: Anthropic message

    Returns:
        List of OpenAI messages
    """
    # Simple string content
    if isinstance(msg.content, str):
        return [Message(role=msg.role, content=msg.content)]

    # Content is a list of blocks
    messages = []
    text_parts = []
    tool_calls_for_assistant = []
    # Replayed thinking becomes reasoning_content so the chat template can render it.
    thinking_parts = []
    # Ordered multimodal parts, built in parallel with text_parts. Only used when
    # the message actually carries media, so the text-only path is byte-identical
    # to before -- important because that path is the hot one.
    content_parts: list[dict] = []
    has_media = False

    for block in msg.content:
        if block.type == "text" and block.text:
            text_parts.append(block.text)
            content_parts.append({"type": "text", "text": block.text})

        elif block.type == "thinking" and block.thinking:
            thinking_parts.append(block.thinking)

        elif block.type == "image":
            # Anthropic image block -> OpenAI image_url part.
            #
            # Without this branch the block was parsed (AnthropicContentBlock
            # carries `source`) and then silently DROPPED, so a vision request
            # returned HTTP 200 with a confident text-only answer -- the model
            # never saw the picture. vLLM's own Anthropic surface converts
            # image blocks, so this was also a parity gap.
            source = block.source or {}
            src_type = source.get("type")
            if src_type == "base64":
                media_type = source.get("media_type") or "image/png"
                data = source.get("data") or ""
                if not data:
                    # A data URI with an empty payload is worse than an error: the
                    # request would look well-formed and the model would answer
                    # about nothing.
                    raise ValueError("image block carries no data")
                url = f"data:{media_type};base64,{data}"
            elif src_type == "url":
                url = source.get("url") or ""
            else:
                # Refuse rather than drop: an unknown source type that silently
                # vanishes is the exact failure this branch exists to end.
                raise ValueError(
                    f"unsupported image source type {src_type!r}; "
                    "expected 'base64' or 'url'"
                )
            if not url:
                raise ValueError("image block carries no data")
            content_parts.append({"type": "image_url", "image_url": {"url": url}})
            has_media = True

        elif block.type == "tool_use":
            # Assistant message with tool calls
            tool_input = block.input or {}
            tool_calls_for_assistant.append(
                {
                    "id": block.id or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": block.name or "",
                        "arguments": json.dumps(tool_input),
                    },
                }
            )

        elif block.type == "tool_result" and msg.role == "user":
            # Follow-up (out of scope for the image-block fix): images nested
            # inside tool_result.content still go through this text-only
            # extraction and are not converted to image_url parts.
            # Tool result → OpenAI tool message
            result_content = block.content
            if isinstance(result_content, list):
                # Extract text from content blocks
                parts = []
                for item in result_content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
                    elif isinstance(item, str):
                        parts.append(item)
                result_content = "\n".join(parts)
            elif result_content is None:
                result_content = ""

            # Close the user message that precedes this result.
            if content_parts:
                messages.append(_user_message(text_parts, content_parts, has_media))
                text_parts, content_parts, has_media = [], [], False

            messages.append(
                Message(
                    role="tool",
                    content=str(result_content),
                    tool_call_id=block.tool_use_id or "",
                )
            )

    # Build the messages
    if msg.role == "assistant":
        combined_text = "\n".join(text_parts) if text_parts else None
        reasoning = "\n".join(thinking_parts) or None
        if tool_calls_for_assistant:
            # An assistant turn can carry an image alongside a tool call; the
            # media extraction downstream is role-agnostic, so preserve the
            # full part list rather than flattening to text and dropping it.
            messages.append(
                Message(
                    role="assistant",
                    content=content_parts if has_media else (combined_text or ""),
                    tool_calls=tool_calls_for_assistant,
                    reasoning_content=reasoning,
                )
            )
        elif has_media:
            messages.append(
                Message(
                    role="assistant", content=content_parts, reasoning_content=reasoning
                )
            )
        elif combined_text is not None:
            messages.append(
                Message(
                    role="assistant", content=combined_text, reasoning_content=reasoning
                )
            )
        else:
            messages.append(
                Message(role="assistant", content="", reasoning_content=reasoning)
            )
    elif msg.role == "user":
        # Text and media after the last tool result, or the whole message when
        # there is none. A message with no usable blocks becomes an empty one.
        if content_parts or not messages:
            messages.append(_user_message(text_parts, content_parts, has_media))
    else:
        # Other roles
        if has_media:
            messages.append(Message(role=msg.role, content=content_parts))
        else:
            combined_text = "\n".join(text_parts) if text_parts else ""
            messages.append(Message(role=msg.role, content=combined_text))

    return messages


def _user_message(
    text_parts: list[str], content_parts: list[dict], has_media: bool
) -> Message:
    """Build a user message, as plain text unless it carries media."""
    # Preserve the author's text/image interleaving: for document work the
    # order of "here is the page" vs "now answer this" changes the task.
    content = content_parts if has_media else "\n".join(text_parts)
    return Message(role="user", content=content)


def _convert_tool(tool: AnthropicToolDef) -> ToolDefinition:
    """
    Convert an Anthropic tool definition to OpenAI format.

    Anthropic: {"name": "...", "description": "...", "input_schema": {...}}
    OpenAI: {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    return ToolDefinition(
        type="function",
        function={
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema or {"type": "object", "properties": {}},
        },
    )


def _convert_tool_choice(tool_choice: dict) -> str | dict | None:
    """
    Convert Anthropic tool_choice to OpenAI format.

    Anthropic: {"type": "auto"} | {"type": "any"} | {"type": "tool", "name": "..."}
    OpenAI: "auto" | "none" | "required" | {"type": "function", "function": {"name": "..."}}
    """
    choice_type = tool_choice.get("type", "auto")

    if choice_type == "auto":
        return "auto"
    elif choice_type == "any":
        return "required"
    elif choice_type == "tool":
        return {
            "type": "function",
            "function": {"name": tool_choice.get("name", "")},
        }
    elif choice_type == "none":
        return "none"

    return "auto"


def _convert_stop_reason(openai_reason: str | None) -> str:
    """
    Convert OpenAI finish_reason to Anthropic stop_reason.

    OpenAI: "stop" | "tool_calls" | "length" | "content_filter"
    Anthropic: "end_turn" | "tool_use" | "max_tokens" | "stop_sequence"
    """
    if openai_reason is None:
        return "end_turn"

    mapping = {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "length": "max_tokens",
        "content_filter": "end_turn",
    }
    return mapping.get(openai_reason, "end_turn")
