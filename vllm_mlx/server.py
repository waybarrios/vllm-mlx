# SPDX-License-Identifier: Apache-2.0
"""
Unified OpenAI-compatible API server for vllm-mlx.

This module provides a FastAPI server that exposes an OpenAI-compatible
API for LLM and MLLM (Multimodal Language Model) inference using MLX on Apple Silicon.

Supports two modes:
- Simple mode (default): Maximum throughput for single-user scenarios
- Batched mode: Continuous batching for multiple concurrent users

Features:
- Text-only LLM inference (mlx-lm)
- Multimodal MLLM inference with images and video (mlx-vlm)
- OpenAI-compatible chat/completions API
- Streaming responses
- MCP (Model Context Protocol) tool integration
- Tool calling (Qwen/Llama formats)

Usage:
    # Simple mode (maximum throughput)
    python -m vllm_mlx.server --model mlx-community/Llama-3.2-3B-Instruct-4bit

    # Batched mode (for multiple concurrent users)
    python -m vllm_mlx.server --model mlx-community/Llama-3.2-3B-Instruct-4bit --continuous-batching

    # With MCP tools
    python -m vllm_mlx.server --model mlx-community/Qwen3-4B-4bit --mcp-config mcp.json

The server provides:
    - POST /v1/completions - Text completions
    - POST /v1/chat/completions - Chat completions (with multimodal support)
    - GET /v1/models - List available models
    - GET /health - Health check
    - GET /v1/mcp/tools - List MCP tools
    - GET /v1/mcp/servers - MCP server status
    - POST /v1/mcp/execute - Execute MCP tool
"""

import argparse
import asyncio
import copy
import hashlib
from dataclasses import dataclass
import inspect
import json
import logging
import os
import re
import secrets
import socket as _socket
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Sequence,
)
from contextlib import aclosing, suppress
from typing import TYPE_CHECKING, Any, NoReturn, TypedDict, TypeVar, overload

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from starlette.routing import Match
from typing_extensions import Unpack

# Import from new modular API
# Re-export for backwards compatibility with tests
from .api.anthropic_adapter import anthropic_to_openai
from .api.anthropic_models import (
    AnthropicRequest,
    AnthropicResponse,
    AnthropicResponseContentBlock,
    AnthropicUsage,
)
from .api.models import (
    AssistantMessage,  # noqa: F401
    ChatCompletionChoice,  # noqa: F401
    ChatCompletionChunk,  # noqa: F401
    ChatCompletionChunkChoice,  # noqa: F401
    ChatCompletionChunkDelta,  # noqa: F401
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionChoice,  # noqa: F401
    CompletionRequest,
    CompletionResponse,
    ContentPart,  # noqa: F401
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
    FunctionCall,
    GenerationMetadata,
    ImageUrl,  # noqa: F401
    MCPExecuteRequest,
    MCPExecuteResponse,
    MCPServerInfo,  # noqa: F401
    MCPServersResponse,
    MCPToolInfo,  # noqa: F401
    MCPToolsResponse,
    Message,  # noqa: F401
    ModelInfo,  # noqa: F401
    ModelsResponse,
    RerankRequest,
    RerankResponse,
    RerankResult,
    RerankUsage,
    ResponseFormat,
    ToolCall,
    Usage,  # noqa: F401
    VideoUrl,  # noqa: F401
)
from .api.prompt_canonicalize import canonicalize_system_messages
from .api.responses_models import (
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseError,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallItem,
    ResponseFunctionCallOutputItem,
    ResponseFunctionTool,
    ResponseIncompleteDetails,
    ResponseInProgressEvent,
    ResponseMessageItem,
    ResponseObject,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputTextDeltaEvent,
    ResponseOutputTextDoneEvent,
    ResponseReasoningItem,
    ResponseReasoningTextDeltaEvent,
    ResponseReasoningTextDoneEvent,
    ResponseReasoningTextPart,
    ResponseTextContentPart,
    ResponsesRequest,
    ResponsesUsage,
)
from .api.tool_calling import (
    InvalidResponseFormatOutput,
    StreamingJsonFenceStripper,
    apply_response_format_or_error,
    build_json_logits_processor,
    build_json_system_prompt,
    convert_tools_for_template,
    parse_tool_calls,
)
from .api.utils import (
    SPECIAL_TOKENS_PATTERN,
    clean_output_text,
    extract_multimodal_content,
    _try_read_config_json,
    has_media_content,
    is_mllm_model,  # noqa: F401
)
from .atem import drop_reasoning_channel as drop_atem_reasoning_channel
from .atem import user_reply_start as atem_user_reply_start
from .audio_limits import (
    DEFAULT_MAX_AUDIO_UPLOAD_BYTES,
    DEFAULT_MAX_AUDIO_UPLOAD_MB,
    DEFAULT_MAX_TTS_INPUT_CHARS,
    save_upload_with_limit,
    validate_tts_input_length,
)
from .cli_arg_types import (
    SAMPLING_LIMITS,
    check_sampling_value,
    make_auto_or_positive_int_arg_parser,
    make_json_object_arg_parser,
    make_positive_int_arg_parser,
    make_sampling_default_arg_parser,
)
from .engine import BaseEngine, BatchedEngine, GenerationOutput, SimpleEngine
from .endpoint_model_policies import (
    resolve_embedding_model_name,
    resolve_stt_model_name,
    resolve_tts_model_name,
)
from .engine.base import EngineBusy, suspend_cancellation
from .lifecycle import ModelSpec, ResidencyManager
from .model_registry import (
    ModelLease,
    ModelManager,
    RegistryServeDefaults,
    build_memory_budget_report,
    load_registry_config,
    log_memory_budget_report,
)
from .metrics import metrics as _metrics
from .models.mllm import UnsafeRemoteURLError, _validate_url_safety, is_url
from .reasoning import DeltaMessage, get_parser as get_reasoning_parser
from .reasoning.base import ReasoningParser
from .reasoning.gemma4_parser import Gemma4ReasoningParser
from .reasoning.muse_glimmer_parser import MuseGlimmerReasoningParser
from .tool_parsers import ToolParserManager, get_parser_stop_tokens
from .tool_parsers.gemma4_tool_parser import (
    TOOL_CALL_START as GEMMA4_TOOL_CALL_START,
    split_tool_call_text,
)
from .tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser

if TYPE_CHECKING:
    from .tool_parsers.abstract_tool_parser import ToolParserTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_IMPORTED_SIMPLE_ENGINE = SimpleEngine

# Global engine instance
_engine: BaseEngine | None = None
_model_manager: ModelManager | None = None
_model_name: str | None = None
_model_path: str | None = (
    None  # Actual model path (for cache dir, not affected by --served-model-name)
)
_model_is_mllm: bool | None = None  # Loading route resolved by load_model
_warm_prompts_path: str | None = None  # Path to JSON of prompts to pre-warm at startup
_default_model_key: str | None = None
_default_max_tokens: int = 32768
_max_request_tokens: int = 32768
_embedding_max_length: int | None = (
    None  # Set via --embedding-max-length ('auto' = None)
)
_embedding_overflow_policy: str = "truncate"  # Set via --embedding-overflow-policy
_default_timeout: float = 300.0  # Default request timeout in seconds (5 minutes)
_default_temperature: float | None = None  # Set via --default-temperature
_default_top_p: float | None = None  # Set via --default-top-p
_default_chat_template_kwargs: dict[str, object] | None = None
_default_top_k: int | None = None  # Set via --default-top-k
_default_min_p: float | None = None  # Set via --default-min-p
_default_presence_penalty: float | None = None  # Set via --default-presence-penalty
_default_repetition_penalty: float | None = None  # Set via --default-repetition-penalty
_metrics_enabled = False
_max_audio_upload_bytes: int = DEFAULT_MAX_AUDIO_UPLOAD_BYTES
_max_tts_input_chars: int = DEFAULT_MAX_TTS_INPUT_CHARS
_force_mllm_model: bool = False
_default_thinking_token_budget: int | None = (
    None  # Set via --default-thinking-token-budget
)
_auto_unload_idle_seconds: float = 0.0
_lazy_load_model: bool = False
_residency_manager: ResidencyManager | None = None
_lifecycle_task: asyncio.Task | None = None
_registry_idle_reaper_task: asyncio.Task | None = None
_lifespan_active: bool = False

_FALLBACK_TEMPERATURE = 0.7
_FALLBACK_TOP_P = 0.9
_FALLBACK_TOP_K = 0
_FALLBACK_MIN_P = 0.0
_FALLBACK_PRESENCE_PENALTY = 0.0
_FALLBACK_REPETITION_PENALTY = 1.0


def _check_request_sampling_value(name: str, value: float) -> float:
    """Return a client-supplied sampling value, or raise a 400 naming it."""
    try:
        return check_sampling_value(name, value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_request_sampling(request: BaseModel) -> None:
    """Reject unusable sampling values before acquiring an engine or streaming.

    Text requests share one batch step, so a value that makes mlx-lm raise there
    would fail every other request in the batch.
    """
    for name in SAMPLING_LIMITS:
        value = getattr(request, name, None)
        if value is not None:
            _check_request_sampling_value(name, value)


def _resolve_temperature(request_value: float | None) -> float:
    """Resolve temperature: request > CLI default > fallback."""
    if request_value is not None:
        return _check_request_sampling_value("temperature", request_value)
    if _default_temperature is not None:
        return _default_temperature
    return _FALLBACK_TEMPERATURE


def _resolve_top_p(request_value: float | None) -> float:
    """Resolve top_p: request > CLI default > fallback."""
    if request_value is not None:
        return _check_request_sampling_value("top_p", request_value)
    if _default_top_p is not None:
        return _default_top_p
    return _FALLBACK_TOP_P


def _resolve_top_k(request_value: int | None) -> int:
    """Resolve top_k: request > CLI default > fallback."""
    if request_value is not None:
        return request_value
    if _default_top_k is not None:
        return _default_top_k
    return _FALLBACK_TOP_K


def _resolve_min_p(request_value: float | None) -> float:
    """Resolve min_p: request > CLI default > fallback."""
    if request_value is not None:
        return _check_request_sampling_value("min_p", request_value)
    if _default_min_p is not None:
        return _default_min_p
    return _FALLBACK_MIN_P


def _resolve_presence_penalty(request_value: float | None) -> float:
    """Resolve presence_penalty: request > CLI default > fallback."""
    if request_value is not None:
        return _check_request_sampling_value("presence_penalty", request_value)
    if _default_presence_penalty is not None:
        return _default_presence_penalty
    return _FALLBACK_PRESENCE_PENALTY


def _resolve_repetition_penalty(request_value: float | None) -> float:
    """Resolve repetition_penalty: request > CLI default > fallback."""
    if request_value is not None:
        return _check_request_sampling_value("repetition_penalty", request_value)
    if _default_repetition_penalty is not None:
        return _default_repetition_penalty
    return _FALLBACK_REPETITION_PENALTY


def _resolve_request_max_tokens(requested_value: int | None) -> int:
    """Resolve and validate a request's max_tokens budget."""
    if requested_value is None:
        return _default_max_tokens
    if requested_value > _max_request_tokens:
        raise HTTPException(
            status_code=400,
            detail=f"max_tokens exceeds server limit ({_max_request_tokens})",
        )
    return requested_value


def _resolve_chat_template_kwargs(
    request_value: dict[str, object] | None,
    request_reasoning_effort: str | None = None,
) -> dict[str, object]:
    """Resolve chat kwargs: server default < effort < explicit request kwargs."""
    resolved: dict[str, object] = {}
    if _default_chat_template_kwargs:
        resolved.update(_default_chat_template_kwargs)
    if request_reasoning_effort is not None:
        resolved["reasoning_effort"] = request_reasoning_effort
    if request_value:
        resolved.update(request_value)
    return resolved


class ChatGenerationKwargs(TypedDict, total=False):
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float
    tools: list[dict] | None
    stop: list[str] | None
    images: list[str] | None
    videos: list[str] | None
    video_fps: float
    video_max_frames: int
    specprefill: bool
    specprefill_keep_pct: float
    specprefill_backbone_pct: float
    mllm_draft: bool
    chat_template_kwargs: dict[str, object]
    enable_thinking: bool
    logits_processors: list[Callable[[Any, Any], Any]]


class CompletionGenerationKwargs(ChatGenerationKwargs):
    prompt: str


@dataclass
class PreparedChatInvocation:
    """Fully prepared inputs for a single engine.chat/stream_chat call."""

    messages: list[dict]
    chat_kwargs: ChatGenerationKwargs
    response_format: ResponseFormat | dict[str, Any] | None
    json_logits_processor: object | None
    thinking_processor: object | None = None


def _prepare_chat_messages(
    engine: BaseEngine,
    request_messages: Sequence[Message | dict],
    *,
    validate_remote_media: bool = True,
) -> tuple[list[dict], list, list, list, bool]:
    """Normalize messages and collect media once for both stream/non-stream paths."""
    if validate_remote_media:
        _validate_remote_media_urls(request_messages)

    is_mllm = bool(getattr(engine, "is_mllm", False))
    preserve_native = bool(getattr(engine, "preserve_native_tool_format", False))
    # Harmony rendering needs the structural ``tool_calls`` / ``role=tool``
    # shape to survive ``extract_multimodal_content`` — otherwise prior
    # assistant tool calls reach ``render_messages()`` as ``[Calling tool: …]``
    # bracket text and the harmony renderer can't reconstruct the
    # commentary channel. The flag is set by ``_detect_harmony_rendering()``
    # only when the harmony parser is active AND ``openai-harmony`` is
    # importable, so non-harmony parsers and the no-extras install path see
    # no change.
    if bool(getattr(engine, "use_harmony_rendering", False)):
        preserve_native = True

    if is_mllm:
        # For MLLM models, keep original messages with embedded images
        # (MLLM.chat() extracts images from message content internally)
        messages = []
        for msg in request_messages:
            if hasattr(msg, "model_dump"):
                msg_dict = msg.model_dump(exclude_none=True)
            else:
                raw = dict(msg)
                msg_dict = {k: v for k, v in raw.items() if v is not None}
            messages.append(msg_dict)
        images: list[str] = []
        videos: list[str] = []
        audios: list[str] = []  # MLLM extracts these from messages
        logger.debug(f"MLLM: Processing {len(messages)} messages")
        # Convert tool_call arguments from JSON string to dict so that
        # chat templates can iterate them (e.g. GLM-4.6V calls .items()).
        # The LLM path does this inside extract_multimodal_content(), but
        # the MLLM path bypasses that function.
        if preserve_native:
            for msg_dict in messages:
                for tc in msg_dict.get("tool_calls") or []:
                    func = tc.get("function") or {}
                    args = func.get("arguments")
                    if isinstance(args, str):
                        try:
                            func["arguments"] = json.loads(args)
                        except (json.JSONDecodeError, ValueError):
                            pass
        messages = _normalize_messages(messages)
    else:
        # For LLM, extract text and media separately
        messages, images, videos, audios = extract_multimodal_content(
            request_messages,
            preserve_native_format=preserve_native,
        )
        messages = _normalize_messages(messages)

    messages = canonicalize_system_messages(messages)

    has_media = bool(images or videos or audios)
    if is_mllm and not has_media:
        # MLLM extracts media from messages directly, so images/videos are
        # always empty. Check message content for video/image types instead.
        for msg in request_messages:
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            if isinstance(content, list):
                for item in content:
                    item_type = (
                        item.type
                        if hasattr(item, "type")
                        else (item.get("type", "") if isinstance(item, dict) else "")
                    )
                    if item_type in (
                        "image_url",
                        "image",
                        "video",
                        "video_url",
                        "audio",
                        "audio_url",
                    ):
                        has_media = True
                        break
            if has_media:
                break

    return messages, images, videos, audios, has_media


def _iter_remote_media_urls(messages: Sequence[Message | dict]):
    """Yield remote media URLs from OpenAI-style multimodal message content."""
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else msg.content
        if not isinstance(content, list):
            continue
        for item in content:
            if hasattr(item, "model_dump"):
                item = item.model_dump(exclude_none=True)
            elif hasattr(item, "dict"):
                item = {k: v for k, v in item.dict().items() if v is not None}
            if not isinstance(item, dict):
                continue

            item_type = item.get("type", "")
            media_value = None
            if item_type == "image_url":
                media_value = item.get("image_url", {})
            elif item_type == "video_url":
                media_value = item.get("video_url", {})
            elif item_type == "audio_url":
                media_value = item.get("audio_url", {})
            elif item_type in {"image", "video", "audio"}:
                media_value = item.get(item_type, item.get("url", ""))

            if isinstance(media_value, dict):
                media_value = media_value.get("url", "")
            if isinstance(media_value, str) and is_url(media_value):
                yield media_value


def _validate_remote_media_urls(messages: Sequence[Message | dict]) -> None:
    """Validate remote media URLs during request preparation."""
    for url in _iter_remote_media_urls(messages):
        _validate_url_safety(url)


def _raise_remote_media_http_error(exc: UnsafeRemoteURLError) -> NoReturn:
    """Log internal URL-safety detail while returning a generic client error."""
    logger.warning(
        "Blocked unsafe remote media URL: %s",
        _sanitize_log_text(exc, limit=500),
    )
    raise HTTPException(status_code=400, detail=exc.public_message) from exc


_OUTLINES_BACKEND_UNAVAILABLE_DETAIL = (
    "response_format backend 'outlines' is unavailable"
)


def _is_outlines_backend_selector(value: object) -> bool:
    """Return whether a backend selector explicitly names Outlines."""
    return isinstance(value, str) and value.strip().casefold() == "outlines"


def _response_format_uses_outlines_backend(response_format: object | None) -> bool:
    """Inspect only response-format backend selector fields."""
    if isinstance(response_format, dict):
        return _is_outlines_backend_selector(
            response_format.get("type")
        ) or _is_outlines_backend_selector(response_format.get("backend"))

    return _is_outlines_backend_selector(
        getattr(response_format, "type", None)
    ) or _is_outlines_backend_selector(getattr(response_format, "backend", None))


def _request_uses_outlines_backend(payload: object) -> bool:
    """Inspect approved OpenAI/vLLM backend selector paths only.

    The request model intentionally permits vendor extensions.  This detector
    therefore operates on the raw JSON payload so an explicit selector is not
    lost to Pydantic's default extra-field handling, without forbidding or
    recursively searching unrelated request/schema fields.
    """
    if not isinstance(payload, dict):
        return False

    if _is_outlines_backend_selector(payload.get("guided_decoding_backend")):
        return True

    for namespace in ("guided_decoding", "structured_outputs"):
        options = payload.get(namespace)
        if not isinstance(options, dict):
            continue
        if _is_outlines_backend_selector(options.get("backend")):
            return True
        if _is_outlines_backend_selector(options.get("guided_decoding_backend")):
            return True

    return _response_format_uses_outlines_backend(payload.get("response_format"))


def _raise_if_outlines_backend_requested(payload: object) -> None:
    """Fail closed for an explicit Outlines request without advertising it."""
    if _request_uses_outlines_backend(payload):
        raise HTTPException(
            status_code=422,
            detail=_OUTLINES_BACKEND_UNAVAILABLE_DETAIL,
        )


def _raise_if_outlines_response_format_requested(
    response_format: object | None,
) -> None:
    """Fail closed for an internal response-format object or dict."""
    if _response_format_uses_outlines_backend(response_format):
        raise HTTPException(
            status_code=422,
            detail=_OUTLINES_BACKEND_UNAVAILABLE_DETAIL,
        )


async def _preflight_response_format_backend(raw_request: Request | None) -> None:
    """Reject unsupported backend selectors before acquiring a model."""
    if raw_request is None:
        return
    _raise_if_outlines_backend_requested(await raw_request.json())


def _prepare_json_logits_processor(
    engine: BaseEngine,
    messages: list[dict],
    response_format: ResponseFormat | dict[str, Any] | None,
    *,
    tools: list | None,
    tool_choice: object | None,
    log_context: str | None = None,
    thinking_model: bool = False,
) -> tuple[list[dict], Callable[[Any, Any], Any] | None]:
    """Inject response_format instruction and build constrained decoding processor."""
    _raise_if_outlines_response_format_requested(response_format)
    json_logits_processor = None
    if not response_format:
        return messages, json_logits_processor

    json_instruction = build_json_system_prompt(
        response_format, thinking_model=thinking_model
    )
    if json_instruction:
        messages = _inject_json_instruction(messages, json_instruction)

    # ``tools`` + ``response_format`` is undefined in OpenAI. Do not silently
    # downgrade a declared constrained-output request to prompt-only behavior.
    if tools and tool_choice != "none":
        raise HTTPException(
            status_code=400,
            detail="tools and response_format cannot be combined",
        )

    tokenizer_obj = _get_engine_tokenizer(engine)
    if tokenizer_obj is None:
        raise HTTPException(
            status_code=422,
            detail="response_format is unavailable: serving tokenizer not found",
        )

    try:
        json_logits_processor = build_json_logits_processor(
            response_format, tokenizer_obj
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"response_format is unavailable: {exc}",
        ) from exc

    if json_logits_processor is not None:
        log_label = f" for {log_context}" if log_context else ""
        logger.info(
            "Constrained decoding enabled%s response_format.type=%s",
            log_label,
            (
                getattr(response_format, "type", None)
                if not isinstance(response_format, dict)
                else response_format.get("type")
            ),
        )

    return messages, json_logits_processor


def _build_thinking_processor(
    engine: BaseEngine,
    thinking_token_budget: int,
    *,
    inner: Callable[[Any, Any], Any] | None = None,
    prompt_has_think_tag: bool = True,
) -> Callable[[Any, Any], Any] | None:
    """Build a ThinkingAwareLogitsProcessor if the tokenizer has think tokens."""
    from .constrained.thinking_processor import ThinkingAwareLogitsProcessor

    tokenizer = _get_engine_tokenizer(engine)
    if tokenizer is None:
        return None

    # Resolve <think> and </think> token IDs from the tokenizer.
    try:
        encode = getattr(tokenizer, "encode")
        start_ids = encode("<think>", add_special_tokens=False)
        end_ids = encode("</think>", add_special_tokens=False)
    except Exception:
        logger.debug("Tokenizer cannot encode think tags; skipping thinking processor")
        return None

    if not start_ids or not end_ids:
        return None

    vocab_size = getattr(tokenizer, "vocab_size", 152064)

    no_final_content_token_limit = _resolve_no_final_content_token_limit()
    if (
        no_final_content_token_limit is not None
        and no_final_content_token_limit >= thinking_token_budget
    ):
        logger.warning(
            "VLLM_MLX_NO_FINAL_CONTENT_TOKEN_LIMIT=%d will not fire because "
            "thinking_token_budget=%d is reached first",
            no_final_content_token_limit,
            thinking_token_budget,
        )

    proc = ThinkingAwareLogitsProcessor(
        start_token_ids=start_ids,
        end_token_ids=end_ids,
        thinking_token_budget=thinking_token_budget,
        inner=inner,
        vocab_size=vocab_size,
        prompt_has_think_tag=prompt_has_think_tag,
        no_final_content_token_limit=no_final_content_token_limit,
    )
    logger.info(
        "Thinking processor enabled: budget=%d, start=%s, end=%s",
        thinking_token_budget,
        start_ids,
        end_ids,
    )
    return proc


def _resolve_no_final_content_token_limit() -> int | None:
    raw = os.environ.get("VLLM_MLX_NO_FINAL_CONTENT_TOKEN_LIMIT")
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid VLLM_MLX_NO_FINAL_CONTENT_TOKEN_LIMIT=%r", raw)
        return None
    if value <= 0:
        return None
    return value


def _generation_metadata(
    thinking_processor: object | None,
    output: object | None = None,
) -> GenerationMetadata | None:
    mtp_drafts = getattr(output, "mtp_drafts", 0) or 0
    mtp_accepted = getattr(output, "mtp_accepted", 0) or 0
    has_mtp_activity = bool(mtp_drafts or mtp_accepted)
    specprefill_outcome = getattr(output, "specprefill_outcome", None)
    if (
        thinking_processor is None
        and not has_mtp_activity
        and specprefill_outcome is None
    ):
        return None
    return GenerationMetadata(
        no_final_content_watchdog_tokens=getattr(
            thinking_processor, "_no_final_content_token_limit", None
        ),
        no_final_content_watchdog_enforced=bool(
            getattr(thinking_processor, "watchdog_was_enforced", False)
        ),
        mtp_drafts=mtp_drafts if has_mtp_activity else None,
        mtp_accepted=mtp_accepted if has_mtp_activity else None,
        specprefill_requested=getattr(specprefill_outcome, "requested", None),
        specprefill_engaged=(
            getattr(specprefill_outcome, "engaged", None)
            if specprefill_outcome is not None
            else None
        ),
        specprefill_reason=getattr(specprefill_outcome, "reason", None),
        specprefill_route=getattr(specprefill_outcome, "route", None),
        specprefill_model_module=getattr(specprefill_outcome, "model_module", None),
        specprefill_language_module=getattr(
            specprefill_outcome, "language_module", None
        ),
        specprefill_model_type=getattr(specprefill_outcome, "model_type", None),
        specprefill_original_tokens=getattr(
            specprefill_outcome, "original_tokens", None
        ),
        specprefill_selected_tokens=getattr(
            specprefill_outcome, "selected_tokens", None
        ),
    )


class _ThinkingAwareLogitsProcessor:
    """Wrap a ``JSONSchemaLogitsProcessor`` so JSON constraining only activates
    after the model emits ``</think>``, letting it reason freely first.

    Without this wrapper ``enable_thinking`` is forced to ``False`` when
    constrained decoding is active, which degrades output for thinking models
    (Qwen 3.5/3.6, DeepSeek-R1, etc.) — the model produces degenerated
    whitespace/brace loops instead of valid JSON because it was trained to
    think before answering.
    """

    def __init__(self, inner, prompt_has_think_tag: bool = False):
        self._inner = inner
        self._active = False
        # When the chat template already injects ``<think>\n`` into the prompt,
        # the model's output starts INSIDE the thinking block — so ``<think>``
        # will never appear in the generated tokens.  Pre-set ``_in_thinking``
        # to skip the 3-token detection and go straight to ``</think>`` scan.
        self._in_thinking: bool | None = True if prompt_has_think_tag else None
        self._waiting_for_json = False  # Waiting for { or [ before activating
        self._base_prompt_len: int | None = None
        self._json_scan_offset: int | None = None  # Absolute offset to start scanning
        self._tokenizer = inner._tokenizer

    def _scan_for_json_start(self, tokens_list, tokens, logits):
        """Scan generated tokens for the first ``{`` or ``[``.

        Scans from ``_json_scan_offset`` (set when entering the waiting
        phase) so that thinking-span tokens are never considered.  After
        50 tokens past the scan offset without a JSON start character the
        enforcer is force-activated as a safety net.
        """
        n = len(tokens_list)
        start = self._json_scan_offset
        scan_tokens = tokens_list[start:]
        for i in range(len(scan_tokens)):
            try:
                decoded = self._tokenizer.decode([scan_tokens[i]])
            except Exception:
                continue
            if any(c in decoded for c in ("{", "[")):
                self._active = True
                self._inner._prompt_len = start + i
                return self._inner(tokens, logits)
        # Safety: >50 tokens past scan offset without JSON start
        if len(scan_tokens) > 50:
            self._active = True
            self._inner._prompt_len = n
            return self._inner(tokens, logits)
        return logits

    def __call__(self, tokens, logits):
        if self._active:
            return self._inner(tokens, logits)

        tokens_list = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        if isinstance(tokens_list, int):
            tokens_list = [tokens_list]
        elif tokens_list and isinstance(tokens_list[0], list):
            tokens_list = tokens_list[0]

        n = len(tokens_list)
        if self._base_prompt_len is None:
            self._base_prompt_len = max(0, n - 1)

        # --- Phase: waiting for JSON start ({ or [) ---
        if self._waiting_for_json:
            return self._scan_for_json_start(tokens_list, tokens, logits)

        gen_tokens = tokens_list[self._base_prompt_len :]
        if not gen_tokens:
            return logits

        if self._in_thinking is None:
            # Decode the first few generated tokens to detect <think>.
            try:
                text = self._tokenizer.decode(gen_tokens[: min(3, len(gen_tokens))])
            except Exception:
                return logits
            if "<think>" in text:
                self._in_thinking = True
            elif len(gen_tokens) >= 3:
                # No <think> detected — scan for JSON start immediately.
                self._waiting_for_json = True
                self._json_scan_offset = self._base_prompt_len
                return self._scan_for_json_start(tokens_list, tokens, logits)
            else:
                return logits  # Wait for more tokens to decide.

        if self._in_thinking:
            # Check a small window of recent tokens for </think>.
            window = min(5, len(gen_tokens))
            try:
                recent = self._tokenizer.decode(gen_tokens[-window:])
            except Exception:
                return logits
            if "</think>" in recent:
                # Thinking ended — scan only tokens AFTER the thinking span.
                self._waiting_for_json = True
                self._json_scan_offset = n
                return self._scan_for_json_start(tokens_list, tokens, logits)

        return logits

    # Forward read-only attributes so callers can inspect the inner processor.
    @property
    def schema(self):
        return self._inner.schema

    @property
    def _disabled(self):
        return self._inner._disabled


def _attach_response_format_logits_processor(
    chat_kwargs: ChatGenerationKwargs,
    json_logits_processor: Callable[[Any, Any], Any],
) -> Callable[[Any, Any], Any]:
    """Attach response_format constraints and keep thinking disabled.

    response_format content must be constrained from the first generated token.
    If the processor is hidden behind thinking-state handling, direct JSON
    emissions can bypass the constraint and run until max_tokens.
    """

    chat_kwargs["enable_thinking"] = False
    if "chat_template_kwargs" in chat_kwargs:
        chat_kwargs["chat_template_kwargs"] = dict(chat_kwargs["chat_template_kwargs"])
        chat_kwargs["chat_template_kwargs"]["enable_thinking"] = False

    existing = chat_kwargs.get("logits_processors") or []
    chat_kwargs["logits_processors"] = list(existing) + [json_logits_processor]
    return json_logits_processor


def _coerce_logit_bias(logit_bias: dict[str, float]) -> dict[int, float]:
    coerced: dict[int, float] = {}
    for token_id, bias in logit_bias.items():
        try:
            coerced[int(token_id)] = float(bias)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"logit_bias token id must be an integer string: {token_id!r}",
            ) from exc
    return coerced


def _validate_logit_bias_token_ids(tokenizer: Any, token_ids: Iterable[int]) -> None:
    """Raise a 400 for token ids that the tokenizer does not have."""
    id_to_token = getattr(tokenizer, "convert_ids_to_tokens", None)
    for token_id in token_ids:
        known = token_id >= 0
        if known and callable(id_to_token):
            try:
                known = id_to_token(token_id) is not None
            except (IndexError, KeyError, OverflowError, ValueError):
                known = False
        if not known:
            raise HTTPException(
                status_code=400,
                detail=f"logit_bias token id is not in the vocabulary: {token_id}",
            )


def _make_logit_bias_processor(
    logit_bias: dict[int, float],
) -> Callable[[Any, Any], Any]:
    """Build a logit bias processor that never indexes past the logits.

    MLX does not check bounds, so an id past the end can crash the process. A
    tokenizer may have more tokens than the model has logits, so the real width
    is only known here.
    """
    from mlx_lm.sample_utils import make_logits_processors

    processors: list[Callable[[Any, Any], Any]] | None = None

    def process(tokens: Any, logits: Any) -> Any:
        nonlocal processors
        if processors is None:
            width = logits.shape[-1]
            processors = make_logits_processors(
                logit_bias={i: bias for i, bias in logit_bias.items() if i < width}
            )
        for processor in processors:
            logits = processor(tokens, logits)
        return logits

    return process


def _attach_logit_bias_processor(
    chat_kwargs: ChatGenerationKwargs,
    logit_bias: dict[str, float] | None,
    tokenizer: Any = None,
):
    if not logit_bias:
        return

    coerced = _coerce_logit_bias(logit_bias)
    _validate_logit_bias_token_ids(tokenizer, coerced)
    existing = chat_kwargs.get("logits_processors") or []
    chat_kwargs["logits_processors"] = [
        *existing,
        _make_logit_bias_processor(coerced),
    ]


def _prepare_chat_completion_invocation(
    engine: BaseEngine,
    request: ChatCompletionRequest,
    effective_max_tokens: int,
) -> PreparedChatInvocation:
    """Precompute messages, kwargs, and decoding constraints for chat completions."""
    messages, images, videos, audios, has_media = _prepare_chat_messages(
        engine, request.messages
    )
    response_format = request.response_format
    messages, json_logits_processor = _prepare_json_logits_processor(
        engine,
        messages,
        response_format,
        tools=request.tools,
        tool_choice=request.tool_choice,
        thinking_model=bool(_reasoning_parser),
    )

    chat_kwargs: ChatGenerationKwargs = {
        "max_tokens": effective_max_tokens,
        "temperature": _resolve_temperature(request.temperature),
        "top_p": _resolve_top_p(request.top_p),
        "top_k": _resolve_top_k(request.top_k),
        "min_p": _resolve_min_p(request.min_p),
        "presence_penalty": _resolve_presence_penalty(request.presence_penalty),
        "repetition_penalty": _resolve_repetition_penalty(request.repetition_penalty),
    }
    _attach_logit_bias_processor(
        chat_kwargs,
        getattr(request, "logit_bias", None),
        _get_engine_tokenizer(engine),
    )

    if has_media:
        chat_kwargs["images"] = images if images else None
        chat_kwargs["videos"] = videos if videos else None
        video_fps = getattr(request, "video_fps", None)
        if video_fps:
            chat_kwargs["video_fps"] = video_fps
        video_max_frames = getattr(request, "video_max_frames", None)
        if video_max_frames:
            chat_kwargs["video_max_frames"] = video_max_frames

    if request.specprefill is not None:
        chat_kwargs["specprefill"] = request.specprefill
    if request.specprefill_keep_pct is not None:
        chat_kwargs["specprefill_keep_pct"] = request.specprefill_keep_pct
    specprefill_backbone_pct = getattr(request, "specprefill_backbone_pct", None)
    if specprefill_backbone_pct is not None:
        chat_kwargs["specprefill_backbone_pct"] = specprefill_backbone_pct
    resolved_chat_template_kwargs = _resolve_chat_template_kwargs(
        request.chat_template_kwargs,
        request_reasoning_effort=getattr(request, "reasoning_effort", None),
    )
    if resolved_chat_template_kwargs:
        chat_kwargs["chat_template_kwargs"] = resolved_chat_template_kwargs

    if request.enable_thinking is not None:
        chat_kwargs["enable_thinking"] = request.enable_thinking

    mllm_draft = getattr(request, "mllm_draft", None)
    if mllm_draft is not None:
        chat_kwargs["mllm_draft"] = mllm_draft

    if request.tools and request.tool_choice != "none":
        template_tools = convert_tools_for_template(request.tools)
        template_tools, messages = _apply_forced_tool_choice(
            request.tool_choice, template_tools, messages, chat_kwargs
        )
        chat_kwargs["tools"] = template_tools

    parser_name = _tool_call_parser if _enable_auto_tool_choice else None
    merged_stop = get_parser_stop_tokens(parser_name, request.stop)
    if merged_stop:
        chat_kwargs["stop"] = merged_stop

    if json_logits_processor is not None:
        json_logits_processor = _attach_response_format_logits_processor(
            chat_kwargs, json_logits_processor
        )

    # Thinking-aware logits processor: cap reasoning tokens when a budget is set.
    # Only build when thinking is actually enabled for this request -- a CLI
    # default budget should not alter non-thinking requests.
    thinking_budget = request.thinking_token_budget or _default_thinking_token_budget
    enable_thinking = chat_kwargs.get("enable_thinking", True)
    thinking_proc = None
    if thinking_budget is not None and enable_thinking is not False:
        thinking_proc = _build_thinking_processor(
            engine,
            thinking_budget,
            inner=json_logits_processor,
            prompt_has_think_tag=bool(enable_thinking),
        )
        if thinking_proc is not None:
            # Replace the logits_processors list: the thinking processor wraps
            # the JSON processor as its inner delegate, so we don't double-add.
            existing_processors = list(chat_kwargs.get("logits_processors") or [])
            if (
                json_logits_processor is not None
                and existing_processors
                and existing_processors[-1] is json_logits_processor
            ):
                existing_processors = existing_processors[:-1]
            chat_kwargs["logits_processors"] = existing_processors + [thinking_proc]

    return PreparedChatInvocation(
        messages=messages,
        chat_kwargs=chat_kwargs,
        response_format=response_format,
        json_logits_processor=json_logits_processor,
        thinking_processor=thinking_proc,
    )


def _prepare_anthropic_invocation(
    engine: BaseEngine,
    openai_request: ChatCompletionRequest,
    effective_max_tokens: int,
) -> PreparedChatInvocation:
    """Precompute messages, kwargs, and decoding constraints for Anthropic API."""
    messages, _, _, _, _ = _prepare_chat_messages(engine, openai_request.messages)
    response_format = openai_request.response_format
    messages, json_logits_processor = _prepare_json_logits_processor(
        engine,
        messages,
        response_format,
        tools=openai_request.tools,
        tool_choice=openai_request.tool_choice,
        log_context="Anthropic",
        thinking_model=bool(_reasoning_parser),
    )

    chat_kwargs: ChatGenerationKwargs = {
        "max_tokens": effective_max_tokens,
        "temperature": _resolve_temperature(openai_request.temperature),
        "top_p": _resolve_top_p(openai_request.top_p),
        "top_k": _resolve_top_k(openai_request.top_k),
        "min_p": _resolve_min_p(openai_request.min_p),
        "presence_penalty": _resolve_presence_penalty(openai_request.presence_penalty),
        "repetition_penalty": _resolve_repetition_penalty(
            openai_request.repetition_penalty
        ),
    }
    resolved_chat_template_kwargs = _resolve_chat_template_kwargs(
        openai_request.chat_template_kwargs
    )
    if resolved_chat_template_kwargs:
        chat_kwargs["chat_template_kwargs"] = resolved_chat_template_kwargs

    if openai_request.tools and openai_request.tool_choice != "none":
        template_tools = convert_tools_for_template(openai_request.tools)
        template_tools, messages = _apply_forced_tool_choice(
            openai_request.tool_choice, template_tools, messages, chat_kwargs
        )
        chat_kwargs["tools"] = template_tools

    if json_logits_processor is not None:
        json_logits_processor = _attach_response_format_logits_processor(
            chat_kwargs, json_logits_processor
        )

    return PreparedChatInvocation(
        messages=messages,
        chat_kwargs=chat_kwargs,
        response_format=response_format,
        json_logits_processor=json_logits_processor,
    )


# Global MCP manager
_mcp_manager = None
_mcp_executor = None

# Global embedding engine (lazy loaded)
_embedding_engine = None
_embedding_model_locked: str | None = None  # Set when --embedding-model is used

# Global reranker engine (lazy loaded)
_rerank_engine = None
_rerank_model_locked: str | None = None  # Set when --rerank-model is used

# API key authentication
_api_key: str | None = None
_auth_warning_logged: bool = False

# Reasoning parser (for models like Qwen3, DeepSeek-R1)
_reasoning_parser: ReasoningParser | None = None
_reasoning_parser_name: str | None = None


def _thinking_disabled(
    request, chat_kwargs: ChatGenerationKwargs | None = None
) -> bool:
    """Return True iff thinking is explicitly disabled for this request.

    Checks both the request-level ``enable_thinking`` field and the resolved
    ``chat_template_kwargs`` (which may carry the server-wide default set via
    ``--default-chat-template-kwargs``). When thinking is disabled the prompt
    contains no injected ``<think>`` block, so the streaming reasoning parser
    must not default to implicit-thinking mode and swallow plain content into
    a ``thinking`` block.
    """
    if getattr(request, "enable_thinking", None) is False:
        return True
    if chat_kwargs:
        ctk = chat_kwargs.get("chat_template_kwargs") or {}
        if ctk.get("enable_thinking") is False:
            return True
    return False


# Tool calling configuration
_enable_auto_tool_choice: bool = False
_tool_call_parser: str | None = None  # Parser name: auto, mistral, qwen, llama, hermes
_tool_parser_instance = None  # Instantiated parser
_responses_store: OrderedDict[str, dict] = OrderedDict()
_RESPONSES_STORE_MAX_SIZE: int = 1000
# Stored messages keep base64 images of up to 30 MB each, and every follow-up
# stores its whole history, so the number of responses does not bound the memory.
_RESPONSES_STORE_MAX_BYTES: int = 256 * 1024 * 1024

# Pattern to strip leaked tool call markup from content output.
# Safety net: the tool parser should consume these, but if it doesn't
# (e.g. malformed JSON, stray closing tags), strip them before emitting.
_TOOL_MARKUP_PATTERN = re.compile(r"</?tool_call>|</?tool_call_reasoning>")
_STREAMING_TOOL_MARKERS = (
    "<tool_call>",
    "<|tool_call>",
    "<function=",
    "[Calling tool:",
    "[TOOL_CALLS]",
    "<minimax:tool_call>",
    '<invoke name="',
    # gpt-oss harmony: commentary channel addresses tools, and <|call|>
    # terminates a tool call. Note the raw (unstripped) delta is what the
    # streaming gates scan, so the harmony tokens remain present.
    "<|channel|>commentary",
    "<|call|>",
    # DeepSeek-V4 DSML. Listed as the bare token rather than the full
    # <｜DSML｜tool_calls> marker so a partial chunk still trips the gate.
    "｜DSML｜",
)
_STREAMING_BARE_BRACKET_MARKER = re.compile(r"\[\w+\(\{")
_STREAMING_BARE_BRACKET_PARTIAL = re.compile(r"\[\w+\($")
_STREAMING_BARE_JSON_MARKER = re.compile(r'^\s*\{\s*"(?:name|type)"\s*:')
_STREAMING_BARE_JSON_PARTIAL = re.compile(
    r'^\s*\{\s*"?(?:n(?:a(?:m(?:e)?)?)?|t(?:y(?:p(?:e)?)?)?)?"?\s*:?\s*$'
)
_STREAMING_TOOL_MARKUP_SCAN_CHARS = 512


@overload
def _strip_backslash_before_unicode(obj: str) -> str: ...


@overload
def _strip_backslash_before_unicode(obj: object) -> object: ...


def _strip_backslash_before_unicode(obj: object) -> object:
    """Remove spurious backslashes before non-ASCII chars in JSON string values.

    lm-format-enforcer's grammar allows ``\\`` (valid JSON escape) followed by
    non-ASCII characters such as Korean syllables.  The model therefore generates
    ``\\빠\\르\\게`` — valid JSON whose decoded value contains literal backslashes.
    This helper strips those spurious backslashes so clients receive clean text.
    """
    if isinstance(obj, dict):
        return {k: _strip_backslash_before_unicode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_backslash_before_unicode(v) for v in obj]
    if isinstance(obj, str):
        return re.sub(r"\\([^\x00-\x7F])", r"\1", obj)
    return obj


def _sanitize_log_text(value: object, limit: int | None = None) -> str:
    """Escape control characters before logging untrusted text."""
    text = str(value)
    escaped: list[str] = []
    for ch in text:
        if ch == "\n":
            escaped.append("\\n")
        elif ch == "\r":
            escaped.append("\\r")
        elif ch == "\t":
            escaped.append("\\t")
        elif ch.isprintable():
            escaped.append(ch)
        else:
            code = ord(ch)
            if code <= 0xFF:
                escaped.append(f"\\x{code:02x}")
            else:
                escaped.append(f"\\u{code:04x}")
    sanitized = "".join(escaped)
    if limit is not None and len(sanitized) > limit:
        return sanitized[:limit] + "..."
    return sanitized


def _log_and_raise_internal_error(
    log_prefix: str, exc: Exception, detail: str
) -> NoReturn:
    """Log a sanitized exception string and raise a generic 500 response."""
    logger.error("%s: %s", log_prefix, _sanitize_log_text(exc, limit=500))
    raise HTTPException(status_code=500, detail=detail)


class GenerationError(HTTPException):
    """The engine finished a request with ``finish_reason="error"``.

    The schedulers report a request that failed inside the engine (for example
    a Metal out-of-memory error during prefill) as a finished output with
    ``finish_reason="error"`` and no tokens. That value is internal: it is not
    an OpenAI finish reason, and clients read a stream ending with it as a
    successful, empty completion. Raising this turns it into HTTP 500 for
    non-streaming requests and an SSE error event for streaming ones, the same
    way vLLM handles its ``GenerationError``.
    """

    def __init__(self) -> None:
        super().__init__(
            status_code=500, detail="Internal server error during generation"
        )


def _raise_if_generation_error(output) -> None:
    """Raise :class:`GenerationError` if the engine reported a failed request."""
    if output is not None and getattr(output, "finish_reason", None) == "error":
        logger.error("Request failed with an internal error during generation")
        raise GenerationError()


def _stream_error_payload(exc: Exception) -> dict:
    """Status and message to expose for an exception raised mid-stream.

    ``HTTPException`` details are written for clients; anything else may carry
    internal state, so it is reported generically (the server log has it).
    """
    if isinstance(exc, HTTPException) and isinstance(exc.detail, str):
        return {"code": exc.status_code, "message": exc.detail}
    return {"code": 500, "message": "Internal server error"}


def _openai_sse_error_frame(exc: Exception) -> str:
    """OpenAI-style SSE error event (``data: {"error": {...}}``).

    Not part of the chunk schema, but it is what vLLM and llama.cpp send and
    what the OpenAI Python SDK raises ``APIError`` on.
    """
    payload = _stream_error_payload(exc)
    error = {
        "message": payload["message"],
        "type": (
            "InternalServerError" if payload["code"] >= 500 else "BadRequestError"
        ),
        "param": None,
        "code": payload["code"],
    }
    return f"data: {json.dumps({'error': error})}\n\n"


def _anthropic_sse_error_frame(exc: Exception) -> str:
    """Anthropic Messages streaming ``error`` event."""
    payload = _stream_error_payload(exc)
    error_type = "api_error" if payload["code"] >= 500 else "invalid_request_error"
    data = {
        "type": "error",
        "error": {"type": error_type, "message": payload["message"]},
    }
    return f"event: error\ndata: {json.dumps(data)}\n\n"


def _raise_engine_busy(exc: EngineBusy) -> None:
    """Translate serialized-engine admission failures into retryable HTTP 503."""
    raise HTTPException(
        status_code=503,
        detail={
            "error": exc.code,
            "message": str(exc),
        },
    ) from exc


@dataclass
class RequestModelContext:
    """Request-scoped engine/lease context."""

    model_name: str
    engine: BaseEngine
    lease: ModelLease | None = None

    async def release(self) -> None:
        if self.lease is not None:
            lease = self.lease
            self.lease = None
            await lease.release()


def _list_available_model_names() -> list[str]:
    if _model_manager is not None:
        return _model_manager.registered_model_names
    return [_model_name] if _model_name else []


def _response_model_name(request_model: str) -> str:
    """Return the response model field for single-model or registry mode."""
    return _model_name or request_model


async def _acquire_request_model(request_model: str) -> RequestModelContext:
    """Acquire the model/engine that should serve this request."""
    _validate_model_name(request_model)

    if _model_manager is None:
        engine = get_engine()
        engine.preserve_native_tool_format = _detect_native_tool_support()
        engine.use_harmony_rendering = _detect_harmony_rendering()
        return RequestModelContext(
            model_name=_model_name or request_model, engine=engine
        )

    try:
        lease = await _model_manager.acquire(request_model)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    lease.engine.preserve_native_tool_format = _detect_native_tool_support()

    lease.engine.use_harmony_rendering = _detect_harmony_rendering()
    return RequestModelContext(
        model_name=request_model,
        engine=lease.engine,
        lease=lease,
    )


def _build_tool_parser(engine: BaseEngine | None):
    """Create a fresh tool parser instance for a single request/stream."""
    if not _enable_auto_tool_choice or not _tool_call_parser:
        return None

    parser_cls = (
        type(_tool_parser_instance)
        if _tool_parser_instance is not None
        else ToolParserManager.get_tool_parser(_tool_call_parser)
    )
    tokenizer = _get_engine_tokenizer(engine if engine is not None else _engine)
    try:
        return parser_cls(tokenizer)
    except TypeError:
        return parser_cls()


def _build_reasoning_parser(
    engine: BaseEngine | None = None,
) -> ReasoningParser | None:
    """Create a fresh reasoning parser instance for a single request/stream."""
    tokenizer = getattr(engine, "tokenizer", None) if engine is not None else None
    if _reasoning_parser_name is not None:
        parser_cls = get_reasoning_parser(_reasoning_parser_name)
        try:
            return parser_cls(tokenizer)
        except TypeError:
            return parser_cls()
    if _reasoning_parser is None:
        return None
    try:
        return type(_reasoning_parser)(tokenizer)
    except TypeError:
        return type(_reasoning_parser)()


# Keyed partly on request-supplied chat_template_kwargs, so an adversarial or
# merely varied client can mint unbounded entries. Bound it FIFO, same shape as
# _responses_store above. Templates-per-model is tiny in practice; this is a
# safety net, not a working-set limit.
_IMPLICIT_THINKING_CACHE_MAX_SIZE: int = 256
_implicit_thinking_cache: dict[tuple, bool] = {}


def _template_signature(engine: BaseEngine) -> str | None:
    """Stable identity for the chat template the engine will render with.

    ``model_name`` is only a proxy for the template: a local override, a
    re-pull, or a swapped tokenizer changes what ``<think>`` behaviour the
    template has while the name stays put, and a verdict cached under the name
    would outlive the template that produced it.

    Both the processor's and the tokenizer's templates are hashed, rather than
    re-deriving which one ``_apply_chat_template`` will actually pick. That
    selection is engine-private (``_is_mllm`` and processor capability), and a
    copy of it here is a second place to drift. Hashing both can only cost a
    spurious re-probe if the unused one changes; missing a change would cost a
    stale verdict, which is the bug this guards.

    Returns ``None`` when no template is reachable -- the caller must then skip
    the cache entirely, since there is nothing to invalidate against.
    """
    sources = []
    for attr in ("_processor", "tokenizer"):
        template = getattr(getattr(engine, attr, None), "chat_template", None)
        if template is not None:
            sources.append(f"{attr}={template!r}")
    if not sources:
        return None
    joined = "\x00".join(sources).encode("utf-8", "surrogatepass")
    return hashlib.sha256(joined).hexdigest()


def _tool_signature(tools: list | None) -> tuple[str, ...] | None:
    """Stable, low-cardinality identity for a request's tool set.

    Used in the implicit-thinking cache key. Tool *names* are what a chat
    template can plausibly branch on; ordering is normalized so two requests
    offering the same tools in a different order share one entry.
    """
    if not tools:
        return None
    names = []
    for tool in tools:
        name = _tool_name(tool) if isinstance(tool, dict) else None
        names.append(name or repr(tool))
    return tuple(sorted(names))


def _detect_implicit_thinking(
    engine: BaseEngine, chat_kwargs: ChatGenerationKwargs | None
) -> bool:
    """Return True iff the chat template injects an open ``<think>``.

    GLM-5.2/5.3 templates end the rendered prompt with ``<think>``, so
    generation starts INSIDE the reasoning block and the model only ever
    emits the closing tag. A streaming parser that defaults untagged output
    to content would put the whole chain-of-thought in ``content``.

    This is a property of the template, not of the conversation, so it is
    probed once per (model, chat_template_kwargs) with a throwaway message
    and cached -- rendering the real prompt on every request would put a
    second template application in the hot path.

    ``tools`` are forwarded and keyed on: a template may gate the ``<think>``
    injection on tool presence, and ``chat_kwargs["tools"]`` is per-request.
    The key carries the sorted tool *names*, not the full schemas -- enough to
    separate "tools" from "no tools" and one tool set from another, without
    minting a fresh entry (and a fresh template render) for every argument
    schema a client happens to send. A template that opened ``<think>`` based
    on a tool's *parameters* rather than its name would still be misread.

    The key carries a hash of the chat template itself, not just the model
    name: two engines can share a name and render differently, and the same
    engine's template can be swapped underneath it. See ``_template_signature``.
    A template that cannot be identified is probed every time rather than
    cached under an identity that could go stale.

    ``enable_thinking`` is forwarded and keyed on because it is resolved
    per-request: ``_apply_forced_tool_choice`` sets it to ``False`` on
    ``chat_kwargs`` directly, not inside ``chat_template_kwargs``. Probing
    without it would let the engine default (``"coder" not in model_name``)
    disagree with the flag the real prompt render is about to use.
    """
    apply_template = getattr(engine, "_apply_chat_template", None)
    if apply_template is None:
        return False

    ctk = (chat_kwargs or {}).get("chat_template_kwargs") or {}
    # Absent means "let the engine pick its default", which is not the same as
    # False -- forward only what the request actually resolved.
    enable_thinking = (chat_kwargs or {}).get("enable_thinking")
    tools = (chat_kwargs or {}).get("tools") or None
    template_sig = _template_signature(engine)
    key = (
        getattr(engine, "model_name", None),
        template_sig,
        repr(sorted(ctk.items())),
        enable_thinking,
        _tool_signature(tools),
    )
    if template_sig is not None:
        cached = _implicit_thinking_cache.get(key)
        if cached is not None:
            return cached

    probe_kwargs: dict[str, object] = {"chat_template_kwargs": dict(ctk) or None}
    if enable_thinking is not None:
        probe_kwargs["enable_thinking"] = enable_thinking
    if tools:
        probe_kwargs["tools"] = tools

    try:
        prompt = apply_template([{"role": "user", "content": "hi"}], **probe_kwargs)
    except Exception:
        # A template that won't render for the probe is not evidence either
        # way -- don't cache, and leave the existing default in place.
        logger.debug("implicit-thinking probe failed", exc_info=True)
        return False

    result = bool(prompt) and prompt.rstrip().endswith("<think>")
    if template_sig is None:
        return result
    _implicit_thinking_cache[key] = result
    while len(_implicit_thinking_cache) > _IMPLICIT_THINKING_CACHE_MAX_SIZE:
        _implicit_thinking_cache.pop(next(iter(_implicit_thinking_cache)))
    return result


def _prepare_streaming_reasoning_parser(
    engine: BaseEngine,
    request: ChatCompletionRequest | ResponsesRequest | None,
    chat_kwargs: ChatGenerationKwargs,
    *,
    allowed: bool = True,
    allow_disabled_thinking: bool = False,
):
    """Build and reset request-local reasoning state when eligible."""
    if not allowed or (
        _thinking_disabled(request, chat_kwargs) and not allow_disabled_thinking
    ):
        return None
    parser = _build_reasoning_parser(engine)
    if parser is not None:
        parser.reset_state(implicit_mode=_detect_implicit_thinking(engine, chat_kwargs))
        parser.recover_tool_calls = bool(
            getattr(request, "tools", None)
        ) and not _tool_choice_disabled(request)
    return parser


def _prepare_openai_stream_reasoning_state(
    engine: BaseEngine,
    request: ChatCompletionRequest,
    chat_kwargs: ChatGenerationKwargs,
) -> tuple[ReasoningParser | None, bool]:
    """Return request-local reasoning state and the legacy Nemotron marker state."""
    parser = _prepare_streaming_reasoning_parser(
        engine,
        request,
        chat_kwargs,
        allow_disabled_thinking=True,
    )
    is_thinking_model = (
        "nemotron" in (engine.model_name or "").lower()
        and not parser
        and not _thinking_disabled(request, chat_kwargs)
    )
    return parser, is_thinking_model


def _streaming_json_fence_stripper(
    request: ChatCompletionRequest,
) -> StreamingJsonFenceStripper | None:
    """Create a fence stripper only for JSON-constrained streaming responses."""
    response_format = getattr(request, "response_format", None)
    response_format_type = getattr(response_format, "type", None)
    if response_format_type is None and isinstance(response_format, dict):
        response_format_type = response_format.get("type")
    if response_format_type in ("json_object", "json_schema"):
        return StreamingJsonFenceStripper()
    return None


def _extract_streaming_reasoning_delta(
    parser: ReasoningParser,
    previous_text: str,
    current_text: str,
    delta_text: str,
    *,
    finished: bool,
    tool_parser=None,
) -> DeltaMessage | None:
    """Parse one reasoning delta and flush buffered text on the final output."""
    delta = parser.extract_reasoning_streaming(previous_text, current_text, delta_text)
    if finished:
        finalize_stream = getattr(parser, "finalize_stream", None)
        final = finalize_stream() if finalize_stream is not None else None
        if delta is None:
            delta = final
        elif final is not None:
            delta = DeltaMessage(
                role=delta.role or final.role,
                reasoning=((delta.reasoning or "") + (final.reasoning or "")) or None,
                content=((delta.content or "") + (final.content or "")) or None,
            )
    if isinstance(parser, MuseGlimmerReasoningParser) and isinstance(
        tool_parser, MuseGlimmerToolParser
    ):
        # The tool parser needs the raw channel boundaries to distinguish
        # calls from examples quoted in the user reply.
        return DeltaMessage(
            reasoning=delta.reasoning if delta else None, content=delta_text
        )
    return delta


# Lifecycle startup coordination — an Event lets the lifecycle loop block
# efficiently instead of polling with short sleeps.  Created lazily so
# it binds to the correct event loop at runtime rather than import time.
#
# Important: the Event is bound to the loop that was running when
# _get_idle_unload_event() is first called.  In production this is always
# the single uvicorn event loop, but test fixtures must reset this to None
# between tests to avoid cross-loop contamination when pytest creates
# fresh loops per test.
_idle_unload_enabled: asyncio.Event | None = None


def _get_idle_unload_event() -> asyncio.Event:
    """Return the idle-unload gate event, creating it on first use.

    The returned Event is bound to the running loop at creation time.
    Reset ``_idle_unload_enabled`` to ``None`` when tearing down the
    server or switching event loops (e.g. in test fixtures).
    """
    global _idle_unload_enabled
    if _idle_unload_enabled is None:
        _idle_unload_enabled = asyncio.Event()
        _idle_unload_enabled.set()
    return _idle_unload_enabled


def _invalidate_tool_parser_cache(reason: str | None = None) -> None:
    """Drop cached parser state when the serving tokenizer changes."""
    global _tool_parser_instance

    if _tool_parser_instance is None:
        return

    if reason:
        logger.debug(f"Invalidating tool parser cache: {reason}")
    _tool_parser_instance = None


async def _load_prefix_cache_from_disk(engine: BaseEngine | None = None) -> None:
    """Load prefix cache from disk during startup."""
    target_engine = engine or _engine
    if target_engine is None:
        return

    try:
        d = _get_cache_dir()
        logger.info(f"[lifespan] Loading prefix cache from {d}")
        owned_load = getattr(target_engine, "_load_cache_from_disk_on_owner", None)
        if owned_load is not None:
            loaded = await owned_load(d)
        else:
            load_cache = getattr(target_engine, "load_cache_from_disk")
            if inspect.iscoroutinefunction(load_cache):
                loaded = await load_cache(d)
            else:
                loaded = await asyncio.to_thread(load_cache, d)
        if loaded > 0:
            logger.info(f"[lifespan] Loaded {loaded} prefix cache entries")
        else:
            logger.info("[lifespan] No prefix cache entries found on disk")
    except Exception as e:
        logger.warning(
            "[lifespan] Failed to load cache from disk: %s",
            _sanitize_log_text(e, limit=500),
        )


async def _save_prefix_cache_to_disk(engine: BaseEngine | None = None) -> None:
    """Save prefix cache to disk during shutdown."""
    target_engine = engine or _engine
    if target_engine is None:
        return

    try:
        d = _get_cache_dir()
        logger.info(f"[lifespan] Saving prefix cache to {d}")
        owned_save = getattr(target_engine, "_save_cache_to_disk_on_owner", None)
        if owned_save is not None:
            saved = await owned_save(d)
        else:
            save_cache = getattr(target_engine, "save_cache_to_disk")
            if inspect.iscoroutinefunction(save_cache):
                saved = await save_cache(d)
            else:
                saved = await asyncio.to_thread(save_cache, d)
        if saved:
            logger.info(f"[lifespan] Saved prefix cache to {d}")
        else:
            logger.info("[lifespan] No cache to save")
    except Exception as e:
        logger.warning(
            "[lifespan] Failed to save cache to disk: %s",
            _sanitize_log_text(e, limit=500),
        )


def _get_cache_dir() -> str:
    """Get cache persistence directory based on actual model path."""
    # Use _model_path (actual model path) not _model_name (which may be overridden
    # by --served-model-name). This ensures cache is shared regardless of served name.
    model_name = (
        _model_path if _model_path else (_model_name if _model_name else "default")
    )
    logger.info(
        f"[_get_cache_dir] _model_path={_model_path!r} type={type(_model_path)}"
    )
    # Sanitize model name for filesystem
    safe_name = str(model_name).replace("/", "--").replace("\\", "--")
    cache_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "vllm-mlx", "prefix_cache", safe_name
    )
    logger.info(f"[_get_cache_dir] cache_dir={cache_dir!r}")
    return cache_dir


def _build_engine(spec: ModelSpec) -> BaseEngine:
    """Construct an engine instance from a model spec without starting it."""
    if spec.use_batching:
        from .engine.batched import BatchedEngine

        logger.info(f"Preparing BatchedEngine for residency: {spec.model_name}")
        return BatchedEngine(
            model_name=spec.model_name,
            scheduler_config=spec.scheduler_config,
            stream_interval=spec.stream_interval,
            force_mllm=spec.force_mllm,
            specprefill_enabled=spec.specprefill_enabled,
            specprefill_threshold=spec.specprefill_threshold,
            specprefill_keep_pct=spec.specprefill_keep_pct,
            specprefill_backbone_pct=spec.specprefill_backbone_pct,
            specprefill_draft_model=spec.specprefill_draft_model,
            model_path=spec.model_path,
        )

    from .engine.simple import SimpleEngine

    logger.info(f"Preparing SimpleEngine for residency: {spec.model_name}")
    max_kv_size = (
        getattr(spec.scheduler_config, "max_kv_size", 0) if spec.scheduler_config else 0
    )
    return SimpleEngine(
        model_name=spec.model_name,
        force_mllm=spec.force_mllm,
        mtp=spec.mtp,
        prefill_step_size=spec.prefill_step_size,
        specprefill_enabled=spec.specprefill_enabled,
        specprefill_threshold=spec.specprefill_threshold,
        specprefill_keep_pct=spec.specprefill_keep_pct,
        specprefill_backbone_pct=spec.specprefill_backbone_pct,
        specprefill_draft_model=spec.specprefill_draft_model,
        max_kv_size=max_kv_size,
        prefix_trie_cache=spec.prefix_trie_cache,
        prefix_trie_cache_size=spec.prefix_trie_cache_size,
        prefix_trie_cache_memory_mb=spec.prefix_trie_cache_memory_mb,
        model_path=spec.model_path,
    )


async def _engine_factory(spec: ModelSpec) -> BaseEngine:
    """Async engine factory used by the residency manager."""
    return _build_engine(spec)


async def _run_blocking_engine_cache_io(io_fn, engine: BaseEngine) -> None:
    """Run cache persistence through the engine's owned execution context.

    If the caller is canceled while waiting, finish the in-flight thread before
    propagating cancellation so engine state cannot keep mutating in the
    background after lifecycle cleanup has started.
    """
    if inspect.iscoroutinefunction(io_fn):
        task = asyncio.create_task(io_fn(engine))
    else:
        task = asyncio.create_task(asyncio.to_thread(io_fn, engine))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        with suspend_cancellation():
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        raise


async def _restore_engine_state(spec: ModelSpec, engine: BaseEngine) -> None:
    """Restore engine-local state, such as prefix cache, after a cold load."""
    if hasattr(engine, "load_cache_from_disk"):
        await _run_blocking_engine_cache_io(_load_prefix_cache_from_disk, engine)


async def _persist_engine_state(spec: ModelSpec, engine: BaseEngine) -> None:
    """Persist engine-local state before an idle unload or shutdown unload."""
    if hasattr(engine, "save_cache_to_disk"):
        await _run_blocking_engine_cache_io(_save_prefix_cache_to_disk, engine)


def _activate_engine(engine: BaseEngine | None) -> BaseEngine | None:
    """Set the global engine pointer and refresh parser-sensitive state."""
    global _engine

    if engine is not _engine:
        _invalidate_tool_parser_cache("resident engine changed")
    _engine = engine
    if _engine is not None:
        _engine.preserve_native_tool_format = _detect_native_tool_support()
        _engine.use_harmony_rendering = _detect_harmony_rendering()
    return _engine


def _sync_engine_from_residency() -> BaseEngine | None:
    """Sync the global engine pointer from the residency manager state.

    Safety: all callers run on the single-threaded asyncio event loop and do not
    yield between reading the residency state and writing ``_engine``, so no
    additional locking is required.
    """
    if _residency_manager is None or _default_model_key is None:
        return _engine

    return _activate_engine(_residency_manager.get_engine(_default_model_key))


def _get_lifecycle_status() -> dict | None:
    """Get lifecycle status for the default resident if lifecycle is enabled."""
    if _residency_manager is None or _default_model_key is None:
        return None
    return _residency_manager.get_status(_default_model_key)


def _public_lifecycle_status(lifecycle: dict | None) -> dict | None:
    """Return residency status safe for unauthenticated public endpoints."""
    if lifecycle is None:
        return None
    public = dict(lifecycle)
    if _model_name:
        public["model_name"] = _model_name
    # Surface a generic error indicator without exposing raw exception text.
    if "last_error" in public:
        public["last_error"] = (
            "model_load_failed" if public["last_error"] is not None else None
        )
    return public


async def _lifecycle_loop() -> None:
    """Background idle-unload loop for the default resident."""
    while True:
        if _residency_manager is None or _default_model_key is None:
            await asyncio.sleep(1.0)
            continue

        # Block until idle-unload is enabled instead of polling.
        await _get_idle_unload_event().wait()

        try:
            await _residency_manager.unload_if_idle(_default_model_key)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Idle unload iteration failed")
        finally:
            _sync_engine_from_residency()

        sleep_for = min(_auto_unload_idle_seconds / 2, 5.0)
        await asyncio.sleep(sleep_for)


async def _acquire_default_engine(*, count_activity: bool = True) -> BaseEngine:
    """Acquire the default engine, auto-loading via the residency manager if needed."""
    if _residency_manager is None or _default_model_key is None:
        return get_engine()

    if count_activity:
        engine = await _residency_manager.acquire(_default_model_key)
    else:
        engine = await _residency_manager.acquire(
            _default_model_key,
            count_activity=False,
        )
    activated_engine = _activate_engine(engine)
    if activated_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return activated_engine


async def _release_default_engine(*, count_activity: bool = True) -> None:
    """Release the default engine after request processing."""
    if _residency_manager is None or _default_model_key is None:
        return

    if count_activity:
        await _residency_manager.release(_default_model_key)
    else:
        await _residency_manager.release(_default_model_key, count_activity=False)
    _sync_engine_from_residency()


async def lifespan(app: FastAPI):
    """FastAPI lifespan for startup/shutdown events."""
    global _engine, _mcp_manager, _model_manager, _lifecycle_task, _lifespan_active
    global _registry_idle_reaper_task
    primary_exc: BaseException | None = None
    try:
        _get_idle_unload_event().clear()

        # Startup: ensure resident is loaded on the serving event loop when lifecycle
        # management is enabled, unless lazy startup is requested.
        if _residency_manager is not None and _default_model_key is not None:
            if not _lazy_load_model:
                await _residency_manager.ensure_loaded(_default_model_key)
            _sync_engine_from_residency()
        elif (
            _engine is not None and hasattr(_engine, "_loaded") and not _engine._loaded
        ):
            await _engine.start()
        if _model_manager is not None:
            await _model_manager.preload()
            if _model_manager.idle_unload_seconds > 0:
                _registry_idle_reaper_task = asyncio.create_task(
                    _model_manager.run_idle_reaper()
                )

        # Load persisted cache from disk (AFTER engine start — AsyncEngineCore must exist)
        if (
            _residency_manager is None
            and _engine is not None
            and hasattr(_engine, "load_cache_from_disk")
        ):
            await _load_prefix_cache_from_disk()

        # Warm up prefix cache with user-provided prompts (AFTER disk cache load,
        # so any already-persisted entries are preserved and warm-up only fills
        # gaps).
        if (
            _warm_prompts_path
            and _engine is not None
            and hasattr(_engine, "stream_chat")
        ):
            try:
                from vllm_mlx.prompt_warmup import load_warmup_file, warm_prefix_cache

                prompts = load_warmup_file(_warm_prompts_path)
                logger.info(
                    "[lifespan] Warming prefix cache with %d prompts from %s",
                    len(prompts),
                    _warm_prompts_path,
                )
                result = await warm_prefix_cache(_engine, prompts)
                logger.info(
                    "[lifespan] Warm-up done (%s): %d completed, %d skipped, %d prompt tokens in %.1fs",
                    result.get("mode", "?"),
                    result["count"],
                    result["skipped"],
                    result["total_prompt_tokens"],
                    result["elapsed_ms"] / 1000,
                )
            except Exception as e:
                logger.warning(
                    "[lifespan] Warm-up failed: %s",
                    _sanitize_log_text(e, limit=500),
                )

        if _residency_manager is not None and _auto_unload_idle_seconds > 0:
            _lifecycle_task = asyncio.create_task(_lifecycle_loop())

        # Initialize MCP if config provided
        mcp_config = os.environ.get("VLLM_MLX_MCP_CONFIG")
        if mcp_config:
            await init_mcp(mcp_config)

        _get_idle_unload_event().set()
        _lifespan_active = True
        yield
    except BaseException as exc:
        primary_exc = exc

    cleanup_exc: BaseException | None = None
    try:
        # Shutdown: Save cache to disk BEFORE stopping engine
        if (
            _residency_manager is None
            and _engine is not None
            and hasattr(_engine, "save_cache_to_disk")
        ):
            await _save_prefix_cache_to_disk()

        # Shutdown: Close MCP connections and stop engine
        if _lifecycle_task is not None:
            _lifecycle_task.cancel()
            with suppress(asyncio.CancelledError):
                await _lifecycle_task
            _lifecycle_task = None
        if _mcp_manager is not None:
            await _mcp_manager.stop()
            logger.info("MCP manager stopped")
        if _residency_manager is not None:
            await _residency_manager.shutdown()
            _sync_engine_from_residency()
            logger.info("Lifecycle manager shut down")
        elif _engine is not None:
            await _engine.stop()
            _engine = None
            logger.info("Engine stopped")
        if _registry_idle_reaper_task is not None:
            _registry_idle_reaper_task.cancel()
            with suppress(asyncio.CancelledError):
                await _registry_idle_reaper_task
            _registry_idle_reaper_task = None
        if _model_manager is not None:
            await _model_manager.shutdown()
            logger.info("Model manager stopped")
    except BaseException as exc:
        cleanup_exc = exc
    finally:
        _get_idle_unload_event().set()
        _lifespan_active = False

    if primary_exc is not None:
        if cleanup_exc is not None:
            logger.error(
                "Lifecycle cleanup failed while preserving the original exception",
                exc_info=(
                    type(cleanup_exc),
                    cleanup_exc,
                    cleanup_exc.__traceback__,
                ),
            )
        raise primary_exc

    if cleanup_exc is not None:
        raise cleanup_exc


app = FastAPI(
    title="vllm-mlx API",
    description="OpenAI-compatible API for MLX LLM/MLLM inference on Apple Silicon",
    version="0.4.1",
    lifespan=lifespan,
)

security = HTTPBearer(auto_error=False)


def _metrics_result_from_status(status_code: int) -> str:
    """Map HTTP-ish status codes to low-cardinality inference results."""
    if status_code == 499:
        return "client_closed"
    if status_code == 504:
        return "timeout"
    if status_code >= 500:
        return "error"
    return "success"


def _metrics_path_for_request(request: Request) -> str:
    """Prefer route templates over raw URLs to keep metrics cardinality bounded."""
    route = request.scope.get("route")
    if route is not None:
        path = getattr(route, "path", None)
        if path:
            return str(path)
    for candidate in app.router.routes:
        match, _ = candidate.matches(request.scope)
        if match in (Match.FULL, Match.PARTIAL):
            path = getattr(candidate, "path", None)
            if path:
                return str(path)
    return "__unmatched__"


class _MetricsFinishOnCallExit:
    """Thin ASGI-callable wrapper around a response, so `on_call_end()` runs
    once the response's own ASGI call returns OR raises, by any path.

    This exists alongside `_metrics_middleware`'s `body_iterator` wrapping,
    not instead of it -- the two cover different failure modes:

    - `body_iterator` wrapping (in `_metrics_middleware` below) finishes
      metrics when the body generator itself is exhausted, raises, or is
      explicitly closed.
    - This wrapper additionally covers a `send()` failure -- e.g. a genuine
      client disconnect -- raised by the ASGI server *while consuming* that
      body_iterator. Starlette's `_StreamingResponse.__call__` does
      `async for chunk in self.body_iterator: await send(...)` with no
      `try/finally` of its own, so when `send()` raises, the exception
      propagates straight out and the generator is simply abandoned,
      still suspended at its current `yield` -- neither `async for` nor a
      propagating exception calls `aclose()` on it. Left alone, that
      generator's own `finally` only runs whenever it happens to be
      garbage-collected, which settles the metrics late and
      unpredictably (confirmed: PR #782 review, Thump604, against a real
      Starlette `_StreamingResponse.__call__`). Wrapping the *call* instead
      of only the iterator settles metrics synchronously, exactly when the
      request ends, regardless of which side (generator or `send()`) is
      what actually fails.

    `on_call_end` is idempotent (see `_metrics_middleware`), so whichever of
    the two paths fires first wins and the other is a no-op.
    """

    def __init__(self, response, on_call_end):
        self._response = response
        self._on_call_end = on_call_end
        self.status_code = response.status_code

    def __getattr__(self, name):
        return getattr(self._response, name)

    async def __call__(self, scope, receive, send):
        try:
            await self._response(scope, receive, send)
        finally:
            self._on_call_end()


@app.middleware("http")
async def _metrics_middleware(request: Request, call_next):
    """Capture generic HTTP request metrics when enabled."""
    if not _metrics.enabled:
        return await call_next(request)

    method = request.method
    path = _metrics_path_for_request(request)
    if path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    _metrics.observe_http_start(method=method, path=path)

    finished = False

    def finish(status_code: int) -> None:
        nonlocal finished
        if finished:
            return
        finished = True
        _metrics.observe_http_finish(
            method=method,
            path=path,
            status_code=status_code,
            duration=time.perf_counter() - start_time,
        )

    try:
        response = await call_next(request)
    except Exception:
        finish(500)
        raise

    # `call_next()` resolves as soon as the ASGI response has STARTED
    # (headers + earliest body availability), not when a streaming body
    # finishes sending -- Starlette's BaseHTTPMiddleware.call_next() always
    # hands back a `_StreamingResponse` wrapping `body_iterator`, a lazy
    # generator the ASGI server pulls from *after* this middleware returns
    # (see starlette/middleware/base.py). Finishing metrics right here would
    # decrement the in-flight gauge (and record request duration) within
    # milliseconds of request start for any streaming endpoint -- long
    # before real generation happens, let alone finishes. Defer the finish
    # call until the response is actually done, instead. `body_iterator` is
    # a private Starlette attribute (same caveat as `_find_uvicorn_cycle`
    # above); if a future Starlette drops it, fall back to the old
    # immediate-finish timing rather than raising.
    body_iterator = getattr(response, "body_iterator", None)
    if body_iterator is None:
        finish(response.status_code)
        return response

    async def tracked_body():
        try:
            async for chunk in body_iterator:
                yield chunk
        finally:
            finish(response.status_code)

    response.body_iterator = tracked_body()

    # See `_MetricsFinishOnCallExit`: `tracked_body()` alone settles metrics
    # on normal exhaustion or a generator-raised error, but not when the
    # ASGI server's own `send()` fails mid-stream and abandons the iterator
    # without closing it. Wrapping the call itself closes that gap.
    return _MetricsFinishOnCallExit(response, lambda: finish(response.status_code))


class RateLimiter:
    """Simple in-memory rate limiter using sliding window."""

    def __init__(self, requests_per_minute: int = 60, enabled: bool = False):
        self.requests_per_minute = requests_per_minute
        self.enabled = enabled
        self.window_size = 60.0  # 1 minute window
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def is_allowed(self, client_id: str) -> tuple[bool, int]:
        """
        Check if request is allowed for client.

        Returns:
            (is_allowed, retry_after_seconds)
        """
        if not self.enabled:
            return True, 0

        current_time = time.time()
        window_start = current_time - self.window_size

        with self._lock:
            # Clean old requests outside window
            self._requests[client_id] = [
                t for t in self._requests[client_id] if t > window_start
            ]

            # Check rate limit
            if len(self._requests[client_id]) >= self.requests_per_minute:
                # Calculate retry-after
                oldest = min(self._requests[client_id])
                retry_after = int(oldest + self.window_size - current_time) + 1
                return False, max(1, retry_after)

            # Record this request
            self._requests[client_id].append(current_time)
            return True, 0


# Global rate limiter (disabled by default)
_rate_limiter = RateLimiter(requests_per_minute=60, enabled=False)


async def check_rate_limit(request: Request):
    """Rate limiting dependency."""
    # Use API key as client ID if available, otherwise use IP
    client_id = request.headers.get(
        "Authorization", request.client.host if request.client else "unknown"
    )

    allowed, retry_after = _rate_limiter.is_allowed(client_id)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API key if authentication is enabled."""
    global _auth_warning_logged

    if _api_key is None:
        # Log warning once about running without authentication
        if not _auth_warning_logged:
            logger.warning(
                "SECURITY WARNING: Server running without API key authentication. "
                "Anyone can access the API. Use --api-key to enable authentication."
            )
            _auth_warning_logged = True
        return True  # No auth required

    if credentials is None:
        raise HTTPException(status_code=401, detail="API key required")
    # Use constant-time comparison to prevent timing attacks
    if not secrets.compare_digest(credentials.credentials, _api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True


def get_engine() -> BaseEngine:
    """Get the loaded engine, raising error if not loaded."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _engine


def _coerce_tool_arguments(
    arguments_json: str, tool_name: str, tools: list[dict] | None
) -> str:
    """Losslessly recover tool argument types from the request schema."""
    if not tools:
        return arguments_json

    # Find the schema for this tool
    schema = None
    for tool in tools:
        if isinstance(tool, dict) and tool.get("function", {}).get("name") == tool_name:
            schema = tool["function"].get("parameters", {})
            break

    if not schema or "properties" not in schema:
        return arguments_json

    try:
        arguments = json.loads(arguments_json)
    except (json.JSONDecodeError, TypeError):
        return arguments_json

    if not isinstance(arguments, dict):
        return arguments_json

    properties = schema.get("properties", {})
    changed = False

    for key, value in arguments.items():
        property_schema = properties.get(key)
        if not isinstance(property_schema, dict):
            continue
        normalized = _coerce_tool_argument_value(value, property_schema.get("type"))
        if normalized != value or type(normalized) is not type(value):
            arguments[key] = normalized
            changed = True

    if changed:
        try:
            return json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        except ValueError:
            # Do not replace non-JSON numbers or alter an invalid source payload.
            return arguments_json

    return arguments_json


def _coerce_tool_argument_value(value: object, declared_type: object) -> object:
    expected_types: tuple[str, ...]
    if isinstance(declared_type, str):
        expected_types = (declared_type,)
    elif isinstance(declared_type, list):
        expected_types = tuple(item for item in declared_type if isinstance(item, str))
    else:
        return value

    if any(_tool_argument_matches_type(value, kind) for kind in expected_types):
        return value

    if "string" in expected_types and isinstance(value, (dict, list)):
        try:
            return json.dumps(
                value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
        except ValueError:
            return value

    if not isinstance(value, str):
        return value

    for kind in expected_types:
        normalized = _decode_tool_argument_string(value, kind)
        if _tool_argument_matches_type(normalized, kind):
            return normalized
    return value


def _decode_tool_argument_string(value: str, expected_type: str) -> object:
    if expected_type not in {"array", "object", "integer", "number", "boolean", "null"}:
        return value
    try:
        decoded = json.loads(value)
        # Check nested values too: Python accepts NaN/Infinity and overflow
        # during loads, but these must not become newly emitted JSON numbers.
        json.dumps(decoded, allow_nan=False)
    except (ValueError, TypeError):
        return value
    return decoded


def _tool_argument_matches_type(value: object, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


def _merge_streaming_tool_call_fragments(
    calls: dict[int, dict], fragments: list[dict]
) -> list[dict]:
    """Buffer arguments, returning newly established call identity once."""
    identities = []
    for fragment in fragments:
        index = int(fragment.get("index", 0))
        call = calls.setdefault(
            index,
            {
                "index": index,
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        identity: dict[str, object] = {"index": index}
        if fragment.get("id") and not call["id"]:
            call["id"] = fragment["id"]
            identity["id"] = call["id"]
            identity["type"] = fragment.get("type") or "function"
        if fragment.get("type"):
            call["type"] = fragment["type"]
        function = fragment.get("function") or {}
        if function.get("name") and not call["function"]["name"]:
            call["function"]["name"] = function["name"]
            identity["function"] = {"name": function["name"]}
        call["function"]["arguments"] += function.get("arguments") or ""
        if len(identity) > 1:
            identities.append(identity)
    return identities


def _finalize_streaming_tool_calls(
    calls: dict[int, dict], tools: list[dict] | None
) -> list[dict]:
    """Emit complete arguments only; call identities have already streamed."""
    finalized = []
    for index in sorted(calls):
        call = calls[index]
        function = call["function"]
        arguments = _coerce_tool_arguments(
            function["arguments"], function["name"], tools
        )
        finalized.append({"index": index, "function": {"arguments": arguments}})
    return finalized


def _validate_model_name(request_model: str) -> None:
    """Validate that the request model name matches the served model."""
    if _model_manager is not None:
        if not _model_manager.has_model(request_model):
            available = ", ".join(f"`{name}`" for name in _list_available_model_names())
            raise HTTPException(
                status_code=404,
                detail=(
                    f"The model `{request_model}` does not exist. "
                    f"Available models: {available}"
                ),
            )
        return

    if _model_name and request_model != _model_name:
        raise HTTPException(
            status_code=404,
            detail=f"The model `{request_model}` does not exist. "
            f"Available model: `{_model_name}`",
        )


# Muse Glimmer's ATEM protocol routes each assistant turn by an unprefixed
# recipient name: "self" is the reasoning channel, "user" is the final-answer
# channel, and any other value addresses a tool. A tool named "self" or
# "user" would authorize a channel open a constrained decoder can't tell
# apart from those two reserved channels; reject the name at request time
# instead of relying on the parser to guess correctly afterwards (matching
# upstream vLLM's muse_glimmer tool-name validation).
_MUSE_GLIMMER_RESERVED_TOOL_NAMES = frozenset({"self", "user"})


def _tool_names_from_request_tools(tools) -> list[str]:
    """Extract tool names from OpenAI-, Responses-, or Anthropic-shaped tools."""
    names = []
    for tool in tools or []:
        if isinstance(tool, dict):
            if tool.get("type", "function") != "function":
                continue
            function = tool.get("function")
            name = tool.get("name")
            if "name" not in tool and isinstance(function, dict):
                name = function.get("name")
        else:
            if getattr(tool, "type", "function") != "function":
                continue
            name = getattr(tool, "name", None)
            if name is None:
                function = getattr(tool, "function", None)
                if isinstance(function, dict):
                    name = function.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _validate_muse_glimmer_tool_names(tools) -> None:
    """Reject tool names that collide with Muse Glimmer's reserved recipients."""
    if _tool_call_parser != "muse_glimmer":
        return
    collisions = sorted(
        set(_tool_names_from_request_tools(tools)) & _MUSE_GLIMMER_RESERVED_TOOL_NAMES
    )
    if collisions:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Tool name(s) {collisions} are reserved by the muse_glimmer "
                "ATEM protocol ('self' is the reasoning channel, 'user' is "
                "the answer channel) and cannot be used as tool names."
            ),
        )


def _get_or_init_tool_parser(engine: BaseEngine | None = None):
    """Return the cached tool parser, initializing it from the given engine."""
    global _tool_parser_instance

    if _tool_parser_instance is None:
        assert _tool_call_parser is not None
        parser_cls = ToolParserManager.get_tool_parser(_tool_call_parser)
        tokenizer = _get_engine_tokenizer(engine if engine is not None else _engine)
        _tool_parser_instance = parser_cls(tokenizer)
        logger.info(f"Initialized tool call parser: {_tool_call_parser}")

    return _tool_parser_instance


def _parse_tool_calls_with_parser(
    output_text: str,
    request: ChatCompletionRequest | None = None,
    engine: BaseEngine | None = None,
) -> tuple[str, list | None]:
    """
    Parse tool calls from model output using the configured parser.

    If --enable-auto-tool-choice is set with --tool-call-parser, uses the
    selected parser. Otherwise falls back to the generic parse_tool_calls.

    Args:
        output_text: The model output text
        request: The original request (for context)
        engine: The request-local engine to use for parser initialization

    Returns:
        Tuple of (cleaned_text, tool_calls)
    """
    global _tool_parser_instance

    request_dict = request.model_dump() if request else None

    # Tool parsing is valid only when the request declares available tools.
    if request is not None and not getattr(request, "tools", None):
        return output_text, None

    # tool_choice="none" means never return tool calls, so skip all parsing.
    if request is not None:
        tool_choice = getattr(request, "tool_choice", None)
        if tool_choice is None and request_dict:
            tool_choice = request_dict.get("tool_choice")
        if tool_choice == "none":
            return output_text, None

    # If auto tool choice is not enabled, use the generic parser
    if not _enable_auto_tool_choice or not _tool_call_parser:
        return parse_tool_calls(output_text, request_dict)

    # Initialize parser if needed
    if _tool_parser_instance is None:
        try:
            _get_or_init_tool_parser(engine)
        except Exception as e:
            logger.warning(
                "Failed to initialize tool parser '%s': %s",
                _tool_call_parser,
                _sanitize_log_text(e, limit=500),
            )
            logger.warning("Falling back to generic parser")
            return parse_tool_calls(output_text, request_dict)

    # Use the configured parser
    try:
        # Reset parser state between requests
        assert _tool_parser_instance is not None
        _tool_parser_instance.reset()
        result = _tool_parser_instance.extract_tool_calls(output_text, request_dict)
        if result.tools_called:
            tools = request_dict.get("tools") if request_dict else None
            tool_calls = [
                ToolCall(
                    id=tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                    type="function",
                    function=FunctionCall(
                        name=tc["name"],
                        arguments=_coerce_tool_arguments(
                            tc["arguments"], tc["name"], tools
                        ),
                    ),
                )
                for tc in result.tool_calls
            ]
            return result.content or "", tool_calls

        if isinstance(_tool_parser_instance, MuseGlimmerToolParser) and (
            atem_user_reply_start(drop_atem_reasoning_channel(output_text)) is not None
        ):
            return result.content or "", None

        # Specific parser didn't find any tool calls. Try the generic parser
        # which handles additional formats (e.g. Nemotron XML).
        fallback_text, fallback_calls = parse_tool_calls(output_text, request_dict)
        if fallback_calls:
            return fallback_text, fallback_calls

        # Neither parser found tool calls. Prefer the specific parser's cleaned
        # content (which may have stripped truncated tool-call markup left by
        # max_tokens cut-offs) over the raw model output. Falling back to the
        # raw text here leaks partial <tool_call>/<function= markup into the
        # response `content` when generation was cut mid-tool-call.
        if result.content is not None:
            return result.content, None
        return fallback_text, None
    except Exception as e:
        logger.warning("Tool parser error: %s", _sanitize_log_text(e, limit=500))
        return parse_tool_calls(output_text, request_dict)


def _apply_response_format_or_raise(
    text: str,
    response_format: ResponseFormat | dict[str, Any] | None,
    *,
    ensure_ascii: bool = False,
) -> str:
    """Return validated JSON content or fail before returning a success response."""
    try:
        text = apply_response_format_or_error(
            text, response_format, ensure_ascii=ensure_ascii
        )
    except InvalidResponseFormatOutput as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_response_format_output",
                "message": exc.message,
            },
        ) from exc
    return _strip_backslash_before_unicode(text)


def _response_format_type(response_format: object | None) -> str | None:
    if response_format is None:
        return None
    if isinstance(response_format, dict):
        return response_format.get("type")
    return getattr(response_format, "type", None)


def _promote_streaming_response_format_delta(
    content: str | None,
    reasoning: str | None,
    request: ChatCompletionRequest,
) -> tuple[str | None, str | None]:
    """Keep response_format JSON on the streaming content channel.

    Some thinking parsers classify direct JSON output as reasoning when the
    model emits JSON without an explicit reasoning end marker.  For
    response_format requests, that JSON is the final assistant content.
    """
    if content or not reasoning:
        return content, reasoning
    if _response_format_type(getattr(request, "response_format", None)) in (
        "json_object",
        "json_schema",
    ):
        return reasoning, None
    return content, reasoning


def _new_response_item_id(prefix: str) -> str:
    """Generate stable OpenAI-style item ids."""
    return f"{prefix}_{uuid.uuid4().hex}"


def _response_content_to_text(content) -> str:
    """Normalize Responses API content items into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    text_parts = []
    for part in content:
        if isinstance(part, dict):
            part_type = part.get("type")
            text = part.get("text", "")
        else:
            part_type = getattr(part, "type", None)
            text = getattr(part, "text", "")
        if part_type in {"text", "input_text", "output_text"}:
            text_parts.append(text)
    return "\n".join(part for part in text_parts if part)


def _response_content_to_chat_content(content, role: str) -> str | list[dict]:
    """Convert Responses content to chat content, keeping user images in order.

    A part that cannot be used is an error, so the model never answers without it.
    """
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise HTTPException(
            status_code=400,
            detail="Responses content must be a string or a list of content parts",
        )

    parts: list[dict] = []
    has_image = False
    for part in content:
        part_type = part.get("type") if isinstance(part, dict) else None
        if part_type in {"text", "input_text", "output_text"}:
            if part.get("text"):
                parts.append({"type": "text", "text": part["text"]})
            continue
        if part_type != "input_image":
            raise HTTPException(
                status_code=400,
                detail=f"Responses content type {part_type!r} is not supported on this backend",
            )
        if role in {"system", "tool"}:
            raise HTTPException(
                status_code=400,
                detail=f"Responses input_image is not supported in {role} content",
            )
        url = part.get("image_url")
        if not url or not isinstance(url, str):
            raise HTTPException(
                status_code=400,
                detail="Responses input_image requires image_url, a URL or a data URL",
            )
        image_url = {"url": url}
        if part.get("detail"):
            image_url["detail"] = part["detail"]
        parts.append({"type": "image_url", "image_url": image_url})
        has_image = True
    return parts if has_image else _response_content_to_text(content)


def _responses_tool_choice_to_chat(
    tool_choice: str | dict | None, tools: list[dict] | None
) -> str | dict | None:
    """Convert a named function to the chat form and check that it is declared."""
    if not isinstance(tool_choice, dict) or tool_choice.get("type") != "function":
        return tool_choice
    name = tool_choice.get("name") or _get_forced_tool_name(tool_choice)
    available = [_tool_name(tool) for tool in tools or []]
    if name not in available:
        raise HTTPException(
            status_code=400,
            detail=(
                f"tool_choice function '{name}' not found in tools. "
                f"Available: {available}"
            ),
        )
    return {"type": "function", "function": {"name": name}}


def _validate_responses_media(messages: list[Message]) -> None:
    """Reject images that the model cannot see or that the server must not fetch."""
    if has_media_content(messages) and not getattr(get_engine(), "is_mllm", False):
        raise HTTPException(
            status_code=400,
            detail="The loaded model does not support image input",
        )
    _validate_remote_media_urls(messages)


def _responses_tools_to_chat_tools(
    tools: list[ResponseFunctionTool | dict],
) -> tuple[list[dict] | None, list[str]]:
    """Convert supported Responses tools and report unsupported tool types."""
    if not tools:
        return None, []

    supported: list[dict] = []
    unsupported: list[str] = []

    for tool in tools:
        if isinstance(tool, ResponseFunctionTool):
            tool_type = tool.type
            tool_name = tool.name
            tool_description = tool.description or ""
            tool_parameters = tool.parameters
        elif isinstance(tool, dict):
            tool_type = tool.get("type", "unknown")
            tool_name = tool.get("name", "")
            tool_description = tool.get("description", "")
            tool_parameters = tool.get("parameters", {})
        else:
            unsupported.append(type(tool).__name__)
            continue

        if tool_type == "function":
            supported.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "description": tool_description,
                        "parameters": tool_parameters
                        or {"type": "object", "properties": {}},
                    },
                }
            )
        else:
            unsupported.append(tool_type)

    return supported or None, unsupported


def _responses_input_to_chat_messages(request: ResponsesRequest) -> list[dict]:
    """Convert Responses API input items into chat-completions-style messages."""
    messages: list[dict] = []

    if request.previous_response_id:
        previous = _responses_store.get(request.previous_response_id)
        if previous is None:
            raise HTTPException(
                status_code=404,
                detail=f"Previous response `{request.previous_response_id}` not found",
            )
        messages.extend(copy.deepcopy(previous["messages"]))

    if request.instructions:
        messages.append({"role": "system", "content": request.instructions})

    if isinstance(request.input, str):
        messages.append({"role": "user", "content": request.input})
        return messages

    for item in request.input:
        if isinstance(item, dict):
            # The type is optional for messages.
            item_type = item.get("type") or ("message" if "role" in item else "")
            if item_type == "message":
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                messages.append(
                    {
                        "role": role,
                        "content": _response_content_to_chat_content(
                            item.get("content"), role
                        ),
                    }
                )
            elif item_type == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": item.get(
                                    "call_id", _new_response_item_id("call")
                                ),
                                "type": "function",
                                "function": {
                                    "name": item.get("name", ""),
                                    "arguments": item.get("arguments", ""),
                                },
                            }
                        ],
                    }
                )
            elif item_type == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": _response_content_to_chat_content(
                            item.get("output", ""), "tool"
                        ),
                    }
                )
            elif item_type == "reasoning":
                parts = item.get("content", [])
                reasoning_text = "\n".join(
                    p.get("text", "") for p in parts if isinstance(p, dict)
                )
                if reasoning_text:
                    messages.append({"role": "assistant", "content": reasoning_text})
            else:
                logger.info(
                    "Skipping unsupported Responses input item type %r", item_type
                )
            continue

        if isinstance(item, ResponseMessageItem):
            role = item.role
            if role == "developer":
                role = "system"
            messages.append(
                {
                    "role": role,
                    "content": _response_content_to_text(item.content),
                }
            )
        elif isinstance(item, ResponseFunctionCallItem):
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": item.call_id,
                            "type": "function",
                            "function": {
                                "name": item.name,
                                "arguments": item.arguments,
                            },
                        }
                    ],
                }
            )
        elif isinstance(item, ResponseFunctionCallOutputItem):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.call_id,
                    "content": item.output,
                }
            )
        elif isinstance(item, ResponseReasoningItem):
            reasoning_text = "\n".join(part.text for part in (item.content or []))
            if reasoning_text:
                messages.append({"role": "assistant", "content": reasoning_text})
        else:
            logger.info(
                "Skipping unsupported Responses input item type %r",
                getattr(item, "type", type(item).__name__),
            )

    return messages


def _responses_request_to_new_persisted_messages(
    request: ResponsesRequest,
) -> list[dict]:
    """Persist only the current request's replayable input items."""
    request_without_history = request.model_copy(
        update={"previous_response_id": None, "instructions": None},
        deep=True,
    )
    return _responses_input_to_chat_messages(request_without_history)


def _responses_request_to_persisted_messages(request: ResponsesRequest) -> list[dict]:
    """Persist replayable history for chained previous_response_id requests.

    Responses `instructions` are intentionally not replayed across
    `previous_response_id`, but replayable message items are.
    """
    messages: list[dict] = []
    if request.previous_response_id:
        previous = _responses_store.get(request.previous_response_id)
        if previous is None:
            raise HTTPException(
                status_code=404,
                detail=f"Previous response `{request.previous_response_id}` not found",
            )
        messages.extend(copy.deepcopy(previous["messages"]))
    messages.extend(_responses_request_to_new_persisted_messages(request))
    return messages


def _responses_request_to_chat_request(
    request: ResponsesRequest,
) -> ChatCompletionRequest:
    """Build a ChatCompletionRequest from a ResponsesRequest."""
    if request.text.format.type == "json_object":
        raise HTTPException(
            status_code=400,
            detail="Responses text.format.type='json_object' is not supported on this backend",
        )
    if request.reasoning is not None:
        logger.debug("Ignoring reasoning configuration (not supported on this backend)")

    tools, unsupported_tools = _responses_tools_to_chat_tools(request.tools)
    messages = _responses_input_to_chat_messages(request)
    if unsupported_tools:
        tool_list = ", ".join(sorted(set(unsupported_tools)))
        messages.insert(
            0,
            {
                "role": "system",
                "content": (
                    "The following requested tool types are not available on this "
                    f"backend: {tool_list}. Do not call them."
                ),
            },
        )

    system_messages = [msg for msg in messages if msg.get("role") == "system"]
    non_system_messages = [msg for msg in messages if msg.get("role") != "system"]
    merged_system_content = "\n\n".join(
        str(msg.get("content", "")).strip()
        for msg in system_messages
        if str(msg.get("content", "")).strip()
    )
    messages = (
        [{"role": "system", "content": merged_system_content}]
        if merged_system_content
        else []
    ) + non_system_messages

    return ChatCompletionRequest.model_validate(
        {
            "model": request.model,
            "messages": [Message(**msg) for msg in messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_output_tokens,
            "stream": False,
            "tools": tools,
            "tool_choice": _responses_tool_choice_to_chat(request.tool_choice, tools),
            "chat_template_kwargs": request.chat_template_kwargs,
        }
    )


def _build_responses_output_items(
    text: str | None,
    reasoning: str | None,
    tool_calls: list[ToolCall] | None,
) -> list[ResponseMessageItem | ResponseReasoningItem | ResponseFunctionCallItem]:
    """Convert parsed assistant output into Responses API output items."""
    output_items: list[
        ResponseMessageItem | ResponseReasoningItem | ResponseFunctionCallItem
    ] = []

    if reasoning:
        output_items.append(
            ResponseReasoningItem(
                id=_new_response_item_id("rs"),
                content=[ResponseReasoningTextPart(text=reasoning)],
            )
        )

    if text:
        output_items.append(
            ResponseMessageItem(
                id=_new_response_item_id("msg"),
                role="assistant",
                content=[ResponseTextContentPart(type="output_text", text=text)],
            )
        )

    for tool_call in tool_calls or []:
        output_items.append(
            ResponseFunctionCallItem(
                id=_new_response_item_id("fc"),
                call_id=tool_call.id,
                name=tool_call.function.name,
                arguments=tool_call.function.arguments,
            )
        )

    return output_items


def _response_output_items_to_chat_messages(output_items: list) -> list[dict]:
    """Persist assistant output in chat-completions form for previous_response_id."""
    assistant_text_parts: list[str] = []
    assistant_tool_calls: list[dict] = []

    for item in output_items:
        if isinstance(item, ResponseMessageItem):
            assistant_text_parts.append(_response_content_to_text(item.content))
        elif isinstance(item, ResponseFunctionCallItem):
            assistant_tool_calls.append(
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": item.arguments,
                    },
                }
            )

    if not assistant_text_parts and not assistant_tool_calls:
        return []

    return [
        {
            "role": "assistant",
            "content": "".join(assistant_text_parts),
            "tool_calls": assistant_tool_calls or None,
        }
    ]


def _build_response_object(
    request: ResponsesRequest,
    output_items: list[
        ResponseMessageItem | ResponseReasoningItem | ResponseFunctionCallItem
    ],
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str | None,
    response_id: str | None = None,
) -> ResponseObject:
    """Build a full Responses API object."""
    response = ResponseObject(
        id=response_id or _new_response_item_id("resp"),
        model=_model_name or request.model,
        instructions=request.instructions,
        max_output_tokens=request.max_output_tokens,
        metadata=request.metadata,
        output=output_items,
        parallel_tool_calls=request.parallel_tool_calls,
        previous_response_id=request.previous_response_id,
        text=request.text,
        tool_choice=request.tool_choice,
        tools=request.tools,
        top_p=_resolve_top_p(request.top_p),
        temperature=_resolve_temperature(request.temperature),
        truncation=request.truncation,
        user=request.user,
        store=request.store,
        usage=ResponsesUsage(
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    if finish_reason == "length":
        response.status = "incomplete"
        response.incomplete_details = ResponseIncompleteDetails(
            reason="max_output_tokens"
        )
    return response


def _store_response(response: ResponseObject, messages: list[dict]) -> None:
    """Keep a response for ``previous_response_id``, evicting the oldest first."""
    size = len(json.dumps(messages)) + len(response.model_dump_json())
    if size > _RESPONSES_STORE_MAX_BYTES:
        logger.warning("Response %s is too large to store: %d bytes", response.id, size)
        return
    _responses_store[response.id] = {
        "messages": copy.deepcopy(messages),
        "response": response.model_copy(deep=True),
        "size": size,
    }
    while (
        len(_responses_store) > _RESPONSES_STORE_MAX_SIZE
        or sum(entry["size"] for entry in _responses_store.values())
        > _RESPONSES_STORE_MAX_BYTES
    ):
        _responses_store.popitem(last=False)


def _prepare_responses_request(
    request: ResponsesRequest,
    *,
    validate_remote_media: bool = True,
) -> tuple[BaseEngine, ChatCompletionRequest, list[dict], ChatGenerationKwargs]:
    """Prepare a Responses request for execution on the chat engine."""
    _validate_model_name(request.model)
    _validate_muse_glimmer_tool_names(request.tools)
    engine = get_engine()
    chat_request = _responses_request_to_chat_request(request)

    if chat_request.messages:
        logger.info(
            f"[REQUEST] POST /v1/responses stream={request.stream} "
            f"model={request.model!r} items="
            f"{len(request.input) if isinstance(request.input, list) else 1} "
            f"tools={len(request.tools)}"
        )

    if validate_remote_media:
        _validate_responses_media(chat_request.messages)

    if has_media_content(chat_request.messages):
        messages, images, videos, _, _ = _prepare_chat_messages(
            engine, chat_request.messages, validate_remote_media=False
        )
    else:
        messages, images, videos, _ = extract_multimodal_content(
            chat_request.messages,
            preserve_native_format=engine.preserve_native_tool_format,
        )
        messages = canonicalize_system_messages(messages)

    chat_kwargs: ChatGenerationKwargs = {
        "max_tokens": chat_request.max_tokens or _default_max_tokens,
        "temperature": _resolve_temperature(chat_request.temperature),
        "top_p": _resolve_top_p(chat_request.top_p),
    }
    resolved_chat_template_kwargs = _resolve_chat_template_kwargs(
        chat_request.chat_template_kwargs
    )
    if resolved_chat_template_kwargs:
        chat_kwargs["chat_template_kwargs"] = resolved_chat_template_kwargs
    if chat_request.tools and chat_request.tool_choice != "none":
        template_tools, messages = _apply_forced_tool_choice(
            chat_request.tool_choice,
            convert_tools_for_template(chat_request.tools),
            messages,
            chat_kwargs,
        )
        chat_kwargs["tools"] = template_tools
    if images:
        chat_kwargs["images"] = images
    if videos:
        chat_kwargs["videos"] = videos

    return engine, chat_request, messages, chat_kwargs


def _prepare_streaming_responses_request(
    request: ResponsesRequest,
) -> tuple[BaseEngine, ChatCompletionRequest, list[dict], ChatGenerationKwargs]:
    """Prepare a streaming Responses request after eager URL validation."""
    return _prepare_responses_request(request, validate_remote_media=False)


async def _run_responses_request(
    request: ResponsesRequest,
    raw_request: Request,
) -> tuple[ResponseObject | None, list[dict]]:
    """Execute a Responses API request against the backend chat engine."""
    engine, chat_request, messages, chat_kwargs = _prepare_responses_request(request)
    # Read now: the previous response can be evicted during generation.
    persisted_messages = _responses_request_to_persisted_messages(request)

    timeout = _default_timeout
    output = await _wait_with_disconnect(
        engine.chat(messages=messages, **chat_kwargs),
        raw_request,
        timeout=timeout,
    )
    if output is None:
        return None, []
    _raise_if_generation_error(output)

    cleaned_text: str | None
    cleaned_text, tool_calls = _parse_tool_calls_with_parser(output.text, chat_request)
    reasoning_text = None
    if _reasoning_parser:
        reasoning_text, remaining_text = _reasoning_parser.extract_reasoning(
            output.text
        )
        suppress_orphan = _thinking_disabled(
            chat_request, chat_kwargs
        ) and _has_gemma4_bare_channel_end(output.text)
        if not tool_calls:
            cleaned_text = remaining_text
        elif (
            suppress_orphan
            and reasoning_text
            and not _has_gemma4_bare_channel_end(cleaned_text)
        ):
            # The tool parser kept only the prefix before the closing marker.
            cleaned_text = ""
        else:
            # Tool parser already stripped tool markup from cleaned_text,
            # but reasoning markers (e.g. <|channel>thought...<channel|>)
            # remain. Run reasoning parser on cleaned_text to strip them.
            _, cleaned_text = _reasoning_parser.extract_reasoning(cleaned_text or "")
        if suppress_orphan or (
            _thinking_disabled(chat_request, chat_kwargs)
            and _explicit_reasoning_markers_present(output.text)
        ):
            reasoning_text = None

    output_items = _build_responses_output_items(
        clean_output_text(cleaned_text) if cleaned_text else None,
        reasoning_text,
        tool_calls,
    )
    response_object = _build_response_object(
        request=request,
        output_items=output_items,
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        finish_reason=output.finish_reason,
    )

    persisted_messages.extend(_response_output_items_to_chat_messages(output_items))
    if request.store:
        _store_response(response_object, persisted_messages)

    return response_object, persisted_messages


async def _ensure_responses_terminal(request: ResponsesRequest) -> AsyncIterator[str]:
    """Stream a response, and end it with ``response.failed`` if it fails.

    The HTTP status is already 200 by then, so the event is the only way to tell
    the client. ``_stream_responses_request`` numbers one event per chunk.
    """
    response_id = _new_response_item_id("resp")
    sequence = 1
    error = None
    async with aclosing(_stream_responses_request(request, response_id)) as events:
        try:
            async for event in events:
                sequence += 1
                yield event
        except Exception as exc:
            logger.error("Responses stream failed: %s", _sanitize_log_text(exc))
            error = _stream_error_payload(exc)
    if error is None:
        return

    response = _build_response_object(
        request=request,
        output_items=[],
        prompt_tokens=0,
        completion_tokens=0,
        finish_reason=None,
        response_id=response_id,
    )
    response.status = "failed"
    response.usage = None
    response.error = ResponseError(
        code="server_error" if error["code"] >= 500 else "invalid_prompt",
        message=error["message"],
    )
    yield _responses_sse_event(
        "response.failed",
        ResponseFailedEvent(sequence_number=sequence, response=response),
    )


async def _stream_responses_request(
    request: ResponsesRequest, response_id: str | None = None
) -> AsyncGenerator[str, None]:
    """Execute a Responses API request and stream SSE events incrementally."""
    engine, chat_request, messages, chat_kwargs = _prepare_streaming_responses_request(
        request
    )
    tool_request_context = chat_request.model_dump()
    # Read now: the previous response can be evicted during generation.
    persisted_messages = _responses_request_to_persisted_messages(request)

    response_id = response_id or _new_response_item_id("resp")
    sequence = 1
    base_response = _build_response_object(
        request=request,
        output_items=[],
        prompt_tokens=0,
        completion_tokens=0,
        finish_reason=None,
        response_id=response_id,
    )
    base_response.status = "in_progress"
    base_response.usage = None

    yield _responses_sse_event(
        "response.created",
        ResponseCreatedEvent(sequence_number=sequence, response=base_response),
    )
    sequence += 1
    yield _responses_sse_event(
        "response.in_progress",
        ResponseInProgressEvent(sequence_number=sequence, response=base_response),
    )
    sequence += 1

    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = None
    last_output = None
    raw_accumulated_text = ""
    accumulated_text = ""
    accumulated_reasoning = ""

    text_item_id: str | None = None
    text_output_index = 0
    reasoning_item_id: str | None = None
    reasoning_output_index = 0
    next_output_index = 0

    def _start_text_item() -> list[str]:
        nonlocal text_item_id, text_output_index, next_output_index, sequence
        events: list[str] = []
        if text_item_id is None:
            text_item_id = _new_response_item_id("msg")
            text_output_index = next_output_index
            next_output_index += 1
            events.append(
                _responses_sse_event(
                    "response.output_item.added",
                    ResponseOutputItemAddedEvent(
                        sequence_number=sequence,
                        output_index=text_output_index,
                        item=ResponseMessageItem(
                            id=text_item_id,
                            role="assistant",
                            status="in_progress",
                            content=[],
                        ),
                    ),
                )
            )
            sequence += 1
            events.append(
                _responses_sse_event(
                    "response.content_part.added",
                    ResponseContentPartAddedEvent(
                        sequence_number=sequence,
                        item_id=text_item_id,
                        output_index=text_output_index,
                        content_index=0,
                        part=ResponseTextContentPart(type="output_text", text=""),
                    ),
                )
            )
            sequence += 1
        return events

    def _start_reasoning_item() -> list[str]:
        nonlocal reasoning_item_id, reasoning_output_index, next_output_index, sequence
        events: list[str] = []
        if reasoning_item_id is None:
            reasoning_item_id = _new_response_item_id("rs")
            reasoning_output_index = next_output_index
            next_output_index += 1
            events.append(
                _responses_sse_event(
                    "response.output_item.added",
                    ResponseOutputItemAddedEvent(
                        sequence_number=sequence,
                        output_index=reasoning_output_index,
                        item=ResponseReasoningItem(
                            id=reasoning_item_id,
                            status="in_progress",
                            content=[],
                        ),
                    ),
                )
            )
            sequence += 1
            events.append(
                _responses_sse_event(
                    "response.content_part.added",
                    ResponseContentPartAddedEvent(
                        sequence_number=sequence,
                        item_id=reasoning_item_id,
                        output_index=reasoning_output_index,
                        content_index=0,
                        part=ResponseReasoningTextPart(text=""),
                    ),
                )
            )
            sequence += 1
        return events

    reasoning_parser = _prepare_streaming_reasoning_parser(
        engine,
        request,
        chat_kwargs,
        allow_disabled_thinking=True,
    )

    # Streaming counterpart of the explicit-marker guard in
    # _extract_reasoning_and_tool_calls: with thinking disabled the parser
    # stays off until the model emits an explicit reasoning marker; from
    # that point deltas are parsed so raw markers don't leak into the text
    # output. Parsed reasoning is suppressed — the request disabled
    # thinking, so only cleaned content is emitted.
    thinking_off = _thinking_disabled(request, chat_kwargs)
    disabled_reasoning_latched = False

    tool_parser = _get_streaming_tool_parser(chat_request, engine)
    tool_accumulated_text = ""
    tool_markup_possible = _requires_eager_tool_streaming(tool_parser)
    tool_calls_detected = False
    drop_post_call_text = _parser_drops_text_after_tool_call(tool_parser)

    def _tool_result_content(result: dict | None) -> str:
        """Keep incremental text consistent across both Responses branches."""
        nonlocal tool_calls_detected
        if result is None:
            return ""
        if drop_post_call_text and tool_calls_detected:
            return ""
        content = result.get("content") or ""
        if result.get("tool_calls"):
            tool_calls_detected = True
            if drop_post_call_text:
                content = _assistant_text_before_tool_call(
                    tool_parser, tool_accumulated_text, content
                )
        return content

    async for output in engine.stream_chat(messages=messages, **chat_kwargs):
        _raise_if_generation_error(output)
        last_output = output
        finish_reason = output.finish_reason
        if hasattr(output, "prompt_tokens") and output.prompt_tokens:
            prompt_tokens = output.prompt_tokens
        if hasattr(output, "completion_tokens") and output.completion_tokens:
            completion_tokens = output.completion_tokens

        delta_text = output.new_text or ""
        output_finished = bool(getattr(output, "finished", False))
        use_reasoning = reasoning_parser and not _thinking_disabled(
            request, chat_kwargs
        )
        if not delta_text and not (
            ((use_reasoning or disabled_reasoning_latched) and output_finished)
            or (tool_parser and tool_markup_possible and output_finished)
        ):
            continue

        previous_text = raw_accumulated_text
        raw_accumulated_text += delta_text

        # Thinking is off, but the model emitted explicit reasoning markers
        # anyway. Parse them rather than letting them detokenize into visible
        # content. Latched: once markers appear, the rest of the stream is
        # parsed too, so a marker split across chunks cannot re-open the gate
        # halfway through.
        if (
            reasoning_parser
            and thinking_off
            and not disabled_reasoning_latched
            and _explicit_reasoning_markers_present(
                raw_accumulated_text, reasoning_parser
            )
        ):
            disabled_reasoning_latched = True

        if use_reasoning or disabled_reasoning_latched:
            delta_msg = _extract_streaming_reasoning_delta(
                reasoning_parser,
                previous_text,
                raw_accumulated_text,
                delta_text,
                finished=output_finished,
                tool_parser=tool_parser,
            )
            if delta_msg is None:
                if output_finished and tool_parser and tool_markup_possible:
                    delta_msg = DeltaMessage()
                else:
                    continue

            if delta_msg.reasoning and not thinking_off:
                for event in _start_reasoning_item():
                    yield event
                assert reasoning_item_id is not None
                accumulated_reasoning += delta_msg.reasoning
                yield _responses_sse_event(
                    "response.reasoning_text.delta",
                    ResponseReasoningTextDeltaEvent(
                        sequence_number=sequence,
                        item_id=reasoning_item_id,
                        output_index=reasoning_output_index,
                        content_index=0,
                        delta=delta_msg.reasoning,
                    ),
                )
                sequence += 1

            content = delta_msg.content or ""
            if tool_parser and (content or (output_finished and tool_markup_possible)):
                tool_accumulated_text, tool_result = _extract_streaming_tool_delta(
                    tool_parser,
                    tool_accumulated_text,
                    content,
                    tool_request_context,
                )
                if output_finished and (
                    tool_result is None or _requires_eager_tool_streaming(tool_parser)
                ):
                    tool_result = _finalize_streaming_tool_result(
                        tool_parser, tool_accumulated_text, tool_result
                    )
                content = _tool_result_content(tool_result)

            if thinking_off:
                content = SPECIAL_TOKENS_PATTERN.sub("", content)
            if content:
                for event in _start_text_item():
                    yield event
                assert text_item_id is not None
                accumulated_text += content
                yield _responses_sse_event(
                    "response.output_text.delta",
                    ResponseOutputTextDeltaEvent(
                        sequence_number=sequence,
                        item_id=text_item_id,
                        output_index=text_output_index,
                        content_index=0,
                        delta=content,
                    ),
                )
                sequence += 1
            continue

        content = SPECIAL_TOKENS_PATTERN.sub("", delta_text)
        if tool_parser and (delta_text or (output.finished and tool_markup_possible)):
            # Fast path: skip parsing until a tool-markup marker appears.
            # Use _streaming_tool_markup_possible to catch all supported
            # shapes (<tool_call>, <function=, [Calling tool:, [TOOL_CALLS],
            # bare bracket [func({...})], etc.) — the old `"<" not in` check
            # missed bracket formats and let Qwen3.6-style tool calls leak.
            if (
                not tool_markup_possible
                and not _streaming_tool_markup_possible_after_delta(
                    tool_accumulated_text, delta_text, tool_parser
                )
            ):
                tool_accumulated_text += delta_text
            else:
                if not tool_markup_possible:
                    tool_markup_possible = True
                tool_accumulated_text, tool_result = _extract_streaming_tool_delta(
                    tool_parser,
                    tool_accumulated_text,
                    delta_text,
                    tool_request_context,
                )
                if output.finished and (
                    tool_result is None or _requires_eager_tool_streaming(tool_parser)
                ):
                    tool_result = _finalize_streaming_tool_result(
                        tool_parser, tool_accumulated_text, tool_result
                    )
                content = _tool_result_content(tool_result)

        if not content:
            continue

        for event in _start_text_item():
            yield event
        assert text_item_id is not None
        accumulated_text += content
        yield _responses_sse_event(
            "response.output_text.delta",
            ResponseOutputTextDeltaEvent(
                sequence_number=sequence,
                item_id=text_item_id,
                output_index=text_output_index,
                content_index=0,
                delta=content,
            ),
        )
        sequence += 1

    cleaned_text, tool_calls = _parse_tool_calls_with_parser(
        raw_accumulated_text, chat_request
    )
    final_text = accumulated_text
    if cleaned_text and not final_text and not tool_calls:
        if reasoning_parser and (not thinking_off or disabled_reasoning_latched):
            # Nothing was streamed as text. Split the full output the way a
            # non-streaming response does, so reasoning cut short by the token
            # limit is not returned as the reply.
            _, visible = reasoning_parser.extract_reasoning(raw_accumulated_text)
            visible = visible or ""
            start_token = getattr(reasoning_parser, "start_token", None)
            if visible.strip() == raw_accumulated_text.strip() and (
                (start_token and visible.lstrip().startswith(start_token))
                or (not thinking_off and _detect_implicit_thinking(engine, chat_kwargs))
            ):
                # The block opened here or in the prompt, and never closed.
                visible = ""
            if "<|channel|>" in raw_accumulated_text:
                # Harmony calls have their own channel, read above. The final
                # channel is a reply, even when it shows a call.
                cleaned_text, tool_calls = visible, None
            else:
                cleaned_text, tool_calls = _parse_tool_calls_with_parser(
                    visible, chat_request
                )
            declared = {tool.function.get("name") for tool in chat_request.tools or ()}
            bare_json = visible.lstrip().startswith(("[", "{"))
            if any(call.function.name not in declared for call in tool_calls or ()) or (
                bare_json and not _JSON_CALL_ARGUMENTS_RE.search(visible)
            ):
                # The reply only looks like a call, so return it as text.
                cleaned_text, tool_calls = visible, None
        if cleaned_text:
            final_text = clean_output_text(cleaned_text)

    reasoning_item = None
    if reasoning_item_id is not None:
        reasoning_item = ResponseReasoningItem(
            id=reasoning_item_id,
            status="completed",
            content=[ResponseReasoningTextPart(text=accumulated_reasoning)],
        )
        yield _responses_sse_event(
            "response.reasoning_text.done",
            ResponseReasoningTextDoneEvent(
                sequence_number=sequence,
                item_id=reasoning_item_id,
                output_index=reasoning_output_index,
                content_index=0,
                text=accumulated_reasoning,
            ),
        )
        sequence += 1
        yield _responses_sse_event(
            "response.content_part.done",
            ResponseContentPartDoneEvent(
                sequence_number=sequence,
                item_id=reasoning_item_id,
                output_index=reasoning_output_index,
                content_index=0,
                part=reasoning_item.content[0],
            ),
        )
        sequence += 1
        yield _responses_sse_event(
            "response.output_item.done",
            ResponseOutputItemDoneEvent(
                sequence_number=sequence,
                output_index=reasoning_output_index,
                item=reasoning_item,
            ),
        )
        sequence += 1

    text_item = None
    if text_item_id is not None or final_text:
        if text_item_id is None:
            for event in _start_text_item():
                yield event
        assert text_item_id is not None
        text_content_part = ResponseTextContentPart(type="output_text", text=final_text)
        text_item = ResponseMessageItem(
            id=text_item_id,
            role="assistant",
            status="completed",
            content=[text_content_part],
        )
        yield _responses_sse_event(
            "response.output_text.done",
            ResponseOutputTextDoneEvent(
                sequence_number=sequence,
                item_id=text_item_id,
                output_index=text_output_index,
                content_index=0,
                text=final_text,
            ),
        )
        sequence += 1
        yield _responses_sse_event(
            "response.content_part.done",
            ResponseContentPartDoneEvent(
                sequence_number=sequence,
                item_id=text_item_id,
                output_index=text_output_index,
                content_index=0,
                part=text_content_part,
            ),
        )
        sequence += 1
        yield _responses_sse_event(
            "response.output_item.done",
            ResponseOutputItemDoneEvent(
                sequence_number=sequence,
                output_index=text_output_index,
                item=text_item,
            ),
        )
        sequence += 1

    function_call_items: list[ResponseFunctionCallItem] = []
    for tool_call in tool_calls or []:
        output_index = next_output_index
        next_output_index += 1
        function_item_id = _new_response_item_id("fc")
        item = ResponseFunctionCallItem(
            id=function_item_id,
            call_id=tool_call.id,
            name=tool_call.function.name,
            arguments=tool_call.function.arguments,
        )
        function_call_items.append(item)
        yield _responses_sse_event(
            "response.output_item.added",
            ResponseOutputItemAddedEvent(
                sequence_number=sequence,
                output_index=output_index,
                item=item.model_copy(update={"status": "in_progress"}),
            ),
        )
        sequence += 1
        yield _responses_sse_event(
            "response.function_call_arguments.delta",
            ResponseFunctionCallArgumentsDeltaEvent(
                sequence_number=sequence,
                item_id=function_item_id,
                output_index=output_index,
                delta=item.arguments,
            ),
        )
        sequence += 1
        yield _responses_sse_event(
            "response.output_item.done",
            ResponseOutputItemDoneEvent(
                sequence_number=sequence,
                output_index=output_index,
                item=item,
            ),
        )
        sequence += 1

    output_items: list[
        ResponseMessageItem | ResponseReasoningItem | ResponseFunctionCallItem
    ] = []
    if reasoning_item is not None:
        output_items.append(reasoning_item)
    if text_item is not None:
        output_items.append(text_item)
    output_items.extend(function_call_items)

    response_object = _build_response_object(
        request=request,
        output_items=output_items,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        response_id=response_id,
    )

    if request.store and last_output is not None:
        persisted_messages.extend(_response_output_items_to_chat_messages(output_items))
        _store_response(response_object, persisted_messages)

    yield _responses_sse_event(
        "response.completed",
        ResponseCompletedEvent(sequence_number=sequence, response=response_object),
    )


def _responses_sse_event(event_type: str, payload: BaseModel | dict) -> str:
    """Encode a Responses API SSE event."""
    data = (
        payload.model_dump_json()
        if isinstance(payload, BaseModel)
        else json.dumps(payload)
    )
    return f"event: {event_type}\ndata: {data}\n\n"


def _explicit_reasoning_markers_present(text: str, parser=None) -> bool:
    """
    True when an explicit reasoning marker appears in ``text``.

    The allow_reasoning gate (PR #537) exists to keep implicit-thinking
    parsers from swallowing plain content into reasoning when thinking is
    disabled. But models can open an explicit reasoning block regardless of
    the template kwarg (Gemma 4 emits <|channel>thought even when thinking
    is disabled) — with explicit markers present the implicit-swallowing
    hazard cannot occur, while skipping the parser leaks the raw markers
    into content. Non-streaming checks the complete output; streaming paths
    use this as a latch on the accumulated raw text.

    Parsers whose framing also appears without a reasoning marker (a channel
    header, say) opt in with ``has_explicit_markers(text)``.
    """
    active_parser = parser if parser is not None else _reasoning_parser
    if not active_parser:
        return False
    has_markers = getattr(active_parser, "has_explicit_markers", None)
    if has_markers is not None and has_markers(text):
        return True
    # A parser may know model-specific shapes of a reasoning block written
    # without its opener (Gemma 4), which the check below cannot see.
    own_check = getattr(active_parser, "thinking_off_markers_present", None)
    if callable(own_check) and own_check(text):
        return True
    start = getattr(active_parser, "start_token", None)
    if start and start in text:
        return True
    end = getattr(active_parser, "end_token", None)
    # Think-tag parsers accept a closing tag without an opening tag when the
    # prompt seeded reasoning. <channel|> can also be ordinary text, so it
    # does not activate a parser here; Gemma 4 decides through
    # thinking_off_markers_present() above.
    return bool(end and end != "<channel|>" and end in text)


def _has_gemma4_bare_channel_end(text: str) -> bool:
    return (
        isinstance(_reasoning_parser, Gemma4ReasoningParser)
        and _reasoning_parser.start_token not in text
        and _reasoning_parser.end_token in text
    )


_HARMONY_ANALYSIS_BLOCK_RE = re.compile(
    r"<\|channel\|>analysis[^<]*(?:<\|constrain\|>[^<]*)?<\|message\|>.*?"
    r"(?=<\|channel\|>|<\|end\|>|\Z)",
    re.DOTALL,
)


_JSON_CALL_ARGUMENTS_RE = re.compile(r'"(?:arguments|parameters)"\s*:')


def _strip_harmony_analysis_blocks(text: str) -> str:
    """Remove harmony analysis-channel blocks (and their content) so reasoning
    text is never handed to the tool parser, while commentary/final text is
    preserved."""
    return _HARMONY_ANALYSIS_BLOCK_RE.sub("", text)


def _extract_reasoning_and_tool_calls(
    output_text: str,
    request: ChatCompletionRequest | None = None,
    *,
    allow_reasoning: bool = True,
    engine: BaseEngine | None = None,
) -> tuple[str | None, str | None, list[ToolCall] | None]:
    """
    Extract reasoning first, then parse tool calls from the cleaned content.

    Non-streaming responses can contain both a reasoning block and structured
    tool calls in the same final output. If tool parsing runs first and the
    response contains tools, the caller can no longer reliably recover the
    reasoning segment because the usual response path skips reasoning parsing
    once tool_calls is truthy.
    """
    only_reasoning = False
    reasoning_text = None
    text_for_tool_parse = output_text
    recovered_call = ""

    suppress_reasoning = not allow_reasoning
    if _reasoning_parser and suppress_reasoning:
        # Thinking is disabled, but the model opened an explicit reasoning
        # block anyway — parse iff markers are present (see
        # _explicit_reasoning_markers_present).
        allow_reasoning = _explicit_reasoning_markers_present(output_text)

    if _reasoning_parser and allow_reasoning:
        reasoning_text, cleaned_reasoning_text = _reasoning_parser.extract_reasoning(
            output_text
        )
        if cleaned_reasoning_text is not None:
            text_for_tool_parse = cleaned_reasoning_text
            # A late closing marker can put a tool call inside the orphan
            # thought. Recover it without exposing the rest of the thought.
            if (
                request is not None
                and getattr(request, "tools", None)
                and GEMMA4_TOOL_CALL_START not in cleaned_reasoning_text
                and _has_gemma4_bare_channel_end(output_text)
            ):
                _, call, native = split_tool_call_text(
                    output_text.rpartition("<channel|>")[0]
                )
                # A fallback form can be a draft, so it needs an empty answer.
                if native or not cleaned_reasoning_text.strip():
                    recovered_call = call
        elif reasoning_text is not None:
            # Reasoning extracted but no final content channel - gpt-oss
            # jumped from <|channel|>analysis straight into
            # <|channel|>commentary to=functions.*. Hand the tool parser the
            # output with the analysis (reasoning) blocks removed so the
            # commentary call can be extracted without reasoning text
            # reaching the generic fallback.
            if request is not None and getattr(request, "tools", None):
                text_for_tool_parse = _strip_harmony_analysis_blocks(output_text)
                only_reasoning = text_for_tool_parse == output_text
            else:
                text_for_tool_parse = ""
        if suppress_reasoning:
            # Keep the cleaned answer, but do not expose thoughts emitted
            # despite enable_thinking=False.
            reasoning_text = None

    # Skip tool parsing when the request defines no tools — otherwise the
    # parser can misinterpret JSON output (e.g. response_format) as tool calls.
    if request is not None and getattr(request, "tools", None):
        if (
            _enable_auto_tool_choice
            and _tool_call_parser == "muse_glimmer"
            and isinstance(_reasoning_parser, MuseGlimmerReasoningParser)
            and not _tool_choice_disabled(request)
            and atem_user_reply_start(drop_atem_reasoning_channel(output_text))
            is not None
        ):
            text_for_tool_parse = output_text
        tool_input = recovered_call or text_for_tool_parse
        try:
            cleaned_text, tool_calls = _parse_tool_calls_with_parser(
                tool_input,
                request,
                engine=engine,
            )
        except TypeError as exc:
            if "unexpected keyword argument 'engine'" not in str(exc):
                raise
            cleaned_text, tool_calls = _parse_tool_calls_with_parser(
                tool_input,
                request,
            )
        if recovered_call:
            # Text after a recovered call is dropped, as Gemma's tool parser does.
            cleaned_text = "" if tool_calls else text_for_tool_parse
    else:
        cleaned_text, tool_calls = text_for_tool_parse, None

    if only_reasoning:
        # A call can still be recovered, but the text is all reasoning.
        cleaned_text = ""
    return reasoning_text, cleaned_text, tool_calls


def _detect_native_tool_support() -> bool:
    """
    Detect if the active tool parser supports native tool format.

    Native format means role="tool" messages and tool_calls fields
    are preserved instead of being converted to text.

    Returns:
        True if native format should be preserved
    """
    if not _enable_auto_tool_choice or not _tool_call_parser:
        return False

    try:
        parser_cls = ToolParserManager.get_tool_parser(_tool_call_parser)
        return parser_cls.supports_native_format()
    except KeyError:
        # Parser not found - this is a configuration error, log as error
        logger.error(
            f"Tool parser '{_tool_call_parser}' not found. "
            f"Available parsers: {ToolParserManager.list_registered()}"
        )
        return False
    except Exception as e:
        # Unexpected error during detection
        logger.warning(
            "Failed to detect native tool support: %s",
            _sanitize_log_text(e, limit=500),
        )
        return False


def _detect_harmony_rendering() -> bool:
    """Detect whether the harmony rendering path should handle prompt building.

    Returns True when ALL of:
    - ``--tool-call-parser`` is set to ``harmony`` or ``gpt-oss``
    - ``--enable-auto-tool-choice`` is on
    - the optional ``openai-harmony`` Python package is importable

    The third condition keeps non-gpt-oss deployments free of an extra
    runtime dependency: if the package isn't installed, the engine falls
    back to the standard ``tokenizer.apply_chat_template`` path. The
    HarmonyToolParser's existing text-flatten behavior also stays in force
    in that fallback so the response side is unchanged.
    """
    if not _enable_auto_tool_choice or not _tool_call_parser:
        return False
    try:
        from .utils.harmony_render import (
            HAS_HARMONY,
            is_harmony_parser_name,
        )
    except ImportError:
        return False
    if not is_harmony_parser_name(_tool_call_parser):
        return False
    if not HAS_HARMONY:
        logger.warning(
            "tool-call-parser=%s requested but `openai-harmony` is not "
            "installed; falling back to tokenizer.apply_chat_template. "
            "`pip install openai-harmony` to enable harmony rendering.",
            _tool_call_parser,
        )
        return False
    return True


def _tool_choice_disabled(request: ChatCompletionRequest | None) -> bool:
    """Return True when tool_choice explicitly disables tool calling."""
    if request is None:
        return False

    tool_choice = getattr(request, "tool_choice", None)
    if tool_choice is None:
        request_dict = request.model_dump()
        tool_choice = request_dict.get("tool_choice")
    return tool_choice == "none"


def _get_streaming_tool_parser(
    request: ChatCompletionRequest | None,
    engine: BaseEngine | None = None,
):
    """Get a streaming-capable tool parser for this request.

    Uses the configured parser when auto tool choice is enabled, otherwise falls
    back to the generic auto parser so streaming still matches the generic
    non-streaming tool parsing behavior.
    """
    if request is None:
        return None
    if not getattr(request, "tools", None):
        return None
    if _tool_choice_disabled(request):
        return None

    tokenizer = _get_engine_tokenizer(engine if engine is not None else _engine)

    if _enable_auto_tool_choice and _tool_call_parser:
        try:
            return _build_tool_parser(engine)
        except Exception as e:
            logger.warning(
                "Failed to init tool parser for streaming: %s",
                _sanitize_log_text(e, limit=500),
            )
            return None

    try:
        parser_cls = ToolParserManager.get_tool_parser("auto")
        parser = parser_cls(tokenizer)
        parser.reset()
        return parser
    except Exception as e:
        logger.warning(f"Failed to init generic streaming tool parser: {e}")
        return None


def _extract_streaming_tool_delta(
    parser,
    previous_text: str,
    delta_text: str,
    request_context: dict,
) -> tuple[str, dict | None]:
    """Parse one request-local streaming delta and return new accumulated text."""
    current_text = previous_text + delta_text
    result = parser.extract_tool_calls_streaming(
        previous_text,
        current_text,
        delta_text,
        request=request_context,
    )
    if (
        not (result or {}).get("content")
        and GEMMA4_TOOL_CALL_START in delta_text
        and GEMMA4_TOOL_CALL_START not in previous_text
    ):
        # Text can arrive in the same delta as the marker.
        before = delta_text.partition(GEMMA4_TOOL_CALL_START)[0]
        if before:
            result = {**(result or {}), "content": before}
    return current_text, result


def _stream_request_metadata(
    request: ChatCompletionRequest,
) -> tuple[dict, list | None, bool]:
    tools = (
        request.model_dump(include={"tools"}).get("tools") if request.tools else None
    )
    include_usage = bool(
        request.stream_options and request.stream_options.include_usage
    )
    return {"tools": tools or []}, tools, include_usage


def _parser_drops_text_after_tool_call(parser) -> bool:
    """Whether this parser's non-streaming contract discards post-call text.

    ``Glm47ToolParser`` and its ``PoolsideV1ToolParser`` subclass cut the
    visible content at the first ``_START`` and return only the prefix, so
    text arriving after the call is not user-visible. They are identified by
    declaring the ``_END`` marker; parsers without it keep today's behaviour,
    which is what stops this from touching the DeepSeek-V4 split-marker path
    (that parser uses module-level constants, not a class attribute).
    """
    return isinstance(getattr(parser, "_END", None), str)


def _text_after_tool_call(parser, accumulated_text: str) -> str:
    """Raw text that follows the last completed tool call, if the parser marks one."""
    end_marker = getattr(parser, "_END", None)
    if not isinstance(end_marker, str) or not end_marker:
        return ""
    tail = accumulated_text.rfind(end_marker)
    if tail < 0:
        return ""
    return accumulated_text[tail + len(end_marker) :]


def _assistant_text_before_tool_call(
    parser, accumulated_text: str, parsed_content: str
) -> str:
    """Drop text a buffering parser folded in from *after* the tool call.

    Non-streaming keeps only the prefix — ``PoolsideV1ToolParser`` returns
    ``cleaned_text[:cleaned_text.find("<tool_call>")]`` and discards the rest —
    but its streaming counterpart buffers prose and can hand back both sides
    concatenated, so ``Before<tool_call>…</tool_call>After`` arrives as
    ``"BeforeAfter"``. Streaming would then answer a different string than
    non-streaming for the same model output.

    Only the trailing part is removed, and only when it matches the raw text
    following the call: the parser's content is what this delta has not emitted
    yet, so recomputing it from the accumulated deltas would re-send text the
    client already has.
    """
    content = _TOOL_MARKUP_PATTERN.sub("", parsed_content)
    after = _text_after_tool_call(parser, accumulated_text)
    if after and content.endswith(after):
        content = content[: -len(after)]
    # This delta may continue previously emitted text. Its whitespace can be
    # a word separator, paragraph break, or indentation and must be preserved.
    return content


def _parse_streaming_tool_content(
    parser,
    accumulated_text: str,
    delta_text: str,
    request_context: dict,
) -> tuple[str, dict | None, bool]:
    accumulated_text, result = _extract_streaming_tool_delta(
        parser,
        accumulated_text,
        delta_text,
        request_context,
    )
    # A delta may legitimately carry both. A parser that has buffered prose and
    # then sees the whole tool-call block arrive in one delta has nowhere else
    # to put that prose, and dropping it loses user-visible assistant text.
    # Suppress only when there is nothing to show.
    suppress = result is None or ("tool_calls" in result and not result.get("content"))
    return accumulated_text, result, suppress


def _streaming_tool_markup_possible(text: str, tool_parser=None) -> bool:
    """Heuristic marker check to avoid parser work on ordinary text chunks."""
    parser_markers = getattr(tool_parser, "STREAMING_MARKERS", ())
    supports_bare_json = bool(
        getattr(tool_parser, "SUPPORTS_BARE_JSON_STREAMING", False)
    )
    return (
        any(marker in text for marker in _STREAMING_TOOL_MARKERS)
        or any(marker in text for marker in parser_markers)
        or _STREAMING_BARE_BRACKET_MARKER.search(text) is not None
        or _STREAMING_BARE_BRACKET_PARTIAL.search(text) is not None
        or (
            supports_bare_json
            and (
                _STREAMING_BARE_JSON_MARKER.search(text) is not None
                or _STREAMING_BARE_JSON_PARTIAL.search(text) is not None
            )
        )
    )


def _requires_eager_tool_streaming(tool_parser) -> bool:
    """Return whether a parser must receive every delta from response start."""
    return bool(getattr(tool_parser, "REQUIRES_EAGER_STREAMING", False))


def _streaming_tool_markup_possible_after_delta(
    accumulated_text: str, delta_text: str, tool_parser=None
) -> bool:
    """
    Check only the boundary window needed to detect newly appearing tool markup.

    Streaming paths call this before any marker has been seen. Scanning the full
    accumulated text on every ordinary chunk is quadratic for long responses, so
    keep enough trailing context to catch markers split across chunk boundaries.
    Once markup is possible, callers switch to the parser path with the full
    accumulated text.
    """
    if not delta_text:
        return False
    check_text = accumulated_text[-_STREAMING_TOOL_MARKUP_SCAN_CHARS:] + delta_text
    return _streaming_tool_markup_possible(check_text, tool_parser)


def _finalize_streaming_tool_result(
    tool_parser, current_text: str, result: dict | None = None
):
    """Let parsers resolve an ambiguous prefix at end of generation."""
    finalize = getattr(tool_parser, "finalize_streaming", None)
    if finalize is None:
        return result
    final = finalize(current_text)
    if final is None:
        return result
    if result is None:
        return final

    merged = dict(result)
    if final.get("content"):
        merged["content"] = (merged.get("content") or "") + final["content"]
    if final.get("tool_calls"):
        merged["tool_calls"] = [
            *(merged.get("tool_calls") or []),
            *final["tool_calls"],
        ]
    return merged


def load_embedding_model(
    model_name: str | None,
    *,
    lock: bool = False,
    reuse_existing: bool = True,
) -> None:
    """Load or reuse the embedding model engine when configured."""
    global _embedding_engine, _embedding_model_locked

    if not model_name:
        return

    if lock:
        _embedding_model_locked = model_name

    if (
        reuse_existing
        and _embedding_engine is not None
        and _embedding_engine.model_name == model_name
    ):
        return

    from .embedding import EmbeddingEngine

    _embedding_engine = EmbeddingEngine(
        model_name,
        max_length_ceiling=_embedding_max_length,
        overflow_policy=_embedding_overflow_policy,
    )
    _embedding_engine.load()


def load_reranker_model(
    model_name: str | None,
    *,
    lock: bool = False,
    reuse_existing: bool = True,
) -> None:
    """Load or reuse the reranker model engine when configured."""
    global _rerank_engine, _rerank_model_locked

    if not model_name:
        return

    if lock:
        _rerank_model_locked = model_name

    if (
        reuse_existing
        and _rerank_engine is not None
        and _rerank_engine.model_name == model_name
    ):
        return

    from .rerank import RerankEngine

    _rerank_engine = RerankEngine(model_name)
    _rerank_engine.load()


def load_model(
    model_name: str,
    use_batching: bool = False,
    scheduler_config=None,
    stream_interval: int = 1,
    max_tokens: int = 32768,
    max_request_tokens: int = 32768,
    force_mllm: bool = False,
    gpu_memory_utilization: float = 0.90,
    served_model_name: str | None = None,
    trust_remote_code: bool = False,
    mtp: bool = False,
    prefill_step_size: int = 2048,
    specprefill_enabled: bool = False,
    specprefill_threshold: int = 8192,
    specprefill_keep_pct: float = 0.3,
    specprefill_backbone_pct: float = 0.0,
    specprefill_draft_model: str | None = None,
    prefix_trie_cache: bool = False,
    prefix_trie_cache_size: int = 32,
    prefix_trie_cache_memory_mb: int | None = None,
    mllm_draft_model: str | None = None,
    mllm_draft_kind: str | None = None,
    mllm_draft_block_size: int | None = None,
    warm_prompts_path: str | None = None,
    auto_unload_idle_seconds: float = 0.0,
    lazy_load_model: bool = False,
    default_mllm_draft: bool = False,
    model_path: str | None = None,
    eagle3_draft_bits: int | None = None,
):
    """
    Load a model (auto-detects MLLM vs LLM).

    Args:
        model_name: HuggingFace model name or local path; the model's identity
            for name-based defaults and the default served name
        use_batching: Use continuous batching (BatchedEngine) vs simple mode (SimpleEngine)
        scheduler_config: Scheduler config for batched mode
        stream_interval: Tokens to batch before streaming (batched mode only)
        max_tokens: Default max tokens for generation
        max_request_tokens: Maximum max_tokens accepted from API clients
        force_mllm: Force loading as MLLM even if not auto-detected
        trust_remote_code: Allow HuggingFace remote code execution during model/tokenizer loading
        mtp: Enable native MTP speculative decoding (SimpleEngine only)
        prefill_step_size: Chunk size for prompt prefill processing (default: 2048)
        specprefill_enabled: Enable SpecPrefill
        specprefill_threshold: Minimum suffix tokens to trigger SpecPrefill (default: 8192)
        specprefill_keep_pct: Fraction of tokens to keep (default: 0.3)
        specprefill_backbone_pct: Fraction of chunks reserved for evenly spaced coverage
        specprefill_draft_model: Path to small draft model for SpecPrefill scoring
        prefix_trie_cache: Enable mlx-lm LRUPromptCache for pure-LLM SimpleEngine chat
        prefix_trie_cache_size: Maximum prompt-cache trie entries
        prefix_trie_cache_memory_mb: Optional prompt-cache trie memory cap in MB
        mllm_draft_model: Optional MLLM speculative draft/assistant model path.
        mllm_draft_kind: Optional mlx-vlm draft kind, for example "mtp".
        mllm_draft_block_size: Optional speculative block size passed to mlx-vlm.
        eagle3_draft_bits: Optional 4- or 8-bit quantization of Eagle3 projections.
        auto_unload_idle_seconds: Idle time before auto-unloading the main model.
            When non-zero, the main model is managed through lifecycle
            residency instead of being loaded immediately in this function.
        lazy_load_model: When lifecycle residency is enabled, defer the first
            resident load until the first request instead of FastAPI lifespan
            startup.
        default_mllm_draft: Enable a configured assistant drafter unless a
            request explicitly opts out.
        model_path: Already-resolved local snapshot to load ``model_name``
            from (e.g. from ``ensure_model_downloaded()``). Loading only;
            identity stays ``model_name``.
    """
    global _engine, _model_manager, _model_name, _model_path, _default_max_tokens
    global _max_request_tokens, _tool_parser_instance, _warm_prompts_path
    global _default_model_key, _auto_unload_idle_seconds, _residency_manager
    global _force_mllm_model, _lazy_load_model, _lifespan_active
    global _model_is_mllm

    _warm_prompts_path = warm_prompts_path

    if max_tokens < 1:
        raise ValueError("Default max tokens must be at least 1")
    if max_request_tokens < 1:
        raise ValueError("Max request tokens must be at least 1")
    if max_tokens > max_request_tokens:
        raise ValueError("Default max tokens cannot exceed max request tokens")
    if eagle3_draft_bits is not None and (
        eagle3_draft_bits not in (4, 8)
        or not mllm_draft_model
        or mllm_draft_kind != "eagle3"
    ):
        raise ValueError("eagle3_draft_bits requires an Eagle3 drafter and 4 or 8 bits")
    if mllm_draft_model and not force_mllm:
        raise ValueError("MLLM draft models require force_mllm/--mllm")
    if default_mllm_draft and not mllm_draft_model:
        raise ValueError("default_mllm_draft requires an MLLM draft model")
    if mllm_draft_model and use_batching and mllm_draft_kind == "eagle3":
        raise ValueError("Eagle3 uses SimpleEngine and cannot use continuous batching")
    if mllm_draft_model and use_batching and mllm_draft_kind != "mtp":
        raise ValueError(
            "Continuous-batching MLLM draft models require mllm_draft_kind='mtp'"
        )
    if (
        mllm_draft_model
        and mllm_draft_kind == "eagle3"
        and mllm_draft_block_size is not None
        and mllm_draft_block_size < 2
    ):
        raise ValueError("Eagle3 draft block size must be at least 2")
    if mllm_draft_block_size is not None and mllm_draft_block_size <= 0:
        raise ValueError("MLLM draft block size must be a positive integer")
    if mllm_draft_model and (auto_unload_idle_seconds > 0 or lazy_load_model):
        raise ValueError(
            "MLLM draft models are not supported with lifecycle residency yet"
        )

    if _lifespan_active:
        raise RuntimeError(
            "Cannot call load_model() after FastAPI lifespan startup; "
            "restart the server to reconfigure the main model"
        )

    if _residency_manager is None and _engine is not None:
        existing_loaded_attr = getattr(_engine, "_loaded", False)
        existing_stopped_attr = getattr(_engine, "stopped", False)
        existing_loaded = (
            existing_loaded_attr if isinstance(existing_loaded_attr, bool) else False
        )
        existing_stopped = (
            existing_stopped_attr if isinstance(existing_stopped_attr, bool) else None
        )
        existing_live = existing_loaded or existing_stopped is False
        if auto_unload_idle_seconds > 0 or lazy_load_model or existing_live:
            raise RuntimeError("Cannot replace an existing engine while it is live")

    if _residency_manager is not None and _default_model_key is not None:
        existing_engine = _residency_manager.get_engine(_default_model_key)
        existing_status = _residency_manager.get_status(_default_model_key)
        existing_state = existing_status.get("state")
        if (
            existing_engine is not None
            or existing_status.get("active_requests", 0) > 0
            or existing_state in {"loading", "loaded", "unloading"}
        ):
            raise RuntimeError(
                "Cannot replace an existing residency manager while it is live"
            )

    _default_max_tokens = max_tokens
    _max_request_tokens = max_request_tokens
    _model_manager = None
    _model_path = model_name
    _model_is_mllm = force_mllm or is_mllm_model(model_path or model_name)
    _model_name = served_model_name or model_name
    _default_model_key = "default"
    _force_mllm_model = force_mllm
    _auto_unload_idle_seconds = auto_unload_idle_seconds
    _lazy_load_model = lazy_load_model
    # Reset tool parser instance when model is reloaded (tokenizer may change)
    _invalidate_tool_parser_cache("model reloaded")

    if force_mllm:
        logger.info("Force MLLM mode enabled via --mllm flag")

    if auto_unload_idle_seconds > 0 or lazy_load_model:
        spec = ModelSpec(
            model_key=_default_model_key,
            model_name=model_name,
            use_batching=use_batching,
            scheduler_config=scheduler_config,
            stream_interval=stream_interval if use_batching else 1,
            max_tokens=max_tokens,
            force_mllm=force_mllm,
            mtp=mtp,
            prefill_step_size=prefill_step_size,
            specprefill_enabled=specprefill_enabled,
            specprefill_threshold=specprefill_threshold,
            specprefill_keep_pct=specprefill_keep_pct,
            specprefill_backbone_pct=specprefill_backbone_pct,
            specprefill_draft_model=specprefill_draft_model,
            prefix_trie_cache=prefix_trie_cache,
            prefix_trie_cache_size=prefix_trie_cache_size,
            prefix_trie_cache_memory_mb=prefix_trie_cache_memory_mb,
            model_path=model_path,
        )
        _residency_manager = ResidencyManager(
            _engine_factory,
            on_engine_loaded=_restore_engine_state,
            on_engine_unloading=_persist_engine_state,
            auto_unload_idle_seconds=auto_unload_idle_seconds,
        )
        _residency_manager.register_model(spec)
        _engine = None
        logger.info(
            "Lifecycle manager enabled: auto_unload_idle_seconds=%.1f",
            auto_unload_idle_seconds,
        )
        return

    _residency_manager = None
    _auto_unload_idle_seconds = 0.0
    _lazy_load_model = False

    if use_batching:
        logger.info(f"Loading model with BatchedEngine: {model_name}")
        _engine = BatchedEngine(
            model_name=model_name,
            trust_remote_code=trust_remote_code,
            scheduler_config=scheduler_config,
            stream_interval=stream_interval,
            force_mllm=force_mllm,
            gpu_memory_utilization=gpu_memory_utilization,
            mllm_draft_model=mllm_draft_model,
            mllm_draft_kind=mllm_draft_kind,
            mllm_draft_block_size=mllm_draft_block_size,
            default_mllm_draft=default_mllm_draft,
            specprefill_enabled=specprefill_enabled,
            specprefill_threshold=specprefill_threshold,
            specprefill_keep_pct=specprefill_keep_pct,
            specprefill_backbone_pct=specprefill_backbone_pct,
            specprefill_draft_model=specprefill_draft_model,
            model_path=model_path,
        )
        # BatchedEngine will be started in lifespan (uvicorn's event loop)
        # Just log for now
        logger.info(f"Model loaded (batched mode): {model_name}")
    else:
        simple_engine_cls = SimpleEngine
        if simple_engine_cls is _IMPORTED_SIMPLE_ENGINE:
            from .engine import simple as simple_mod

            simple_engine_cls = simple_mod.SimpleEngine

        logger.info(f"Loading model with SimpleEngine: {model_name}")
        _max_kv = getattr(scheduler_config, "max_kv_size", 0) if scheduler_config else 0
        _engine = simple_engine_cls(
            model_name=model_name,
            trust_remote_code=trust_remote_code,
            force_mllm=force_mllm,
            mtp=mtp,
            prefill_step_size=prefill_step_size,
            specprefill_enabled=specprefill_enabled,
            specprefill_threshold=specprefill_threshold,
            specprefill_keep_pct=specprefill_keep_pct,
            specprefill_backbone_pct=specprefill_backbone_pct,
            specprefill_draft_model=specprefill_draft_model,
            max_kv_size=_max_kv,
            mllm_draft_model=mllm_draft_model,
            mllm_draft_kind=mllm_draft_kind,
            mllm_draft_block_size=mllm_draft_block_size,
            eagle3_draft_bits=eagle3_draft_bits,
            prefix_trie_cache=prefix_trie_cache,
            prefix_trie_cache_size=prefix_trie_cache_size,
            prefix_trie_cache_memory_mb=prefix_trie_cache_memory_mb,
            default_mllm_draft=default_mllm_draft,
            model_path=model_path,
        )
        # Start SimpleEngine synchronously (no background loop)
        # Use new_event_loop() for Python 3.10+ compatibility (get_event_loop() is deprecated)
        previous_loop = None
        try:
            previous_loop = asyncio.get_event_loop()
        except RuntimeError:
            previous_loop = None
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(_engine.start())
        finally:
            with suppress(Exception):
                loop.run_until_complete(loop.shutdown_default_executor())
            loop.close()
            if previous_loop is not None and not previous_loop.is_closed():
                asyncio.set_event_loop(previous_loop)
            else:
                asyncio.set_event_loop(None)
        model_type = "MLLM" if _engine.is_mllm else "LLM"
        logger.info(f"{model_type} model loaded (simple mode): {model_name}")

    # Set native tool format support on the engine (thread-safe via instance property)
    _engine.preserve_native_tool_format = _detect_native_tool_support()
    _engine.use_harmony_rendering = _detect_harmony_rendering()
    if _engine.preserve_native_tool_format:
        logger.info(f"Native tool format enabled for parser: {_tool_call_parser}")
    if _engine.use_harmony_rendering:
        logger.info(f"Harmony prompt rendering enabled for parser: {_tool_call_parser}")

    logger.info(f"Default max tokens: {_default_max_tokens}")
    logger.info(f"Max request tokens: {_max_request_tokens}")


def load_model_registry(
    config_path: str,
    *,
    defaults: RegistryServeDefaults,
    memory_budget_gb: float | None = None,
) -> None:
    """Load a registry-backed model manager from YAML configuration."""
    global _engine, _model_manager, _model_name, _model_path, _default_max_tokens
    global _model_is_mllm

    manager_config, registry = load_registry_config(
        config_path,
        defaults,
        memory_budget_gb=memory_budget_gb,
    )
    _engine = None
    _model_path = None
    _model_is_mllm = None
    _model_name = None
    _default_max_tokens = defaults.max_tokens
    _model_manager = ModelManager(manager_config, registry, defaults)

    logger.info(
        "Loaded models config: %s (%d models, %.1f GB budget)",
        config_path,
        len(registry),
        manager_config.memory_budget_bytes / (1024**3),
    )
    log_memory_budget_report(
        build_memory_budget_report(manager_config, registry, defaults)
    )


def get_usage(output: GenerationOutput) -> Usage:
    """Extract usage metrics from GenerationOutput."""
    total_prompt_tokens = (
        output.prompt_tokens if hasattr(output, "prompt_tokens") else 0
    )
    total_completion_tokens = (
        output.completion_tokens if hasattr(output, "completion_tokens") else 0
    )
    return Usage(
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        total_tokens=total_prompt_tokens + total_completion_tokens,
    )


@app.get("/metrics")
async def metrics():
    """Prometheus scrape endpoint (disabled by default)."""
    if not _metrics.enabled:
        raise HTTPException(status_code=404, detail="Metrics endpoint is disabled")

    engine = (
        _model_manager.get_metrics_engine() if _model_manager is not None else _engine
    )
    payload, content_type = _metrics.render_metrics(
        engine=engine,
        mcp_manager=_mcp_manager,
    )
    return Response(content=payload, headers={"Content-Type": content_type})


@app.get("/health")
async def health():
    """Health check endpoint."""
    mcp_info = None
    if _mcp_manager is not None:
        connected = sum(
            1 for s in _mcp_manager.get_server_status() if s.state.value == "connected"
        )
        total = len(_mcp_manager.get_server_status())
        mcp_info = {
            "enabled": True,
            "servers_connected": connected,
            "servers_total": total,
            "tools_available": len(_mcp_manager.get_all_tools()),
        }

    engine_stats = _engine.get_stats() if _engine else {}
    lifecycle = _get_lifecycle_status()
    health_status = (
        "unhealthy"
        if lifecycle is not None and lifecycle.get("state") == "failed"
        else "healthy"
    )

    payload = {
        "status": health_status,
        "model_loaded": _engine is not None or _model_manager is not None,
        "model_name": _model_name,
        "available_models": _list_available_model_names(),
        "model_type": (
            "mllm"
            if (_engine and _engine.is_mllm)
            or (_model_manager is not None and _model_manager.is_mllm)
            or _force_mllm_model
            or (
                _engine is None
                and (_model_path or _model_name)
                and (
                    # The checkpoint decides. Without it, keep the startup route.
                    is_mllm_model(_model_path or _model_name)
                    if _model_is_mllm is None
                    or _try_read_config_json(_model_path or _model_name)
                    else _model_is_mllm
                )
            )
            else "llm"
        ),
        "engine_type": engine_stats.get("engine_type", "unknown"),
        "mcp": mcp_info,
    }
    if lifecycle is not None:
        lifecycle_fields = {
            "residency_state": lifecycle["state"],
            "active_requests": lifecycle["active_requests"],
            "last_used_at": lifecycle["last_used_at"],
            "loaded_at": lifecycle["loaded_at"],
            "auto_unload_idle_seconds": lifecycle["auto_unload_idle_seconds"],
        }
        if lifecycle.get("state") == "failed":
            lifecycle_fields["last_error"] = (
                "model_load_failed" if lifecycle.get("last_error") is not None else None
            )
        payload.update(lifecycle_fields)
    return payload


def _embedding_status() -> dict[str, object] | None:
    """Effective embedding config, for status/config reporting."""
    if _embedding_engine is None:
        return None
    return {
        "model": _embedding_engine.model_name,
        # The truncation length actually applied by embed() — resolved from
        # the loaded model's config and clamped by max_length_ceiling below.
        # A 512-token model with an 8192 ceiling still uses 512; reporting
        # the ceiling itself here would be misleading in that case.
        "max_length": _embedding_engine.effective_max_length,
        # None means no operator ceiling is configured. This field is
        # int | None, a single consistent type API consumers can rely on.
        "max_length_ceiling": _embedding_max_length,
        "overflow_policy": _embedding_overflow_policy,
    }


@app.get("/v1/status", dependencies=[Depends(verify_api_key)])
async def status():
    """Real-time status with per-request details for debugging and monitoring."""
    if _model_manager is not None:
        return {
            "status": "running",
            "model_manager": {
                "memory_budget_gb": round(
                    _model_manager.memory_budget_bytes / (1024**3), 2
                ),
                "idle_unload_seconds": _model_manager.idle_unload_seconds,
                "models": _model_manager.list_models(),
            },
            "embedding": _embedding_status(),
        }
    lifecycle = _public_lifecycle_status(_get_lifecycle_status())
    if _engine is None:
        return {
            "status": "not_loaded",
            "model": _model_name,
            "residency": lifecycle,
            "requests": [],
            "embedding": _embedding_status(),
        }

    stats = _engine.get_stats()

    # Extract batch_generator throughput when available (MLLM scheduler).
    bg = stats.get("batch_generator", {})

    payload = {
        "status": "running" if stats.get("running") else "stopped",
        "model": _model_name,
        "residency": lifecycle,
        "embedding": _embedding_status(),
        "uptime_s": round(stats.get("uptime_seconds", 0), 1),
        "steps_executed": stats.get("steps_executed", 0),
        "num_running": stats.get("num_running", 0),
        "num_waiting": stats.get("num_waiting", 0),
        "total_requests_processed": stats.get("num_requests_processed", 0),
        "total_prompt_tokens": stats.get("total_prompt_tokens", 0),
        "total_completion_tokens": stats.get("total_completion_tokens", 0),
        "generation_tps": bg.get("generation_tps", 0),
        "prompt_tps": bg.get("prompt_tps", 0),
        "metal": {
            "active_memory_gb": stats.get("metal_active_memory_gb"),
            "peak_memory_gb": stats.get("metal_peak_memory_gb"),
            "cache_memory_gb": stats.get("metal_cache_memory_gb"),
        },
        "cache": stats.get("memory_aware_cache")
        or stats.get("paged_cache")
        or stats.get("prefix_cache"),
        "mtp": stats.get("mtp") or {"enabled": False},
        "requests": stats.get("requests", []),
    }
    if "speculative" in stats:
        payload["speculative"] = stats["speculative"]
    return payload


@app.get("/v1/cache/stats", dependencies=[Depends(verify_api_key)])
async def cache_stats():
    """Get cache statistics for debugging and monitoring."""
    engine_cache = None
    if _engine is not None and hasattr(_engine, "get_cache_stats"):
        try:
            engine_cache = _engine.get_cache_stats()
        except Exception as exc:
            engine_cache = {"error": f"engine cache stats failed: {exc}"}

    try:
        from mlx_vlm.utils import (
            get_multimodal_kv_cache_stats,
            get_pil_cache_stats,
            get_pixel_values_cache_stats,
        )

        return {
            "engine_cache": engine_cache,
            "multimodal_kv_cache": get_multimodal_kv_cache_stats(),
            "pixel_values_cache": get_pixel_values_cache_stats(),
            "pil_image_cache": get_pil_cache_stats(),
        }
    except ImportError:
        return {
            "engine_cache": engine_cache,
            "error": "Cache stats not available (mlx_vlm not loaded)",
        }


async def _clear_engine_runtime_caches(
    engine: BaseEngine,
) -> tuple[bool, dict[str, Any] | None]:
    """Clear one engine's runtime caches; failures are reported, not raised.

    Return whether the engine cleared any cache and its detailed result.
    Schedulers report a boolean per cache, SimpleEngine reports drop counts.
    """
    if not hasattr(engine, "clear_runtime_caches"):
        return False, None
    try:
        owned_clear = getattr(engine, "_clear_runtime_caches_on_owner", None)
        if owned_clear is not None:
            cleared = await owned_clear()
        else:
            cleared = engine.clear_runtime_caches()
            if inspect.isawaitable(cleared):
                cleared = await cleared
        return bool(cleared and any(cleared.values())), cleared
    except Exception as exc:
        logger.warning("Failed to clear engine caches: %s", exc, exc_info=True)
        return False, {"error": str(exc)}


async def _clear_engine_prefix_cache(engine: BaseEngine) -> bool:
    """Clear one engine's prefix cache; returns whether it was cleared.

    Only an explicit ``True`` from the engine counts: an engine whose clear
    returns without clearing (no prefix cache, no core to delegate to) must
    not be reported as cleared.
    """
    if not hasattr(engine, "clear_prefix_cache"):
        return False
    try:
        owned_clear = getattr(engine, "_clear_prefix_cache_on_owner", None)
        if owned_clear is not None:
            clear_result = await owned_clear()
        else:
            clear_result = engine.clear_prefix_cache()
            if inspect.isawaitable(clear_result):
                clear_result = await clear_result
        return clear_result is True
    except Exception as e:
        logger.warning(
            "[clear_prefix_cache] engine.clear_prefix_cache failed: %s",
            _sanitize_log_text(e, limit=500),
        )
        return False


async def _clear_registry_caches(
    manager: ModelManager,
    clear: Callable[[BaseEngine], Awaitable[Any]],
    model: str | None,
) -> dict[str, Any]:
    """Run ``clear`` on every loaded registry engine, or only on ``model``.

    Raises 404 if ``model`` is not registered or not currently loaded, so a
    targeted clear never reports success without touching anything.
    """
    if model is not None:
        _validate_model_name(model)
    results = await manager.clear_caches(clear, model_name=model)
    if model is not None and not results:
        raise HTTPException(
            status_code=404,
            detail=f"The model `{model}` is not loaded; there is no cache to clear.",
        )
    return results


def _registry_clear_status(outcomes: list[bool]) -> str:
    """Summarise per-model clear outcomes as cleared, partial or not_supported."""
    if all(outcomes):
        return "cleared"
    if not any(outcomes):
        return "not_supported"
    return "partial"


@app.delete("/v1/cache", dependencies=[Depends(verify_api_key)])
async def clear_cache(model: str | None = None):
    """Clear all caches.

    In registry mode (``--models-config``) every loaded engine is cleared and
    reported under ``engine_caches``; ``?model=<name>`` limits the clear to that
    engine and leaves the process-wide mlx-vlm caches alone. ``status`` is
    ``not_supported`` or ``partial`` when some engine has no runtime clear or
    its clear failed, using the same vocabulary as ``/v1/cache/prefix``.
    """
    if _model_manager is not None:
        outcomes = await _clear_registry_caches(
            _model_manager, _clear_engine_runtime_caches, model
        )
        response: dict[str, Any] = {
            "status": _registry_clear_status([ok for ok, _ in outcomes.values()]),
            "engine_caches": {name: result for name, (_, result) in outcomes.items()},
        }
        if model is not None:
            return response
    else:
        if model is not None:
            _validate_model_name(model)
        cleared_engine = None
        if _engine is not None:
            _, cleared_engine = await _clear_engine_runtime_caches(_engine)
        response = {"status": "cleared", "engine_cache": cleared_engine}

    try:
        # mlx-vlm ships these helpers without stubs mypy can see.
        from mlx_vlm.utils import (  # type: ignore[attr-defined]
            clear_multimodal_kv_cache,
            clear_pixel_values_cache,
        )

        clear_multimodal_kv_cache()
        clear_pixel_values_cache()
        response["caches"] = ["multimodal_kv", "pixel_values", "pil_image"]
    except ImportError:
        response["error"] = "Cache clear not available (mlx_vlm not loaded)"
    return response


@app.delete("/v1/cache/prefix", dependencies=[Depends(verify_api_key)])
async def clear_prefix_cache(model: str | None = None):
    """Clear the text prefix cache used for KV reuse in continuous batching.

    If the server was started with ``--warm-prompts``, the warm-up is
    re-run in the background after clear so the next real request still
    hits the cache. Response returns immediately without waiting for
    the re-warm to finish.

    In registry mode (``--models-config``) every loaded engine is cleared and
    reported per model under ``models``; ``?model=<name>`` limits the clear to
    that engine. ``--warm-prompts`` is not wired into registry mode, so no
    re-warm is scheduled there.
    """
    if _model_manager is not None:
        results = await _clear_registry_caches(
            _model_manager, _clear_engine_prefix_cache, model
        )
        if not results:
            return {"status": "no_engine", "rewarm_scheduled": False, "models": {}}
        return {
            "status": _registry_clear_status(list(results.values())),
            "rewarm_scheduled": False,
            "models": {
                name: {"status": "cleared" if cleared else "not_supported"}
                for name, cleared in results.items()
            },
        }

    if model is not None:
        _validate_model_name(model)
    if _engine is None:
        return {"status": "no_engine"}
    engine = _engine
    cleared = await _clear_engine_prefix_cache(engine)

    # Auto re-warm in background if warm-prompts was configured.
    rewarm_scheduled = False
    if cleared and _warm_prompts_path and hasattr(engine, "stream_chat"):

        async def _rewarm():
            try:
                from vllm_mlx.prompt_warmup import (
                    load_warmup_file,
                    warm_prefix_cache,
                )

                prompts = load_warmup_file(_warm_prompts_path)
                result = await warm_prefix_cache(engine, prompts)
                logger.info(
                    "[clear_prefix_cache] re-warm done: %d completed, %d skipped, %.1fs",
                    result["count"],
                    result["skipped"],
                    result["elapsed_ms"] / 1000,
                )
            except Exception as e:
                logger.warning(
                    "[clear_prefix_cache] re-warm failed: %s",
                    _sanitize_log_text(e, limit=500),
                )

        asyncio.create_task(_rewarm())
        rewarm_scheduled = True

    status = "cleared" if cleared else "not_supported"
    return {"status": status, "rewarm_scheduled": rewarm_scheduled}


@app.post(
    "/v1/requests/{request_id}/cancel",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def cancel_request(request_id: str):
    """Cancel an active or queued request.

    The request_id is the chatcmpl-xxx ID from the first SSE streaming chunk.
    """
    engine = get_engine()
    try:
        aborted = await engine.abort_request(request_id)
    except Exception as exc:
        logger.exception("Failed to cancel request %s", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to cancel request {request_id}: {exc}",
        ) from exc

    if not aborted:
        raise HTTPException(
            status_code=404,
            detail=f"Request not found or cancellation is unsupported: {request_id}",
        )

    logger.info("[cancel_request] accepted request_id=%s", request_id)
    return {
        "object": "request.cancel",
        "id": request_id,
        "cancelled": True,
        "model": _model_name,
    }


@app.delete(
    "/v1/requests/{request_id}",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def delete_request(request_id: str):
    """OpenAI-style alias for cancelling an active or queued request."""
    return await cancel_request(request_id)


@app.get("/v1/models", dependencies=[Depends(verify_api_key)])
async def list_models() -> ModelsResponse:
    """List available models."""
    models: list[ModelInfo] = []
    if _model_manager is not None:
        models.extend(ModelInfo(id=item["id"]) for item in _model_manager.list_models())
    elif _model_name:
        models.append(ModelInfo(id=_model_name))
    if _embedding_engine is not None:
        models.append(
            ModelInfo(id=_embedding_engine.model_name, owned_by="vllm-mlx-embedding")
        )
    if _rerank_engine is not None:
        models.append(
            ModelInfo(id=_rerank_engine.model_name, owned_by="vllm-mlx-reranker")
        )
    return ModelsResponse(data=models)


# =============================================================================
# Embeddings Endpoint
# =============================================================================


@app.post(
    "/v1/embeddings",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    """
    Create embeddings for the given input text(s).

    OpenAI-compatible embeddings API supporting single or batch inputs.

    Single text:
    ```json
    {
      "model": "mlx-community/all-MiniLM-L6-v2-4bit",
      "input": "The quick brown fox jumps over the lazy dog"
    }
    ```

    Batch of texts:
    ```json
    {
      "model": "mlx-community/embeddinggemma-300m-6bit",
      "input": [
        "I love machine learning",
        "Deep learning is fascinating",
        "Neural networks are powerful"
      ]
    }
    ```

    Response:
    ```json
    {
      "object": "list",
      "data": [
        {"object": "embedding", "index": 0, "embedding": [0.023, -0.982, ...]},
        {"object": "embedding", "index": 1, "embedding": [0.112, -0.543, ...]},
        {"object": "embedding", "index": 2, "embedding": [0.876, 0.221, ...]}
      ],
      "model": "mlx-community/embeddinggemma-300m-6bit",
      "usage": {"prompt_tokens": 24, "total_tokens": 24}
    }
    ```

    Supported request-time models:
    - mlx-community/all-MiniLM-L6-v2-4bit (fast, compact)
    - mlx-community/embeddinggemma-300m-6bit (high quality)
    - mlx-community/bge-large-en-v1.5-4bit (best for English)
    - mlx-community/multilingual-e5-small-mlx
    - mlx-community/multilingual-e5-large-mlx
    - mlx-community/bert-base-uncased-mlx
    - mlx-community/ModernBERT-base-mlx

    Other embedding models must be pinned explicitly with --embedding-model at
    server startup.
    """
    global _embedding_engine
    from .embedding import EmbeddingLengthExceededError

    tracker = _metrics.track_inference("embeddings", stream=False)

    try:
        # Resolve model name before any lazy-load path is reached.
        model_name = resolve_embedding_model_name(
            request.model,
            locked_model=_embedding_model_locked,
        )

        # Lazy-load or swap embedding engine
        load_embedding_model(model_name, lock=False, reuse_existing=True)

        # Normalise input to list
        texts = request.input if isinstance(request.input, list) else [request.input]

        if not texts:
            raise HTTPException(status_code=400, detail="Input must not be empty")

        start_time = time.perf_counter()

        # Count tokens for usage reporting
        assert _embedding_engine is not None
        prompt_tokens = _embedding_engine.count_tokens(texts)

        # Generate embeddings (batch)
        embeddings = _embedding_engine.embed(texts)

        elapsed = time.perf_counter() - start_time
        logger.info(
            f"Embeddings: {len(texts)} inputs, {prompt_tokens} tokens in {elapsed:.2f}s"
        )

        # Build OpenAI-compatible response with ordered indices
        data = [
            EmbeddingData(index=i, embedding=vec) for i, vec in enumerate(embeddings)
        ]

        response = EmbeddingResponse(
            data=data,
            model=model_name,
            usage=EmbeddingUsage(
                prompt_tokens=prompt_tokens,
                total_tokens=prompt_tokens,
            ),
        )
        tracker.finish(
            result="success",
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
        )
        return response

    except EmbeddingLengthExceededError as exc:
        tracker.finish(result="error")
        raise HTTPException(
            status_code=400,
            detail={
                "error": "embedding_input_too_long",
                "message": str(exc),
                "input_index": exc.text_index,
                "token_count": exc.token_count,
                "max_length": exc.max_length,
            },
        ) from exc
    except ImportError:
        tracker.finish(result="error")
        raise HTTPException(
            status_code=503,
            detail=(
                "mlx-embeddings not installed. Install with: pip install mlx-embeddings"
            ),
        )
    except HTTPException as exc:
        tracker.finish(result=_metrics_result_from_status(exc.status_code))
        raise
    except Exception as e:
        tracker.finish(result="error")
        _log_and_raise_internal_error(
            "Embedding generation failed",
            e,
            "Embedding generation failed",
        )


# =============================================================================
# Reranking Endpoint
# =============================================================================


@app.post(
    "/v1/rerank",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def rerank_documents(request: RerankRequest) -> RerankResponse:
    """
    Rerank documents against a query using a cross-encoder model.

    Jina/Cohere-compatible reranking API. Accepts a query and a list of
    documents (strings or {text: ...} objects), returns results sorted
    by relevance score descending.
    """
    global _rerank_engine

    try:
        model_name = request.model

        # If a reranker model was pre-configured at startup, only allow that model
        if _rerank_model_locked is not None and model_name != _rerank_model_locked:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Reranker model '{model_name}' is not available. "
                    f"This server was started with --rerank-model {_rerank_model_locked}. "
                    f"Only '{_rerank_model_locked}' can be used for reranking. "
                    f"Restart the server with a different --rerank-model to use '{model_name}'."
                ),
            )

        # Validate query
        if not request.query or not request.query.strip():
            raise HTTPException(status_code=400, detail="Query must not be empty")

        # Validate documents
        if not request.documents:
            raise HTTPException(
                status_code=400, detail="Documents list must not be empty"
            )

        # Validate top_n
        if request.top_n is not None and request.top_n > len(request.documents):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"top_n ({request.top_n}) must not exceed the number of "
                    f"documents ({len(request.documents)})"
                ),
            )

        # Require --rerank-model at startup; no unconstrained lazy loading
        if _rerank_engine is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No reranker model loaded. Start the server with "
                    "--rerank-model to enable the /v1/rerank endpoint."
                ),
            )

        # Extract text from documents (handle both string and object formats)
        doc_texts = []
        original_docs = []
        for doc in request.documents:
            if isinstance(doc, str):
                doc_texts.append(doc)
                original_docs.append({"text": doc})
            elif isinstance(doc, dict) and "text" in doc:
                doc_texts.append(doc["text"])
                original_docs.append(doc)
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Each document must be a string or an object with a 'text' field. "
                        f"Got: {type(doc).__name__}"
                    ),
                )

        start_time = time.perf_counter()

        # Run scoring off the event loop with concurrency limit.
        # score_pairs returns (scores, total_tokens) from the same
        # tokenization pass used for scoring — no double tokenization.
        import asyncio

        async with _rerank_engine._semaphore:
            scores, total_tokens = await asyncio.to_thread(
                _rerank_engine.score_pairs, request.query, doc_texts
            )

        elapsed = time.perf_counter() - start_time
        logger.info(
            f"Rerank: {len(doc_texts)} documents, {total_tokens} tokens in {elapsed:.2f}s"
        )

        # Build results with original index and optional document
        results = []
        for i, score in enumerate(scores):
            result = RerankResult(
                index=i,
                relevance_score=score,
                document=original_docs[i] if request.return_documents else None,
            )
            results.append(result)

        # Sort by relevance score descending
        results.sort(key=lambda r: r.relevance_score, reverse=True)

        # Apply top_n limit
        if request.top_n is not None:
            results = results[: request.top_n]

        return RerankResponse(
            model=model_name,
            results=results,
            usage=RerankUsage(total_tokens=total_tokens),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Reranking failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# MCP Endpoints
# =============================================================================


@app.get("/v1/mcp/tools", dependencies=[Depends(verify_api_key)])
async def list_mcp_tools() -> MCPToolsResponse:
    """List all available MCP tools."""
    if _mcp_manager is None:
        return MCPToolsResponse(tools=[], count=0)

    tools = []
    for tool in _mcp_manager.get_all_tools():
        tools.append(
            MCPToolInfo(
                name=tool.full_name,
                description=tool.description,
                server=tool.server_name,
                parameters=tool.input_schema,
            )
        )

    return MCPToolsResponse(tools=tools, count=len(tools))


@app.get("/v1/mcp/servers", dependencies=[Depends(verify_api_key)])
async def list_mcp_servers() -> MCPServersResponse:
    """Get status of all MCP servers."""
    if _mcp_manager is None:
        return MCPServersResponse(servers=[])

    servers = []
    for status in _mcp_manager.get_server_status():
        servers.append(
            MCPServerInfo(
                name=status.name,
                state=status.state.value,
                transport=status.transport.value,
                tools_count=status.tools_count,
                error=status.error,
            )
        )

    return MCPServersResponse(servers=servers)


@app.post("/v1/mcp/execute", dependencies=[Depends(verify_api_key)])
async def execute_mcp_tool(request: MCPExecuteRequest) -> MCPExecuteResponse:
    """Execute an MCP tool."""
    global _mcp_executor

    if _mcp_manager is None:
        raise HTTPException(
            status_code=503, detail="MCP not configured. Start server with --mcp-config"
        )

    if _mcp_executor is None:
        from vllm_mlx.mcp import ToolExecutor

        _mcp_executor = ToolExecutor(_mcp_manager)

    tool_call = {
        "id": f"mcp-{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {
            "name": request.tool_name,
            "arguments": request.arguments,
        },
    }
    result, _ = (await _mcp_executor.execute_tool_calls([tool_call], parallel=False))[0]

    return MCPExecuteResponse(
        tool_name=result.tool_name,
        content=result.content,
        is_error=result.is_error,
        error_message=result.error_message,
    )


# =============================================================================
# Audio Endpoints
# =============================================================================

# Global audio engines (lazy loaded)
_stt_engine = None
_tts_engine = None


@app.post("/v1/audio/transcriptions", dependencies=[Depends(verify_api_key)])
async def create_transcription(
    file: UploadFile,
    model: str = "whisper-large-v3",
    language: str | None = None,
    response_format: str = "json",
):
    """
    Transcribe audio to text (OpenAI Whisper API compatible).

    Supported models:
    - whisper-large-v3 (multilingual, best quality)
    - whisper-large-v3-turbo (faster)
    - whisper-medium, whisper-small (lighter)
    - parakeet-tdt-0.6b-v2 (English, fastest)
    """
    global _stt_engine
    tracker = _metrics.track_inference("audio_transcriptions", stream=False)

    try:
        from .audio.stt import STTEngine  # Lazy import - optional feature

        model_name = resolve_stt_model_name(model)

        # Load engine if needed
        if _stt_engine is None or _stt_engine.model_name != model_name:
            _stt_engine = STTEngine(model_name)
            _stt_engine.load()

        # Stream uploaded file to disk under a hard size cap.
        tmp_path = await save_upload_with_limit(
            file,
            max_bytes=_max_audio_upload_bytes,
            default_suffix=".wav",
        )

        try:
            result = _stt_engine.transcribe(tmp_path, language=language)
        finally:
            os.unlink(tmp_path)

        if response_format == "text":
            tracker.finish(result="success")
            return result.text

        tracker.finish(result="success")
        return {
            "text": result.text,
            "language": result.language,
            "duration": result.duration,
        }

    except ImportError:
        tracker.finish(result="error")
        raise HTTPException(
            status_code=503,
            detail="mlx-audio not installed. Install with: pip install mlx-audio",
        )
    except HTTPException as exc:
        tracker.finish(result=_metrics_result_from_status(exc.status_code))
        raise
    except Exception as e:
        tracker.finish(result="error")
        _log_and_raise_internal_error(
            "Transcription failed",
            e,
            "Transcription failed",
        )


@app.post("/v1/audio/speech", dependencies=[Depends(verify_api_key)])
async def create_speech(
    model: str = "kokoro",
    input: str = "",
    voice: str = "af_heart",
    speed: float = 1.0,
    response_format: str = "wav",
):
    """
    Generate speech from text (OpenAI TTS API compatible).

    Supported models:
    - kokoro (fast, lightweight)
    - chatterbox (multilingual, expressive)
    - vibevoice (realtime)
    - voxcpm (Chinese/English)
    """
    global _tts_engine
    tracker = _metrics.track_inference("audio_speech", stream=False)

    try:
        from .audio.tts import TTSEngine  # Lazy import - optional feature

        model_name = resolve_tts_model_name(model)
        validate_tts_input_length(input, max_chars=_max_tts_input_chars)

        # Load engine if needed
        if _tts_engine is None or _tts_engine.model_name != model_name:
            _tts_engine = TTSEngine(model_name)
            _tts_engine.load()

        audio = _tts_engine.generate(input, voice=voice, speed=speed)
        audio_bytes = _tts_engine.to_bytes(audio, format=response_format)

        content_type = (
            "audio/wav" if response_format == "wav" else f"audio/{response_format}"
        )
        tracker.finish(result="success")
        return Response(content=audio_bytes, media_type=content_type)

    except ImportError:
        tracker.finish(result="error")
        raise HTTPException(
            status_code=503,
            detail="mlx-audio not installed. Install with: pip install mlx-audio",
        )
    except HTTPException as exc:
        tracker.finish(result=_metrics_result_from_status(exc.status_code))
        raise
    except Exception as e:
        tracker.finish(result="error")
        _log_and_raise_internal_error(
            "TTS generation failed",
            e,
            "Speech generation failed",
        )


@app.get("/v1/audio/voices", dependencies=[Depends(verify_api_key)])
async def list_voices(model: str = "kokoro"):
    """List available voices for a TTS model."""
    from .audio.tts import CHATTERBOX_VOICES, KOKORO_VOICES

    if "kokoro" in model.lower():
        return {"voices": KOKORO_VOICES}
    elif "chatterbox" in model.lower():
        return {"voices": CHATTERBOX_VOICES}
    else:
        return {"voices": ["default"]}


# =============================================================================
# Streaming disconnect detection
# =============================================================================


async def _ensure_sse_terminal(
    generator: AsyncIterator[str],
    terminal_frame: str,
    error_frame: Callable[[Exception], str] = _openai_sse_error_frame,
) -> AsyncIterator[str]:
    """Guarantee that *terminal_frame* is emitted exactly once at the end of
    *generator*, even if the generator raises mid-stream.

    If the inner generator already yields the terminal frame on its happy path,
    the wrapper detects it and avoids double-emission.  If the generator raises
    before reaching the terminal, the wrapper first emits ``error_frame(exc)``
    so the client can tell the failure from a normal end of stream (the HTTP
    status is already 200 by then), then the terminal frame in ``finally``.
    """
    emitted = False
    try:
        async for chunk in generator:
            if chunk == terminal_frame:
                emitted = True
            yield chunk
    except Exception as e:
        logger.error(f"Streaming error, ensuring terminal frame: {e}")
        if not emitted:
            yield error_frame(e)
    finally:
        if not emitted:
            yield terminal_frame


async def _collect_stream_chunks(generator: AsyncIterator[str]) -> list[str]:
    """Collect a structured-output stream before exposing a success response."""
    return [chunk async for chunk in generator]


async def _build_chat_streaming_response(
    engine,
    messages,
    request,
    raw_request,
    metrics_tracker,
    chat_kwargs,
    total_timeout,
    deadline,
    *,
    thinking_processor=None,
) -> tuple[StreamingResponse | Response, bool]:
    """Build a chat stream and report whether caller cleanup remains required."""
    stream_generator = stream_chat_completion(
        engine,
        messages,
        request,
        metrics_tracker=metrics_tracker,
        thinking_processor=thinking_processor,
        **chat_kwargs,
    )
    if _response_format_type(request.response_format) in (
        "json_object",
        "json_schema",
    ):
        chunks = await _wait_with_disconnect(
            _collect_stream_chunks(stream_generator),
            raw_request,
            timeout=_remaining_request_timeout(total_timeout, deadline),
            timeout_detail_seconds=total_timeout,
        )
        if chunks is None:
            return Response(status_code=499), True
        return StreamingResponse(iter(chunks), media_type="text/event-stream"), True

    response = StreamingResponse(
        _disconnect_guard(
            _ensure_sse_terminal(stream_generator, "data: [DONE]\n\n"),
            raw_request,
            cleanup=_make_release_cleanup(raw_request),
            timeout=total_timeout,
        ),
        media_type="text/event-stream",
    )
    return response, False


def _record_structured_stream_content(
    parts: list[str], content: str, enabled: bool, tool_calls_detected: bool
) -> None:
    if content and enabled and not tool_calls_detected:
        parts.append(content)


def _validate_structured_stream(
    request: ChatCompletionRequest,
    content_parts: list[str],
    tool_calls_detected: bool,
) -> None:
    if request.response_format is not None and not tool_calls_detected:
        _apply_response_format_or_raise("".join(content_parts), request.response_format)


def _find_uvicorn_cycle(obj, depth=0, visited=None):
    """Walk through middleware wrappers to find uvicorn's RequestResponseCycle.

    This relies on uvicorn's internal ``RequestResponseCycle.disconnected``
    attribute and Starlette's middleware closure layout.  Tested against
    uvicorn 0.34-0.40 and starlette 0.44-0.46.  If either changes the
    internal layout, this function returns None and disconnect detection
    silently falls back to timeout-only behaviour.
    """
    if depth > 8:
        return None
    if visited is None:
        visited = set()
    obj_id = id(obj)
    if obj_id in visited:
        return None
    visited.add(obj_id)

    # Direct hit: object has 'disconnected' bool attr (RequestResponseCycle)
    if hasattr(obj, "disconnected") and isinstance(getattr(obj, "disconnected"), bool):
        return obj

    # Check __self__ of bound methods
    self_obj = getattr(obj, "__self__", None)
    if self_obj is not None:
        result = _find_uvicorn_cycle(self_obj, depth + 1, visited)
        if result:
            return result

    # Check _receive attribute (Starlette Request -> inner receive)
    inner = getattr(obj, "_receive", None)
    if inner is not None:
        result = _find_uvicorn_cycle(inner, depth + 1, visited)
        if result:
            return result

    # Check closure cells (BaseHTTPMiddleware wrappers)
    if hasattr(obj, "__closure__") and obj.__closure__:
        for cell in obj.__closure__:
            try:
                val = cell.cell_contents
                result = _find_uvicorn_cycle(val, depth + 1, visited)
                if result:
                    return result
            except ValueError:
                pass

    return None


def _is_client_disconnected(raw_request: Request) -> bool:
    """Reliable client disconnect check.

    Starlette's ``is_disconnected()`` uses an immediately-cancelled
    ``anyio.CancelScope`` which prevents the ASGI ``receive()`` from
    executing — so it always returns False for non-streaming requests.

    This function bypasses Starlette and reads uvicorn's internal
    ``disconnected`` flag directly from the ``RequestResponseCycle``,
    walking through any middleware wrappers via closures.
    """
    if getattr(raw_request, "_is_disconnected", False):
        return True
    # Cache the cycle reference on the request for fast subsequent checks
    cycle = getattr(raw_request, "_uvicorn_cycle", None)
    if cycle is None:
        receive = getattr(raw_request, "_receive", None)
        if receive is None:
            return False
        cycle = _find_uvicorn_cycle(receive)
        # Cache even if None (to avoid repeated searches)
        setattr(raw_request, "_uvicorn_cycle", cycle)
    if cycle is not None and cycle.disconnected:
        raw_request._is_disconnected = True
        return True
    return False


async def _disconnect_guard(
    generator: AsyncIterator[str],
    raw_request: Request,
    poll_interval: float = 0.5,
    heartbeat_interval: float = 5.0,
    cleanup=None,
    timeout: float | None = None,
) -> AsyncIterator[str]:
    """Wrap streaming generator to abort on client disconnect.

    Uses asyncio racing: each __anext__() on the inner generator is
    raced against a disconnect poller.  When neither completes within
    ``heartbeat_interval`` seconds, an SSE comment is yielded as a
    heartbeat.  This forces an ASGI write which triggers broken-pipe
    detection — without heartbeats, ``is_disconnected()`` stays False
    during long prefill because no data is written to the socket.

    If *timeout* is set, it bounds inactivity from the inner generator,
    not the total stream lifetime. A stream that continues to produce
    chunks must be allowed to complete even when generation takes longer
    than the configured interval. Heartbeats force ASGI writes to detect a
    disconnected client, but do not count as generator progress.

    On disconnect, the cancellation propagates to stream_outputs()
    finally-block → abort_request() → abort_prefill().
    """
    import time as _time

    _t0 = _time.monotonic()

    def _elapsed():
        return f"{_time.monotonic() - _t0:.1f}s"

    _chunk_timeout = timeout or _default_timeout

    logger.info(
        f"[disconnect_guard] START poll={poll_interval}s heartbeat={heartbeat_interval}s "
        f"chunk_timeout={_chunk_timeout:.0f}s"
    )

    async def _wait_disconnect():
        poll_count = 0
        while True:
            await asyncio.sleep(poll_interval)
            poll_count += 1
            is_disc = _is_client_disconnected(raw_request)
            if poll_count % 10 == 0 or is_disc:
                logger.info(
                    f"[disconnect_guard] poll #{poll_count} "
                    f"disconnected={is_disc} elapsed={_elapsed()}"
                )
            if is_disc:
                return

    chunk_count = 0
    heartbeat_count = 0
    last_chunk_at = _t0
    disconnect_task: asyncio.Task | None = None
    anext_task: asyncio.Task | None = None
    try:
        aiter = generator.__aiter__()
        disconnect_task = asyncio.create_task(_wait_disconnect())
        anext_task = None
        while True:
            idle_seconds = _time.monotonic() - last_chunk_at
            if idle_seconds >= _chunk_timeout:
                logger.warning(
                    f"[disconnect_guard] OUTPUT INACTIVITY TIMEOUT after "
                    f"{idle_seconds:.1f}s without a generator chunk, "
                    f"{chunk_count} chunks, {heartbeat_count} heartbeats, "
                    f"elapsed={_elapsed()}"
                )
                if anext_task and not anext_task.done():
                    anext_task.cancel()
                    try:
                        await anext_task
                    except (asyncio.CancelledError, StopAsyncIteration):
                        pass
                break

            if anext_task is None:
                anext_task = asyncio.ensure_future(aiter.__anext__())

            done, _ = await asyncio.wait(
                [anext_task, disconnect_task],
                return_when=asyncio.FIRST_COMPLETED,
                timeout=min(heartbeat_interval, _chunk_timeout - idle_seconds),
            )

            if disconnect_task in done:
                logger.info(
                    f"[disconnect_guard] CLIENT DISCONNECTED after "
                    f"{chunk_count} chunks, {heartbeat_count} heartbeats, "
                    f"elapsed={_elapsed()}"
                )
                anext_task.cancel()
                try:
                    await anext_task
                except (asyncio.CancelledError, StopAsyncIteration):
                    pass
                break

            if anext_task in done:
                try:
                    chunk = anext_task.result()
                except StopAsyncIteration:
                    logger.info(
                        f"[disconnect_guard] generator exhausted normally, "
                        f"{chunk_count} chunks, elapsed={_elapsed()}"
                    )
                    break
                except Exception as exc:
                    logger.error(
                        f"[disconnect_guard] generator raised {type(exc).__name__}: {exc}, "
                        f"after {chunk_count} chunks, elapsed={_elapsed()}"
                    )
                    break
                chunk_count += 1
                last_chunk_at = _time.monotonic()
                if chunk_count == 1:
                    logger.info(
                        f"[disconnect_guard] first chunk arrived, elapsed={_elapsed()}"
                    )
                yield chunk
                anext_task = None
                continue

            # Timeout — no chunk and no disconnect detected yet.
            # Send SSE comment as heartbeat to force an ASGI write.
            # If the client has disconnected, this write will fail and
            # the next is_disconnected() poll will return True.
            heartbeat_count += 1
            yield ": heartbeat\n\n"

    except GeneratorExit:
        logger.info(
            f"[disconnect_guard] GeneratorExit after {chunk_count} chunks, elapsed={_elapsed()}"
        )
    finally:
        if disconnect_task and not disconnect_task.done():
            disconnect_task.cancel()
        if anext_task and not anext_task.done():
            anext_task.cancel()
        # Close the generator so that stream_outputs() finally-block fires
        # abort_request(), removing the request from the scheduler.
        # We defer the close by 0.5s to avoid a Metal thread-safety race:
        # scheduler.step() runs in run_in_executor and may be mid-eval —
        # closing the generator immediately could trigger mlx::core::eval
        # on the main thread concurrently → Metal assertion failure.
        _gen_to_close = aiter

        async def _deferred_generator_close():
            await asyncio.sleep(0.5)
            try:
                await _gen_to_close.aclose()
            except Exception as _exc:
                logger.debug(
                    f"[disconnect_guard] deferred aclose raised "
                    f"{type(_exc).__name__}: {_exc}"
                )

        asyncio.create_task(_deferred_generator_close())
        if cleanup is not None:
            result = cleanup()
            if asyncio.iscoroutine(result):
                await result
        logger.info(
            f"[disconnect_guard] CLEANUP done, {chunk_count} chunks, "
            f"{heartbeat_count} heartbeats, elapsed={_elapsed()}"
        )


_AwaitedResult = TypeVar("_AwaitedResult")


async def _wait_with_disconnect(
    coro: Awaitable[_AwaitedResult],
    raw_request: Request,
    timeout: float,
    poll_interval: float = 0.5,
    timeout_detail_seconds: float | None = None,
    cleanup_result: Callable[[_AwaitedResult], Awaitable[None]] | None = None,
) -> _AwaitedResult | None:
    """Run a coroutine with both timeout and client disconnect detection.

    For non-streaming requests where _disconnect_guard() can't be used.
    Races the coroutine against a disconnect poller, same pattern as
    _disconnect_guard but for awaitable (non-generator) coroutines.
    """
    import time as _time

    _t0 = _time.monotonic()

    task = asyncio.ensure_future(coro)

    async def _wait_disconnect():
        poll_count = 0
        while True:
            await asyncio.sleep(poll_interval)
            poll_count += 1
            is_disc = _is_client_disconnected(raw_request)
            if poll_count % 10 == 0 or is_disc:
                logger.info(
                    f"[disconnect_guard] poll #{poll_count} "
                    f"disconnected={is_disc} elapsed={_time.monotonic() - _t0:.1f}s"
                )
            if is_disc:
                return

    disconnect_task = asyncio.create_task(_wait_disconnect())

    try:
        done, _ = await asyncio.wait(
            [task, disconnect_task],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if not done:
            # Timeout
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            raise HTTPException(
                status_code=504,
                detail=(
                    "Request timed out after "
                    f"{(timeout_detail_seconds or timeout):.1f} seconds"
                ),
            )

        if disconnect_task in done:
            # Client disconnected
            logger.info(
                f"[disconnect_guard] CLIENT DISCONNECTED (non-stream) "
                f"elapsed={_time.monotonic() - _t0:.1f}s"
            )
            if task in done:
                try:
                    result = task.result()
                except (asyncio.CancelledError, Exception):
                    pass
                else:
                    if cleanup_result is not None:
                        cleanup = cleanup_result(result)
                        if asyncio.iscoroutine(cleanup):
                            await cleanup
            else:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            return None  # Signal to caller that client disconnected

        # Task completed
        return task.result()

    finally:
        if not disconnect_task.done():
            disconnect_task.cancel()
        if not task.done():
            task.cancel()


def _start_request_budget(timeout: float | None) -> tuple[float, float]:
    """Return the total timeout and absolute deadline for a request."""
    total_timeout = timeout or _default_timeout
    return total_timeout, time.monotonic() + total_timeout


def _remaining_request_timeout(total_timeout: float, deadline: float) -> float:
    """Compute remaining request budget or raise the standard timeout error."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise HTTPException(
            status_code=504,
            detail=f"Request timed out after {total_timeout:.1f} seconds",
        )
    return remaining


_active_request_contexts: dict[int, RequestModelContext] = {}


async def _acquire_default_engine_for_request(
    raw_request: Request,
    *,
    total_timeout: float,
    deadline: float,
    count_activity: bool = True,
    model: str | None = None,
) -> BaseEngine | None:
    """Acquire the engine for a request, using the model registry when active.

    When ``_model_manager`` is set (registry mode), acquires the engine for the
    requested *model* via ``_acquire_request_model``.  The resulting
    ``RequestModelContext`` is stashed in ``_active_request_contexts`` keyed by
    ``id(raw_request)`` so that the matching ``_release_default_engine`` call
    can release the lease.

    In single-model mode the behaviour is unchanged.
    """
    if _model_manager is not None and model is not None:

        async def _registry_acquire() -> BaseEngine:
            ctx = await _acquire_request_model(model)
            if raw_request is not None:
                _active_request_contexts[id(raw_request)] = ctx
            return ctx.engine

        async def _registry_cleanup(_result):
            ctx = _active_request_contexts.pop(id(raw_request), None)
            if ctx is not None:
                await ctx.release()

        if raw_request is None:
            return await _registry_acquire()

        return await _wait_with_disconnect(
            _registry_acquire(),
            raw_request,
            timeout=_remaining_request_timeout(total_timeout, deadline),
            timeout_detail_seconds=total_timeout,
            cleanup_result=lambda _r: _registry_cleanup(_r),
        )

    if count_activity:
        acquire_coro = _acquire_default_engine()
        cleanup = lambda _result: _release_default_engine()
    else:
        acquire_coro = _acquire_default_engine(count_activity=False)
        cleanup = lambda _result: _release_default_engine(count_activity=False)

    if raw_request is None:
        return await acquire_coro

    return await _wait_with_disconnect(
        acquire_coro,
        raw_request,
        timeout=_remaining_request_timeout(total_timeout, deadline),
        timeout_detail_seconds=total_timeout,
        cleanup_result=cleanup,
    )


async def _release_engine_for_request(
    raw_request: Request | None, *, count_activity: bool = True
) -> None:
    """Release the engine acquired for this request.

    In registry mode, releases the model lease stashed by
    ``_acquire_default_engine_for_request``.  In single-model mode, falls
    through to the default release path.  ``count_activity`` must match the
    flag used on the matching acquire so idle-unload accounting stays correct.
    """
    if raw_request is not None:
        ctx = _active_request_contexts.pop(id(raw_request), None)
        if ctx is not None:
            await ctx.release()
            return
    await _release_default_engine(count_activity=count_activity)


def _make_release_cleanup(raw_request: Request | None):
    """Return a cleanup callable suitable for ``_disconnect_guard``."""
    if _model_manager is not None and raw_request is not None:

        async def _cleanup():
            ctx = _active_request_contexts.pop(id(raw_request), None)
            if ctx is not None:
                await ctx.release()
            else:
                await _release_default_engine()

        return _cleanup
    return _release_default_engine


# =============================================================================
# Completion Endpoints
# =============================================================================


@app.post(
    "/v1/completions", dependencies=[Depends(verify_api_key), Depends(check_rate_limit)]
)
async def create_completion(request: CompletionRequest, raw_request: Request):
    """Create a text completion."""
    _validate_model_name(request.model)
    effective_max_tokens = _resolve_request_max_tokens(request.max_tokens)
    _validate_request_sampling(request)
    tracker = _metrics.track_inference("completions", stream=request.stream)

    # Handle single prompt or list of prompts
    prompts = request.prompt if isinstance(request.prompt, list) else [request.prompt]
    total_timeout, deadline = _start_request_budget(request.timeout)

    # --- Detailed request logging ---
    prompt_preview = prompts[0][:200] if prompts else "(empty)"
    prompt_len = sum(len(p) for p in prompts)
    logger.info(
        f"[REQUEST] POST /v1/completions stream={request.stream} "
        f"max_tokens={request.max_tokens} temp={request.temperature} "
        f"top_p={request.top_p} top_k={request.top_k} min_p={request.min_p} "
        f"presence_penalty={request.presence_penalty} "
        f"repetition_penalty={request.repetition_penalty} "
        f"prompt_chars={prompt_len} "
        f"prompt_preview={_sanitize_log_text(prompt_preview, limit=200)}"
    )

    # Resolve repetition penalty for completions
    comp_rep_penalty = request.repetition_penalty

    engine = await _acquire_default_engine_for_request(
        raw_request,
        total_timeout=total_timeout,
        deadline=deadline,
        model=request.model,
    )
    if engine is None:
        return Response(status_code=499)
    release_on_exit = True

    try:
        if request.stream:
            response = StreamingResponse(
                _disconnect_guard(
                    _ensure_sse_terminal(
                        stream_completion(
                            engine,
                            prompts[0],
                            request,
                            effective_max_tokens,
                            repetition_penalty=comp_rep_penalty,
                            metrics_tracker=tracker,
                        ),
                        "data: [DONE]\n\n",
                    ),
                    raw_request,
                    cleanup=_make_release_cleanup(raw_request),
                    timeout=total_timeout,
                ),
                media_type="text/event-stream",
            )
            release_on_exit = False
            return response

        # Non-streaming response with timing and timeout
        start_time = time.perf_counter()
        choices = []
        total_completion_tokens = 0
        total_prompt_tokens = 0
        for i, prompt in enumerate(prompts):
            generate_kwargs: CompletionGenerationKwargs = {
                "prompt": prompt,
                "max_tokens": effective_max_tokens,
                "temperature": _resolve_temperature(request.temperature),
                "top_p": _resolve_top_p(request.top_p),
                "top_k": _resolve_top_k(request.top_k),
                "min_p": _resolve_min_p(request.min_p),
                "presence_penalty": _resolve_presence_penalty(request.presence_penalty),
                "stop": request.stop,
            }
            generate_kwargs["repetition_penalty"] = _resolve_repetition_penalty(
                comp_rep_penalty
            )
            if request.specprefill is not None:
                generate_kwargs["specprefill"] = request.specprefill
            if request.specprefill_keep_pct is not None:
                generate_kwargs["specprefill_keep_pct"] = request.specprefill_keep_pct
            specprefill_backbone_pct = getattr(
                request, "specprefill_backbone_pct", None
            )
            if specprefill_backbone_pct is not None:
                generate_kwargs["specprefill_backbone_pct"] = specprefill_backbone_pct
            mllm_draft = getattr(request, "mllm_draft", None)
            if mllm_draft is not None:
                generate_kwargs["mllm_draft"] = mllm_draft
            try:
                if raw_request is None:
                    output = await engine.generate(**generate_kwargs)
                else:
                    output = await _wait_with_disconnect(
                        engine.generate(**generate_kwargs),
                        raw_request,
                        timeout=_remaining_request_timeout(total_timeout, deadline),
                        timeout_detail_seconds=total_timeout,
                    )
                _raise_if_generation_error(output)
            except HTTPException as exc:
                tracker.finish(result=_metrics_result_from_status(exc.status_code))
                raise
            except EngineBusy as exc:
                tracker.finish(result="busy")
                _raise_engine_busy(exc)
            if output is None:
                tracker.finish(
                    result="client_closed",
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                )
                return Response(status_code=499)  # Client closed request

            choices.append(
                CompletionChoice(
                    index=i,
                    text=output.text,
                    finish_reason=output.finish_reason,
                )
            )
            total_completion_tokens += output.completion_tokens
            total_prompt_tokens += (
                output.prompt_tokens if hasattr(output, "prompt_tokens") else 0
            )

        elapsed = time.perf_counter() - start_time
        tokens_per_sec = total_completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Completion: {total_prompt_tokens} prompt + {total_completion_tokens} completion tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        tracker.finish(
            result="success",
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
        )
        return CompletionResponse(
            model=_response_model_name(request.model),
            choices=choices,
            usage=Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
        )
    finally:
        if release_on_exit:
            await _release_engine_for_request(raw_request)


@app.post(
    "/v1/chat/completions",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):
    """
    Create a chat completion (supports multimodal content for VLM models).

    OpenAI-compatible multimodal format for images:
    ```json
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": "https://..."}}
        ]
    }]
    ```

    Video support:
    ```json
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What happens in this video?"},
            {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
        ]
    }]
    ```

    Structured output (JSON mode):
    ```json
    response_format={"type": "json_object"}
    ```

    Structured output (JSON Schema):
    ```json
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "my_schema",
            "schema": {"type": "object", "properties": {...}}
        }
    }
    ```
    """
    _validate_model_name(request.model)
    _validate_muse_glimmer_tool_names(request.tools)
    effective_max_tokens = _resolve_request_max_tokens(request.max_tokens)
    _validate_request_sampling(request)
    _raise_if_outlines_response_format_requested(request.response_format)
    await _preflight_response_format_backend(raw_request)
    tracker = _metrics.track_inference("chat_completions", stream=request.stream)
    total_timeout, deadline = _start_request_budget(request.timeout)

    # --- Detailed request logging ---
    n_msgs = len(request.messages)
    msg_roles = [m.role for m in request.messages]
    total_chars = 0
    last_user_preview = ""
    for m in request.messages:
        content = m.content if isinstance(m.content, str) else str(m.content)
        total_chars += len(content)
        if m.role == "user":
            last_user_preview = content[:300]
    n_tools = len(request.tools) if request.tools else 0
    logger.info(
        f"[REQUEST] POST /v1/chat/completions stream={request.stream} "
        f"model={request.model!r} max_tokens={request.max_tokens} "
        f"temp={request.temperature} top_p={request.top_p} "
        f"top_k={request.top_k} min_p={request.min_p} "
        f"presence_penalty={request.presence_penalty} "
        f"repetition_penalty={request.repetition_penalty} "
        f"msgs={n_msgs} roles={msg_roles} "
        f"total_chars={total_chars} tools={n_tools} "
        f"response_format={request.response_format}"
    )
    logger.info(
        "[REQUEST] last user message preview: %s",
        _sanitize_log_text(last_user_preview, limit=300),
    )

    engine = await _acquire_default_engine_for_request(
        raw_request,
        total_timeout=total_timeout,
        deadline=deadline,
        model=request.model,
    )
    if engine is None:
        return Response(status_code=499)

    release_on_exit = True
    try:
        try:
            prepared = _prepare_chat_completion_invocation(
                engine,
                request,
                effective_max_tokens,
            )
        except UnsafeRemoteURLError as exc:
            tracker.finish(result="client_error")
            _raise_remote_media_http_error(exc)

        if request.stream:
            response, release_on_exit = await _build_chat_streaming_response(
                engine,
                prepared.messages,
                request,
                raw_request,
                tracker,
                prepared.chat_kwargs,
                total_timeout,
                deadline,
                thinking_processor=prepared.thinking_processor,
            )
            return response

        start_time = time.perf_counter()

        try:
            output = await _wait_with_disconnect(
                engine.chat(messages=prepared.messages, **prepared.chat_kwargs),
                raw_request,
                timeout=_remaining_request_timeout(total_timeout, deadline),
                timeout_detail_seconds=total_timeout,
            )
            _raise_if_generation_error(output)
        except HTTPException as exc:
            tracker.finish(result=_metrics_result_from_status(exc.status_code))
            raise
        except EngineBusy as exc:
            tracker.finish(result="busy")
            _raise_engine_busy(exc)
        if output is None:
            tracker.finish(result="client_closed")
            return Response(status_code=499)  # Client closed request

        elapsed = time.perf_counter() - start_time
        tokens_per_sec = output.completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Chat completion: {output.completion_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        reasoning_text, cleaned_text, tool_calls = _extract_reasoning_and_tool_calls(
            output.text,
            request,
            allow_reasoning=not _thinking_disabled(request, prepared.chat_kwargs),
            engine=engine,
        )

        # Process response_format if specified (after reasoning parser cleaned the text)
        if prepared.response_format and not tool_calls:
            json_input = cleaned_text or (
                "" if _has_gemma4_bare_channel_end(output.text) else output.text
            )
            try:
                cleaned_text = _apply_response_format_or_raise(
                    json_input,
                    prepared.response_format,
                    ensure_ascii=False,
                )
            except HTTPException as exc:
                if prepared.json_logits_processor is not None:
                    logger.error(
                        "Constrained decoding produced invalid JSON: %s", exc.detail
                    )
                else:
                    logger.warning("JSON validation failed: %s", exc.detail)
                raise

        # Determine finish reason
        finish_reason = "tool_calls" if tool_calls else output.finish_reason

        tracker.finish(
            result="success",
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
        )
        return ChatCompletionResponse(
            model=_response_model_name(request.model),
            choices=[
                ChatCompletionChoice(
                    message=AssistantMessage(
                        content=(
                            clean_output_text(cleaned_text) if cleaned_text else None
                        ),
                        reasoning_content=reasoning_text,
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                total_tokens=output.prompt_tokens + output.completion_tokens,
            ),
            generation_metadata=_generation_metadata(
                prepared.thinking_processor, output
            ),
        )
    finally:
        if release_on_exit:
            await _release_engine_for_request(raw_request)


def _normalize_messages(messages: list[dict]) -> list[dict]:
    """Normalize message roles and merge consecutive same-role messages.

    1. Maps non-standard roles to standard ones (e.g. ``developer`` -> ``system``).
    2. Merges consecutive same-role messages to satisfy chat template constraints
       (Qwen 3.5, Llama, etc. require alternating roles).

    Only merges when both messages have string content. Messages with list
    content (multimodal) are left as-is to preserve image/video attachments.
    Tool results and assistant tool calls retain their individual identities.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.

    Returns:
        New list with normalized roles and consecutive same-role messages merged.
    """
    # OpenAI Responses API uses "developer" instead of "system".
    # Map it so chat templates don't fail and fall back to raw prefill.
    _ROLE_MAP = {"developer": "system"}

    if not messages:
        return messages

    merged = [messages[0].copy()]
    if merged[0]["role"] in _ROLE_MAP:
        merged[0]["role"] = _ROLE_MAP[merged[0]["role"]]
    for msg in messages[1:]:
        prev = merged[-1]
        role = _ROLE_MAP.get(msg["role"], msg["role"])
        if (
            role == prev["role"]
            and role in ("system", "user", "assistant")
            and not prev.get("tool_calls")
            and not msg.get("tool_calls")
            and isinstance(prev.get("content"), str)
            and isinstance(msg.get("content"), str)
        ):
            # Merge string content with double newline separator
            prev["content"] = prev["content"] + "\n\n" + msg["content"]
            logger.debug(
                f"Merged consecutive {role} messages "
                f"({len(prev['content'])} chars total)"
            )
        else:
            copy = msg.copy()
            copy["role"] = role
            merged.append(copy)

    mapped_roles = sum(1 for m in messages if m["role"] in _ROLE_MAP)
    merged_count = len(messages) - len(merged)
    if mapped_roles or merged_count:
        parts = []
        if mapped_roles:
            parts.append(f"mapped {mapped_roles} role(s)")
        if merged_count:
            parts.append(f"merged {len(messages)} -> {len(merged)}")
        logger.info(f"Normalized messages: {', '.join(parts)}")

    return merged


def _get_engine_tokenizer(engine) -> "ToolParserTokenizer | None":
    """
    Return the tokenizer backing ``engine``, if exposed.

    Different engine classes store the tokenizer under different attributes.
    We try the common ones and return ``None`` if nothing matches, so that
    optional features like constrained decoding can degrade gracefully.
    """
    for attr in ("_tokenizer", "tokenizer", "_processor", "processor"):
        tok: ToolParserTokenizer | None = getattr(engine, attr, None)
        if tok is not None:
            return tok
    return None


@app.post(
    "/v1/responses",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_response(request: ResponsesRequest, raw_request: Request):
    """Create a Responses API response."""
    if _is_outlines_backend_selector(request.text.format.type):
        raise HTTPException(
            status_code=422,
            detail=_OUTLINES_BACKEND_UNAVAILABLE_DETAIL,
        )
    _validate_request_sampling(request)
    await _preflight_response_format_backend(raw_request)
    try:
        if request.stream:
            _validate_model_name(request.model)
            _validate_muse_glimmer_tool_names(request.tools)
            chat_request = _responses_request_to_chat_request(request)
            _validate_responses_media(chat_request.messages)
            return StreamingResponse(
                _disconnect_guard(_ensure_responses_terminal(request), raw_request),
                media_type="text/event-stream",
            )

        response_object, _persisted_messages = await _run_responses_request(
            request, raw_request
        )
    except UnsafeRemoteURLError as exc:
        _raise_remote_media_http_error(exc)

    if response_object is None:
        return Response(status_code=499)

    return response_object


def _get_forced_tool_name(tool_choice) -> str | None:
    """Extract forced tool name from tool_choice, if any.

    Returns the function name when tool_choice is a dict like
    {"type": "function", "function": {"name": "X"}}, or None otherwise.
    """
    if not isinstance(tool_choice, dict):
        return None
    if tool_choice.get("type") != "function":
        return None
    func = tool_choice.get("function")
    if isinstance(func, dict):
        return func.get("name")
    return None


def _apply_forced_tool_choice(tool_choice, tools, messages, chat_kwargs=None):
    """Apply forced tool_choice by filtering tools and injecting instructions.

    Handles:
    - tool_choice={"type":"function","function":{"name":"X"}} -> filter + instruct
    - tool_choice="required" -> instruct model to call at least one tool

    Args:
        tool_choice: The tool_choice value from the request
        tools: List of converted tools for the template
        messages: The message list (will be copied if modified)
        chat_kwargs: Optional dict to modify (e.g. disable thinking)

    Returns:
        Tuple of (tools, messages) - potentially filtered/modified
    """
    if not tools:
        return tools, messages

    forced_name = _get_forced_tool_name(tool_choice)
    if forced_name:
        # Filter tools to only the forced function
        filtered = [t for t in tools if _tool_name(t) == forced_name]
        if not filtered:
            available = [_tool_name(t) for t in tools if _tool_name(t)]
            raise ValueError(
                f"tool_choice function '{forced_name}' not found in tools. "
                f"Available: {available}"
            )
        tools = filtered
        instruction = (
            f"[IMPORTANT INSTRUCTION] You MUST call the `{forced_name}` function. "
            f"Do NOT respond with plain text. Respond ONLY with a tool call to "
            f"`{forced_name}`. This is mandatory."
        )
        messages = _inject_json_instruction(messages, instruction)
        # Disable thinking to prevent model from reasoning its way out
        if chat_kwargs is not None:
            chat_kwargs["enable_thinking"] = False
    elif tool_choice == "required":
        instruction = (
            "[IMPORTANT INSTRUCTION] You MUST call at least one of the available "
            "tools. Do NOT respond with plain text only."
        )
        messages = _inject_json_instruction(messages, instruction)

    return tools, messages


def _tool_name(tool: dict) -> str | None:
    """Extract function name from a tool definition dict."""
    func = tool.get("function")
    if isinstance(func, dict):
        return func.get("name")
    return None


def _inject_json_instruction(messages: list, instruction: str) -> list:
    """
    Inject JSON instruction into messages.

    If a system message exists, append to it. Otherwise, prepend a new system message.
    """
    messages = list(messages)  # Make a copy

    # Find existing system message
    system_idx = None
    for i, msg in enumerate(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        if role == "system":
            system_idx = i
            break

    if system_idx is not None:
        # Append to existing system message
        msg = messages[system_idx]
        if isinstance(msg, dict):
            existing = msg.get("content", "")
            msg["content"] = f"{existing}\n\n{instruction}"
        else:
            existing = getattr(msg, "content", "") or ""
            msg.content = f"{existing}\n\n{instruction}"
    else:
        # Prepend new system message
        messages.insert(0, {"role": "system", "content": instruction})

    return messages


# =============================================================================
# Anthropic Messages API Endpoints
# =============================================================================


def _convert_anthropic_stop_reason(openai_reason: str | None) -> str:
    """Convert OpenAI finish_reason to Anthropic stop_reason."""
    mapping = {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "length": "max_tokens",
        "content_filter": "end_turn",
    }
    return mapping.get(openai_reason or "", "end_turn")


def _prepare_anthropic_endpoint_invocation(
    engine: BaseEngine,
    openai_request: ChatCompletionRequest,
    effective_max_tokens: int,
) -> PreparedChatInvocation:
    """Prepare Anthropic invocation and convert URL-safety errors to 400s."""
    try:
        return _prepare_anthropic_invocation(
            engine,
            openai_request,
            effective_max_tokens,
        )
    except UnsafeRemoteURLError as exc:
        _raise_remote_media_http_error(exc)


@app.post(
    "/v1/messages", dependencies=[Depends(verify_api_key), Depends(check_rate_limit)]
)
async def create_anthropic_message(
    request: Request,
):
    """
    Anthropic Messages API endpoint.

    Translates Anthropic-format requests to OpenAI format, runs inference
    through the existing engine, and converts the response back.

    Supports both streaming and non-streaming modes.
    """
    tracker = _metrics.track_inference("anthropic_messages", stream=False)

    # Parse the raw body to handle Anthropic request format.
    # Some clients (e.g. Claude Code) may send JSON with invalid escape
    # sequences like \s, \d in regex patterns within tool definitions.
    # Python's json.loads is strict per RFC 8259 and rejects these.
    try:
        body = await request.json()
    except json.JSONDecodeError as e:
        if "Invalid \\escape" in str(e):
            raw = await request.body()
            # Replace lone backslashes (not valid JSON escapes) with \\
            body = json.loads(re.sub(rb'\\(?!["\\/bfnrtu])', rb"\\\\", raw))
        else:
            raise
    anthropic_request = AnthropicRequest(**body)

    _validate_model_name(anthropic_request.model)
    _validate_muse_glimmer_tool_names(anthropic_request.tools)
    effective_max_tokens = _resolve_request_max_tokens(anthropic_request.max_tokens)
    _validate_request_sampling(anthropic_request)

    # --- Detailed request logging ---
    n_msgs = len(anthropic_request.messages)
    total_chars = 0
    last_user_preview = ""
    for m in anthropic_request.messages:
        content = m.content if isinstance(m.content, str) else str(m.content)
        total_chars += len(content)
        if m.role == "user":
            last_user_preview = content[:300]
    sys_chars = len(anthropic_request.system) if anthropic_request.system else 0
    n_tools = len(anthropic_request.tools) if anthropic_request.tools else 0
    logger.info(
        f"[REQUEST] POST /v1/messages (anthropic) stream={anthropic_request.stream} "
        f"model={anthropic_request.model!r} max_tokens={anthropic_request.max_tokens} "
        f"msgs={n_msgs} total_chars={total_chars} system_chars={sys_chars} "
        f"tools={n_tools}"
    )
    logger.info(
        "[REQUEST] last user message preview: %s",
        _sanitize_log_text(last_user_preview, limit=300),
    )

    # Convert Anthropic request -> OpenAI request. Conversion errors are
    # client-input errors (e.g. an image block with an empty payload or an
    # unknown source type) and must surface as 400s before any engine is
    # acquired, never as unhandled 500s.
    try:
        openai_request = anthropic_to_openai(anthropic_request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    total_timeout, deadline = _start_request_budget(None)
    engine = await _acquire_default_engine_for_request(
        request,
        total_timeout=total_timeout,
        deadline=deadline,
        model=openai_request.model,
    )
    if engine is None:
        return Response(status_code=499)
    release_on_exit = True

    try:
        # Preparation can reject media URLs after acquisition, so it must
        # share the same lease cleanup as generation failures.
        prepared = _prepare_anthropic_endpoint_invocation(
            engine,
            openai_request,
            effective_max_tokens,
        )
        if anthropic_request.stream:
            anthropic_terminal = (
                f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
            )
            response = StreamingResponse(
                _disconnect_guard(
                    _ensure_sse_terminal(
                        _stream_anthropic_messages(
                            engine,
                            openai_request,
                            anthropic_request,
                            prepared,
                            metrics_tracker=tracker,
                        ),
                        anthropic_terminal,
                        _anthropic_sse_error_frame,
                    ),
                    request,
                    cleanup=_make_release_cleanup(request),
                    timeout=total_timeout,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            release_on_exit = False
            return response

        start_time = time.perf_counter()
        try:
            output = await _wait_with_disconnect(
                engine.chat(messages=prepared.messages, **prepared.chat_kwargs),
                request,
                timeout=_remaining_request_timeout(total_timeout, deadline),
                timeout_detail_seconds=total_timeout,
            )
            _raise_if_generation_error(output)
        except HTTPException as exc:
            tracker.finish(result=_metrics_result_from_status(exc.status_code))
            raise
        if output is None:
            tracker.finish(result="client_closed")
            return Response(status_code=499)  # Client closed request

        elapsed = time.perf_counter() - start_time
        tokens_per_sec = output.completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Anthropic messages: {output.completion_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        reasoning_text, cleaned_text, tool_calls = _extract_reasoning_and_tool_calls(
            output.text,
            openai_request,
            allow_reasoning=(
                not _thinking_disabled(openai_request, prepared.chat_kwargs)
                and (
                    prepared.json_logits_processor is None
                    or isinstance(
                        prepared.json_logits_processor,
                        _ThinkingAwareLogitsProcessor,
                    )
                )
            ),
            engine=engine,
        )

        if prepared.response_format and not tool_calls:
            json_input = cleaned_text or (
                "" if _has_gemma4_bare_channel_end(output.text) else output.text
            )
            try:
                cleaned_text = _apply_response_format_or_raise(
                    json_input,
                    prepared.response_format,
                    ensure_ascii=False,
                )
            except HTTPException as exc:
                if prepared.json_logits_processor is not None:
                    logger.error(
                        "Constrained decoding produced invalid JSON on Anthropic endpoint: %s",
                        exc.detail,
                    )
                else:
                    logger.warning(
                        "JSON validation failed on Anthropic endpoint: %s", exc.detail
                    )
                raise

        # Clean output text
        final_content = None
        if cleaned_text:
            final_content = clean_output_text(cleaned_text)

        # Determine finish reason
        finish_reason = "tool_calls" if tool_calls else output.finish_reason

        # Build Anthropic content blocks directly (with thinking support)
        content_blocks = []

        if reasoning_text:
            content_blocks.append(
                AnthropicResponseContentBlock(type="thinking", thinking=reasoning_text)
            )

        if final_content:
            content_blocks.append(
                AnthropicResponseContentBlock(type="text", text=final_content)
            )

        if tool_calls:
            for tc in tool_calls:
                try:
                    tool_input = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, AttributeError):
                    tool_input = {}
                content_blocks.append(
                    AnthropicResponseContentBlock(
                        type="tool_use",
                        id=tc.id,
                        name=tc.function.name,
                        input=tool_input,
                    )
                )

        if not content_blocks:
            content_blocks.append(AnthropicResponseContentBlock(type="text", text=""))

        stop_reason = _convert_anthropic_stop_reason(
            "tool_calls" if tool_calls else output.finish_reason
        )

        anthropic_response = AnthropicResponse(
            model=_response_model_name(anthropic_request.model),
            content=content_blocks,
            stop_reason=stop_reason,
            usage=AnthropicUsage(
                input_tokens=output.prompt_tokens,
                output_tokens=output.completion_tokens,
            ),
        )
        tracker.finish(
            result="success",
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
        )
        return Response(
            content=anthropic_response.model_dump_json(exclude_none=True),
            media_type="application/json",
        )
    finally:
        if release_on_exit:
            await _release_engine_for_request(request)


@app.post(
    "/v1/messages/count_tokens",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def count_anthropic_tokens(request: Request):
    """
    Count tokens for an Anthropic Messages API request.

    Uses the model's tokenizer for accurate counting.
    Claude Code calls this endpoint for token budgeting.
    Note: Don't parse via AnthropicRequest — count_tokens requests
    from Claude Code don't include max_tokens.
    """
    body = await request.json()
    request_model = body.get("model")
    if isinstance(request_model, str) and request_model:
        _validate_model_name(request_model)
    total_timeout, deadline = _start_request_budget(None)
    engine = await _acquire_default_engine_for_request(
        request,
        total_timeout=total_timeout,
        deadline=deadline,
        count_activity=False,
        model=request_model,
    )
    if engine is None:
        return Response(status_code=499)

    tokenizer = engine.tokenizer
    is_mllm = bool(getattr(engine, "is_mllm", False))

    total_tokens = 0

    try:
        # System message
        system = body.get("system", "")
        if isinstance(system, str) and system:
            total_tokens += len(tokenizer.encode(system))
        elif isinstance(system, list):
            for block in system:
                if isinstance(block, dict):
                    text = block.get("text", "")
                    if text:
                        total_tokens += len(tokenizer.encode(text))

        # Messages
        for msg in body.get("messages", []):
            content = msg.get("content", "")
            if isinstance(content, str):
                if content:
                    total_tokens += len(tokenizer.encode(content))
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text", "")
                        if text:
                            total_tokens += len(tokenizer.encode(text))
                        # Replayed assistant thinking reaches the prompt as
                        # reasoning_content only on the MLLM path; the text-only
                        # path in _prepare_chat_messages drops it.
                        thinking = block.get("thinking", "")
                        if (
                            is_mllm
                            and msg.get("role") == "assistant"
                            and isinstance(thinking, str)
                            and thinking
                        ):
                            total_tokens += len(tokenizer.encode(thinking))
                        # tool_use input
                        if block.get("input"):
                            total_tokens += len(
                                tokenizer.encode(json.dumps(block["input"]))
                            )
                        # tool_result content
                        sub_content = block.get("content", "")
                        if isinstance(sub_content, str) and sub_content:
                            total_tokens += len(tokenizer.encode(sub_content))
                        elif isinstance(sub_content, list):
                            for item in sub_content:
                                if isinstance(item, dict):
                                    item_text = item.get("text", "")
                                    if item_text:
                                        total_tokens += len(tokenizer.encode(item_text))

        # Tools
        for tool in body.get("tools", []):
            name = tool.get("name", "")
            if name:
                total_tokens += len(tokenizer.encode(name))
            desc = tool.get("description", "")
            if desc:
                total_tokens += len(tokenizer.encode(desc))
            if tool.get("input_schema"):
                total_tokens += len(tokenizer.encode(json.dumps(tool["input_schema"])))

        return {"input_tokens": total_tokens}
    finally:
        await _release_engine_for_request(request, count_activity=False)


def _emit_content_pieces(
    pieces: list[tuple[str, str]],
    current_block_type: str | None,
    block_index: int,
) -> tuple[list[str], str | None, int]:
    """Emit Anthropic SSE events for content pieces from the think router.

    Handles block type transitions (thinking <-> text), emitting
    content_block_start/stop/delta events as needed.

    Args:
        pieces: List of (block_type, text) from StreamingThinkRouter
        current_block_type: Current open block type, or None
        block_index: Current block index

    Returns:
        Tuple of (events, updated_block_type, updated_block_index)
    """
    events = []
    for block_type, text in pieces:
        if block_type != current_block_type:
            # Close previous block if open
            if current_block_type is not None:
                events.append(
                    f"event: content_block_stop\ndata: "
                    f"{json.dumps({'type': 'content_block_stop', 'index': block_index})}\n\n"
                )
                block_index += 1
            # Start new block
            current_block_type = block_type
            content_block = (
                {"type": block_type, "text": ""}
                if block_type == "text"
                else {"type": block_type, "thinking": ""}
            )
            events.append(
                f"event: content_block_start\ndata: "
                f"{json.dumps({'type': 'content_block_start', 'index': block_index, 'content_block': content_block})}\n\n"
            )
        # Emit delta
        delta_key = "thinking" if block_type == "thinking" else "text"
        delta_type = "thinking_delta" if block_type == "thinking" else "text_delta"
        delta_event = {
            "type": "content_block_delta",
            "index": block_index,
            "delta": {"type": delta_type, delta_key: text},
        }
        events.append(
            f"event: content_block_delta\ndata: {json.dumps(delta_event)}\n\n"
        )
    return events, current_block_type, block_index


async def _stream_anthropic_messages(
    engine: BaseEngine,
    openai_request: ChatCompletionRequest,
    anthropic_request: AnthropicRequest,
    prepared: PreparedChatInvocation,
    metrics_tracker=None,
) -> AsyncIterator[str]:
    """
    Stream Anthropic Messages API SSE events.

    Converts OpenAI streaming chunks to Anthropic event format:
    message_start -> content_block_start -> content_block_delta* ->
    content_block_stop -> message_delta -> message_stop

    When a reasoning parser is active, emits a ``thinking`` content block
    (index 0) for reasoning tokens and a ``text`` content block (index 1)
    for the actual response, matching the Anthropic extended thinking format.
    """
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    start_time = time.perf_counter()
    result_label = "success"
    prompt_tokens = 0
    finish_reason = None

    messages = prepared.messages
    chat_kwargs = prepared.chat_kwargs.copy()

    # Emit message_start
    message_start = {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": _response_model_name(anthropic_request.model),
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
            },
        },
    }
    yield f"event: message_start\ndata: {json.dumps(message_start)}\n\n"

    reasoning_parser = _prepare_streaming_reasoning_parser(
        engine,
        openai_request,
        chat_kwargs,
        allowed=not chat_kwargs.get("logits_processors"),
        allow_disabled_thinking=True,
    )
    thinking_off = _thinking_disabled(openai_request, chat_kwargs)
    use_reasoning = reasoning_parser is not None and not thinking_off

    # Streaming counterpart of the explicit-marker guard in
    # _extract_reasoning_and_tool_calls: with thinking disabled the parser
    # stays off until the model emits an explicit reasoning marker; from
    # that point deltas are parsed so raw markers don't leak into the text
    # block. Parsed reasoning is suppressed — the request disabled
    # thinking, so only cleaned content is emitted into the already-open
    # text block (no thinking block is started).
    disabled_reasoning_latched = False

    # Block index tracking: with reasoning parser we use index 0 for
    # thinking and index 1 for text; without parser, index 0 for text.
    thinking_block_started = False
    text_block_started = False
    thinking_index = 0
    text_index = 1 if use_reasoning else 0

    if not use_reasoning:
        # No reasoning parser — start text block immediately
        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
        text_block_started = True

    # Stream content deltas
    accumulated_text = ""
    raw_reasoning_text = ""
    muse_glimmer = isinstance(reasoning_parser, MuseGlimmerReasoningParser)
    completion_tokens = 0

    # Tool call streaming suppression — prevents raw tool markup from leaking
    # as text_delta events. Mirrors the OpenAI streaming path logic.
    tool_accumulated_text = ""
    tool_parser = _get_streaming_tool_parser(openai_request, engine)
    tool_markup_possible = _requires_eager_tool_streaming(tool_parser)
    tool_request_context = openai_request.model_dump()

    try:
        async for output in engine.stream_chat(messages=messages, **chat_kwargs):
            _raise_if_generation_error(output)
            if metrics_tracker is not None:
                metrics_tracker.observe_ttft()
            delta_text = output.new_text or ""
            output_finished = bool(getattr(output, "finished", False))

            if hasattr(output, "prompt_tokens") and output.prompt_tokens:
                prompt_tokens = output.prompt_tokens

            finish_reason = getattr(output, "finish_reason", None) or finish_reason

            # Track token counts
            if hasattr(output, "completion_tokens") and output.completion_tokens:
                completion_tokens = output.completion_tokens

            finalize_reasoning = output_finished and (
                use_reasoning or disabled_reasoning_latched
            )
            if not delta_text and not (
                finalize_reasoning
                or (tool_parser and tool_markup_possible and output_finished)
            ):
                continue

            # Keep the raw ATEM header available to the reasoning parser.
            previous_raw_reasoning = raw_reasoning_text
            if muse_glimmer:
                raw_reasoning_text += delta_text
            filtered = SPECIAL_TOKENS_PATTERN.sub("", delta_text)
            if (
                not filtered
                and not muse_glimmer
                and not (
                    finalize_reasoning
                    or (tool_parser and tool_markup_possible and output_finished)
                )
            ):
                continue

            if (
                reasoning_parser
                and thinking_off
                and not disabled_reasoning_latched
                and _explicit_reasoning_markers_present(
                    accumulated_text + filtered, reasoning_parser
                )
            ):
                disabled_reasoning_latched = True

            if not (use_reasoning or disabled_reasoning_latched):
                # Simple path — no reasoning parsing
                accumulated_text += filtered
                content_to_emit = filtered

                # Filter tool call markup during streaming. The tool parser
                # must see the raw delta (harmony control tokens intact) so a
                # gpt-oss commentary block can activate the gate; only the
                # emitted text stays SPECIAL_TOKENS-stripped.
                if tool_parser and (
                    delta_text or (output.finished and tool_markup_possible)
                ):
                    if (
                        not tool_markup_possible
                        and not _streaming_tool_markup_possible_after_delta(
                            tool_accumulated_text, delta_text, tool_parser
                        )
                    ):
                        tool_accumulated_text += delta_text
                    else:
                        if not tool_markup_possible:
                            tool_markup_possible = True
                        tool_accumulated_text, tool_result, _ = (
                            _parse_streaming_tool_content(
                                tool_parser,
                                tool_accumulated_text,
                                delta_text,
                                tool_request_context,
                            )
                        )
                        if output.finished and (
                            tool_result is None
                            or _requires_eager_tool_streaming(tool_parser)
                        ):
                            tool_result = _finalize_streaming_tool_result(
                                tool_parser, tool_accumulated_text, tool_result
                            )

                        if tool_result is None:
                            # Inside tool markup, so suppress this delta.
                            continue
                        content_to_emit = tool_result.get("content", "")
                        if content_to_emit:
                            content_to_emit = _TOOL_MARKUP_PATTERN.sub(
                                "", content_to_emit
                            )
                        if not content_to_emit:
                            continue

                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': content_to_emit}})}\n\n"
                continue

            # Reasoning parser path
            previous_text = accumulated_text
            accumulated_text += filtered
            assert reasoning_parser is not None
            delta_msg = _extract_streaming_reasoning_delta(
                reasoning_parser,
                previous_raw_reasoning if muse_glimmer else previous_text,
                raw_reasoning_text if muse_glimmer else accumulated_text,
                delta_text if muse_glimmer else filtered,
                finished=output_finished,
                tool_parser=tool_parser,
            )

            if delta_msg is None:
                if output_finished and tool_parser and tool_markup_possible:
                    delta_msg = DeltaMessage()
                else:
                    continue

            if delta_msg.reasoning and not thinking_off:
                if not thinking_block_started:
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': thinking_index, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                    thinking_block_started = True
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': thinking_index, 'delta': {'type': 'thinking_delta', 'thinking': delta_msg.reasoning}})}\n\n"

            content_to_emit = delta_msg.content or ""
            if content_to_emit or (
                tool_parser and output_finished and tool_markup_possible
            ):

                # Filter tool call markup during streaming
                if tool_parser and (
                    content_to_emit or (output.finished and tool_markup_possible)
                ):
                    if (
                        not tool_markup_possible
                        and not _streaming_tool_markup_possible_after_delta(
                            tool_accumulated_text, content_to_emit, tool_parser
                        )
                    ):
                        tool_accumulated_text += content_to_emit
                    else:
                        if not tool_markup_possible:
                            tool_markup_possible = True
                        tool_accumulated_text, tool_result, _ = (
                            _parse_streaming_tool_content(
                                tool_parser,
                                tool_accumulated_text,
                                content_to_emit,
                                tool_request_context,
                            )
                        )
                        if output.finished and (
                            tool_result is None
                            or _requires_eager_tool_streaming(tool_parser)
                        ):
                            tool_result = _finalize_streaming_tool_result(
                                tool_parser, tool_accumulated_text, tool_result
                            )

                        if tool_result is None:
                            # Inside tool markup, so suppress this delta.
                            continue
                        content_to_emit = tool_result.get("content", "")
                        if content_to_emit:
                            content_to_emit = _TOOL_MARKUP_PATTERN.sub(
                                "", content_to_emit
                            )
                        if not content_to_emit:
                            continue

                if thinking_block_started and not text_block_started:
                    # Close thinking block, open text block
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': thinking_index})}\n\n"
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': text_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                    text_block_started = True
                elif not text_block_started:
                    # No thinking was emitted, start text block at index 0
                    text_index = 0
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': text_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                    text_block_started = True
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': text_index, 'delta': {'type': 'text_delta', 'text': content_to_emit}})}\n\n"

        # Close any open thinking block that was never followed by text
        if thinking_block_started and not text_block_started:
            yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': thinking_index})}\n\n"
            # Emit empty text block so response always has text content
            text_index = thinking_index + 1
            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': text_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
            text_block_started = True

        # Check for tool calls in the raw tool accumulation (harmony control
        # tokens intact) so a commentary block that ended at EOS still yields
        # its tool call. Fall back to the stripped accumulation when no tool
        # parser was active (mirrors prior behavior for non-tool responses).
        _, tool_calls = _parse_tool_calls_with_parser(
            tool_accumulated_text or accumulated_text,
            openai_request,
            engine=engine,
        )

        # Close text block
        if text_block_started:
            yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': text_index})}\n\n"

        # If there are tool calls, emit tool_use blocks
        next_index = (text_index + 1) if text_block_started else 0
        if tool_calls:
            for i, tc in enumerate(tool_calls):
                tool_index = next_index + i
                try:
                    tool_input = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, AttributeError):
                    tool_input = {}

                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': tool_index, 'content_block': {'type': 'tool_use', 'id': tc.id, 'name': tc.function.name, 'input': {}}})}\n\n"
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': tool_index, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(tool_input)}})}\n\n"
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': tool_index})}\n\n"

        # Determine stop reason
        stop_reason = _convert_anthropic_stop_reason(
            "tool_calls" if tool_calls else finish_reason
        )

        # Emit message_delta with stop_reason and usage
        message_delta = {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
            },
        }
        yield f"event: message_delta\ndata: {json.dumps(message_delta)}\n\n"

        # Log throughput
        elapsed = time.perf_counter() - start_time
        tokens_per_sec = completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Anthropic messages (stream): {completion_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        # Emit message_stop
        yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
    except HTTPException as exc:
        result_label = _metrics_result_from_status(exc.status_code)
        raise
    except (asyncio.CancelledError, GeneratorExit):
        result_label = "cancelled"
        raise
    except Exception:
        result_label = "error"
        raise
    finally:
        if metrics_tracker is not None:
            metrics_tracker.finish(
                result=result_label,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )


# =============================================================================
# Streaming Helpers
# =============================================================================


async def stream_completion(
    engine: BaseEngine,
    prompt: str,
    request: CompletionRequest,
    max_tokens: int,
    repetition_penalty: float | None = None,
    metrics_tracker=None,
) -> AsyncIterator[str]:
    """Stream completion response."""
    result = "success"
    prompt_tokens = 0
    completion_tokens = 0
    generate_kwargs: CompletionGenerationKwargs = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": _resolve_temperature(request.temperature),
        "top_p": _resolve_top_p(request.top_p),
        "top_k": _resolve_top_k(request.top_k),
        "min_p": _resolve_min_p(request.min_p),
        "presence_penalty": _resolve_presence_penalty(request.presence_penalty),
        "stop": request.stop,
    }
    generate_kwargs["repetition_penalty"] = _resolve_repetition_penalty(
        repetition_penalty
    )
    if request.specprefill is not None:
        generate_kwargs["specprefill"] = request.specprefill
    if request.specprefill_keep_pct is not None:
        generate_kwargs["specprefill_keep_pct"] = request.specprefill_keep_pct
    specprefill_backbone_pct = getattr(request, "specprefill_backbone_pct", None)
    if specprefill_backbone_pct is not None:
        generate_kwargs["specprefill_backbone_pct"] = specprefill_backbone_pct
    mllm_draft = getattr(request, "mllm_draft", None)
    if mllm_draft is not None:
        generate_kwargs["mllm_draft"] = mllm_draft

    try:
        async for output in engine.stream_generate(**generate_kwargs):
            _raise_if_generation_error(output)
            if metrics_tracker is not None:
                metrics_tracker.observe_ttft()
            prompt_tokens = (
                output.prompt_tokens
                if hasattr(output, "prompt_tokens")
                else prompt_tokens
            )
            completion_tokens = (
                output.completion_tokens
                if hasattr(output, "completion_tokens")
                else completion_tokens
            )
            data = {
                "id": f"cmpl-{uuid.uuid4().hex[:8]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": _response_model_name(request.model),
                "choices": [
                    {
                        "index": 0,
                        "text": output.new_text,
                        "finish_reason": (
                            output.finish_reason if output.finished else None
                        ),
                    }
                ],
            }
            if output.finished:
                data["usage"] = get_usage(output).model_dump()
            yield f"data: {json.dumps(data)}\n\n"
        # Only on success: on failure _ensure_sse_terminal emits the error
        # event first and then [DONE] (clients stop reading at [DONE]).
        yield "data: [DONE]\n\n"
    except HTTPException as exc:
        result = _metrics_result_from_status(exc.status_code)
        raise
    except (asyncio.CancelledError, GeneratorExit):
        result = "cancelled"
        raise
    except Exception:
        result = "error"
        raise
    finally:
        if metrics_tracker is not None:
            metrics_tracker.finish(
                result=result,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )


async def stream_chat_completion(
    engine: BaseEngine,
    messages: list,
    request: ChatCompletionRequest,
    metrics_tracker=None,
    *,
    thinking_processor: object | None = None,
    **kwargs: Unpack[ChatGenerationKwargs],
) -> AsyncIterator[str]:
    """Stream chat completion response."""
    response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    start_time = time.perf_counter()
    result_label = "success"

    # Tools schema for argument coercion is invariant for the request;
    # compute once instead of model_dump()-ing the whole request on every
    # tool-call delta during streaming.
    tool_request_context, tools_dict, include_usage = _stream_request_metadata(request)

    def attach_terminal_metadata(
        chunk: ChatCompletionChunk, output: object | None
    ) -> None:
        if (
            not include_usage
            and chunk.choices
            and chunk.choices[0].finish_reason is not None
        ):
            chunk.generation_metadata = _generation_metadata(thinking_processor, output)

    # First chunk with role
    first_chunk = ChatCompletionChunk(
        id=response_id,
        model=_response_model_name(request.model),
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(role="assistant"),
            )
        ],
    )
    yield f"data: {first_chunk.model_dump_json()}\n\n"

    # Track if we need to add <think> prefix for thinking models (when no reasoning parser)
    # The template adds <think> to the prompt, so the model output starts inside the think block
    reasoning_parser, is_thinking_model = _prepare_openai_stream_reasoning_state(
        engine, request, kwargs
    )
    think_prefix_sent = False

    # Track accumulated text for reasoning parser
    accumulated_text = ""

    # Raw engine output accumulated across all deltas (the reasoning branch
    # below only updates accumulated_text when it runs, so it can't serve as
    # full-stream context). Used as parser context and for the
    # disabled-thinking marker latch: the streaming counterpart of the
    # explicit-marker guard in _extract_reasoning_and_tool_calls. With
    # thinking disabled the parser stays off until the model emits an
    # explicit reasoning marker; from that point deltas are parsed so raw
    # markers don't leak into content. Parsed reasoning is suppressed — the
    # request disabled thinking, so only cleaned content is emitted.
    raw_stream_text = ""
    thinking_off = _thinking_disabled(request, kwargs)
    disabled_reasoning_latched = False

    # Track token counts for usage reporting
    prompt_tokens = 0
    completion_tokens = 0
    last_output = None

    # Response-format streaming filter — strip markdown code fences from
    # content when client asked for JSON. Non-streaming path strips fences
    # via ``parse_json_output``; without this, streaming clients see
    # ``"```json{...}```"`` instead of ``"{...}"`` for models that wrap
    # their structured output in markdown (e.g. Gemma 4).
    fence_stripper = _streaming_json_fence_stripper(request)
    response_format_content: list[str] = []

    # Tool call streaming state
    tool_parser = None
    tool_accumulated_text = ""
    tool_calls_detected = False
    tool_parser = _get_streaming_tool_parser(request, engine)
    tool_markup_possible = _requires_eager_tool_streaming(tool_parser)
    buffer_typed_tool_calls = request.tool_argument_recovery == "buffered"
    buffered_tool_calls: dict[int, dict] = {}
    # Whether any emitted chunk carried a terminal finish_reason. The engine's
    # finished=True output can be swallowed by a parser `continue` below (e.g.
    # a bare end-of-turn token arriving after a completed tool call); without
    # the post-loop guard the stream would end with no finish_reason chunk.
    finish_reason_emitted = False

    try:
        # Stream content
        async for output in engine.stream_chat(messages=messages, **kwargs):
            _raise_if_generation_error(output)
            if metrics_tracker is not None:
                metrics_tracker.observe_ttft()
            delta_text = output.new_text or ""
            output_finished = bool(getattr(output, "finished", False))
            last_output = output

            # Track token counts from output (updated each chunk)
            if hasattr(output, "prompt_tokens") and output.prompt_tokens:
                prompt_tokens = output.prompt_tokens
            if hasattr(output, "completion_tokens") and output.completion_tokens:
                completion_tokens = output.completion_tokens

            if reasoning_parser and delta_text:
                previous_raw = raw_stream_text
                raw_stream_text += delta_text
                if (
                    thinking_off
                    and not disabled_reasoning_latched
                    and _explicit_reasoning_markers_present(
                        raw_stream_text, reasoning_parser
                    )
                ):
                    disabled_reasoning_latched = True

            # Use reasoning parser if enabled (skip when enable_thinking=False
            # is set either on the request or via the resolved chat template
            # kwargs / server default — unless the disabled-thinking marker
            # latch above has fired).
            if (
                reasoning_parser
                and (delta_text or output_finished)
                and (not thinking_off or disabled_reasoning_latched)
            ):
                previous_text = accumulated_text
                accumulated_text += delta_text
                delta_msg = _extract_streaming_reasoning_delta(
                    reasoning_parser,
                    previous_text,
                    accumulated_text,
                    delta_text,
                    finished=output_finished,
                    tool_parser=tool_parser,
                )

                if delta_msg is None:
                    if output_finished and (
                        fence_stripper is not None
                        or (tool_parser and tool_markup_possible)
                    ):
                        delta_msg = DeltaMessage()
                    else:
                        # Skip this chunk (e.g., <think> token itself)
                        continue

                content = delta_msg.content
                reasoning = delta_msg.reasoning
                content, reasoning = _promote_streaming_response_format_delta(
                    content, reasoning, request
                )
                content = content or ""

                # Some models (e.g. MiniMax) wrap tool calls in <think>
                # blocks, so reasoning parser captures tool call XML as
                # reasoning while content stays None.  Redirect reasoning
                # to the content stream so the tool parser can handle it.
                if (
                    tool_parser
                    and reasoning
                    and not content
                    and tool_parser.TOOL_MARKUP_IN_REASONING
                ):
                    _check = tool_accumulated_text + reasoning
                    if isinstance(reasoning_parser, Gemma4ReasoningParser):
                        # Only the call leaves the thought, not the text before it.
                        start = _check.find(GEMMA4_TOOL_CALL_START)
                        if start >= 0:
                            start = max(0, start - len(tool_accumulated_text))
                            content = reasoning[start:]
                            reasoning = reasoning[:start] or None
                    elif _streaming_tool_markup_possible(_check, tool_parser):
                        content = reasoning
                        reasoning = None

                if thinking_off and reasoning:
                    # The request disabled thinking — surface only parsed
                    # content; drop reasoning the model emitted anyway.
                    reasoning = None
                    if not content and not (
                        output_finished and tool_parser and tool_markup_possible
                    ):
                        continue

                # Tool call parsing on content portion
                if tool_parser and (
                    content or (output_finished and tool_markup_possible)
                ):
                    if (
                        not tool_markup_possible
                        and not _streaming_tool_markup_possible_after_delta(
                            tool_accumulated_text, content, tool_parser
                        )
                    ):
                        tool_accumulated_text += content
                        # Emit as-is; no tool markup is even possible yet.
                    else:
                        if not tool_markup_possible:
                            tool_markup_possible = True
                        tool_accumulated_text, tool_result = (
                            _extract_streaming_tool_delta(
                                tool_parser,
                                tool_accumulated_text,
                                content,
                                tool_request_context,
                            )
                        )

                        if output.finished and (
                            tool_result is None
                            or _requires_eager_tool_streaming(tool_parser)
                        ):
                            tool_result = _finalize_streaming_tool_result(
                                tool_parser, tool_accumulated_text, tool_result
                            )

                        if (
                            output.finished
                            and buffer_typed_tool_calls
                            and buffered_tool_calls
                            and not (tool_result or {}).get("tool_calls")
                        ):
                            tool_result = {**(tool_result or {}), "tool_calls": []}

                        if tool_result is None:
                            # Inside tool markup - suppress content output
                            if reasoning:
                                # Still emit reasoning while buffering tool call
                                chunk = ChatCompletionChunk(
                                    id=response_id,
                                    model=_response_model_name(request.model),
                                    choices=[
                                        ChatCompletionChunkChoice(
                                            delta=ChatCompletionChunkDelta(
                                                reasoning_content=reasoning,
                                            ),
                                            finish_reason=None,
                                        )
                                    ],
                                    usage=None,
                                )
                                yield f"data: {chunk.model_dump_json()}\n\n"
                            continue

                        if "tool_calls" in tool_result:
                            # Text buffered ahead of the block arrives in the
                            # same delta when the whole block lands at once.
                            # Emit it as its own chunk first — dropping it with
                            # the `continue` below loses assistant text the
                            # non-streaming path returns.
                            leading = _assistant_text_before_tool_call(
                                tool_parser,
                                tool_accumulated_text,
                                tool_result.get("content", ""),
                            )
                            if leading:
                                yield f"data: {ChatCompletionChunk(id=response_id, model=_response_model_name(request.model), choices=[ChatCompletionChunkChoice(delta=ChatCompletionChunkDelta(content=leading))]).model_dump_json()}\n\n"

                            # Emit structured tool calls
                            tool_calls_detected = True
                            emitted_tool_calls = tool_result["tool_calls"]
                            if buffer_typed_tool_calls:
                                emitted_tool_calls = (
                                    _merge_streaming_tool_call_fragments(
                                        buffered_tool_calls, emitted_tool_calls
                                    )
                                )
                                if not output.finished:
                                    if not emitted_tool_calls and not reasoning:
                                        continue
                                else:
                                    emitted_tool_calls += (
                                        _finalize_streaming_tool_calls(
                                            buffered_tool_calls, tools_dict
                                        )
                                    )
                            chunk = ChatCompletionChunk(
                                id=response_id,
                                model=_response_model_name(request.model),
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=ChatCompletionChunkDelta(
                                            tool_calls=emitted_tool_calls or None,
                                            # `leading` above already emitted
                                            # this text as its own chunk, so
                                            # repeating it here would double it.
                                            content=None,
                                            reasoning_content=reasoning,
                                        ),
                                        finish_reason=(
                                            "tool_calls" if output.finished else None
                                        ),
                                    )
                                ],
                                usage=get_usage(output) if output.finished else None,
                            )
                            attach_terminal_metadata(chunk, output)
                            yield f"data: {chunk.model_dump_json()}\n\n"
                            finish_reason_emitted = finish_reason_emitted or bool(
                                chunk.choices[0].finish_reason
                            )
                            continue

                        # Normal content from tool parser
                        content = tool_result.get("content", "")
                        if (
                            content
                            and tool_calls_detected
                            and _parser_drops_text_after_tool_call(tool_parser)
                        ):
                            # The call already went out, and this parser's
                            # non-streaming contract keeps only the prefix.
                            # Emitting a later delta's text here is what makes
                            # streaming answer "BeforeAfter" where
                            # extract_tool_calls() answers "Before".
                            content = ""
                        # Strip any leaked tool markup tags
                        if content:
                            content = _TOOL_MARKUP_PATTERN.sub("", content)

                if thinking_off and content:
                    content = SPECIAL_TOKENS_PATTERN.sub("", content)

                # Strip markdown code fences when response_format is set.
                if fence_stripper is not None and not tool_calls_detected:
                    content = fence_stripper.feed(content) if content else ""
                    if output.finished:
                        flush = fence_stripper.finalize()
                        if flush:
                            content = content + flush

                _record_structured_stream_content(
                    response_format_content,
                    content,
                    fence_stripper is not None,
                    tool_calls_detected,
                )

                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=_response_model_name(request.model),
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                content=content if content else None,
                                reasoning_content=reasoning,
                            ),
                            finish_reason=(
                                "tool_calls"
                                if (output.finished and tool_calls_detected)
                                else (output.finish_reason if output.finished else None)
                            ),
                        )
                    ],
                    usage=(
                        get_usage(output)
                        if output.finished
                        and (tool_calls_detected or output.finish_reason)
                        else None
                    ),
                )
                attach_terminal_metadata(chunk, output)
                yield f"data: {chunk.model_dump_json()}\n\n"
                finish_reason_emitted = finish_reason_emitted or bool(
                    chunk.choices[0].finish_reason
                )
            else:
                # Standard path without reasoning parsing
                content = delta_text

                # Filter special tokens that may leak into streaming output
                if content:
                    content = SPECIAL_TOKENS_PATTERN.sub("", content)

                # Add <think> prefix on first content chunk for thinking models
                if is_thinking_model and not think_prefix_sent and content:
                    content = "<think>" + content
                    think_prefix_sent = True

                # Tool call streaming parsing
                if tool_parser and (
                    delta_text or (output.finished and tool_markup_possible)
                ):
                    # Fast path: skip full parsing until likely tool markup appears.
                    # This preserves the cheap path for ordinary text while still
                    # allowing generic streaming tool parsing when no explicit
                    # parser flags are configured.
                    if (
                        not tool_markup_possible
                        and not _streaming_tool_markup_possible_after_delta(
                            tool_accumulated_text, delta_text, tool_parser
                        )
                    ):
                        tool_accumulated_text += delta_text
                        # No tool markup yet, fall through to normal chunk emission
                    else:
                        if not tool_markup_possible:
                            tool_markup_possible = True
                        tool_accumulated_text, tool_result = (
                            _extract_streaming_tool_delta(
                                tool_parser,
                                tool_accumulated_text,
                                delta_text,
                                tool_request_context,
                            )
                        )

                        if output.finished and (
                            tool_result is None
                            or _requires_eager_tool_streaming(tool_parser)
                        ):
                            tool_result = _finalize_streaming_tool_result(
                                tool_parser, tool_accumulated_text, tool_result
                            )

                        if (
                            output.finished
                            and buffer_typed_tool_calls
                            and buffered_tool_calls
                            and not (tool_result or {}).get("tool_calls")
                        ):
                            tool_result = {**(tool_result or {}), "tool_calls": []}

                        if tool_result is None:
                            # Inside tool markup - suppress output
                            continue

                        if "tool_calls" in tool_result:
                            # Text buffered ahead of the block arrives in the
                            # same delta when the whole block lands at once.
                            # Emit it as its own chunk first — dropping it with
                            # the `continue` below loses assistant text the
                            # non-streaming path returns.
                            leading = _assistant_text_before_tool_call(
                                tool_parser,
                                tool_accumulated_text,
                                tool_result.get("content", ""),
                            )
                            if leading:
                                yield f"data: {ChatCompletionChunk(id=response_id, model=_response_model_name(request.model), choices=[ChatCompletionChunkChoice(delta=ChatCompletionChunkDelta(content=leading))]).model_dump_json()}\n\n"

                            # Emit structured tool calls
                            tool_calls_detected = True
                            emitted_tool_calls = tool_result["tool_calls"]
                            if buffer_typed_tool_calls:
                                emitted_tool_calls = (
                                    _merge_streaming_tool_call_fragments(
                                        buffered_tool_calls, emitted_tool_calls
                                    )
                                )
                                if not output.finished:
                                    if not emitted_tool_calls:
                                        continue
                                else:
                                    emitted_tool_calls += (
                                        _finalize_streaming_tool_calls(
                                            buffered_tool_calls, tools_dict
                                        )
                                    )
                            chunk = ChatCompletionChunk(
                                id=response_id,
                                model=_response_model_name(request.model),
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=ChatCompletionChunkDelta(
                                            tool_calls=emitted_tool_calls or None,
                                            # `leading` above already emitted
                                            # this text as its own chunk, so
                                            # repeating it here would double it.
                                            content=None,
                                        ),
                                        finish_reason=(
                                            "tool_calls" if output.finished else None
                                        ),
                                    )
                                ],
                                usage=get_usage(output) if output.finished else None,
                            )
                            attach_terminal_metadata(chunk, output)
                            yield f"data: {chunk.model_dump_json()}\n\n"
                            finish_reason_emitted = finish_reason_emitted or bool(
                                chunk.choices[0].finish_reason
                            )
                            continue

                        # Normal content from tool parser
                        content = tool_result.get("content", "")
                        if (
                            content
                            and tool_calls_detected
                            and _parser_drops_text_after_tool_call(tool_parser)
                        ):
                            # The call already went out, and this parser's
                            # non-streaming contract keeps only the prefix.
                            # Emitting a later delta's text here is what makes
                            # streaming answer "BeforeAfter" where
                            # extract_tool_calls() answers "Before".
                            content = ""
                        # Strip any leaked tool markup tags
                        if content:
                            content = _TOOL_MARKUP_PATTERN.sub("", content)

                # Strip markdown code fences when response_format is set.
                if fence_stripper is not None and not tool_calls_detected:
                    content = fence_stripper.feed(content) if content else ""
                    if output.finished:
                        flush = fence_stripper.finalize()
                        if flush:
                            content = content + flush

                _record_structured_stream_content(
                    response_format_content,
                    content,
                    fence_stripper is not None,
                    tool_calls_detected,
                )

                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=_response_model_name(request.model),
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                content=content if content else None
                            ),
                            finish_reason=(
                                "tool_calls"
                                if (output.finished and tool_calls_detected)
                                else (output.finish_reason if output.finished else None)
                            ),
                        )
                    ],
                    usage=(
                        get_usage(output)
                        if output.finished
                        and (tool_calls_detected or output.finish_reason)
                        else None
                    ),
                )
                attach_terminal_metadata(chunk, output)
                yield f"data: {chunk.model_dump_json()}\n\n"
                finish_reason_emitted = finish_reason_emitted or bool(
                    chunk.choices[0].finish_reason
                )

        # Fallback: if tool parser accumulated text but never emitted tool_calls
        # (e.g., </tool_call> never arrived, <function= block still incomplete,
        # or a harmony commentary block ended at EOS without <|call|>). Parse
        # the raw accumulation so the closing commentary block yields its call.
        if (
            tool_parser
            and tool_accumulated_text
            and not tool_calls_detected
            and _streaming_tool_markup_possible(tool_accumulated_text, tool_parser)
        ):
            final_parse_result = tool_parser.extract_tool_calls(
                tool_accumulated_text, tool_request_context
            )
            if final_parse_result.tools_called:
                tool_chunk = ChatCompletionChunk(
                    id=response_id,
                    model=_response_model_name(request.model),
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                tool_calls=[
                                    {
                                        "index": i,
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": {
                                            "name": tc["name"],
                                            "arguments": _coerce_tool_arguments(
                                                tc["arguments"], tc["name"], tools_dict
                                            ),
                                        },
                                    }
                                    for i, tc in enumerate(
                                        final_parse_result.tool_calls
                                    )
                                ]
                            ),
                            finish_reason="tool_calls",
                        )
                    ],
                )
                attach_terminal_metadata(tool_chunk, last_output)
                yield f"data: {tool_chunk.model_dump_json()}\n\n"
                finish_reason_emitted = True

        # Terminal-chunk guard: if the engine's finished output was swallowed
        # by a parser `continue` above (e.g. a bare end-of-turn token arriving
        # after a completed tool call), no chunk carried finish_reason and
        # OpenAI clients abort with "stream ended without finish_reason".
        # Emit the terminal chunk now.
        if (
            last_output is not None
            and getattr(last_output, "finished", False)
            and not finish_reason_emitted
        ):
            terminal_chunk = ChatCompletionChunk(
                id=response_id,
                model=_response_model_name(request.model),
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(),
                        finish_reason=(
                            "tool_calls"
                            if tool_calls_detected
                            else (getattr(last_output, "finish_reason", None) or "stop")
                        ),
                    )
                ],
                usage=get_usage(last_output),
            )
            attach_terminal_metadata(terminal_chunk, last_output)
            yield f"data: {terminal_chunk.model_dump_json()}\n\n"

        # Structured streams are buffered by the endpoint until this independent
        # validation succeeds, so invalid content cannot be returned as a
        # successful stream.
        _validate_structured_stream(
            request, response_format_content, tool_calls_detected
        )

        # Log throughput
        elapsed = time.perf_counter() - start_time
        tokens_per_sec = completion_tokens / elapsed if elapsed > 0 else 0
        logger.info(
            f"Chat completion (stream): {completion_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)"
        )

        # Send final chunk with usage if requested
        if include_usage:
            terminal_metadata = (
                _generation_metadata(thinking_processor, last_output)
                if last_output is not None
                else None
            )
            usage_chunk = ChatCompletionChunk(
                id=response_id,
                model=_response_model_name(request.model),
                choices=[],  # Empty choices for usage-only chunk
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
                generation_metadata=terminal_metadata,
            )
            yield f"data: {usage_chunk.model_dump_json()}\n\n"

        yield "data: [DONE]\n\n"
    except HTTPException as exc:
        result_label = _metrics_result_from_status(exc.status_code)
        raise
    except (asyncio.CancelledError, GeneratorExit):
        result_label = "cancelled"
        raise
    except Exception:
        result_label = "error"
        raise
    finally:
        if metrics_tracker is not None:
            metrics_tracker.finish(
                result=result_label,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )


# =============================================================================
# MCP Initialization
# =============================================================================


async def init_mcp(config_path: str):
    """Initialize MCP manager from config file."""
    global _mcp_manager, _mcp_executor

    try:
        from vllm_mlx.mcp import (
            MCPClientManager,
            ToolExecutor,
            ToolSandbox,
            load_mcp_config,
        )

        config = load_mcp_config(config_path)
        _mcp_manager = MCPClientManager(config)
        await _mcp_manager.start()

        sandbox = ToolSandbox(allowed_high_risk_tools=config.allowed_high_risk_tools)
        _mcp_executor = ToolExecutor(_mcp_manager, sandbox=sandbox)

        logger.info(f"MCP initialized with {len(_mcp_manager.get_all_tools())} tools")

    except ImportError:
        logger.error("MCP SDK not installed. Install with: pip install mcp")
        raise
    except Exception as e:
        logger.error("Failed to initialize MCP: %s", _sanitize_log_text(e, limit=500))
        raise


# =============================================================================
# TCP Keepalive
# =============================================================================


def _make_keepalive_http_protocol(idle=10, interval=5, count=3):
    """Create a uvicorn HTTP protocol class with aggressive TCP keepalive.

    When a client abruptly disconnects (power-off, network loss), the server
    TCP stack won't notice for ~2 hours (default keepalive).  With aggressive
    keepalive (idle=10s, interval=5s, count=3), dead connections are detected
    in ~25 seconds, letting ``_wait_with_disconnect()`` abort the request and
    stop wasting GPU cycles on tokens nobody will receive.
    """
    from uvicorn.protocols.http.h11_impl import H11Protocol

    _Base = H11Protocol

    class _KeepaliveProtocol(_Base):
        def connection_made(self, transport):
            super().connection_made(transport)
            sock = transport.get_extra_info("socket")
            if sock is None:
                return
            try:
                sock.setsockopt(_socket.SOL_SOCKET, _socket.SO_KEEPALIVE, 1)
                # macOS: TCP_KEEPALIVE (idle time), Linux: TCP_KEEPIDLE
                if hasattr(_socket, "TCP_KEEPALIVE"):
                    sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_KEEPALIVE, idle)
                elif hasattr(_socket, "TCP_KEEPIDLE"):
                    sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_KEEPIDLE, idle)
                if hasattr(_socket, "TCP_KEEPINTVL"):
                    sock.setsockopt(
                        _socket.IPPROTO_TCP, _socket.TCP_KEEPINTVL, interval
                    )
                if hasattr(_socket, "TCP_KEEPCNT"):
                    sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_KEEPCNT, count)
            except OSError:
                pass  # best-effort; some platforms may not support all options

    return _KeepaliveProtocol


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    """Run the server."""
    parser = create_parser()
    args = parser.parse_args()

    # Set global configuration
    global _api_key, _default_timeout, _rate_limiter, _metrics_enabled
    global _default_temperature, _default_top_p, _default_chat_template_kwargs
    global _default_top_k, _default_min_p
    global _default_presence_penalty, _default_repetition_penalty
    global _max_audio_upload_bytes, _max_tts_input_chars
    global _embedding_max_length, _embedding_overflow_policy
    _api_key = args.api_key
    _default_timeout = args.timeout
    _metrics_enabled = args.enable_metrics
    _metrics.configure(enabled=args.enable_metrics)
    if args.default_temperature is not None:
        _default_temperature = args.default_temperature
    if args.default_top_p is not None:
        _default_top_p = args.default_top_p
    _default_chat_template_kwargs = args.default_chat_template_kwargs
    if args.default_top_k is not None:
        _default_top_k = args.default_top_k
    if args.default_min_p is not None:
        _default_min_p = args.default_min_p
    if args.default_presence_penalty is not None:
        _default_presence_penalty = args.default_presence_penalty
    if args.default_repetition_penalty is not None:
        _default_repetition_penalty = args.default_repetition_penalty
    _max_audio_upload_bytes = args.max_audio_upload_mb * 1024 * 1024
    _max_tts_input_chars = args.max_tts_input_chars
    _embedding_max_length = args.embedding_max_length
    _embedding_overflow_policy = args.embedding_overflow_policy

    # Configure rate limiter
    if args.rate_limit > 0:
        _rate_limiter = RateLimiter(requests_per_minute=args.rate_limit, enabled=True)
        logger.info(
            f"Rate limiting enabled: {args.rate_limit} requests/minute per client"
        )

    # Security summary at startup
    logger.info("=" * 60)
    logger.info("SECURITY CONFIGURATION")
    logger.info("=" * 60)
    if _api_key:
        logger.info("  Authentication: ENABLED (API key required)")
    else:
        logger.warning("  Authentication: DISABLED - Use --api-key to enable")
    if args.rate_limit > 0:
        logger.info(f"  Rate limiting: ENABLED ({args.rate_limit} req/min)")
    else:
        logger.warning("  Rate limiting: DISABLED - Use --rate-limit to enable")
    logger.info(f"  Request timeout: {args.timeout}s")
    if args.enable_metrics:
        logger.info("  Metrics: ENABLED (/metrics, unauthenticated)")
    else:
        logger.info("  Metrics: DISABLED - Use --enable-metrics to expose /metrics")
    if args.auto_unload_idle_seconds > 0:
        logger.info(
            "  Idle auto-unload: ENABLED (%.0fs)", args.auto_unload_idle_seconds
        )
    else:
        logger.info("  Idle auto-unload: DISABLED")
    if args.trust_remote_code:
        logger.warning("  Remote code loading: ENABLED (--trust-remote-code)")
    else:
        logger.info("  Remote code loading: DISABLED (default)")
    logger.info(
        f"  Audio upload limit: {args.max_audio_upload_mb} MiB, "
        f"TTS input limit: {args.max_tts_input_chars} chars"
    )
    logger.info("=" * 60)

    # Set MCP config for lifespan
    if args.mcp_config:
        os.environ["VLLM_MLX_MCP_CONFIG"] = args.mcp_config

    # Initialize reasoning parser if specified
    if args.reasoning_parser:
        global _reasoning_parser, _reasoning_parser_name
        from .reasoning import get_parser

        _reasoning_parser_name = args.reasoning_parser
        parser_cls = get_parser(args.reasoning_parser)
        _reasoning_parser = parser_cls()
        logger.info(f"Reasoning parser enabled: {args.reasoning_parser}")

    # Pre-load embedding model if specified
    load_embedding_model(args.embedding_model, lock=True)

    # Load model before starting server
    load_model(
        args.model,
        use_batching=args.continuous_batching,
        max_tokens=args.max_tokens,
        max_request_tokens=args.max_request_tokens,
        force_mllm=args.mllm,
        trust_remote_code=args.trust_remote_code,
        mllm_draft_model=args.mllm_draft_model,
        mllm_draft_kind=args.mllm_draft_kind,
        mllm_draft_block_size=args.mllm_draft_block_size,
        eagle3_draft_bits=args.eagle3_draft_bits,
        prefix_trie_cache=args.prefix_trie_cache,
        prefix_trie_cache_size=args.prefix_trie_cache_size,
        prefix_trie_cache_memory_mb=args.prefix_trie_cache_memory_mb,
        default_mllm_draft=args.default_mllm_draft,
        auto_unload_idle_seconds=args.auto_unload_idle_seconds,
        lazy_load_model=args.lazy_load_model,
    )

    # Start server with TCP keepalive for fast dead-client detection.
    # Without this, abrupt client disconnects (power-off, network loss) take
    # 2+ hours to detect via default TCP keepalive, wasting GPU cycles.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        http=_make_keepalive_http_protocol(),
    )


def create_parser() -> argparse.ArgumentParser:
    """Create the standalone server CLI parser."""
    parser = argparse.ArgumentParser(
        description="vllm-mlx OpenAI-compatible server for LLM and MLLM inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Start with simple mode (maximum throughput)
    python -m vllm_mlx.server --model mlx-community/Llama-3.2-3B-Instruct-4bit

    # Start with continuous batching (for multiple users)
    python -m vllm_mlx.server --model mlx-community/Llama-3.2-3B-Instruct-4bit --continuous-batching

    # With MCP tools
    python -m vllm_mlx.server --model mlx-community/Qwen3-4B-4bit --mcp-config mcp.json
        """,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mlx-community/Llama-3.2-3B-Instruct-4bit",
        help="Model to load (HuggingFace model name or local path)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to (default: localhost; use 0.0.0.0 to expose externally)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    parser.add_argument(
        "--mllm",
        action="store_true",
        help="Force loading as MLLM (multimodal language model)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow HuggingFace remote code execution during model/tokenizer loading",
    )
    parser.add_argument(
        "--continuous-batching",
        action="store_true",
        help="Enable continuous batching for multiple concurrent users",
    )
    parser.add_argument(
        "--mllm-draft-model",
        type=str,
        default=None,
        help="Local path or Hugging Face repo ID for an mlx-vlm MLLM "
        "draft/assistant model.",
    )
    parser.add_argument(
        "--mllm-draft-kind",
        type=str,
        default=None,
        choices=["mtp", "eagle3"],
        help=(
            "mlx-vlm draft kind for --mllm-draft-model. Eagle3 uses "
            "SimpleEngine and cannot use continuous batching."
        ),
    )
    parser.add_argument(
        "--eagle3-draft-bits",
        type=int,
        choices=(4, 8),
        default=None,
        help="Quantize Eagle3 linear layers at load time. Leaves the target unchanged.",
    )
    parser.add_argument(
        "--mllm-draft-block-size",
        type=make_positive_int_arg_parser("--mllm-draft-block-size"),
        default=None,
        help="Draft block size passed to mlx-vlm for --mllm-draft-model.",
    )
    parser.add_argument(
        "--prefix-trie-cache",
        action="store_true",
        default=False,
        help=(
            "Enable mlx-lm LRUPromptCache for pure-LLM SimpleEngine chat. "
            "Default off; exact system-prefix snapshots still take precedence."
        ),
    )
    parser.add_argument(
        "--prefix-trie-cache-size",
        type=make_positive_int_arg_parser("--prefix-trie-cache-size"),
        default=32,
        help="Maximum prompt-cache trie entries for --prefix-trie-cache.",
    )
    parser.add_argument(
        "--prefix-trie-cache-memory-mb",
        type=make_positive_int_arg_parser("--prefix-trie-cache-memory-mb"),
        default=None,
        help="Optional prompt-cache trie memory cap in MB.",
    )
    parser.add_argument(
        "--default-mllm-draft",
        action="store_true",
        help=(
            "Enable a configured MLLM assistant drafter by default. "
            "Requests may opt out with mllm_draft=false."
        ),
    )
    parser.add_argument(
        "--mcp-config",
        type=str,
        default=None,
        help="Path to MCP configuration file (JSON/YAML)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="Default max tokens for generation",
    )
    parser.add_argument(
        "--max-request-tokens",
        type=int,
        default=32768,
        help="Maximum max_tokens accepted from API clients (default: 32768)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for authentication (if not set, no auth required)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Default request timeout in seconds (default: 300)",
    )
    parser.add_argument(
        "--enable-metrics",
        action="store_true",
        help="Expose Prometheus metrics on /metrics (disabled by default)",
    )
    parser.add_argument(
        "--auto-unload-idle-seconds",
        type=float,
        default=0.0,
        help="Unload idle models after this many seconds (0 = disabled)",
    )
    parser.add_argument(
        "--lazy-load-model",
        action="store_true",
        help="Register the main model at startup but defer loading until first request",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        default=0,
        help="Rate limit requests per minute per client (0 = disabled)",
    )
    # Reasoning parser options - choices loaded dynamically from registry
    from .reasoning import list_parsers

    reasoning_choices = list_parsers()
    parser.add_argument(
        "--reasoning-parser",
        type=str,
        default=None,
        choices=reasoning_choices,
        help=(
            "Enable reasoning content extraction with specified parser. "
            f"Options: {', '.join(reasoning_choices)}."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Pre-load an embedding model at startup (e.g. mlx-community/all-MiniLM-L6-v2-4bit)",
    )
    parser.add_argument(
        "--embedding-max-length",
        type=make_auto_or_positive_int_arg_parser("--embedding-max-length"),
        default=None,
        help=(
            "Maximum token length for embeddings: positive integer or 'auto' "
            "(default: auto, use the model context length)"
        ),
    )
    parser.add_argument(
        "--embedding-overflow-policy",
        choices=("truncate", "error"),
        default="truncate",
        help="How to handle embedding inputs over the effective maximum length",
    )
    parser.add_argument(
        "--default-temperature",
        type=make_sampling_default_arg_parser("temperature"),
        default=None,
        help="Default temperature for generation when not specified in request",
    )
    parser.add_argument(
        "--default-top-p",
        type=make_sampling_default_arg_parser("top_p"),
        default=None,
        help="Default top_p for generation when not specified in request",
    )
    parser.add_argument(
        "--default-chat-template-kwargs",
        type=make_json_object_arg_parser("--default-chat-template-kwargs"),
        default=None,
        help=(
            "Default chat template kwargs to apply to all requests when request "
            "chat_template_kwargs is omitted or empty; empty request kwargs use "
            'existing server defaults (JSON object, e.g. {"enable_thinking": false})'
        ),
    )
    parser.add_argument(
        "--default-top-k",
        type=int,
        default=None,
        help="Default top_k for generation when not specified in request",
    )
    parser.add_argument(
        "--default-min-p",
        type=make_sampling_default_arg_parser("min_p"),
        default=None,
        help="Default min_p for generation when not specified in request",
    )
    parser.add_argument(
        "--default-presence-penalty",
        type=make_sampling_default_arg_parser("presence_penalty"),
        default=None,
        help="Default presence_penalty for generation when not specified in request",
    )
    parser.add_argument(
        "--default-repetition-penalty",
        type=make_sampling_default_arg_parser("repetition_penalty"),
        default=None,
        help=(
            "Default repetition_penalty for generation when not specified in request"
        ),
    )
    parser.add_argument(
        "--max-audio-upload-mb",
        type=int,
        default=DEFAULT_MAX_AUDIO_UPLOAD_MB,
        help="Maximum size of uploaded audio files in MiB (default: 25)",
    )
    parser.add_argument(
        "--max-tts-input-chars",
        type=int,
        default=DEFAULT_MAX_TTS_INPUT_CHARS,
        help="Maximum number of characters accepted by /v1/audio/speech (default: 4096)",
    )
    return parser


if __name__ == "__main__":
    main()
