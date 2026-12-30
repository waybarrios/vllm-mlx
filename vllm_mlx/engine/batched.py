# SPDX-License-Identifier: Apache-2.0
"""
Batched engine for continuous batching with multiple concurrent users.

This engine wraps AsyncEngineCore to provide continuous batching
for better throughput when serving multiple concurrent requests.

For MLLM models, all requests (text-only and multimodal) are routed through
the MLLMScheduler, which handles vision encoding and batched generation via
MLLMBatchGenerator. MLLM models only initialise the MLLM scheduler (not the
LLM engine), so text-only requests must also be routed through it.
"""

import asyncio
import gc
import inspect
import logging
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from ..engine_core import AsyncEngineCore
    from ..mllm_scheduler import MLLMScheduler
    from ..models.mllm import MLXMultimodalLM
    from mlx.nn import Module
    from mlx_lm.tokenizer_utils import TokenizerWrapper

import mlx.core as mx

from ..api.tool_calling import convert_tools_for_template
from ..api.utils import clean_output_text, extract_multimodal_content, is_mllm_model
from .base import (
    BaseEngine,
    GenerationOutput,
    cleanup_startup_cancellation,
    run_blocking_startup_work,
    shield_task,
)
from .chat_template_safety import normalize_messages_for_chat_template
from .drafter_capabilities import (
    continuous_batching_capability,
    explicit_bool,
)

logger = logging.getLogger(__name__)

_ResultT = TypeVar("_ResultT")


_MLX_CACHE_SUFFIX_MULTIPLIERS = {
    "b": 1,
    "kb": 1024,
    "mb": 1024**2,
    "gb": 1024**3,
    "tb": 1024**4,
}


class _NonPositiveLimitError(ValueError):
    """Non-positive MLX_BUFFER_CACHE_LIMIT value."""

    pass


def _parse_mlx_buffer_cache_limit(raw: str) -> int:
    """Parse MLX_BUFFER_CACHE_LIMIT; bare values integer-only, suffixed may be float."""
    if not isinstance(raw, str):
        raise ValueError(f"invalid MLX_BUFFER_CACHE_LIMIT={raw!r}")
    text = raw.strip()
    if not text:
        raise ValueError(f"invalid MLX_BUFFER_CACHE_LIMIT={raw!r}")
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([A-Za-z]*)", text)
    if match is None:
        raise ValueError(f"invalid MLX_BUFFER_CACHE_LIMIT={raw!r}")
    number_text, suffix = match.groups()
    suffix = suffix.lower()
    if not suffix:
        try:
            limit = int(number_text)
        except ValueError:
            raise ValueError(f"invalid MLX_BUFFER_CACHE_LIMIT={raw!r}") from None
        if limit <= 0:
            raise _NonPositiveLimitError(f"non-positive MLX_BUFFER_CACHE_LIMIT={raw!r}")
        return limit
    if suffix not in _MLX_CACHE_SUFFIX_MULTIPLIERS:
        raise ValueError(f"invalid MLX_BUFFER_CACHE_LIMIT={raw!r}")
    number = float(number_text)
    try:
        limit = int(number * _MLX_CACHE_SUFFIX_MULTIPLIERS[suffix])
    except OverflowError:
        raise ValueError(f"invalid MLX_BUFFER_CACHE_LIMIT={raw!r}") from None
    if limit <= 0:
        raise _NonPositiveLimitError(f"non-positive MLX_BUFFER_CACHE_LIMIT={raw!r}")
    return limit


def _resolve_metal_buffer_cache_limit(
    max_recommended: int,
    gpu_memory_utilization: float,
) -> tuple[int, str]:
    """Resolve the MLX retained-buffer cache cap for Metal startup."""
    env_limit = os.environ.get("MLX_BUFFER_CACHE_LIMIT")
    if env_limit:
        try:
            limit = _parse_mlx_buffer_cache_limit(env_limit)
        except _NonPositiveLimitError:
            logger.warning(
                "Ignoring non-positive MLX_BUFFER_CACHE_LIMIT=%r; "
                "using device-scaled cap",
                env_limit,
            )
        except ValueError:
            logger.warning(
                "Ignoring invalid MLX_BUFFER_CACHE_LIMIT=%r; "
                "using device-scaled cap",
                env_limit,
            )
        else:
            return limit, "MLX_BUFFER_CACHE_LIMIT"

    return int(max_recommended * gpu_memory_utilization), "device-scaled"


def _normalize_tool_call_arguments_for_template(messages: list[dict]) -> list[dict]:
    """Normalize OpenAI tool-call replay for templates expecting mappings."""
    return normalize_messages_for_chat_template(messages)


class MLLMModelWrapper:
    """
    Wrapper for MLLM models to make them compatible with BatchGenerator.

    BatchGenerator expects model output to be subscriptable (logits array),
    but MLLM models return LanguageModelOutput objects. This wrapper extracts
    the logits from the output.

    Also handles Gemma 3's required pixel_values argument by injecting None
    for text-only requests.
    """

    def __init__(self, model):
        self._model = model
        # Detect if this is a Gemma 3 model (requires pixel_values as positional arg)
        self._is_gemma3 = (
            hasattr(model, "model_type")
            and "gemma3" in str(getattr(model, "model_type", "")).lower()
        )

    def __call__(self, *args, **kwargs):
        """Call the model and extract logits from LanguageModelOutput."""
        # Gemma 3 requires pixel_values as a positional argument, unlike Qwen
        # which makes it optional. Inject pixel_values=None for text-only requests.
        if self._is_gemma3 and "pixel_values" not in kwargs:
            kwargs["pixel_values"] = None

        output = self._model(*args, **kwargs)
        # If output has logits attribute, return just the logits
        if hasattr(output, "logits"):
            return output.logits
        return output

    def __getattr__(self, name):
        """Forward all other attributes to the wrapped model."""
        return getattr(self._model, name)


class BatchedEngine(BaseEngine):
    """
    Batched engine for continuous batching.

    This engine provides better throughput when serving multiple
    concurrent users by batching requests together.

    For MLLM (multimodal) models, this engine uses MLLMScheduler
    which handles images and videos alongside text generation.
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        scheduler_config: Any | None = None,
        stream_interval: int = 1,
        force_mllm: bool = False,
        gpu_memory_utilization: float = 0.90,
        mllm_draft_model: str | None = None,
        mllm_draft_kind: str | None = None,
        mllm_draft_block_size: int | None = None,
        default_mllm_draft: bool = False,
        specprefill_enabled: bool = False,
        specprefill_threshold: int = 8192,
        specprefill_keep_pct: float = 0.3,
        specprefill_backbone_pct: float = 0.0,
        specprefill_draft_model: str | None = None,
        model_path: str | None = None,
    ):
        """
        Initialize the batched engine.

        Args:
            model_name: HuggingFace model name or local path. This is the
                model's identity: name-based defaults (thinking, Qwen3 EOS)
                key on it.
            trust_remote_code: Whether to trust remote code
            scheduler_config: Optional scheduler configuration
            stream_interval: Tokens to batch before streaming (1=every token)
            force_mllm: Force loading as MLLM even if not auto-detected
            gpu_memory_utilization: Fraction of device memory for Metal allocation
                limit and emergency threshold (0.0-1.0, default 0.90)
            default_mllm_draft: Enable the configured assistant drafter unless a
                request explicitly sets ``mllm_draft`` to false.
            specprefill_enabled: Enable media-aware SpecPrefill for supported VLMs
            specprefill_threshold: Minimum media prompt tokens before engagement
            specprefill_keep_pct: Fraction of prompt chunks to retain
            specprefill_backbone_pct: Fraction reserved for uniform coverage
            specprefill_draft_model: Small text model used to score prompt tokens
            model_path: Already-resolved local snapshot to load ``model_name``
                from. Used only for loading and config.json inspection, never
                for name heuristics. Defaults to ``model_name``.
        """
        self._model_name = model_name
        self._model_path = model_path or model_name
        self._created_at = time.time()
        self._trust_remote_code = trust_remote_code
        self._scheduler_config = scheduler_config
        self._stream_interval = stream_interval
        self._gpu_memory_utilization = gpu_memory_utilization
        self._mllm_draft_model = mllm_draft_model
        self._mllm_draft_kind = mllm_draft_kind
        self._mllm_draft_block_size = mllm_draft_block_size
        self._default_mllm_draft = default_mllm_draft
        self._specprefill_enabled = specprefill_enabled
        self._specprefill_threshold = specprefill_threshold
        self._specprefill_keep_pct = specprefill_keep_pct
        self._specprefill_backbone_pct = specprefill_backbone_pct
        self._specprefill_draft_model_path = specprefill_draft_model
        self._specprefill_draft_model: "Module | None" = None
        self._is_mllm = force_mllm or is_mllm_model(self._model_path)

        self._model: Any | None = None
        self._processor: Any | None = None  # For MLLM
        self._tokenizer: Any | None = None  # For LLM
        self._engine: "AsyncEngineCore | None" = None  # AsyncEngineCore for LLM
        self._mllm_scheduler: "MLLMScheduler | None" = None  # MLLMScheduler for MLLM
        self._mllm_instance: "MLXMultimodalLM | None" = None  # MLXMultimodalLM instance
        self._loaded = False
        self._video_preprocess_lock = asyncio.Lock()
        # Single thread that owns the model; see _generation_worker.
        self._generation_executor: ThreadPoolExecutor | None = None
        self._generation_thread_id: int | None = None

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name

    @property
    def is_mllm(self) -> bool:
        """Check if this is a multimodal model."""
        return self._is_mllm

    @property
    def tokenizer(self) -> Any:
        """Get the tokenizer."""
        if self._is_mllm and self._processor:
            return getattr(self._processor, "tokenizer", self._processor)
        return self._tokenizer

    def prepare_for_start(self) -> None:
        """Load heavyweight model state off the serving event loop."""
        if self._model is not None:
            return

        if self._is_mllm:
            self._prepare_mllm_model()
        else:
            self._prepare_llm_model()

    async def start(self) -> None:
        """Start the engine (load model if not loaded)."""
        if self._loaded:
            return

        try:
            if self._model is None:
                # Load on the thread that drives scheduler.step. MLX buffers
                # carry the stream of the thread that built them, and
                # BatchGenerator captures generation_stream into self._stream
                # when it is created, so the two must be the same thread.
                # Which thread that is depends on the path — see
                # _model_load_executor.
                executor = self._model_load_executor()
                if executor is None:
                    # MLLM: MLLMScheduler steps here, on the event loop.
                    # Keep the pre-existing split for an overridden
                    # prepare_for_start — test doubles may block and do not own
                    # MLX state.
                    if self._uses_default_prepare_for_start():
                        self.prepare_for_start()
                    else:
                        await run_blocking_startup_work(self.prepare_for_start)
                else:
                    await run_blocking_startup_work(
                        self.prepare_for_start, executor=executor
                    )

            if self._is_mllm:
                await self._start_mllm()
            else:
                await self._start_llm()

            self._loaded = True
            logger.info(
                f"BatchedEngine loaded: {self._model_name} (mllm={self._is_mllm})"
            )
        except asyncio.CancelledError:
            await cleanup_startup_cancellation(self.stop)
            raise

    def _uses_default_prepare_for_start(self) -> bool:
        """Return True when prepare_for_start is the class implementation."""
        method = getattr(self.prepare_for_start, "__func__", None)
        return method is BatchedEngine.prepare_for_start

    def _model_load_executor(self) -> ThreadPoolExecutor | None:
        """Thread the model must be built on, or None for the event loop.

        The two batched paths step on different threads, so they have to load
        on different threads:

        - MLLM never touches the generation worker. ``_start_mllm`` drives
          MLLMScheduler, whose ``_process_loop`` calls ``step()`` on the event
          loop with no executor hop, so an MLLM model has to be built there —
          exactly as it was before generation was pinned.
        - Everything else runs through AsyncEngineCore, which steps on the
          worker, so it has to load there. Loading inline on the event loop
          (issue #407) is what left BatchGenerator carrying a stream the
          stepping thread did not have.

        ResidencyManager reads this too, so it must answer for an engine that
        has not started yet.
        """
        if self._is_mllm:
            return None
        return self._generation_worker()

    def _generation_worker(self) -> ThreadPoolExecutor:
        """Return the single thread that owns the model and drives stepping.

        The residency manager also looks this up by name to load models here,
        so it must exist before ``prepare_for_start`` runs and must outlive the
        engine loop.
        """
        if self._generation_executor is None:
            self._generation_thread_id = None
            self._generation_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="engine-core",
                initializer=self._record_generation_thread,
            )
        return self._generation_executor

    def _record_generation_thread(self) -> None:
        """Record the sole worker thread so synchronous calls cannot deadlock."""
        self._generation_thread_id = threading.get_ident()

    def _run_on_generation_worker_sync(
        self, operation: Callable[[], _ResultT]
    ) -> _ResultT:
        """Run an MLX operation on its owner while preserving a sync API."""
        if threading.get_ident() == getattr(self, "_generation_thread_id", None):
            return operation()
        return self._generation_worker().submit(operation).result()

    async def _run_on_generation_worker(
        self, operation: Callable[[], _ResultT]
    ) -> _ResultT:
        """Run an MLX operation on the thread that owns the text model."""
        result: _ResultT = await run_blocking_startup_work(
            operation, executor=self._generation_worker()
        )
        return result

    def _prepare_mllm_model(self) -> None:
        """Load the MLLM model before scheduler startup."""
        from ..models.mllm import MLXMultimodalLM

        if self._model is None or self._processor is None:
            max_kv_size = getattr(self._scheduler_config, "max_kv_size", 0)
            self._mllm_instance = MLXMultimodalLM(
                self._model_path,
                trust_remote_code=self._trust_remote_code,
                max_kv_size=max_kv_size,
                draft_model=self._mllm_draft_model,
                draft_kind=self._mllm_draft_kind,
                draft_block_size=self._mllm_draft_block_size,
            )
            self._mllm_instance.load()
            self._model = self._mllm_instance.model
            self._processor = self._mllm_instance.processor

        if (
            self._specprefill_enabled
            and self._specprefill_draft_model_path
            and self._specprefill_draft_model is None
        ):
            try:
                from mlx_lm import load as mlx_lm_load

                # No return_config request means the result is a pair.
                self._specprefill_draft_model, _ = cast(
                    "tuple[Module, TokenizerWrapper]",
                    mlx_lm_load(self._specprefill_draft_model_path),
                )
                logger.info(
                    "Media SpecPrefill draft loaded: model=%s threshold=%d keep=%.0f%%",
                    self._specprefill_draft_model_path,
                    self._specprefill_threshold,
                    self._specprefill_keep_pct * 100,
                )
            except Exception:
                self._specprefill_draft_model = None
                logger.exception(
                    "Media SpecPrefill draft load failed; media requests will "
                    "use dense prefill"
                )

        # Set Metal memory limits (same as LLM path)
        try:
            import mlx.core as mx

            if mx.metal.is_available():
                device_info = mx.device_info()
                # MLX memory-size fields are integer byte counts.
                max_recommended = cast(
                    int,
                    device_info.get(
                        "max_recommended_working_set_size",
                        device_info.get("memory_size", 0),
                    ),
                )
                if max_recommended > 0:
                    soft_limit = int(max_recommended * self._gpu_memory_utilization)
                    cache_limit, cache_limit_source = _resolve_metal_buffer_cache_limit(
                        max_recommended,
                        self._gpu_memory_utilization,
                    )
                    mx.set_memory_limit(soft_limit)
                    mx.set_cache_limit(cache_limit)
                    pct = self._gpu_memory_utilization * 100
                    logger.info(
                        f"Metal memory limits set: "
                        f"allocation_limit={soft_limit / 1e9:.1f}GB "
                        f"({pct:.0f}% of {max_recommended / 1e9:.1f}GB), "
                        f"buffer_cache_limit={cache_limit / 1e9:.1f}GB "
                        f"({cache_limit_source})"
                    )
        except Exception as e:
            logger.warning(f"Failed to set Metal memory limits: {e}")

        # Inject MTP support if enabled
        if (
            self._scheduler_config
            and self._scheduler_config.enable_mtp
            and self._mllm_draft_model is None
        ):
            self._inject_mtp_mllm()

    async def _start_mllm(self) -> None:
        """Start the MLLM engine with MLLMScheduler (continuous batching)."""
        from ..mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        if self._model is None or self._processor is None:
            self._prepare_mllm_model()

        # Create MLLM scheduler config with batch generator support
        if self._scheduler_config and hasattr(self._scheduler_config, "max_num_seqs"):
            max_num_seqs = self._scheduler_config.max_num_seqs
        else:
            max_num_seqs = 16  # Default for continuous batching

        # Get batch sizes from config if available
        prefill_batch_size = getattr(self._scheduler_config, "prefill_batch_size", 4)
        completion_batch_size = getattr(
            self._scheduler_config, "completion_batch_size", 16
        )

        cache_memory_mb = getattr(self._scheduler_config, "cache_memory_mb", None)
        max_kv_size = getattr(self._scheduler_config, "max_kv_size", 0)
        enable_prefix_cache = getattr(
            self._scheduler_config, "enable_prefix_cache", True
        )
        use_memory_aware_cache = getattr(
            self._scheduler_config, "use_memory_aware_cache", True
        )
        prefix_cache_memory_mb = getattr(
            self._scheduler_config, "cache_memory_mb", None
        )
        prefix_cache_memory_percent = getattr(
            self._scheduler_config, "cache_memory_percent", 0.20
        )
        enable_mtp = (
            self._scheduler_config.enable_mtp if self._scheduler_config else False
        )
        mtp_num_draft = getattr(self._scheduler_config, "mtp_num_draft_tokens", 1)
        kv_quant = getattr(self._scheduler_config, "kv_cache_quantization", False)
        kv_bits = getattr(self._scheduler_config, "kv_cache_quantization_bits", 8)
        # SSD cold tier — same SchedulerConfig fields the standard path reads
        # (cli.py populates ssd_cache_dir/ssd_cache_max_gb).  None = disabled.
        ssd_cache_dir = getattr(self._scheduler_config, "ssd_cache_dir", None)
        ssd_cache_max_gb = getattr(self._scheduler_config, "ssd_cache_max_gb", 10.0)
        kv_group_size = getattr(
            self._scheduler_config, "kv_cache_quantization_group_size", 64
        )

        chunked_prefill_tokens = getattr(
            self._scheduler_config, "chunked_prefill_tokens", 0
        )

        prefill_step_size = getattr(
            self._scheduler_config, "mllm_prefill_step_size", None
        )
        if prefill_step_size is None:
            prefill_step_size = getattr(
                self._scheduler_config, "prefill_step_size", None
            )
        mllm_extra = {}
        if prefill_step_size is not None:
            mllm_extra["prefill_step_size"] = prefill_step_size
        mllm_config = MLLMSchedulerConfig(
            max_num_seqs=max_num_seqs,
            prefill_batch_size=prefill_batch_size,
            completion_batch_size=completion_batch_size,
            enable_vision_cache=True,
            vision_cache_size=100,
            cache_memory_mb=cache_memory_mb,
            enable_prefix_cache=enable_prefix_cache,
            use_memory_aware_cache=use_memory_aware_cache,
            prefix_cache_memory_mb=prefix_cache_memory_mb,
            prefix_cache_memory_percent=prefix_cache_memory_percent,
            enable_mtp=enable_mtp,
            mtp_num_draft_tokens=mtp_num_draft,
            kv_cache_quantization=kv_quant,
            kv_cache_quantization_bits=kv_bits,
            kv_cache_quantization_group_size=kv_group_size,
            chunked_prefill_tokens=chunked_prefill_tokens,
            max_kv_size=max_kv_size,
            ssd_cache_dir=ssd_cache_dir,
            ssd_cache_max_gb=ssd_cache_max_gb,
            specprefill_enabled=self._specprefill_enabled,
            specprefill_threshold=self._specprefill_threshold,
            specprefill_keep_pct=self._specprefill_keep_pct,
            specprefill_backbone_pct=self._specprefill_backbone_pct,
            **mllm_extra,
        )

        # Create and start MLLM scheduler
        scheduler_kwargs: dict[str, Any] = {
            "specprefill_draft_model": self._specprefill_draft_model,
        }
        if self._mllm_draft_model is not None:
            scheduler_kwargs.update(
                {
                    "draft_model": getattr(self._mllm_instance, "_draft_model", None),
                    "draft_kind": self._mllm_draft_kind,
                    "draft_block_size": self._mllm_draft_block_size,
                }
            )
        self._mllm_scheduler = MLLMScheduler(
            model=self._model,
            processor=self._processor,
            config=mllm_config,
            **scheduler_kwargs,
        )
        await self._mllm_scheduler.start()

        logger.info(
            f"MLLM Scheduler started with continuous batching: "
            f"max_num_seqs={max_num_seqs}, prefill_batch={prefill_batch_size}, "
            f"completion_batch={completion_batch_size}, "
            f"prefill_step_size={mllm_config.prefill_step_size}"
        )

    def _inject_mtp_mllm(self) -> None:
        """Inject MTP weights into the MLLM model's language_model."""
        import json
        from pathlib import Path

        from mlx_lm.utils import _download

        model = self._model
        assert model is not None
        model_path = Path(_download(self._model_path))
        config_path = model_path / "config.json"
        if not config_path.exists():
            logger.warning("[MTP-MLLM] No config.json found, skipping MTP")
            return

        with open(config_path) as f:
            config = json.load(f)

        text_config = config.get("text_config", config)
        num_mtp = text_config.get("mtp_num_hidden_layers", 0)
        if num_mtp == 0:
            num_mtp = text_config.get(
                "num_nextn_predict_layers",
                config.get("num_nextn_predict_layers", 0),
            )
        if num_mtp == 0:
            logger.info("[MTP-MLLM] No MTP layers in config, skipping")
            return

        # Navigate to text model
        text_model = model
        if hasattr(model, "language_model"):
            text_model = model.language_model
        if getattr(text_model, "mtp", None) is not None:
            logger.info("[MTP-MLLM] Model already has MTP, skipping injection")
            return

        model_type = text_config.get("model_type", config.get("model_type", ""))
        if "qwen3_5" in model_type:
            from ..patches.qwen3_5_mtp import inject_mtp_support

            ok = inject_mtp_support(model, model_path, config)
            if ok:
                logger.info("[MTP-MLLM] Qwen3.5 MTP injected successfully")
            else:
                logger.warning("[MTP-MLLM] Qwen3.5 MTP injection failed")
        else:
            logger.info(f"[MTP-MLLM] MTP not supported for model_type={model_type}")

    def _prepare_llm_model(self) -> None:
        """Load the LLM model/tokenizer before engine loop startup."""
        from ..utils.tokenizer import load_model_with_fallback

        if self._model is not None and self._tokenizer is not None:
            return

        # Build tokenizer config
        tokenizer_config: dict[str, Any] = {
            "trust_remote_code": self._trust_remote_code
        }

        # Qwen3 fix
        if "qwen3" in self._model_name.lower() or "Qwen3" in self._model_name:
            tokenizer_config["eos_token"] = "<|im_end|>"

        self._model, self._tokenizer = load_model_with_fallback(
            self._model_path,
            tokenizer_config=tokenizer_config,
            model_id=self._model_name,
        )

        # Validate MTP support if enabled
        if self._scheduler_config and self._scheduler_config.enable_mtp:
            from ..patches.qwen3_5_mtp import validate_mtp_support as validate_35
            from ..patches.qwen3_next_mtp import validate_mtp_support

            if validate_mtp_support(self._model) or validate_35(self._model):
                logger.info("[MTP] Model validated for MTP speculative decoding")
            else:
                logger.warning(
                    "[MTP] MTP validation failed — --enable-mtp will be ignored. "
                    "See warnings above for details."
                )

        self._configure_metal_memory_limits()

    def _configure_metal_memory_limits(self) -> None:
        """Make MLX allocation failures graceful during startup."""
        try:
            import mlx.core as mx

            if mx.metal.is_available():
                device_info = mx.device_info()
                # MLX memory-size fields are integer byte counts.
                max_recommended = cast(
                    int,
                    device_info.get(
                        "max_recommended_working_set_size",
                        device_info.get("memory_size", 0),
                    ),
                )
                if max_recommended > 0:
                    soft_limit = int(max_recommended * self._gpu_memory_utilization)
                    cache_limit, cache_limit_source = _resolve_metal_buffer_cache_limit(
                        max_recommended,
                        self._gpu_memory_utilization,
                    )
                    mx.set_memory_limit(soft_limit)
                    mx.set_cache_limit(cache_limit)
                    pct = self._gpu_memory_utilization * 100
                    logger.info(
                        f"Metal memory limits set: "
                        f"allocation_limit={soft_limit / 1e9:.1f}GB "
                        f"({pct:.0f}% of {max_recommended / 1e9:.1f}GB), "
                        f"buffer_cache_limit={cache_limit / 1e9:.1f}GB "
                        f"({cache_limit_source})"
                    )
        except Exception as e:
            logger.warning(f"Failed to set Metal memory limits: {e}")

    async def _start_llm(self) -> None:
        """Start the LLM engine with AsyncEngineCore."""
        from ..engine_core import AsyncEngineCore, EngineConfig
        from ..scheduler import SchedulerConfig

        if self._model is None or self._tokenizer is None:
            self._prepare_llm_model()

        # Validate MTP support if enabled
        if self._scheduler_config and self._scheduler_config.enable_mtp:
            from ..patches.qwen3_next_mtp import validate_mtp_support

            if validate_mtp_support(self._model):
                logger.info("[MTP] Model validated for MTP speculative decoding")
            else:
                logger.warning(
                    "[MTP] MTP validation failed — --enable-mtp will be ignored. "
                    "See warnings above for details."
                )

        # Create engine config
        scheduler_config = self._scheduler_config or SchedulerConfig()
        engine_config = EngineConfig(
            model_name=self._model_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
            gpu_memory_utilization=self._gpu_memory_utilization,
        )

        # Create async engine, stepping on the thread that loaded the model.
        self._engine = AsyncEngineCore(
            model=self._model,
            tokenizer=self._tokenizer,
            config=engine_config,
            generation_worker=self._generation_worker(),
        )

        await self._engine.engine.start()

    def is_healthy(self) -> bool:
        """Check whether the underlying scheduler/engine loop is still alive."""
        if not self._loaded:
            return True
        if self._mllm_scheduler is not None and not self._mllm_scheduler.is_healthy():
            return False
        if self._engine is not None and not self._engine.engine.is_healthy():
            return False
        return True

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        mllm_scheduler = self._mllm_scheduler
        if mllm_scheduler is not None:
            await mllm_scheduler.stop()

        engine = self._engine
        if engine is not None:
            await engine.stop()
            await self._run_on_generation_worker(engine.engine.close)

        generation_executor = self._generation_executor
        if generation_executor is not None:
            # Flush thread-local MLX state before retiring the thread that owns
            # the text model and its streams. The dispatch drains before
            # propagating cancellation, so skipped cleanup remains retryable.
            await self._run_on_generation_worker(mx.clear_cache)
            generation_executor.shutdown(wait=True)
            self._generation_executor = None
            self._generation_thread_id = None

        self._mllm_scheduler = None
        self._engine = None
        self._model = None
        self._tokenizer = None
        self._processor = None
        self._mllm_instance = None
        self._specprefill_draft_model = None
        self._loaded = False

        # Chunked prefill and MTP patch closures over the batch generator onto
        # the generator itself, so it (and the model it reaches) sits in a
        # reference cycle that dropping the attributes above cannot free. An
        # idle server can go a long time without a full collection, so collect
        # now (with the locals above released, or they keep the cycle
        # reachable), then hand the freed buffers back to the OS.
        mllm_scheduler = engine = generation_executor = None
        gc.collect()
        mx.clear_cache()
        logger.info("BatchedEngine stopped")

    async def _extract_chat_media(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[str], list[str], list[str]]:
        _, images, videos, audios = extract_multimodal_content(messages)
        if self._is_mllm and videos:
            from ..models.mllm import expand_video_parts

            # The batch generator treats video frames as images. Expand them
            # before templating so every image gets a placeholder in order.
            # Sampling materializes a whole clip before scheduler admission.
            # Keep the slot until the worker finishes, even on request cancellation.
            await self._video_preprocess_lock.acquire()
            task = asyncio.create_task(asyncio.to_thread(expand_video_parts, messages))
            task.add_done_callback(lambda _: self._video_preprocess_lock.release())
            messages = await shield_task(task)
            _, images, videos, audios = extract_multimodal_content(messages)
        return messages, images, videos, audios

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        num_images: int = 0,
        num_audios: int = 0,
        chat_template_kwargs: dict[str, Any] | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        """Apply chat template to messages.

        Uses the processor's (or tokenizer's) apply_chat_template with the
        full message list so that system prompts and conversation history
        are preserved. The previous implementation extracted only the last
        user message text via mlx_vlm.prompt_utils.apply_chat_template,
        which dropped system prompts and all prior turns.
        """
        messages = _normalize_tool_call_arguments_for_template(messages)

        # Choose the best template applicator.
        # For MLLM models, the processor handles special vision tokens.
        # For text-only models, the tokenizer is sufficient.
        template_applicator = None
        if (
            self._is_mllm
            and self._processor
            and hasattr(self._processor, "apply_chat_template")
        ):
            template_applicator = self._processor
        elif hasattr(self.tokenizer, "apply_chat_template"):
            template_applicator = self.tokenizer

        if template_applicator is not None:
            # Convert OpenAI image_url content parts to HuggingFace format
            # so the processor can insert the correct vision placeholder tokens.
            if self._is_mllm and (num_images > 0 or num_audios > 0):
                messages = self._prepare_mllm_messages(messages)

            # Per-request enable_thinking override; default: True unless coder model.
            if enable_thinking is None:
                enable_thinking = "coder" not in self._model_name.lower()
            template_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
            }
            if chat_template_kwargs:
                template_kwargs.update(chat_template_kwargs)
            if tools and "tools" not in template_kwargs:
                template_kwargs["tools"] = tools

            tokenizer_applicator = None
            tokenizer = self.tokenizer
            if template_applicator is not tokenizer and hasattr(
                tokenizer, "apply_chat_template"
            ):
                tokenizer_applicator = tokenizer

            try:
                prompt: str = template_applicator.apply_chat_template(
                    messages, **template_kwargs
                )
                return prompt
            except ValueError as e:
                # Some HF processors define apply_chat_template but do not carry
                # a template (e.g. Gemma-3 processor). Retry on tokenizer.
                if (
                    tokenizer_applicator is not None
                    and "does not have a chat template" in str(e)
                ):
                    prompt = tokenizer_applicator.apply_chat_template(
                        messages, **template_kwargs
                    )
                    return prompt
                raise
            except TypeError as e:
                # Some templates don't accept extra kwargs; retry without them.
                logger.debug(f"Chat template TypeError, retrying without extras: {e}")
                for key in [
                    "tools",
                    "enable_thinking",
                    *(chat_template_kwargs or {}).keys(),
                ]:
                    template_kwargs.pop(key, None)
                prompt = template_applicator.apply_chat_template(
                    messages, **template_kwargs
                )
                return prompt
        else:
            # Fallback for models without apply_chat_template
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            return prompt + "\nassistant:"

    @staticmethod
    def _prepare_mllm_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert OpenAI-style multimodal content to HuggingFace format.

        The OpenAI API uses ``{"type": "image_url", "image_url": {"url": ...}}``
        and ``{"type": "audio_url", "audio_url": {"url": ...}}`` while
        HuggingFace processors expect ``{"type": "image"}`` / ``{"type": "audio"}``.

        Args:
            messages: List of chat messages in OpenAI format. Each message is a
                dict with at least ``role`` and ``content`` keys.

        Returns:
            A new list of messages with ``image_url`` / ``audio_url`` parts
            replaced by ``{"type": "image"}`` / ``{"type": "audio"}`` entries
            for the HuggingFace processor.
        """
        prepared = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                new_content: list[dict | str] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        new_content.append({"type": "image"})
                    elif isinstance(part, dict) and part.get("type") == "audio_url":
                        new_content.append({"type": "audio"})
                    elif isinstance(part, (dict | str)):
                        new_content.append(part)
                    # skip non-dict/non-str parts to avoid passing unexpected types
                prepared.append({**msg, "content": new_content})
            else:
                prepared.append(msg)
        return prepared

    async def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        audio: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate a complete response (non-streaming).

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stop: Stop sequences
            images: Optional image URLs/paths (for MLLM)
            videos: Optional video URLs/paths (for MLLM)
            audio: Optional audio URLs/paths (for MLLM)
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with complete text
        """
        if not self._loaded:
            await self.start()

        if self._is_mllm and self._mllm_scheduler:
            # Use MLLM scheduler for all requests when model is multimodal.
            # MLLM models only initialise the _mllm_scheduler (not _engine),
            # so text-only requests must also be routed here.
            output = await self._mllm_scheduler.generate(
                prompt=prompt,
                images=images,
                videos=videos,
                audio=audio,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=kwargs.pop("top_k", 0),
                min_p=kwargs.pop("min_p", 0.0),
                presence_penalty=kwargs.pop("presence_penalty", 0.0),
                repetition_penalty=kwargs.pop("repetition_penalty", 1.0),
                logits_processors=kwargs.pop("logits_processors", None),
                mllm_draft=bool(kwargs.pop("mllm_draft", self._default_mllm_draft)),
                specprefill=kwargs.pop("specprefill", None),
                specprefill_keep_pct=kwargs.pop("specprefill_keep_pct", None),
                specprefill_backbone_pct=kwargs.pop("specprefill_backbone_pct", None),
            )

            return GenerationOutput(
                text=clean_output_text(output.output_text),
                tokens=output.output_token_ids,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finish_reason=output.finish_reason,
                mtp_drafts=output.mtp_drafts,
                mtp_accepted=output.mtp_accepted,
                specprefill_outcome=getattr(output, "specprefill_outcome", None),
            )

        # Use LLM engine for text-only (non-MLLM models)
        from ..request import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=kwargs.pop("top_k", 0),
            min_p=kwargs.pop("min_p", 0.0),
            presence_penalty=kwargs.pop("presence_penalty", 0.0),
            repetition_penalty=kwargs.pop("repetition_penalty", 1.0),
            stop=stop or [],
            logits_processors=kwargs.pop("logits_processors", None),
        )

        assert self._engine is not None
        output = await self._engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
        )

        text = clean_output_text(output.output_text)

        return GenerationOutput(
            text=text,
            tokens=output.output_token_ids,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            finish_reason=output.finish_reason,
            mtp_drafts=output.mtp_drafts,
            mtp_accepted=output.mtp_accepted,
        )

    async def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: list[str] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        audio: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream generation token by token.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            stop: Stop sequences
            images: Optional image URLs/paths (for MLLM)
            videos: Optional video URLs/paths (for MLLM)
            audio: Optional audio URLs/paths (for MLLM)
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        if not self._loaded:
            await self.start()

        if self._is_mllm and self._mllm_scheduler:
            # Use MLLM scheduler for all streaming when model is multimodal
            request_id = await self._mllm_scheduler.add_request_async(
                prompt=prompt,
                images=images,
                videos=videos,
                audio=audio,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=kwargs.pop("top_k", 0),
                min_p=kwargs.pop("min_p", 0.0),
                presence_penalty=kwargs.pop("presence_penalty", 0.0),
                repetition_penalty=kwargs.pop("repetition_penalty", 1.0),
                logits_processors=kwargs.pop("logits_processors", None),
                mllm_draft=bool(kwargs.pop("mllm_draft", self._default_mllm_draft)),
                specprefill=kwargs.pop("specprefill", None),
                specprefill_keep_pct=kwargs.pop("specprefill_keep_pct", None),
                specprefill_backbone_pct=kwargs.pop("specprefill_backbone_pct", None),
            )

            async for output in self._mllm_scheduler.stream_outputs(request_id):
                yield GenerationOutput(
                    text=clean_output_text(output.output_text),
                    new_text=output.new_text,
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                    finished=output.finished,
                    finish_reason=output.finish_reason,
                    mtp_drafts=output.mtp_drafts,
                    mtp_accepted=output.mtp_accepted,
                    specprefill_outcome=getattr(output, "specprefill_outcome", None),
                )
            return

        # Use LLM engine for text-only
        from ..request import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=kwargs.pop("top_k", 0),
            min_p=kwargs.pop("min_p", 0.0),
            presence_penalty=kwargs.pop("presence_penalty", 0.0),
            repetition_penalty=kwargs.pop("repetition_penalty", 1.0),
            stop=stop or [],
            logits_processors=kwargs.pop("logits_processors", None),
        )

        prefix_boundary = kwargs.pop("prefix_boundary", 0)
        assert self._engine is not None
        request_id = await self._engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            prefix_boundary=prefix_boundary,
        )

        async for output in self._engine.stream_outputs(request_id):
            text = clean_output_text(output.output_text)

            yield GenerationOutput(
                text=text,
                new_text=output.new_text,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finished=output.finished,
                finish_reason=output.finish_reason,
                mtp_drafts=output.mtp_drafts,
                mtp_accepted=output.mtp_accepted,
            )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        tools: list[dict] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Chat completion (non-streaming).

        For MLLM models, all requests (including text-only) are routed through
        the MLLMScheduler for vision-aware batched generation.
        For non-MLLM models, uses the LLM engine with BatchGenerator.

        Args:
            messages: List of chat messages (OpenAI format)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            tools: Optional tool definitions
            images: Optional image URLs/paths
            videos: Optional video URLs/paths
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with assistant response
        """
        if not self._loaded:
            await self.start()

        # Extract images/videos/audio from messages (OpenAI multimodal format)
        # Note: We only use extracted media here, messages are already processed by server
        messages, extracted_images, extracted_videos, extracted_audios = (
            await self._extract_chat_media(messages)
        )
        all_images = (images or []) + extracted_images
        all_videos = (videos or []) + extracted_videos
        all_audios = extracted_audios

        # Convert tools for template
        template_tools = convert_tools_for_template(tools) if tools else None
        chat_template_kwargs = dict(kwargs.pop("chat_template_kwargs", {}) or {})

        # Per-request enable_thinking override
        enable_thinking = kwargs.pop("enable_thinking", None)

        # Apply chat template
        prompt = self._apply_chat_template(
            messages,
            template_tools,
            num_images=len(all_images),
            num_audios=len(all_audios),
            chat_template_kwargs=chat_template_kwargs,
            enable_thinking=enable_thinking,
        )

        return await self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            audio=all_audios if all_audios else None,
            **kwargs,
        )

    def _compute_prefix_boundary(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> int:
        """Compute token count for the shared prefix across message variations.

        Uses a two-tokenization approach: tokenize the full prompt twice
        (once as-is, once with the last user message replaced by a dummy)
        and find the longest common prefix (LCP).  This gives the exact
        boundary where different user suffixes diverge, avoiding template
        discrepancies (e.g. Qwen3 <think> markers on last assistant).
        """
        # Find index of last user message
        last_user_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break
        if last_user_idx is None or last_user_idx == 0:
            return 0
        try:
            template_tools = convert_tools_for_template(tools) if tools else None

            # Tokenize the real prompt
            real_prompt = self._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=chat_template_kwargs,
            )

            # Build a dummy variant with different last user content
            dummy_messages = list(messages)
            dummy_messages[last_user_idx] = {
                **messages[last_user_idx],
                "content": "XXXXXXXXXX",
            }
            dummy_prompt = self._apply_chat_template(
                dummy_messages,
                template_tools,
                chat_template_kwargs=chat_template_kwargs,
            )

            tokenizer = self.tokenizer
            if hasattr(tokenizer, "tokenizer"):
                tokenizer = tokenizer.tokenizer

            real_tokens = tokenizer.encode(real_prompt)
            dummy_tokens = tokenizer.encode(dummy_prompt)

            # Find LCP — the point where the two diverge is the boundary
            lcp = 0
            for j in range(min(len(real_tokens), len(dummy_tokens))):
                if real_tokens[j] != dummy_tokens[j]:
                    break
                lcp = j + 1

            return lcp
        except Exception:
            return 0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        tools: list[dict] | None = None,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream chat completion token by token.

        For MLLM models, all requests (including text-only) are streamed through
        the MLLMScheduler for vision-aware batched generation.
        For non-MLLM models, uses the LLM engine with BatchGenerator.

        Args:
            messages: List of chat messages (OpenAI format)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            tools: Optional tool definitions
            images: Optional image URLs/paths
            videos: Optional video URLs/paths
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        if not self._loaded:
            await self.start()

        # Extract images/videos/audio from messages (OpenAI multimodal format)
        # Note: We only use extracted media here, messages are already processed by server
        messages, extracted_images, extracted_videos, extracted_audios = (
            await self._extract_chat_media(messages)
        )
        all_images = (images or []) + extracted_images
        all_videos = (videos or []) + extracted_videos
        all_audios = extracted_audios

        # Convert tools for template
        template_tools = convert_tools_for_template(tools) if tools else None
        chat_template_kwargs = dict(kwargs.pop("chat_template_kwargs", {}) or {})

        # Per-request enable_thinking override
        enable_thinking = kwargs.pop("enable_thinking", None)

        # Apply chat template
        prompt = self._apply_chat_template(
            messages,
            template_tools,
            num_images=len(all_images),
            num_audios=len(all_audios),
            chat_template_kwargs=chat_template_kwargs,
            enable_thinking=enable_thinking,
        )

        # Compute prefix boundary for cache
        prefix_boundary = self._compute_prefix_boundary(
            messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
        )
        if prefix_boundary > 0:
            kwargs["prefix_boundary"] = prefix_boundary

        async for output in self.stream_generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            audio=all_audios if all_audios else None,
            **kwargs,
        ):
            yield output

    def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        stats: dict[str, Any] = {
            "engine_type": "batched",
            "model_name": self._model_name,
            "uptime_seconds": time.time() - self._created_at,
            "is_mllm": self._is_mllm,
            "loaded": self._loaded,
            "stream_interval": self._stream_interval,
        }

        if self._mllm_scheduler:
            mllm_stats = self._mllm_scheduler.get_stats()
            stats["mllm_scheduler"] = mllm_stats
            # Promote stats to top-level for /v1/status and monitoring
            for key in (
                "running",
                "num_running",
                "num_waiting",
                "num_requests_processed",
                "total_prompt_tokens",
                "total_completion_tokens",
                "steps_executed",
                "metal_active_memory_gb",
                "metal_peak_memory_gb",
                "metal_cache_memory_gb",
                "memory_aware_cache",
                "paged_cache",
                "prefix_cache",
                "batch_generator",
                "mtp",
                "specprefill",
                "requests",
            ):
                if key in mllm_stats:
                    stats[key] = mllm_stats[key]
            if self._mllm_draft_model is not None:
                mtp_stats = stats.setdefault("mtp", {})
                mtp_stats.setdefault("enabled", True)
                mtp_stats.setdefault("implementation", "external_assistant")
                if "continuous_batching_supported" in mtp_stats:
                    batch_capability = explicit_bool(
                        mtp_stats["continuous_batching_supported"]
                    )
                else:
                    loaded_drafter = getattr(self._mllm_instance, "_draft_model", None)
                    batch_capability = continuous_batching_capability(loaded_drafter)
                mtp_stats.update(
                    {
                        "draft_model": self._mllm_draft_model,
                        "draft_kind": self._mllm_draft_kind,
                        "draft_block_size": self._mllm_draft_block_size,
                        "default_enabled": self._default_mllm_draft,
                        "continuous_batching_supported": batch_capability,
                    }
                )
            # MLLM engine is always "running" once loaded
            if "running" not in stats:
                stats["running"] = self._loaded
        elif self._engine:
            stats.update(self._engine.get_stats())

        return stats

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get cache statistics."""
        if self._mllm_scheduler and self._mllm_scheduler.batch_generator:
            return {
                "prefix_cache": self._mllm_scheduler.batch_generator.get_prefix_cache_stats(),
                "vision_embedding_cache": self._mllm_scheduler.batch_generator.get_vision_cache_stats(),
            }
        elif self._engine:
            return self._engine.get_cache_stats()
        return None

    def clear_runtime_caches(self) -> dict[str, Any] | None:
        """Clear engine-managed runtime caches."""
        if self._mllm_scheduler is not None:
            return self._mllm_scheduler.clear_runtime_caches()
        if self._engine is not None:
            return self._run_on_generation_worker_sync(
                self._engine.clear_runtime_caches
            )
        return None

    async def _clear_runtime_caches_on_owner(self) -> dict[str, Any] | None:
        """Clear runtime caches on the thread that owns their MLX arrays."""
        if self._mllm_scheduler is not None:
            return self.clear_runtime_caches()
        if self._engine is not None:
            return await self._run_on_generation_worker(
                self._engine.clear_runtime_caches
            )
        return None

    async def abort_request(self, request_id: str) -> bool:
        """Abort an active or queued batched request by request ID."""
        if self._mllm_scheduler is not None:
            return self._mllm_scheduler.abort_request(request_id)
        if self._engine is not None and hasattr(self._engine, "abort_request"):
            result = self._engine.abort_request(request_id)
            if inspect.isawaitable(result):
                return await result
            return result
        return False

    def save_cache_to_disk(self, cache_dir: str) -> bool:
        """Save prefix cache to disk for persistence across restarts."""
        if self._mllm_scheduler and self._mllm_scheduler.batch_generator:
            pc = self._mllm_scheduler.batch_generator.prefix_cache
            if pc is not None:
                return pc.save_to_disk(cache_dir)
        if self._engine:
            return self._run_on_generation_worker_sync(
                partial(self._engine.save_cache_to_disk, cache_dir)
            )
        return False

    async def _save_cache_to_disk_on_owner(self, cache_dir: str) -> bool:
        """Persist cache data on the model-owner thread."""
        if self._mllm_scheduler is not None:
            return self.save_cache_to_disk(cache_dir)
        if self._engine is not None:
            return await self._run_on_generation_worker(
                partial(self._engine.save_cache_to_disk, cache_dir)
            )
        return False

    def load_cache_from_disk(self, cache_dir: str) -> int:
        """Load prefix cache from disk. Returns number of entries loaded."""
        if self._mllm_scheduler:
            self._mllm_scheduler._ensure_batch_generator()
            assert self._mllm_scheduler.batch_generator is not None
            pc = self._mllm_scheduler.batch_generator.prefix_cache
            if pc is not None:
                return pc.load_from_disk(cache_dir)
        if self._engine:
            return self._run_on_generation_worker_sync(
                partial(self._engine.load_cache_from_disk, cache_dir)
            )
        return 0

    async def _load_cache_from_disk_on_owner(self, cache_dir: str) -> int:
        """Restore cache data on the model-owner thread."""
        if self._mllm_scheduler is not None:
            return self.load_cache_from_disk(cache_dir)
        if self._engine is not None:
            return await self._run_on_generation_worker(
                partial(self._engine.load_cache_from_disk, cache_dir)
            )
        return 0

    def clear_prefix_cache(self) -> bool:
        """Clear the in-memory prefix cache. Used by bench-serve for clean
        cold-start measurements between configurations.

        Returns whether a prefix cache was cleared, so the server never
        reports success for an engine that had nothing it could clear."""
        if self._mllm_scheduler and self._mllm_scheduler.batch_generator:
            pc = self._mllm_scheduler.batch_generator.prefix_cache
            if pc is not None and hasattr(pc, "clear"):
                pc.clear()
                # Return the freed buffers to the OS (issue #793).
                gc.collect()
                mx.clear_cache()
                return True
        if self._engine and hasattr(self._engine, "clear_prefix_cache"):
            cleared = self._run_on_generation_worker_sync(
                self._engine.clear_prefix_cache
            )
            return cleared is True
        return False

    async def _clear_prefix_cache_on_owner(self) -> bool:
        """Clear the prefix cache on the thread that owns its MLX arrays.

        Returns whether a prefix cache was cleared.
        """
        if self._mllm_scheduler is not None:
            return self.clear_prefix_cache()
        if self._engine is not None and hasattr(self._engine, "clear_prefix_cache"):
            cleared = await self._run_on_generation_worker(
                self._engine.clear_prefix_cache
            )
            return cleared is True
        return False
