# SPDX-License-Identifier: Apache-2.0
"""
MLX Language Model wrapper.

This module provides a wrapper around mlx-lm for LLM inference,
integrating with vLLM's model execution system.
"""

import logging
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    import mlx.core as mx

logger = logging.getLogger(__name__)


def make_bounded_prompt_cache(model: Any, max_kv_size: int) -> list[Any]:
    """Build a prompt cache that keeps at most ``max_kv_size`` tokens per layer.

    mlx-lm ignores ``max_kv_size`` for models with their own ``make_cache``
    (Llama, Gemma and others), so bound those layers as the scheduler does.
    """
    from mlx_lm.models.cache import make_prompt_cache

    from ..scheduler import Scheduler

    cache = make_prompt_cache(model, max_kv_size=max_kv_size)
    bounded: list[Any] = Scheduler._bound_cache_layers(cache, max_kv_size)
    return bounded


@dataclass
class GenerationOutput:
    """Output from text generation."""

    text: str
    tokens: list[int]
    finish_reason: str | None = None


@dataclass
class StreamingOutput:
    """Streaming output chunk."""

    text: str
    token: int
    finished: bool = False
    finish_reason: str | None = None
    prompt_tokens: int = 0


class MLXLanguageModel:
    """
    Wrapper around mlx-lm for LLM inference.

    This class provides a unified interface for loading and running
    inference on language models using Apple's MLX framework.

    Example:
        >>> model = MLXLanguageModel("mlx-community/Llama-3.2-3B-Instruct-4bit")
        >>> output = model.generate("Hello, how are you?", max_tokens=100)
        >>> print(output.text)
    """

    def __init__(
        self,
        model_name: str,
        tokenizer_name: str | None = None,
        trust_remote_code: bool = False,
        mtp: bool = False,
        mtp_num_draft_tokens: int = 1,
        model_id: str | None = None,
        max_kv_size: int = 0,
    ):
        """
        Initialize the MLX language model.

        Args:
            model_name: HuggingFace model name or local path
            tokenizer_name: Optional separate tokenizer name
            trust_remote_code: Whether to trust remote code
            mtp: Enable native MTP speculative decoding (model must have MTP head)
            mtp_num_draft_tokens: Draft tokens per speculative MTP step
            model_id: The model's identity when ``model_name`` is a resolved
                local snapshot; name-based fixes key on it. Defaults to
                ``model_name``.
            max_kv_size: Maximum KV cache size per sequence (0 = unbounded)
        """
        self.model_name = model_name
        self.model_id = model_id or model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.trust_remote_code = trust_remote_code
        self._mtp = mtp
        self._mtp_num_draft_tokens = mtp_num_draft_tokens
        self.max_kv_size = max_kv_size

        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self._loaded = False

    def load(self) -> None:
        """Load the model and tokenizer."""
        if self._loaded:
            return

        try:
            from ..utils.tokenizer import load_model_with_fallback

            logger.info(f"Loading model: {self.model_name}")

            # Build tokenizer config
            tokenizer_config: dict[str, Any] = {
                "trust_remote_code": self.trust_remote_code
            }

            # Qwen3 fix: eos_token changed from <|im_end|> to <|endoftext|>
            # but chat template still uses <|im_end|>, so we need to set it explicitly
            if "qwen3" in self.model_id.lower():
                tokenizer_config["eos_token"] = "<|im_end|>"
                logger.info("Qwen3 detected: setting eos_token to <|im_end|>")

            self.model, self.tokenizer = load_model_with_fallback(
                self.model_name,
                tokenizer_config=tokenizer_config,
                model_id=self.model_id,
            )

            self._loaded = True
            logger.info(f"Model loaded successfully: {self.model_name}")

        except ImportError as err:
            raise ImportError(
                "mlx-lm is required for LLM inference. Install with: pip install mlx-lm"
            ) from err
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _create_sampler(
        self,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
    ):
        """Create a sampler for text generation."""
        from mlx_lm.sample_utils import make_sampler

        return make_sampler(
            temp=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )

    def _create_logits_processors(
        self,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
    ):
        """Create logits processors for penalty-based sampling."""
        from mlx_lm.sample_utils import make_logits_processors

        processors = make_logits_processors(
            repetition_penalty=(
                repetition_penalty if repetition_penalty != 1.0 else None
            ),
            presence_penalty=presence_penalty if presence_penalty != 0.0 else None,
        )
        return processors if processors else None

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        stop: list[str] | None = None,
        logits_processors: list | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt text
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (0 = greedy)
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling (0 = disabled)
            min_p: Minimum probability threshold
            presence_penalty: Additive penalty for token presence
            repetition_penalty: Multiplicative penalty for repeating tokens
            stop: List of stop sequences
            logits_processors: Optional externally-supplied logits processors
                (e.g. JSON schema constrained decoding).  Merged with built-in
                penalty processors.

        Returns:
            GenerationOutput with generated text and tokens
        """
        if not self._loaded:
            self.load()

        from mlx_lm import generate

        # Create sampler and logits processors with full Unsloth params
        sampler = self._create_sampler(temperature, top_p, top_k, min_p)
        penalty_processors = self._create_logits_processors(
            presence_penalty, repetition_penalty
        )
        # Merge any externally-provided logits_processors with penalty processors
        all_processors = penalty_processors or []
        if logits_processors:
            all_processors = list(logits_processors) + all_processors

        # Generate text
        assert self.model is not None
        assert self.tokenizer is not None
        cache_kwargs: dict[str, Any] = {}
        if self.max_kv_size > 0:
            cache_kwargs["prompt_cache"] = make_bounded_prompt_cache(
                self.model, self.max_kv_size
            )
        output_text = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=all_processors if all_processors else None,
            verbose=False,
            **cache_kwargs,
        )

        # Tokenize output to get token IDs
        assert self.tokenizer is not None
        tokens = self.tokenizer.encode(output_text)

        # Determine finish reason
        finish_reason = "length" if len(tokens) >= max_tokens else "stop"

        return GenerationOutput(
            text=output_text,
            tokens=tokens,
            finish_reason=finish_reason,
        )

    def stream_generate(
        self,
        prompt: Union[str, "mx.array", list[int]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        stop: list[str] | None = None,
        logits_processors: list | None = None,
        prompt_cache=None,
        **kwargs,
    ) -> Generator[StreamingOutput, None, None]:
        """
        Stream text generation token by token.

        Args:
            prompt: Input prompt text, token array, or token id list
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (0 = greedy)
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling (0 = disabled)
            min_p: Minimum probability threshold
            presence_penalty: Additive penalty for token presence
            repetition_penalty: Multiplicative penalty for repeating tokens
            stop: List of stop sequences
            prompt_cache: Pre-populated KV cache (e.g. from SpecPrefill)

        Yields:
            StreamingOutput for each generated token
        """
        if not self._loaded:
            self.load()

        from mlx_lm import stream_generate

        # Create sampler and logits processors with full Unsloth params
        sampler = self._create_sampler(temperature, top_p, top_k, min_p)
        penalty_processors = self._create_logits_processors(
            presence_penalty, repetition_penalty
        )
        # Merge any externally-provided logits_processors with penalty processors
        all_processors = None
        if penalty_processors or logits_processors:
            all_processors = (logits_processors or []) + (penalty_processors or [])

        # Count prompt tokens once upfront
        assert self.tokenizer is not None
        if isinstance(prompt, str):
            num_prompt_tokens = len(self.tokenizer.encode(prompt))
        else:
            num_prompt_tokens = len(prompt)

        stop_list = stop or []
        max_stop_len = max((len(s) for s in stop_list), default=0)
        accumulated_tail = ""

        mtp_kwargs: dict[str, Any] = {}
        if self._mtp:
            mtp_kwargs["num_draft_tokens"] = self._mtp_num_draft_tokens
        if prompt_cache is None and self.max_kv_size > 0:
            prompt_cache = make_bounded_prompt_cache(self.model, self.max_kv_size)
        if prompt_cache is not None:
            mtp_kwargs["prompt_cache"] = prompt_cache

        assert self.model is not None
        for token_count, response in enumerate(
            stream_generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=all_processors,
                **mtp_kwargs,
            ),
            start=1,
        ):
            # response.text is the new token text (not accumulated)
            new_text = response.text

            # Check for stop sequences against a bounded tail rather than
            # accumulating the full response (which is O(n^2) over the loop).
            should_stop = False
            if max_stop_len > 0:
                combined = accumulated_tail + new_text
                for stop_seq in stop_list:
                    if stop_seq in combined:
                        should_stop = True
                        break
                accumulated_tail = combined[-max_stop_len:]

            # The backend can report EOS on the last allowed token.
            finish_reason = (
                "stop" if should_stop else getattr(response, "finish_reason", None)
            )
            if finish_reason is None and token_count >= max_tokens:
                finish_reason = "length"
            finished = finish_reason is not None

            yield StreamingOutput(
                text=new_text,
                token=response.token if hasattr(response, "token") else 0,
                finished=finished,
                finish_reason=finish_reason,
                prompt_tokens=num_prompt_tokens,
            )

            if finished:
                break

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        tools: list | None = None,
        chat_template_kwargs: dict | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate a chat response.

        Args:
            messages: List of chat messages [{"role": "user", "content": "..."}]
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            tools: Optional list of tools for function calling
            **kwargs: Additional generation parameters

        Returns:
            GenerationOutput with the assistant's response
        """
        if not self._loaded:
            self.load()

        assert self.tokenizer is not None

        # Apply chat template
        if hasattr(self.tokenizer, "apply_chat_template"):
            # Build kwargs for apply_chat_template
            template_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }

            # Add tools if provided and supported
            if tools:
                template_kwargs["tools"] = tools
            if chat_template_kwargs:
                template_kwargs.update(chat_template_kwargs)

            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    **template_kwargs,
                )
            except TypeError:
                # Tokenizer doesn't support all requested template kwargs
                template_kwargs.pop("tools", None)
                for key in (chat_template_kwargs or {}).keys():
                    template_kwargs.pop(key, None)
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    **template_kwargs,
                )
        else:
            # Fallback: simple concatenation
            prompt = "\n".join(f"{msg['role']}: {msg['content']}" for msg in messages)
            prompt += "\nassistant:"

        return self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            **kwargs,
        )

    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        if not self._loaded:
            return {"loaded": False, "model_name": self.model_name}

        info = {
            "loaded": True,
            "model_name": self.model_name,
            "tokenizer_name": self.tokenizer_name,
        }

        # Try to get model config
        if self.model is not None and hasattr(self.model, "config"):
            config = self.model.config
            info.update(
                {
                    "vocab_size": getattr(config, "vocab_size", None),
                    "hidden_size": getattr(config, "hidden_size", None),
                    "num_layers": getattr(config, "num_hidden_layers", None),
                    "num_heads": getattr(config, "num_attention_heads", None),
                }
            )

        return info

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return f"<MLXLanguageModel model={self.model_name} status={status}>"
