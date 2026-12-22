# SPDX-License-Identifier: Apache-2.0
"""Construct an mlx_lm TextModel from mlx_vlm-loaded model weights.

When mlx_vlm loads a model, it strips MTP weights in sanitize().
This module builds a parallel mlx_lm TextModel that:
1. Shares backbone + lm_head weights with the vlm model (zero-copy)
2. Loads MTP weights from safetensors on disk
3. Provides full mlx_lm API: return_hidden, n_confirmed, mtp_forward, make_mtp_cache
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.utils

logger = logging.getLogger(__name__)


# Text-model classes keyed by config ``model_type`` *prefix*, longest first.
# A family has to cover its variants: Gemma 4 reports ``gemma4_text`` on some
# checkpoints and ``gemma4_unified_text`` on others, and an exact match on the
# former silently sent the latter to the generic fallback below.
_TEXT_MODEL_FAMILIES: tuple[tuple[str, str, tuple[str, str]], ...] = (
    ("gemma4", "mlx_lm.models.gemma4_text", ("Model", "ModelArgs")),
)

# Fallback. qwen3_5.TextModel and TextModelArgs handle both dense and MoE
# natively (MTPDecoderLayer auto-selects SparseMoeBlock when
# args.num_experts > 0), which makes them a reasonable generic choice — but it
# is a guess, and a wrong guess dies deep inside the constructor with an error
# that names neither the model nor the class. Hence the logging either side.
_DEFAULT_TEXT_MODEL = ("mlx_lm.models.qwen3_5", ("TextModel", "TextModelArgs"))

# Families whose weights the Qwen3.5 hybrid skeleton above is known to fit
# (Qwen3.5 / 3.6 / 3.8 report qwen3_5 and qwen3_5_moe, with or without _text).
_DEFAULT_TEXT_MODEL_PREFIXES = ("qwen3_5",)

# Extraction is opt-in per family. Everything else -- Qwen2-VL, Qwen2.5-VL,
# Qwen3-VL, Qwen4-Exp, ... -- returns no extracted TextModel, which keeps
# SimpleEngine on the loaded mlx-vlm path for text as well as media instead of
# serving logits from a mechanically loadable but architecturally different
# model (Qwen2-VL's dense mrope attention is not Qwen3.5's hybrid layout).
_EXTRACTABLE_TEXT_MODEL_PREFIXES = _DEFAULT_TEXT_MODEL_PREFIXES + tuple(
    prefix for prefix, _, _ in _TEXT_MODEL_FAMILIES
)


def _import_text_model_classes(model_type: str):
    """Return ``(Model, ModelArgs)`` for a text config's ``model_type``."""
    import importlib

    module_name, (model_attr, args_attr) = _DEFAULT_TEXT_MODEL
    matched = False
    for prefix, family_module, (family_model, family_args) in sorted(
        _TEXT_MODEL_FAMILIES, key=lambda f: len(f[0]), reverse=True
    ):
        if model_type.startswith(prefix):
            module_name, model_attr, args_attr = (
                family_module,
                family_model,
                family_args,
            )
            matched = True
            break

    if not matched:
        logger.debug(
            "No text-model family matches model_type=%r; falling back to %s",
            model_type,
            module_name,
        )
    module = importlib.import_module(module_name)
    return getattr(module, model_attr), getattr(module, args_attr)


def build_text_model(
    vlm_model: Any, model_path: str | Path, *, enable_mtp: bool = True
) -> Any | None:
    """Build an mlx_lm TextModel from a vlm-loaded model's weights.

    Args:
        vlm_model: The mlx_vlm-loaded model (has .language_model attribute)
        model_path: Path to the model directory (contains config.json + safetensors)
        enable_mtp: Whether the serving engine requested speculative MTP decoding.

    Returns:
        mlx_lm TextModel with MTP support, or None on failure.
    """
    if vlm_model is None:
        return None

    local_model_path = Path(model_path) if model_path else None
    if local_model_path is None or not (local_model_path / "config.json").exists():
        return None

    model_type = ""
    text_model_cls = None
    try:
        config = json.loads((local_model_path / "config.json").read_text())
        text_config = config.get("text_config", config)
        model_type = text_config.get("model_type") or config.get("model_type", "")
        if not model_type.startswith(_EXTRACTABLE_TEXT_MODEL_PREFIXES):
            logger.info(
                "Keeping model_type=%r on the mlx-vlm text path; no compatible "
                "mlx-lm TextModel is registered",
                model_type,
            )
            return None
        TextModel, TextModelArgs = _import_text_model_classes(model_type)
        text_model_cls = f"{TextModel.__module__}.{TextModel.__qualname__}"
        logger.debug(
            "Building TextModel for model_type=%r using %s", model_type, text_model_cls
        )

        # Build args with proper __post_init__ (handles partial_rotary_factor,
        # rope_scaling, head_dim derivation)
        args = TextModelArgs.from_dict(text_config)
        text_model = TextModel(args)

        # Keep the ordinary text route independent from draft tensors unless
        # the serving engine explicitly enabled speculative MTP decoding.
        vlm_lm = vlm_model.language_model
        vlm_weights = mlx.utils.tree_flatten(vlm_lm.parameters())
        mtp_weights = _load_mtp_weights(local_model_path) if enable_mtp else []

        all_weight_names = set(pair[0] for pair in vlm_weights)
        all_weight_names.update(name for name, _ in mtp_weights)

        # Quantize the TextModel skeleton to match source weights.
        # Use a predicate that only quantizes layers that have .scales in source.
        # This prevents quantizing layers like mtp.fc which are BF16.
        quantization = text_config.get("quantization", config.get("quantization", None))
        if quantization is not None:
            # Per-layer quantization overrides (e.g. 8-bit MoE gates over a 4-bit
            # body) may be keyed with the source checkpoint's "language_model."
            # wrapper prefix, which the extracted TextModel doesn't carry. Index
            # them by suffix so the prefix-stripped module path resolves to the
            # correct bits/group_size; without this the override is ignored and the
            # layer is quantized at the global width, producing a quantized_matmul
            # shape mismatch at decode.
            per_layer_overrides = {
                k: v for k, v in quantization.items() if isinstance(v, dict)
            }

            def _class_predicate(path, module):
                if not hasattr(module, "to_quantized"):
                    return False
                if f"{path}.scales" not in all_weight_names:
                    return False
                if path in quantization:
                    return quantization[path]
                for key, override in per_layer_overrides.items():
                    if key.endswith("." + path):
                        return override
                return True

            nn.quantize(
                text_model,
                group_size=quantization.get("group_size", 64),
                bits=quantization.get("bits", 8),
                mode=quantization.get("mode") or "affine",
                class_predicate=_class_predicate,
            )

        # Transfer backbone + lm_head weights from vlm language_model (zero-copy).
        # strict=False because TextModel has MTP params that vlm doesn't have yet.
        text_model.load_weights(vlm_weights, strict=False)

        logger.info(
            "Transferred %d weight arrays from vlm language_model", len(vlm_weights)
        )

        # Load and inject draft weights only when the engine requested MTP.
        if enable_mtp and mtp_weights:
            text_model.load_weights(mtp_weights, strict=False)
            logger.info("Loaded %d MTP weights from safetensors", len(mtp_weights))
        elif enable_mtp:
            logger.warning("No MTP weights found in %s", local_model_path.name)

        # Inject MTP if TextModel doesn't have native MTP support.
        # mlx_lm's qwen3_5.TextModel strips MTP weights in sanitize(),
        # so we inject MTP module + methods at runtime.
        if enable_mtp and (not hasattr(text_model, "mtp") or text_model.mtp is None):
            num_mtp = text_config.get("mtp_num_hidden_layers", 0)
            if num_mtp == 0:
                num_mtp = text_config.get("num_nextn_predict_layers", 0)
            if num_mtp > 0:
                from .patches.qwen3_5_mtp import inject_mtp_support

                inject_mtp_support(text_model, local_model_path, config)

        if hasattr(text_model, "mtp") and text_model.mtp is not None:
            mx.eval(text_model.mtp.parameters())
            num_mtp = text_config.get(
                "mtp_num_hidden_layers",
                text_config.get("num_nextn_predict_layers", 0),
            )
            logger.info("TextModel built with MTP support (%d layers)", num_mtp)
        else:
            logger.info("TextModel built without MTP")

        # Put the derived TextModel in eval mode. mlx_lm.load / mlx_vlm.load both
        # eval() their models (this is also what LM Studio's mlx-engine does), but
        # this freshly-constructed TextModel defaults to training=True. Hybrid
        # layers (Qwen3.5/3.6 gated-delta) select their compute path with
        # `use_kernel = not self.training`, so in training mode prefill/decode fall
        # to the slow Python recurrence instead of the Metal kernel.
        text_model.train(False)

        # Realize every array the model holds before it leaves the build
        # thread — including underscore-private module attributes such as
        # RoPE._freqs, which parameters() excludes. MLX lazy graphs are tagged
        # to the stream of the thread that recorded them; a lazy array
        # surviving into generation dies with "There is no Stream(gpu, N) in
        # current thread" the moment a worker on another thread evaluates it
        # (Gemma 4: the scaled-RoPE _freqs of the first full_attention layer).
        if hasattr(text_model, "modules"):
            mx.eval(
                [
                    v
                    for module in text_model.modules()
                    for v in module.values()
                    if isinstance(v, mx.array)
                ]
            )

        return text_model

    except ImportError as e:
        logger.error("Cannot import mlx_lm TextModel (need PR #990): %s", e)
        return None
    except Exception as e:
        # Name the model_type and the class that was picked. Without them this
        # is a bare TypeError from inside someone else's constructor, and the
        # engine carries on with _text_model=None — a route quietly losing its
        # backend, which reads like a warning rather than the failure it is.
        logger.error(
            "Failed to build TextModel from vlm (model_type=%r, class=%s): %s",
            model_type,
            text_model_cls or "<not selected>",
            e,
            exc_info=True,
        )
        return None


def _load_mtp_weights(model_path: Path) -> list[tuple[str, mx.array]]:
    """Load MTP weights from safetensors, stripping the language_model. prefix.

    mlx_vlm's sanitize() strips mtp.* keys during model loading,
    but the weights are still on disk in the safetensors files.
    """
    index_file = model_path / "model.safetensors.index.json"
    if not index_file.exists():
        return []

    index = json.loads(index_file.read_text())
    weight_map = index.get("weight_map", {})

    # Find MTP keys and their shard files
    mtp_keys: dict[str, tuple[str, str]] = {}
    for key, shard in weight_map.items():
        if ".mtp." in key:
            # Strip "language_model." prefix to match mlx_lm namespace
            clean = (
                key.replace("language_model.", "", 1)
                if key.startswith("language_model.")
                else key
            )
            mtp_keys[key] = (clean, shard)

    if not mtp_keys:
        return []

    # Group by shard to minimize I/O
    shards: dict[str, list[tuple[str, str]]] = {}
    for orig, (clean, shard) in mtp_keys.items():
        shards.setdefault(shard, []).append((orig, clean))

    weights = []
    for shard_file, key_pairs in shards.items():
        shard_path = model_path / shard_file
        if not shard_path.exists():
            logger.warning("MTP shard not found: %s", shard_file)
            continue
        shard_data = mx.load(str(shard_path))
        if not isinstance(shard_data, dict):
            raise TypeError(
                "MTP shard must contain a dictionary of named weight arrays"
            )
        for orig, clean in key_pairs:
            if orig in shard_data:
                weights.append((clean, shard_data[orig]))

    return weights
