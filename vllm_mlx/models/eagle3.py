# SPDX-License-Identifier: Apache-2.0
"""MLX-specific Eagle3 preparation, imported only when a drafter is loaded."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map


def quantize_eagle3_drafter(target, drafter, bits: int) -> None:
    """Quantize only draft projections, before mlx-vlm binds shared embeddings."""

    if any(isinstance(layer, nn.QuantizedLinear) for layer in drafter.modules()):
        raise ValueError(
            "Eagle3 drafter is already quantized. Omit --eagle3-draft-bits."
        )
    nn.quantize(
        drafter,
        group_size=64,
        bits=bits,
        class_predicate=lambda _, layer: type(layer) is nn.Linear,
    )
    # Mixed BF16 draft weights and FP16 target embeddings promote replay to FP32.
    lm = getattr(target, "language_model", target)
    embedding = getattr(getattr(lm, "model", lm), "embed_tokens", None)
    weights = getattr(embedding, "scales", None)
    if weights is None:
        weights = getattr(embedding, "weight", None)
    if getattr(weights, "dtype", None) == mx.float16:
        for layer in drafter.modules():
            if isinstance(layer, (nn.QuantizedLinear, nn.RMSNorm)):
                layer.set_dtype(
                    mx.float16, predicate=lambda dtype: dtype == mx.bfloat16
                )
    mx.eval(drafter.parameters())


def prepare_qwen3_verifier(target, drafter):
    """Match the target's prompt split and single-token projection arithmetic.

    SimpleEngine serializes generation. Keep the prompt and verification state
    private to this pair, including when callers opt out on the next request.
    """
    try:
        from mlx_vlm.models.quantized_verifier import optimized_affine_linear
    except ImportError as exc:
        raise ValueError(
            "Qwen3 Eagle3 requires mlx-vlm with optimized_affine_linear "
            "(tested with 0.8.1)."
        ) from exc

    lm = target.language_model
    original_prefill = drafter.prefill_from_target_hidden
    prompt = None
    verifying = False

    def prefill_policy(*, input_ids, draft_model=None, **kwargs):
        nonlocal prompt, verifying
        verifying = False
        prompt = input_ids if draft_model is drafter else None
        return True

    def prefill_from_target_hidden(input_ids, hidden, *args, **kwargs):
        nonlocal prompt, verifying
        # After chunked prefill mlx-vlm passes just the last ID alongside
        # hidden states for the complete prompt. Eagle3 needs them aligned.
        full_ids = prompt if prompt is not None else input_ids
        prompt = None
        if full_ids.shape[1] != hidden.shape[1]:
            raise ValueError("Qwen3 Eagle3 prompt and hidden state lengths differ")
        result = original_prefill(full_ids, hidden, *args, **kwargs)
        verifying = True
        return result

    class VerifyProjection(nn.Module):
        def __init__(self, projection):
            super().__init__()
            self.projection = projection

        def __call__(self, x):
            if verifying and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 1:
                if x.shape[1] <= 8:
                    out = optimized_affine_linear(self.projection, x)
                    if out is not None:
                        return out
                return mx.concatenate(
                    [self.projection(x[:, i : i + 1]) for i in range(x.shape[1])],
                    axis=1,
                )
            return self.projection(x)

    # Limit the adapter to the installed model. Other engines and ordinary
    # decoding keep their own projection and prefill implementations.
    lm.update_modules(
        tree_map(
            lambda layer: (
                VerifyProjection(layer) if type(layer) is nn.QuantizedLinear else layer
            ),
            lm.leaf_modules(),
            is_leaf=nn.Module.is_module,
        )
    )
    target.chunked_prefill_policy = prefill_policy
    drafter.prefill_from_target_hidden = prefill_from_target_hidden
