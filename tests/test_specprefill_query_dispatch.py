from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models import llama
from mlx_lm.models.cache import make_prompt_cache

from vllm_mlx import specprefill


def test_empty_rope_module_is_preserved():
    rope = nn.RoPE(16)
    assert not rope
    assert specprefill._get_rope(SimpleNamespace(rope=rope)) is rope


@pytest.mark.parametrize("identity", ["model_type", "config"])
def test_score_tokens_selects_qwen_gated_queries(monkeypatch, identity):
    attention = SimpleNamespace(
        rope=nn.RoPE(16), num_attention_heads=2, num_key_value_heads=1
    )
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])
    if identity == "config":
        model.config = SimpleNamespace(model_type="qwen3_5")
    else:
        model.model_type = "qwen3_5"
    monkeypatch.setattr(
        specprefill, "_find_attention_layers", lambda _: [(0, model.layers[0])]
    )
    monkeypatch.setattr(specprefill, "make_prompt_cache", lambda _: [])
    monkeypatch.setattr(specprefill, "_prefill_draft", lambda *args, **kwargs: None)

    class CaptureReached(Exception):
        pass

    def capture(model, query_buffer, query_extractor):
        assert query_extractor is specprefill._qwen35_extract_queries
        raise CaptureReached

    monkeypatch.setattr(specprefill, "_patch_attention_for_capture", capture)
    with pytest.raises(CaptureReached):
        specprefill.score_tokens(model, [1, 2, 3])


class _PerTokenRoPE:
    """Reference RoPE that rotates each token on its own at a given position."""

    def __init__(self, rope, positions):
        self._rope = rope
        self._positions = positions

    def __call__(self, x, offset=0):
        positions = self._positions[offset : offset + x.shape[2]]
        return mx.concatenate(
            [
                self._rope(x[:, :, i : i + 1], offset=position)
                for i, position in enumerate(positions)
            ],
            axis=2,
        )


def _tiny_llama():
    mx.random.seed(0)
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=100,
        )
    )
    mx.eval(model.parameters())
    ropes = [layer.self_attn.rope for layer in model.layers]
    assert all(type(rope) is nn.RoPE for rope in ropes)
    return model, ropes


def _prefill_and_decode(model, tokens):
    """Logits after a plain prefill and after one further decode step."""
    cache = make_prompt_cache(model)
    prefill = model(mx.array(tokens)[None], cache=cache)[:, -1]
    decode = model(mx.array([[5]]), cache=cache)[:, -1]
    mx.eval(prefill, decode)
    return prefill, decode


def _sparse_prefill_and_decode(model, tokens, kept):
    cache = make_prompt_cache(model)
    prefill = specprefill.sparse_prefill(model, tokens, kept, cache)[:, -1]
    decode = model(mx.array([[5]]), cache=cache)[:, -1]
    mx.eval(prefill, decode)
    specprefill.cleanup_rope(model)
    return prefill, decode


@pytest.mark.usefixtures("mlx_full_precision")
def test_sparse_prefill_keeping_all_tokens_matches_dense_prefill():
    model, ropes = _tiny_llama()
    tokens = [(i * 7) % 100 for i in range(60)]

    expected = _prefill_and_decode(model, tokens)
    actual = _sparse_prefill_and_decode(model, tokens, list(range(60)))

    for got, want in zip(actual, expected):
        assert mx.allclose(got, want, rtol=0, atol=1e-3).item()
    for layer, rope in zip(model.layers, ropes):
        assert layer.self_attn.rope is rope


@pytest.mark.usefixtures("mlx_full_precision")
def test_sparse_prefill_keeps_original_positions_across_a_gap():
    model, ropes = _tiny_llama()
    tokens = [(i * 7) % 100 for i in range(60)]
    kept = [*range(5), *range(40, 60)]
    kept_tokens = [tokens[i] for i in kept]

    actual = _sparse_prefill_and_decode(model, tokens, kept)
    for layer, rope in zip(model.layers, ropes):
        assert layer.self_attn.rope is rope

    renumbered = _prefill_and_decode(model, kept_tokens)
    # The decoded token follows the full prompt, so it sits at position 60.
    for layer, rope in zip(model.layers, ropes):
        layer.self_attn.rope = _PerTokenRoPE(rope, [*kept, 60])
    expected = _prefill_and_decode(model, kept_tokens)

    for got, want, compact in zip(actual, expected, renumbered):
        assert mx.allclose(got, want, rtol=0, atol=1e-3).item()
        assert not mx.allclose(got, compact, rtol=0, atol=1e-2).item()
