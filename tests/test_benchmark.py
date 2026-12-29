# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the serial LLM benchmark."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")
from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper

from vllm_mlx import benchmark


@pytest.fixture
def tokenizer():
    vocab = {"a": 0, "b": 1}
    return SimpleNamespace(
        vocab=vocab,
        get_vocab=lambda: vocab,
        encode=lambda prompt: [0],
        clean_up_tokenization_spaces=False,
        chat_template=None,
        eos_token_id=2,
    )


@pytest.mark.parametrize("warmup", [0, 1])
def test_serial_benchmark_reuses_detokenizer_lazily(monkeypatch, tokenizer, warmup):
    created = []

    def build(wrapper):
        detok = BPEStreamingDetokenizer(wrapper)
        created.append(detok)
        return detok

    original = TokenizerWrapper(
        tokenizer, detokenizer_class=build, eos_token_ids={2, 3}
    )
    hardware = SimpleNamespace(
        chip_name="Test", total_memory_gb=24, memory_bandwidth_gbs=120, gpu_cores=10
    )
    monkeypatch.setattr("vllm_mlx.optimizations.detect_hardware", lambda: hardware)
    monkeypatch.setattr(
        "vllm_mlx.utils.tokenizer.load_model_with_fallback", lambda _: (None, original)
    )
    monkeypatch.setattr("mlx_lm.sample_utils.make_sampler", lambda temp: temp)
    calls = []

    def stream(model, wrapped, prompt, max_tokens, sampler):
        calls.append((len(created), sampler, wrapped.eos_token_ids))
        detok = wrapped.detokenizer
        detok.add_token(0)
        detok.finalize()
        yield detok.last_segment

    monkeypatch.setattr("mlx_lm.stream_generate", stream)
    summary = benchmark.run_benchmark(
        "test", num_prompts=2, temperature=0.0, warmup_runs=warmup
    )

    assert summary.num_runs == summary.total_generated_tokens == 2
    assert calls == [(0, 0.0, {2, 3})] + [(1, 0.0, {2, 3})] * (warmup + 1)
    assert len(created) == 1
    assert created[0].tokens == [0]
    assert created[0].text == "a"
    assert original.detokenizer is not created[0]


def test_benchmark_keeps_non_resettable_detokenizers_separate(tokenizer):
    original = TokenizerWrapper(tokenizer, detokenizer_class=lambda _: object())
    wrapped = benchmark._benchmark_tokenizer(original)
    assert wrapped.detokenizer is not wrapped.detokenizer


def test_benchmark_leaves_plain_tokenizers_to_mlx_lm(tokenizer):
    assert benchmark._benchmark_tokenizer(tokenizer) is tokenizer


def test_benchmark_preserves_custom_chat_template(tokenizer):
    original = TokenizerWrapper(tokenizer, chat_template=lambda **kwargs: "custom")
    wrapped = benchmark._benchmark_tokenizer(original)

    assert original.has_chat_template
    assert wrapped.apply_chat_template(messages=[], tokenize=False) == "custom"
