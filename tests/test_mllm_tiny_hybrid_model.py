# SPDX-License-Identifier: Apache-2.0
"""MLLM batching checks that run a tiny random Qwen3.5 text model.

Nothing is downloaded. The model is the real mlx-vlm class, so these tests also
notice when a new mlx-vlm release moves a private helper that our patches use.
"""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx.utils import tree_map  # noqa: E402

from vllm_mlx.memory_cache import MemoryCacheConfig  # noqa: E402
from vllm_mlx.mllm_batch_generator import (  # noqa: E402
    MLLMBatchGenerator,
    MLLMBatchRequest,
    install_chunked_prefill_mllm,
)

PADDING_HELPERS = (
    "_target_verify_left_padded_attention",  # mlx-vlm up to 0.6.15
    "_qwen3_5_left_padded_attention",  # mlx-vlm 0.6.16 and later
)
BUDGET = 64


@pytest.fixture
def qwen_language(monkeypatch):
    """The real Qwen3.5 module, with any earlier attention patch undone later."""
    language = pytest.importorskip("mlx_vlm.models.qwen3_5.language")
    attention = language.Qwen3_5Attention
    # Saved first so monkeypatch restores it after the generator replaces it.
    monkeypatch.setattr(attention, "__call__", attention.__call__)
    monkeypatch.setattr(attention, "_batch_patched", False, raising=False)
    return language


@pytest.fixture
def model(qwen_language):
    from mlx_vlm.models.qwen3_5.config import TextConfig

    text_config = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=64,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-5,
        vocab_size=64,
        max_position_embeddings=2048,
        full_attention_interval=2,
        rope_parameters={
            "type": "default",
            "mrope_section": [4, 2, 2],
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25,
        },
    )
    config = SimpleNamespace(
        text_config=text_config,
        model_type="qwen3_5",
        image_token_id=99,
        video_token_id=98,
        vision_start_token_id=97,
        vision_end_token_id=96,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    mx.random.seed(0)
    language_model = qwen_language.LanguageModel(text_config, config)
    language_model.update(
        tree_map(
            lambda p: mx.random.normal(p.shape) * 0.15 if p.ndim > 1 else p,
            language_model.parameters(),
        )
    )
    mx.eval(language_model.parameters())
    return SimpleNamespace(language_model=language_model, config=config)


@pytest.fixture
def make_generator(model):
    generators = []

    def make(budget=0, prefix_cache=False):
        generator = MLLMBatchGenerator(
            model,
            SimpleNamespace(tokenizer=SimpleNamespace(chat_template=None)),
            prefix_cache_config=(
                MemoryCacheConfig(max_memory_mb=64) if prefix_cache else None
            ),
        )
        if budget:
            install_chunked_prefill_mllm(generator, budget=budget)
        generators.append(generator)
        return generator

    yield make
    for generator in generators:
        generator.close()


def _prompt(seed, length):
    return [(seed * 7 + i * 13 + i * i * seed) % 59 for i in range(length)]


def _generate(generator, prompts, max_tokens=6):
    """Return each prompt's logprobs, one row per generated token."""
    requests = [
        MLLMBatchRequest(
            uid=-1,
            request_id=f"req-{i}",
            prompt="",
            max_tokens=max_tokens,
            temperature=0.0,
            input_ids=mx.array([prompt]),
        )
        for i, prompt in enumerate(prompts)
    ]
    generator.insert(requests)
    rows = {request.request_id: [] for request in requests}
    for _ in range(200):
        for response in generator.next():
            assert response.finish_reason != "error"
            rows[response.request_id].append(response.logprobs.reshape(-1))
        if all(len(r) >= max_tokens for r in rows.values()):
            return [mx.stack(rows[request.request_id]) for request in requests]
    raise AssertionError("generation did not finish")


@pytest.mark.parametrize("helper", ["installed", *PADDING_HELPERS, "missing"])
@pytest.mark.usefixtures("mlx_full_precision")
def test_shorter_prompt_in_a_batch_ignores_its_padding(
    qwen_language, make_generator, monkeypatch, helper
):
    if helper != "installed":
        found = [getattr(qwen_language, n, None) for n in PADDING_HELPERS]
        implementation = next((f for f in found if f is not None), None)
        assert implementation is not None, "mlx-vlm moved the padding helper again"
        for name in PADDING_HELPERS:
            monkeypatch.delattr(qwen_language, name, raising=False)
        if helper != "missing":
            monkeypatch.setattr(qwen_language, helper, implementation, raising=False)

    generator = make_generator()
    prompts = [_prompt(1, 60), _prompt(2, 24)]
    alone = [_generate(generator, [prompt])[0] for prompt in prompts]
    together = _generate(generator, prompts)

    for single, batched in zip(alone, together):
        assert mx.allclose(batched, single, atol=1e-3).item()


def _lookup_counts(generator, prompt):
    before = generator.prefix_cache.get_stats()
    _generate(generator, [prompt], max_tokens=2)
    after = generator.prefix_cache.get_stats()
    return tuple(after[k] - before[k] for k in ("hits", "misses", "tokens_saved"))


@pytest.mark.parametrize("budget", [0, BUDGET])
@pytest.mark.parametrize(
    "new_tokens",
    [
        pytest.param(9, id="less-than-one-chunk-left"),
        pytest.param(2 * BUDGET, id="more-than-one-chunk-left"),
    ],
)
def test_prefix_cache_hit_is_counted_once(make_generator, budget, new_tokens):
    generator = make_generator(budget, prefix_cache=True)
    stored = _prompt(1, 300)

    assert _lookup_counts(generator, stored) == (0, 1, 0)
    follow_up = stored + _prompt(3, new_tokens)
    assert _lookup_counts(generator, follow_up) == (1, 0, 300)


@pytest.mark.parametrize("budget", [0, BUDGET])
def test_short_prompt_miss_is_counted_once(make_generator, budget):
    generator = make_generator(budget, prefix_cache=True)

    assert _lookup_counts(generator, _prompt(5, BUDGET // 2)) == (0, 1, 0)


@pytest.mark.usefixtures("mlx_full_precision")
def test_chunked_prefill_hit_matches_output_without_cache(make_generator):
    stored = _prompt(1, 300)
    follow_up = stored + _prompt(3, 9)
    expected = _generate(make_generator(), [follow_up])[0]

    generator = make_generator(BUDGET, prefix_cache=True)
    _generate(generator, [stored])
    result = _generate(generator, [follow_up])[0]

    assert generator.prefix_cache.get_stats()["hits"] == 1
    assert mx.allclose(result, expected, atol=1e-3).item()


def _insert(generator, request_id, prompt, max_tokens):
    generator.insert(
        [
            MLLMBatchRequest(
                uid=-1,
                request_id=request_id,
                prompt="",
                max_tokens=max_tokens,
                temperature=0.0,
                input_ids=mx.array([prompt]),
            )
        ]
    )


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.usefixtures("mlx_full_precision")
def test_short_request_during_a_long_prefill_runs_once(
    make_generator, monkeypatch, warm
):
    # The prefix cache neither stores nor finds prompts below 128 tokens, so
    # the short prompt needs a budget above that to warm the cache.
    budget = 160
    short, long = _prompt(1, 150), _prompt(2, 6 * budget)
    expected = _generate(make_generator(), [short])[0]

    generator = make_generator(budget, prefix_cache=True)
    if warm:
        _generate(generator, [short])
    before = generator.prefix_cache.get_stats()

    prefilled = []
    process_prompts = generator._process_prompts

    def record(requests):
        prefilled.extend(r.request_id for r in requests)
        return process_prompts(requests)

    monkeypatch.setattr(generator, "_process_prompts", record)

    _insert(generator, "long", long, 6)
    generator.next()  # First chunk of the long prompt.
    _insert(generator, "short", short, 6)

    rows, finished = [], []
    for _ in range(40):
        for response in generator.next():
            if response.finish_reason:
                finished.append(response.request_id)
            if response.request_id == "short":
                rows.append(response.logprobs.reshape(-1))
        if "long" in finished and "short" in finished:
            break

    assert prefilled.count("short") == 1
    assert sorted(finished) == ["long", "short"]
    assert len(rows) == len(expected)
    assert mx.allclose(mx.stack(rows), expected, atol=1e-3).item()
    # One lookup for each request. The long prompt always misses.
    after = generator.prefix_cache.get_stats()
    assert after["hits"] - before["hits"] == int(warm)
    assert after["misses"] - before["misses"] == 2 - int(warm)
    assert after["tokens_saved"] - before["tokens_saved"] == len(short) * int(warm)


@pytest.mark.parametrize("method", ["_preprocess_request", "_process_prompts"])
def test_failed_short_request_during_a_long_prefill_is_reported_once(
    make_generator, monkeypatch, method
):
    generator = make_generator(BUDGET)
    _insert(generator, "long", _prompt(2, 6 * BUDGET), 2)
    generator.next()  # First chunk of the long prompt.
    _insert(generator, "short", _prompt(1, 40), 2)

    attempts = []

    def fail(_):
        attempts.append(1)
        raise ValueError("bad prompt")

    # Only the short request reaches these while the long one is prefilling.
    monkeypatch.setattr(generator, method, fail)

    errors, finished = [], []
    for _ in range(20):
        for response in generator.next():
            if response.finish_reason == "error":
                errors.append(response.request_id)
            elif response.finish_reason:
                finished.append(response.request_id)

    assert len(attempts) == 1
    assert errors == ["short"]
    assert finished == ["long"]
