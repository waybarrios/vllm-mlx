# SPDX-License-Identifier: Apache-2.0
"""Scheduler-level parity for prefix-cache reuse safety.

These tests use tiny deterministic MLX modules that write real ``ArraysCache``
and ``KVCache`` state through mlx-lm's ``BatchGenerator``.  They intentionally
avoid model downloads while exercising the production scheduler/cache boundary.
"""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
cache_mod = pytest.importorskip("mlx_lm.models.cache")

from vllm_mlx.request import Request, SamplingParams  # noqa: E402
from vllm_mlx.scheduler import Scheduler, SchedulerConfig  # noqa: E402


class _Tokenizer:
    eos_token_id = 99
    clean_up_tokenization_spaces = False

    @staticmethod
    def encode(text, **_kwargs):
        return [int(token) for token in text.split()]

    @staticmethod
    def decode(tokens, **_kwargs):
        return "".join(chr(65 + int(token) % 26) for token in tokens)


class _CacheWritingModel(nn.Module):
    """A deterministic model whose logits depend on cumulative cache state."""

    def __init__(self, cache_kind):
        super().__init__()
        self.cache_kind = cache_kind
        # ``make_prompt_cache`` only needs a layer count when no model-owned
        # factory exists.  Keep this populated to match a normal language model.
        self.layers = [object()]

    def make_cache(self):
        if self.cache_kind == "arrays":
            return [cache_mod.ArraysCache(1)]
        return [cache_mod.KVCache()]

    def __call__(self, tokens, cache=None):
        values = tokens.astype(mx.float32)
        layer = cache[0]

        if self.cache_kind == "arrays":
            prior = mx.zeros((values.shape[0], 1)) if layer[0] is None else layer[0]
            cumulative = prior + mx.cumsum(values, axis=1)
            layer[0] = cumulative[:, -1:]
        else:
            prior = (
                mx.zeros((values.shape[0], 1))
                if layer.keys is None
                else mx.sum(layer.keys, axis=(1, 2, 3))[:, None]
            )
            cumulative = prior + mx.cumsum(values, axis=1)
            kv = values[:, None, :, None]
            layer.update_and_fetch(kv, kv)

        selected = cumulative.astype(mx.int32) % 8
        vocabulary = mx.arange(8)[None, None, :]
        return mx.where(vocabulary == selected[:, :, None], 10.0, -10.0)


def _scheduler(cache_kind):
    scheduler = Scheduler(
        _CacheWritingModel(cache_kind),
        _Tokenizer(),
        SchedulerConfig(
            enable_prefix_cache=True,
            use_memory_aware_cache=True,
            cache_memory_mb=32,
            max_num_seqs=1,
            prefill_batch_size=1,
            completion_batch_size=1,
        ),
    )
    # Keep the production minimum unchanged; these tiny prompts need a lower
    # threshold solely so the completion-store/reuse path is exercised.
    scheduler.memory_aware_cache._config = replace(
        scheduler.memory_aware_cache._config, min_prefix_tokens=1
    )
    return scheduler


def _generate(scheduler, request_id, prompt, max_tokens=2):
    request = Request(
        request_id=request_id,
        prompt=list(prompt),
        sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0.0),
    )
    scheduler.add_request(request)
    emitted = []
    for _ in range(16):
        result = scheduler.step()
        for output in result.outputs:
            emitted.extend(output.new_token_ids)
        if request_id in result.finished_request_ids:
            return emitted, request
    raise AssertionError(f"request {request_id} did not finish")


def test_plain_kv_first_output_does_not_extract_an_unused_snapshot(monkeypatch):
    scheduler = _scheduler("kv")
    extractions = []
    original = cache_mod.BatchKVCache.extract

    def record_extract(layer, index):
        extractions.append(index)
        return original(layer, index)

    monkeypatch.setattr(cache_mod.BatchKVCache, "extract", record_extract)
    request = Request(
        request_id="plain-first-token",
        prompt=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
    )
    scheduler.add_request(request)
    try:
        for _ in range(8):
            result = scheduler.step()
            if result.outputs:
                assert not result.outputs[0].finished
                assert result.outputs[0].new_token_ids
                assert extractions == [], "a discarded snapshot synchronized live KV"
                break
        else:
            pytest.fail("request did not produce its first token")
    finally:
        scheduler._close_batch_generator()


@pytest.mark.parametrize(
    "kind", ["rotating", "mixed", "subclass", "unknown", "missing", "empty", "iterator"]
)
def test_snapshot_extraction_keeps_nonplain_and_unknown_topologies(kind):
    class CustomBatchKV(cache_mod.BatchKVCache):
        pass

    plain = cache_mod.BatchKVCache([0])
    layers = {
        "rotating": [cache_mod.BatchRotatingKVCache(8, [0])],
        "mixed": [plain, cache_mod.ArraysCache(1)],
        "subclass": [CustomBatchKV([0])],
        "unknown": [object()],
        "missing": None,
        "empty": [],
        "iterator": iter([plain]),
    }[kind]
    extracted = [object()]
    batch = SimpleNamespace(
        uids=[7], prompt_cache=layers, extract_cache=lambda index: extracted
    )
    scheduler = object.__new__(Scheduler)
    scheduler.batch_generator = SimpleNamespace(_generation_batch=batch)
    assert scheduler._extract_cache_for_uid(7) is extracted


def test_arrays_cache_next_turn_matches_cold_when_coverage_is_unknown():
    warm = _scheduler("arrays")
    prompt = [1, 2, 3]
    first_tokens, _ = _generate(warm, "arrays-first", prompt)

    # ArraysCache has cumulative recurrent state but no authoritative offset.
    # The first response must not create a guessed prompt-keyed entry.
    assert list(warm.memory_aware_cache._entries) == []

    next_prompt = prompt + first_tokens + [7]
    warm_tokens, warm_request = _generate(warm, "arrays-next", next_prompt)
    cold_tokens, cold_request = _generate(
        _scheduler("arrays"), "arrays-cold", next_prompt
    )

    assert warm_request.cached_tokens == cold_request.cached_tokens == 0
    assert warm_request.remaining_tokens == cold_request.remaining_tokens == next_prompt
    assert warm_tokens == cold_tokens


def test_identical_plain_kv_prompt_safely_replays_an_authoritative_supersequence():
    warm = _scheduler("kv")
    prompt = [1, 2, 3]
    cold_tokens, _ = _generate(warm, "kv-first", prompt)

    entries = list(warm.memory_aware_cache._entries)
    assert len(entries) == 1
    assert list(entries[0]) == prompt + cold_tokens
    resident = warm.memory_aware_cache._entries[entries[0]].cache[0]
    assert resident.offset == len(entries[0])
    assert resident.keys.shape[2] == resident.values.shape[2] == len(entries[0])
    stored_keys = resident.keys.tolist()
    stored_values = resident.values.tolist()

    replay_tokens, replay_request = _generate(warm, "kv-identical", prompt)
    oracle_tokens, _ = _generate(_scheduler("kv"), "kv-cold", prompt)

    # The authoritative supersequence can be trimmed to the prompt and then
    # independently rewound for one-token replay without duplicating that token.
    assert replay_request.cache_hit_type == "supersequence"
    assert replay_request.cached_tokens == len(prompt) - 1
    assert replay_request.remaining_tokens == prompt[-1:]
    assert replay_request.cached_tokens + len(replay_request.remaining_tokens) == len(
        prompt
    )
    assert replay_tokens == oracle_tokens == cold_tokens
    assert len(warm.memory_aware_cache._entries) == 1
    assert resident.offset == len(entries[0])
    assert resident.keys.tolist() == stored_keys
    assert resident.values.tolist() == stored_values


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param({"use_memory_aware_cache": False}, id="legacy"),
        pytest.param(
            {"use_paged_cache": True, "paged_cache_block_size": 2}, id="paged"
        ),
    ],
)
def test_fully_cached_prompt_does_not_process_its_last_token_twice(backend):
    """A prompt that is wholly in the cache must answer like a cold one."""

    def scheduler(**config):
        return Scheduler(
            _CacheWritingModel("kv"),
            _Tokenizer(),
            SchedulerConfig(
                max_num_seqs=1, prefill_batch_size=1, completion_batch_size=1, **config
            ),
        )

    prompt = [1, 2, 3, 5]
    cold, _ = _generate(scheduler(enable_prefix_cache=False), "cold", prompt)
    # The whole first turn is also a stored key: an exact match, not a longer one.
    turn = prompt + cold
    cold_turn, _ = _generate(scheduler(enable_prefix_cache=False), "cold-turn", turn)

    warm = scheduler(**backend)
    assert _generate(warm, "first", prompt)[0] == cold
    for index in range(2):
        tokens, request = _generate(warm, f"repeat-{index}", prompt)
        assert request.cached_tokens == len(prompt) - 1
        assert tokens == cold
        tokens, request = _generate(warm, f"turn-{index}", turn)
        assert request.cached_tokens == len(turn) - 1
        assert tokens == cold_turn


def _paged_scheduler(**overrides):
    """Seven usable blocks of two tokens; one block is reserved."""
    config = {
        "use_paged_cache": True,
        "paged_cache_block_size": 2,
        "max_cache_blocks": 8,
        "max_num_seqs": 1,
        "prefill_batch_size": 1,
        "completion_batch_size": 1,
        **overrides,
    }
    return Scheduler(_CacheWritingModel("kv"), _Tokenizer(), SchedulerConfig(**config))


def _cold(prompt, max_tokens=2):
    scheduler = _paged_scheduler(use_paged_cache=False, enable_prefix_cache=False)
    return _generate(scheduler, "cold", prompt, max_tokens)[0]


def test_full_paged_cache_evicts_the_oldest_prompt_and_keeps_caching():
    # A prompt and its repeat take five blocks, so two prompts fit in thirteen.
    scheduler = _paged_scheduler(max_cache_blocks=14)
    cache = scheduler.block_aware_cache
    prompts = [[first, 2, 3, 4, 5] for first in range(10, 20)]

    for index, prompt in enumerate(prompts):
        tokens, request = _generate(scheduler, f"new-{index}", prompt)
        assert request.cached_tokens == 0
        assert tokens == _cold(prompt)
        tokens, request = _generate(scheduler, f"repeat-{index}", prompt)
        assert request.cached_tokens == 4, f"prompt {index} was not cached"
        assert tokens == _cold(prompt)

    # Neither finished requests nor lookup entries may pile up.
    assert len(cache) <= 13
    live = cache.paged_cache.allocated_blocks
    assert all(
        block_id in live for _, ids in cache._prefix_index.values() for block_id in ids
    )
    assert cache.get_stats()["total_tokens_cached"] == sum(
        block.token_count for block in live.values()
    )

    for name, prompt, cached in (
        ("recent", prompts[-2], 4),
        ("oldest", prompts[0], 0),
    ):
        tokens, request = _generate(scheduler, name, prompt)
        assert request.cached_tokens == cached
        assert tokens == _cold(prompt)


def test_full_paged_cache_keeps_a_prompt_that_is_still_in_use():
    scheduler = _paged_scheduler()
    popular = [1, 2, 3, 4, 5]
    _generate(scheduler, "popular", popular)

    for index in range(6):
        _generate(scheduler, f"other-{index}", [20 + index, 2, 3])
        tokens, request = _generate(scheduler, f"popular-{index}", popular)
        assert request.cached_tokens == 4
        assert tokens == _cold(popular)


@pytest.mark.parametrize("reuse_id", [False, True], ids=["new-id", "reused-id"])
def test_full_paged_cache_never_evicts_blocks_of_a_running_request(reuse_id):
    scheduler = _paged_scheduler(
        max_num_seqs=2, prefill_batch_size=2, completion_batch_size=2
    )
    cache = scheduler.block_aware_cache
    prompt = [1, 2, 3, 4, 5]
    _generate(scheduler, "seed", prompt)
    scheduler.remove_finished_request("seed")

    running_id = "seed" if reuse_id else "running"
    running = Request(
        request_id=running_id,
        prompt=list(prompt),
        sampling_params=SamplingParams(max_tokens=40, temperature=0.0),
    )
    scheduler.add_request(running)
    assert running.cached_tokens == 4
    held = list(running.block_table.block_ids)
    contents = [
        cache.paged_cache.allocated_blocks[block_id].cache_data[0]["state"][0].tolist()
        for block_id in held
    ]

    emitted = []
    for index in range(5):
        other = Request(
            request_id=f"other-{index}",
            prompt=[30 + index, 2, 3, 4, 5],
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        scheduler.add_request(other)
        while other.request_id in scheduler.requests:
            result = scheduler.step()
            for output in result.outputs:
                if output.request_id == running_id:
                    emitted.extend(output.new_token_ids)
            if other.request_id in result.finished_request_ids:
                scheduler.remove_finished_request(other.request_id)
        assert running_id in scheduler.running
        for block_id, expected in zip(held, contents):
            block = cache.paged_cache.allocated_blocks[block_id]
            assert block.ref_count >= 1
            assert block.cache_data[0]["state"][0].tolist() == expected

    while running_id in scheduler.running:
        for output in scheduler.step().outputs:
            emitted.extend(output.new_token_ids)
    assert emitted == scheduler.requests[running_id].output_token_ids

    # Every reference belongs to a table, so all blocks can be evicted later.
    manager = cache.paged_cache
    references = Counter(
        block_id
        for table in manager.request_tables.values()
        for block_id in table.block_ids
    )
    assert references == {
        block_id: block.ref_count
        for block_id, block in manager.allocated_blocks.items()
        if not block.is_null
    }

    tokens, request = _generate(scheduler, "after", prompt)
    assert request.cached_tokens == 4
    assert tokens == _cold(prompt)


@pytest.mark.parametrize("ending", ["abort", "generation-error"])
def test_paged_blocks_are_released_when_a_request_does_not_finish(ending):
    scheduler = _paged_scheduler()
    manager = scheduler.block_aware_cache.paged_cache
    prompt = [1, 2, 3, 4, 5]
    _generate(scheduler, "seed", prompt)
    before = {key: block.ref_count for key, block in manager.allocated_blocks.items()}

    request = Request(
        request_id="stopped",
        prompt=list(prompt),
        sampling_params=SamplingParams(max_tokens=10, temperature=0.0),
    )
    scheduler.add_request(request)
    assert request.cached_tokens == 4
    scheduler.step()
    if ending == "abort":
        scheduler.abort_request("stopped")
        scheduler.step()
        # Aborting a request that already stored its cache must keep the cache.
        scheduler.abort_request("seed")
        scheduler.step()
    else:
        assert scheduler._recover_from_generation_error() == {"stopped"}

    after = {key: block.ref_count for key, block in manager.allocated_blocks.items()}
    assert after == before
    assert _generate(scheduler, "repeat", prompt)[1].cached_tokens == 4


def test_full_paged_cache_keeps_a_prefix_for_a_prompt_shorter_than_a_block():
    # One usable block of 64 tokens. A prompt shorter than a block can never be
    # found again, so it must not take the block of a prompt that can.
    scheduler = _paged_scheduler(paged_cache_block_size=64, max_cache_blocks=2)
    long_prompt = [1 + index % 7 for index in range(100)]
    _generate(scheduler, "long", long_prompt)
    _generate(scheduler, "short", [3])
    _generate(scheduler, "other-short", [4, 5])

    tokens, request = _generate(scheduler, "long-again", long_prompt)
    assert request.cached_tokens == 64
    assert tokens == _cold(long_prompt)
