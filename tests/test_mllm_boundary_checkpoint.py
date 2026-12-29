# SPDX-License-Identifier: Apache-2.0
"""Conversation-boundary checkpoints for hybrid (non-rewindable) prefix caches.

Hybrid models (Qwen3.5 family) keep recurrent state that cannot be rewound, so
a stored prompt state is reusable only by prompts it is an exact token prefix
of. A thinking-enabled generation prompt ends with the template's think suffix
(``<think>\\n``), which the next turn renders differently once that turn is
history. These tests pin that prefill checkpoints at the boundary before the
suffix, that the checkpoint replaces (not adds to) the full-prompt entry, that
a growing conversation keeps one entry, and that prompts without the suffix
keep the previous full-prompt behaviour.

Runs without MLX: ``tests._mlx_stub`` is installed when mlx is unavailable,
and the fakes below use numpy state so prefix-cache byte accounting is exact.
Keep this file in its own CI invocation (see _mlx_stub.py's docstring).
"""

import sys
import threading
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests import _mlx_stub

_mlx_stub.install_if_unavailable()

import vllm_mlx.mllm_batch_generator as module  # noqa: E402
from vllm_mlx.memory_cache import (  # noqa: E402
    MemoryAwarePrefixCache,
    MemoryCacheConfig,
)
from vllm_mlx.mllm_batch_generator import (  # noqa: E402
    MLLMBatchGenerator,
    MLLMBatchRequest,
    MLLMBatchStats,
)

SUFFIX = (98, 99)  # stands in for the tokenized "<think>\n"
OFF_SUFFIX = (98, 77, 97, 77)  # "<think>\n\n</think>\n\n" (thinking disabled)
BYTES_PER_TOKEN = 4  # float32 state element per token, see _RecurrentLeaf


class _RecurrentLeaf:
    """Non-trimmable leaf whose state grows by one float32 per token."""

    def __init__(self, position=0):
        self.position = position

    @property
    def state(self):
        return [np.zeros(self.position, dtype=np.float32)]

    @state.setter
    def state(self, value):
        self.position = int(value[0].shape[0])

    @property
    def meta_state(self):
        return []

    @classmethod
    def from_state(cls, state, _meta_state):
        return cls(int(state[0].shape[0]))

    def is_trimmable(self):
        return False


@pytest.fixture
def generator(monkeypatch):
    if isinstance(sys.modules["mlx.core"], MagicMock):
        # Under the stub, memory_cache's ``isinstance(x, mx.array)`` would
        # test against a MagicMock and raise. A real class makes numpy state
        # pass through detach unchanged, as with no MLX installed at all.
        # Patch dictionary entries so undo does not call MagicMock.__delattr__
        # and permanently delete its dynamically supplied array/eval children.
        monkeypatch.setitem(
            vars(sys.modules["mlx.core"]), "array", type("_NoMLXArray", (), {})
        )
        monkeypatch.setitem(vars(module.mx), "eval", lambda *_args: None)
    else:
        monkeypatch.setattr(module.mx, "eval", lambda *_args: None)
    monkeypatch.setattr(
        MLLMBatchGenerator, "_cache_class_families", staticmethod(lambda: ((), (), ()))
    )
    monkeypatch.setattr(module, "_eval_prompt_cache", lambda _cache: None)

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.prefix_cache = MemoryAwarePrefixCache(
        MagicMock(),
        MemoryCacheConfig(max_memory_mb=1, min_prefix_tokens=1),
    )
    gen.prefill_step_size = 64
    gen._think_suffix_len = len(SUFFIX)
    gen._think_suffixes = (SUFFIX, OFF_SUFFIX)
    gen._aborted_request_ids = set()
    gen._prefill_progress = {}
    gen._prefix_checkpoint_lock = threading.Lock()
    gen._request_prefix_checkpoints = {}
    gen.calls = []

    def language_model(tokens, cache):
        gen.calls.append(np.asarray(tokens).reshape(-1).tolist())
        cache[0].position += tokens.shape[1]
        return np.zeros((1, tokens.shape[1], 4), dtype=np.float32)

    gen.language_model = language_model
    return gen


def _request(tokens, request_id="req"):
    return SimpleNamespace(
        request_id=request_id,
        input_ids=np.array([tokens]),
        vision_encoded=False,
        is_text_only=True,
        images=None,
        videos=None,
        audio=None,
        pixel_values=None,
        attention_mask=None,
        image_grid_thw=None,
        extra_kwargs={},
    )


def _prefill(gen, tokens, request_id="req"):
    """Run prefill the way _process_prompts does: restore any prefix hit,
    resume prefill there, then publish the post-prefill prompt state."""
    lookup = list(tokens[: -len(SUFFIX)])
    stored, remaining = gen.prefix_cache.fetch(lookup)
    if stored is not None:
        cache = gen._clone_prefix_for_replay(stored)
        start = len(lookup) - len(remaining)
    else:
        cache = [_RecurrentLeaf()]
        start = 0
    req = _request(tokens, request_id)
    logits = gen._run_chunked_text_prefill(req, cache, start=start)
    gen._publish_prompt_state(req, cache, logits[:, -1, :], extends_cached=start > 0)
    return start, cache


def _keys(gen):
    return sorted(gen.prefix_cache._entries)


def test_boundary_checkpoint_replaces_full_prompt_entry(generator):
    turn1 = [10, 11, 12, 13, *SUFFIX]

    start, cache = _prefill(generator, turn1)

    assert start == 0
    # Prefill splits exactly at the boundary, then runs the suffix.
    assert generator.calls == [[10, 11, 12, 13], [*SUFFIX]]
    assert cache[0].position == len(turn1)
    # One entry, keyed at the boundary, with no full-prompt duplicate.
    assert _keys(generator) == [(10, 11, 12, 13)]
    assert generator.prefix_cache.fetch_exact_auxiliary(turn1) is None


def test_next_turn_hits_boundary_across_think_suffix(generator):
    turn1 = [10, 11, 12, 13, *SUFFIX]
    _prefill(generator, turn1)
    generator.calls.clear()

    # History re-renders turn 1 without the generation suffix (50, 51 stand
    # for its reasoning and answer), then the new user turn and the suffix.
    turn2 = [10, 11, 12, 13, 50, 51, 20, 21, *SUFFIX]
    start, cache = _prefill(generator, turn2)

    assert start == 4
    assert generator.calls == [[50, 51, 20, 21], [*SUFFIX]]
    assert cache[0].position == len(turn2)
    # Turn 2's boundary supersedes turn 1's, which it was restored from.
    assert _keys(generator) == [(10, 11, 12, 13, 50, 51, 20, 21)]

    generator.calls.clear()
    turn3 = [*turn2[:-2], 52, 53, 30, *SUFFIX]
    start, _ = _prefill(generator, turn3)
    assert start == len(turn2) - len(SUFFIX)
    assert generator.calls == [[52, 53, 30], [*SUFFIX]]


def test_exact_repeat_replays_only_the_suffix(generator):
    turn1 = [10, 11, 12, 13, *SUFFIX]
    _prefill(generator, turn1)
    generator.calls.clear()

    start, cache = _prefill(generator, turn1, request_id="repeat")

    assert start == 4
    assert generator.calls == [[*SUFFIX]]
    assert cache[0].position == len(turn1)
    assert _keys(generator) == [(10, 11, 12, 13)]


def test_next_turn_hits_boundary_across_disabled_think_block(generator):
    # Thinking disabled on a template that drops the empty think block from
    # history (Qwen3.5): the boundary sits before the 4-token disabled block.
    turn1 = [10, 11, 12, 13, *OFF_SUFFIX]
    _prefill(generator, turn1)
    assert _keys(generator) == [(10, 11, 12, 13)]
    generator.calls.clear()

    turn2 = [10, 11, 12, 13, 50, 20, 21, *OFF_SUFFIX]
    start, _ = _prefill(generator, turn2)

    assert start == 4
    assert generator.calls == [[50, 20, 21], [*OFF_SUFFIX]]
    assert _keys(generator) == [(10, 11, 12, 13, 50, 20, 21)]


def test_no_checkpoint_without_think_suffix(generator):
    # No think block at the end (e.g. a template without thinking support).
    prompt = [10, 11, 12, 13, 14]

    _prefill(generator, prompt)

    assert generator.calls == [[10, 11, 12, 13, 14]]
    assert _keys(generator) == [tuple(prompt)]
    assert generator.prefix_cache.fetch_exact_auxiliary(prompt) is not None


def test_exact_resend_after_a_restart_regains_its_prompt_logits(generator):
    # Entries loaded from disk have no logits. This state cannot be rewound, so
    # the resend prefills again, and that prefill has to store the logits.
    prompt = [10, 11, 12, 13, 14]
    _prefill(generator, prompt)
    entries = generator.prefix_cache._entries
    entries[tuple(prompt)] = replace(entries[tuple(prompt)], auxiliary=None)

    _prefill(generator, prompt, request_id="resend")

    assert _keys(generator) == [tuple(prompt)]
    assert generator.prefix_cache.fetch_exact_auxiliary(prompt) is not None


def test_no_checkpoint_when_model_has_no_think_suffix(generator):
    generator._think_suffix_len = 0
    generator._think_suffixes = ()
    prompt = [10, 11, 12, 13, *SUFFIX]
    req = _request(prompt)

    assert generator._prefill_checkpoint_plan(req.input_ids, [_RecurrentLeaf()]) == (
        None,
        None,
    )


def test_rewindable_cache_never_checkpoints(generator):
    class _KVLeaf(_RecurrentLeaf):
        def is_trimmable(self):
            return True

    prompt = [10, 11, 12, 13, *SUFFIX]
    req = _request(prompt)

    assert generator._prefill_checkpoint_plan(req.input_ids, [_KVLeaf()]) == (
        None,
        None,
    )


def test_memory_accounting_one_entry_per_conversation(generator):
    turns = [
        [10, 11, 12, 13, *SUFFIX],
        [10, 11, 12, 13, 50, 51, 20, 21, *SUFFIX],
        [10, 11, 12, 13, 50, 51, 20, 21, 52, 53, 30, *SUFFIX],
    ]
    for i, tokens in enumerate(turns):
        _prefill(generator, tokens, request_id=f"turn{i}")
        boundary = len(tokens) - len(SUFFIX)
        stats = generator.prefix_cache.get_stats()
        assert stats["entry_count"] == 1
        # Exactly the boundary state: no logits, no superseded parents.
        assert generator.prefix_cache._current_memory == boundary * BYTES_PER_TOKEN


def test_memory_without_suffix_matches_previous_full_prompt_entry(generator):
    prompt = [10, 11, 12, 13, 14]

    _prefill(generator, prompt)

    entry = generator.prefix_cache._entries[tuple(prompt)]
    logits_bytes = 4 * 4  # (1, 4) float32 final logits auxiliary
    assert entry.memory_bytes == len(prompt) * BYTES_PER_TOKEN + logits_bytes
    assert generator.prefix_cache._current_memory == entry.memory_bytes


@pytest.mark.parametrize(
    "tokens, expected",
    [
        ([10, 11, *SUFFIX], 2),
        ([10, 11, 12], None),
        ([*SUFFIX], None),
        ([10, 99, 98], None),
        ([], None),
    ],
)
def test_conversation_boundary(generator, tokens, expected):
    assert generator._conversation_boundary(tokens) == expected


def test_think_suffixes_recorded_for_both_modes_without_bos():
    class Tokenizer:
        def apply_chat_template(self, _messages, **kwargs):
            if kwargs["enable_thinking"]:
                return "<|assistant|>\n<think>\n"
            return "<|assistant|>\n<think>\n\n</think>\n\n"

        def encode(self, text):
            ids = [1]  # BOS on every encode
            ids += {
                "<think>\n": list(SUFFIX),
                "<think>\n\n</think>\n\n": list(OFF_SUFFIX),
            }.get(text, [])
            return ids

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.processor = SimpleNamespace(tokenizer=Tokenizer())

    assert gen._compute_think_suffix_len() == 2
    assert gen._think_suffixes == (SUFFIX, OFF_SUFFIX)


def test_no_disabled_block_when_template_appends_none():
    class Tokenizer:
        def apply_chat_template(self, _messages, **kwargs):
            if kwargs["enable_thinking"]:
                return "<|assistant|>\n<think>\n"
            return "<|assistant|>\n"

        def encode(self, text):
            return list(SUFFIX) if text == "<think>\n" else []

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.processor = SimpleNamespace(tokenizer=Tokenizer())

    assert gen._compute_think_suffix_len() == 2
    assert gen._think_suffixes == (SUFFIX,)


def test_think_suffixes_empty_without_think_template():
    class Tokenizer:
        def apply_chat_template(self, _messages, **_kwargs):
            return "<|assistant|>\n"

        def encode(self, _text):
            return []

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.processor = SimpleNamespace(tokenizer=Tokenizer())

    assert gen._compute_think_suffix_len() == 0
    assert gen._think_suffixes == ()


def test_disabled_block_found_when_thinking_changes_the_preamble():
    # Some templates (Qwen3.8) add a thinking preamble to the system prompt,
    # so only the assistant header is shared between the two prompts.
    class Tokenizer:
        def apply_chat_template(self, _messages, **kwargs):
            if kwargs["enable_thinking"]:
                return "<|system|>\nThink first.\n<|assistant|>\n<think>\n"
            return "<|assistant|>\n<think>\n\n</think>\n\n"

        def encode(self, text):
            return {
                "<think>\n": list(SUFFIX),
                "<think>\n\n</think>\n\n": list(OFF_SUFFIX),
            }.get(text, [])

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.processor = SimpleNamespace(tokenizer=Tokenizer())

    assert gen._compute_think_suffix_len() == 2
    assert gen._think_suffixes == (SUFFIX, OFF_SUFFIX)


# Sliding-window caches (Gemma 4). The thinking-enabled generation prompt ends
# with the bare assistant header; with thinking disabled the template appends
# an empty thought block (``<|channel>thought\n<channel|>``) that history never
# renders. ``RotatingKVCache`` is rewindable while empty but not once it wraps.

GEMMA_OFF_SUFFIX = (100, 45518, 107, 101)  # "<|channel>thought\n<channel|>"


class _RotatingLeaf:
    """Sliding-window leaf: rewindable only until ``max_size`` tokens."""

    def __init__(self, position=0, max_size=4):
        self.max_size = max_size
        self.position = position

    @property
    def position(self):
        return self.offset

    @position.setter
    def position(self, position):
        self.offset = position
        size = min(position, self.max_size)
        self.keys = self.values = np.zeros((1, 1, size, 1), dtype=np.float32)

    @property
    def state(self):
        return self.keys, self.values

    @property
    def meta_state(self):
        return [str(self.offset), str(self.max_size)]

    @classmethod
    def from_state(cls, state, meta_state):
        leaf = cls(*map(int, meta_state))
        leaf.keys, leaf.values = state
        return leaf

    def is_trimmable(self):
        return self.position < self.max_size

    def merge(self, caches):
        (cache,) = caches
        return cache


@pytest.fixture
def sliding_generator(generator):
    generator._think_suffix_len = 0
    generator._think_suffixes = (GEMMA_OFF_SUFFIX,)
    return generator


@pytest.fixture
def blocking_sliding_generator(sliding_generator, monkeypatch):
    from mlx_lm import sample_utils
    from mlx_lm.models import cache as mlx_cache

    gen = sliding_generator
    gen._stats = MLLMBatchStats()
    gen.max_kv_size = 8
    if isinstance(module.mx, MagicMock):
        # The blocking path also samples logits and constructs a batch tensor.

        class _NumpyArray(np.ndarray):
            def __new__(cls, value):
                return np.asarray(value).view(cls)

        monkeypatch.setitem(vars(module.mx), "array", _NumpyArray)
        monkeypatch.setitem(vars(module.mx), "logsumexp", np.logaddexp.reduce)
        monkeypatch.setitem(
            vars(sample_utils),
            "make_sampler",
            lambda **_kwargs: lambda x: np.argmax(x, axis=-1),
        )
        monkeypatch.setitem(vars(mlx_cache), "RotatingKVCache", ())

    monkeypatch.setitem(vars(module.mx), "stream", lambda _stream: nullcontext())
    monkeypatch.setitem(
        vars(mlx_cache),
        "make_prompt_cache",
        lambda _model, max_kv_size: [_RotatingLeaf(max_size=max_kv_size)],
    )

    def forward(tokens, cache):
        gen.calls.append(tokens.reshape(-1).tolist())
        cache[0].position += tokens.shape[1]
        # Distinguish logits at the final prompt token from the boundary.
        scores = np.asarray(tokens, dtype=np.float32)
        return module.mx.array(np.stack((scores - 1, scores, scores - 2), axis=-1))

    gen.language_model = forward
    return gen


def _blocking_prefill(gen, tokens, request_id):
    return gen._process_prompts(
        [
            MLLMBatchRequest(
                uid=0,
                request_id=request_id,
                prompt="",
                input_ids=module.mx.array([tokens]),
                temperature=0.0,
            )
        ]
    )


def _assert_exact_resend(gen, prompt, first):
    auxiliary = gen.prefix_cache.fetch_exact_auxiliary(prompt)
    assert auxiliary is not None
    assert auxiliary["last_logits"].tolist() == [[100.0, 101.0, 99.0]]

    gen.calls.clear()
    repeat = _blocking_prefill(gen, prompt, "repeat")

    assert not gen.calls
    assert first.y.tolist() == repeat.y.tolist() == [1]
    assert repeat.cache[0].position == len(prompt)


def _prefill_sliding(gen, tokens, request_id="req", max_size=4):
    """Like _prefill, for a template with no enabled think tag: the whole
    prompt is the lookup key (``_think_suffix_len == 0``)."""
    stored, remaining = gen.prefix_cache.fetch(list(tokens))
    if stored is not None:
        cache = gen._clone_prefix_for_replay(stored)
        start = len(tokens) - len(remaining)
    else:
        cache = [_RotatingLeaf(max_size=max_size)]
        start = 0
    req = _request(tokens, request_id)
    logits = gen._run_chunked_text_prefill(req, cache, start=start)
    gen._publish_prompt_state(req, cache, logits[:, -1, :], extends_cached=start > 0)
    return start, cache


@pytest.mark.parametrize(
    "position, pending, expected",
    [
        (0, 0, False),
        (0, 3, False),
        (0, 4, True),
        (2, 2, True),
        (4, 0, True),
    ],
)
def test_sliding_window_needs_checkpoint_when_pending_tokens_wrap(
    monkeypatch, position, pending, expected
):
    # Same isolation as the ``generator`` fixture: without it, _cache_leaves
    # imports the real mlx_lm / mlx_vlm cache classes (absent on Linux CI).
    monkeypatch.setattr(
        MLLMBatchGenerator, "_cache_class_families", staticmethod(lambda: ((), (), ()))
    )
    leaf = _RotatingLeaf(position=position, max_size=4)

    assert (
        MLLMBatchGenerator._needs_prefill_checkpoint([leaf], pending_tokens=pending)
        is expected
    )


def test_sliding_window_cold_prefill_checkpoints_at_disabled_block(
    sliding_generator,
):
    turn1 = [10, 11, 12, 13, 14, 15, *GEMMA_OFF_SUFFIX]

    start, cache = _prefill_sliding(sliding_generator, turn1)

    assert start == 0
    # The empty cache would report rewindable; the window wraps during this
    # prefill, so it still splits at the boundary.
    assert sliding_generator.calls == [[10, 11, 12, 13, 14, 15], [*GEMMA_OFF_SUFFIX]]
    assert cache[0].position == len(turn1)
    assert _keys(sliding_generator) == [(10, 11, 12, 13, 14, 15)]
    assert sliding_generator.prefix_cache.fetch_exact_auxiliary(turn1) is None


def test_sliding_window_caches_full_prompt_when_boundary_is_too_short(
    blocking_sliding_generator,
):
    gen = blocking_sliding_generator
    gen.prefix_cache = MemoryAwarePrefixCache(
        MagicMock(), MemoryCacheConfig(max_memory_mb=1, min_prefix_tokens=8)
    )
    boundary = [10, 11, 12, 13, 14, 15]
    prompt = [*boundary, *GEMMA_OFF_SUFFIX]

    first = _blocking_prefill(gen, prompt, "first")

    assert gen.calls == [boundary, list(GEMMA_OFF_SUFFIX)]
    assert boundary not in gen.prefix_cache
    _assert_exact_resend(gen, prompt, first)


def test_sliding_window_caches_full_prompt_when_trimmed_hit_resumes_at_boundary(
    blocking_sliding_generator,
):
    gen = blocking_sliding_generator
    boundary = [10, 11, 12, 13, 14, 15]
    divergent = [*boundary, 50]
    prompt = [*boundary, *GEMMA_OFF_SUFFIX]
    assert gen.prefix_cache.store(
        divergent, [_RotatingLeaf(len(divergent), max_size=8)]
    )
    assert boundary not in gen.prefix_cache

    first = _blocking_prefill(gen, prompt, "first")

    assert gen.calls == [list(GEMMA_OFF_SUFFIX)]
    assert first.cache[0].position == len(prompt)
    assert boundary not in gen.prefix_cache
    _assert_exact_resend(gen, prompt, first)


def test_exact_resend_reports_the_whole_prompt_as_cached(blocking_sliding_generator):
    gen = blocking_sliding_generator
    gen.prefix_cache = MemoryAwarePrefixCache(
        MagicMock(), MemoryCacheConfig(max_memory_mb=1, min_prefix_tokens=8)
    )
    prompt = [10, 11, 12, 13, 14, 15, *GEMMA_OFF_SUFFIX]
    first = _blocking_prefill(gen, prompt, "first")
    gen.calls.clear()

    repeat = _blocking_prefill(gen, prompt, "repeat")

    # Restored with its logits: no token of the repeat is evaluated.
    assert not gen.calls
    assert first.requests[0].cached_tokens == 0
    assert repeat.requests[0].cached_tokens == len(prompt)


def test_sliding_window_next_turn_hits_boundary(sliding_generator):
    turn1 = [10, 11, 12, 13, 14, 15, *GEMMA_OFF_SUFFIX]
    _prefill_sliding(sliding_generator, turn1)
    sliding_generator.calls.clear()

    # History renders turn 1's answer (50, 51) without the empty thought block.
    turn2 = [10, 11, 12, 13, 14, 15, 50, 51, 20, 21, *GEMMA_OFF_SUFFIX]
    start, cache = _prefill_sliding(sliding_generator, turn2)

    assert start == 6
    assert sliding_generator.calls == [[50, 51, 20, 21], [*GEMMA_OFF_SUFFIX]]
    assert cache[0].position == len(turn2)
    assert _keys(sliding_generator) == [(10, 11, 12, 13, 14, 15, 50, 51, 20, 21)]

    sliding_generator.calls.clear()
    turn3 = [*turn2[: -len(GEMMA_OFF_SUFFIX)], 52, 30, *GEMMA_OFF_SUFFIX]
    start, _ = _prefill_sliding(sliding_generator, turn3)
    assert start == len(turn2) - len(GEMMA_OFF_SUFFIX)
    assert sliding_generator.calls == [[52, 30], [*GEMMA_OFF_SUFFIX]]


def test_sliding_window_prompt_within_window_keeps_completion_store(
    sliding_generator,
):
    # Shorter than the window: the cache stays rewindable, so the ordinary
    # completion store (prompt key after rewinding output) still applies.
    prompt = [10, *GEMMA_OFF_SUFFIX]
    req = _request(prompt)

    assert sliding_generator._prefill_checkpoint_plan(
        req.input_ids, [_RotatingLeaf(max_size=8)]
    ) == (None, None)


def test_sliding_window_thinking_enabled_stores_full_prompt(sliding_generator):
    # Thinking enabled: no trailing block, and the full prompt is already a
    # prefix of the next turn. The wrapped window keeps the full-prompt entry.
    prompt = [10, 11, 12, 13, 14, 15]

    _prefill_sliding(sliding_generator, prompt)

    assert sliding_generator.calls == [prompt]
    assert _keys(sliding_generator) == [tuple(prompt)]
    assert sliding_generator.prefix_cache.fetch_exact_auxiliary(prompt) is not None


class _TrimmableLeaf:
    """Ordinary KV leaf: always rewindable, no sliding window."""

    def is_trimmable(self):
        return True


def _counting_input_ids(tokens, ndim):
    """Return ``(input_ids, calls)``; ``calls`` grows on each ``.tolist()``."""
    calls = []

    class _Ids(np.ndarray):
        def tolist(self):
            calls.append(None)
            return np.asarray(self).tolist()

    rows = tokens if ndim == 1 else [tokens]
    return np.array(rows).view(_Ids), calls


PLAN_PROMPT = [10, 11, 12, 13, *GEMMA_OFF_SUFFIX]  # 8 tokens, boundary at 4
PLAN_AT_BOUNDARY = (4, PLAN_PROMPT[:4])
NO_PLAN = (None, None)


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize(
    "make_leaf, start, expected, tolist_calls",
    [
        # Cold prefill: the pending tokens exactly fill the window.
        pytest.param(
            lambda: _RotatingLeaf(max_size=8), 0, PLAN_AT_BOUNDARY, 1, id="fills"
        ),
        # Cold prefill: one token short of the window.
        pytest.param(lambda: _RotatingLeaf(max_size=9), 0, NO_PLAN, 0, id="short"),
        # Prefix hit: offset plus the remaining tokens exactly fill the window.
        pytest.param(
            lambda: _RotatingLeaf(position=2, max_size=8),
            2,
            PLAN_AT_BOUNDARY,
            1,
            id="hit-fills",
        ),
        # Prefix hit: offset plus the remaining tokens stay one short.
        pytest.param(
            lambda: _RotatingLeaf(position=2, max_size=9),
            2,
            NO_PLAN,
            0,
            id="hit-short",
        ),
        # Exact hit on a window that has not wrapped: nothing left to prefill.
        pytest.param(
            lambda: _RotatingLeaf(position=8, max_size=16),
            8,
            NO_PLAN,
            0,
            id="hit-exact",
        ),
        # Exact hit on a wrapped window: needs the IDs, but the boundary is
        # already behind ``start``.
        pytest.param(
            lambda: _RotatingLeaf(position=8, max_size=8),
            8,
            NO_PLAN,
            1,
            id="hit-exact-wrapped",
        ),
        pytest.param(_RecurrentLeaf, 0, PLAN_AT_BOUNDARY, 1, id="recurrent"),
        pytest.param(_TrimmableLeaf, 0, NO_PLAN, 0, id="trimmable"),
    ],
)
def test_checkpoint_plan_reads_token_ids_only_when_needed(
    sliding_generator, make_leaf, start, expected, tolist_calls, ndim
):
    # The eligibility check counts the pending tokens without converting
    # ``input_ids`` to a list; the conversion runs only for a plan.
    input_ids, calls = _counting_input_ids(PLAN_PROMPT, ndim)

    plan = sliding_generator._prefill_checkpoint_plan(input_ids, [make_leaf()], start)

    assert plan == expected
    assert len(calls) == tolist_calls


def test_checkpoint_plan_without_prefix_cache_reads_no_token_ids(sliding_generator):
    sliding_generator.prefix_cache = None
    input_ids, calls = _counting_input_ids(PLAN_PROMPT, 2)

    assert sliding_generator._prefill_checkpoint_plan(
        input_ids, [_RecurrentLeaf()]
    ) == (None, None)
    assert calls == []


def test_disabled_block_recorded_without_enabled_think_tag():
    # Gemma 4: thinking enabled adds a marker to the system turn and ends with
    # the bare assistant header; disabled appends an empty thought block.
    class Tokenizer:
        def apply_chat_template(self, _messages, **kwargs):
            if kwargs["enable_thinking"]:
                return (
                    "<bos><|turn>system\n<|think|>\n<turn|>\n"
                    "<|turn>user\nx<turn|>\n<|turn>model\n"
                )
            return "<bos><|turn>user\nx<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

        def encode(self, text):
            return {"<|channel>thought\n<channel|>": list(GEMMA_OFF_SUFFIX)}.get(
                text, []
            )

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.processor = SimpleNamespace(tokenizer=Tokenizer())

    assert gen._compute_think_suffix_len() == 0
    assert gen._think_suffixes == (GEMMA_OFF_SUFFIX,)


def test_no_disabled_block_when_only_the_preamble_differs():
    class Tokenizer:
        def apply_chat_template(self, _messages, **kwargs):
            if kwargs["enable_thinking"]:
                return "<|system|>\nThink first.\n<|assistant|>\n"
            return "<|assistant|>\n"

        def encode(self, _text):
            return [1, 2]

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.processor = SimpleNamespace(tokenizer=Tokenizer())

    assert gen._compute_think_suffix_len() == 0
    assert gen._think_suffixes == ()
