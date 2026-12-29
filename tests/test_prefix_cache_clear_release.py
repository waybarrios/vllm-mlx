# SPDX-License-Identifier: Apache-2.0
"""Prefix cache clears must serialize with writes and release Metal memory."""

import asyncio
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import mlx.core as mx
import pytest

from vllm_mlx import scheduler as scheduler_module
from vllm_mlx import engine_core as engine_core_module
from vllm_mlx.engine.batched import BatchedEngine
from vllm_mlx.engine_core import AsyncEngineCore, EngineConfig, EngineCore
from vllm_mlx.mllm_scheduler import MLLMScheduler
from vllm_mlx.paged_cache import PagedCacheManager
from vllm_mlx.prefix_cache import BlockAwarePrefixCache, PrefixCacheManager
from vllm_mlx.scheduler import Scheduler


class _RecordingCache:
    def __init__(self, events, name):
        self._events = events
        self._name = name

    def clear(self):
        self._events.append(f"{self._name}.clear")


@pytest.fixture
def events(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        scheduler_module.mx, "clear_cache", lambda: recorded.append("mx.clear_cache")
    )
    return recorded


@pytest.mark.parametrize(
    "method",
    [
        "clear_prefix_cache",
        "clear_runtime_caches",
        "save_cache_to_disk",
        "load_cache_from_disk",
    ],
)
def test_async_engine_core_exposes_cache_methods_the_server_probes(method):
    """The server and BatchedEngine find these with hasattr; keep them real."""
    assert callable(getattr(AsyncEngineCore, method, None))
    assert callable(getattr(EngineCore, method, None))


def test_async_engine_core_clear_prefix_cache_delegates_to_engine_core():
    calls = []

    class FakeEngineCore:
        def clear_prefix_cache(self):
            calls.append("clear_prefix_cache")
            return True

    core = object.__new__(AsyncEngineCore)
    core.engine = FakeEngineCore()

    assert core.clear_prefix_cache() is True
    assert calls == ["clear_prefix_cache"]


def _bare_scheduler(memory_aware=None, prefix=None, block_aware=None):
    sched = object.__new__(Scheduler)
    sched.memory_aware_cache = memory_aware
    sched.prefix_cache = prefix
    sched.block_aware_cache = block_aware
    return sched


@pytest.mark.parametrize("which", ["memory_aware", "prefix", "block_aware"])
def test_clear_prefix_cache_releases_buffers_after_dropping_entries(events, which):
    sched = _bare_scheduler(**{which: _RecordingCache(events, which)})

    assert sched.clear_prefix_cache() is True

    assert events == [f"{which}.clear", "mx.clear_cache"]


def test_clear_prefix_cache_without_a_cache_reports_nothing_cleared(events):
    assert _bare_scheduler().clear_prefix_cache() is False
    assert events == []


@pytest.mark.parametrize(
    ("scheduler", "expected"),
    [
        (lambda events: _bare_scheduler(prefix=_RecordingCache(events, "p")), True),
        (lambda events: _bare_scheduler(), False),
        (lambda events: object(), False),
    ],
    ids=["cleared", "no-prefix-cache", "scheduler-without-clear"],
)
def test_core_clear_prefix_cache_returns_the_scheduler_outcome(
    events, scheduler, expected
):
    engine = object.__new__(EngineCore)
    engine.scheduler = scheduler(events)
    core = object.__new__(AsyncEngineCore)
    core.engine = engine

    assert engine.clear_prefix_cache() is expected
    assert core.clear_prefix_cache() is expected


def test_clear_runtime_caches_releases_buffers_once_after_all_clears(events):
    sched = _bare_scheduler(
        memory_aware=_RecordingCache(events, "memory_aware"),
        prefix=_RecordingCache(events, "prefix"),
        block_aware=_RecordingCache(events, "block_aware"),
    )

    cleared = sched.clear_runtime_caches()

    assert cleared == {
        "paged_cache": True,
        "memory_aware_cache": True,
        "prefix_cache": True,
    }
    assert events == [
        "block_aware.clear",
        "memory_aware.clear",
        "prefix.clear",
        "mx.clear_cache",
    ]


def test_clear_runtime_caches_without_caches_does_not_touch_allocator(events):
    sched = _bare_scheduler()

    cleared = sched.clear_runtime_caches()

    assert not any(cleared.values())
    assert events == []


def test_clear_prefix_cache_is_safe_while_a_request_holds_paged_blocks():
    """A request that hit the paged cache finishes normally after a clear."""
    keys = mx.arange(8, dtype=mx.float32).reshape(1, 1, 8, 1)
    state = [{"state": (keys, keys + 100)}]
    paged = PagedCacheManager(block_size=4, max_blocks=8)
    cache = BlockAwarePrefixCache(object(), paged)
    cache.store_cache("seed", [1, 2, 3, 4, 5, 6, 7, 8], state)
    held, _ = cache.fetch_cache("running", [1, 2, 3, 4, 5, 6, 7, 8])
    prompt_cache = cache.reconstruct_cache(held)
    assert paged.allocated_blocks[held.block_ids[0]].ref_count == 2

    _bare_scheduler(block_aware=cache).clear_prefix_cache()

    assert paged.free_blocks == 7  # everything but the reserved null block
    assert cache.fetch_cache("probe", [1, 2, 3, 4]) == (None, [1, 2, 3, 4])
    # The running request owns its arrays, so the clear cannot pull them away.
    assert mx.array_equal(prompt_cache[0].keys, keys)

    # It then stores its result as a new entry, not on top of the old blocks.
    cache.store_cache("running", [1, 2, 3, 4, 5, 6, 7, 8], state)
    table, remaining = cache.fetch_cache("next", [1, 2, 3, 4, 5, 6, 7, 8])
    assert remaining == []
    restored = cache.reconstruct_cache(table)
    assert mx.array_equal(restored[0].keys, keys)
    assert mx.array_equal(restored[0].values, keys + 100)
    assert paged.free_blocks == 5


@pytest.mark.anyio
async def test_mllm_clear_runtime_caches_releases_buffers_once_on_owner(monkeypatch):
    """MLLM arrays belong to the event loop thread, so release them there."""
    recorded = []
    threads = set()

    def release():
        recorded.append("mx.clear_cache")
        threads.add(threading.get_ident())

    monkeypatch.setattr(scheduler_module.mx, "clear_cache", release)
    scheduler = object.__new__(MLLMScheduler)
    scheduler.batch_generator = SimpleNamespace(
        vision_cache=_RecordingCache(recorded, "vision"),
        prefix_cache=_RecordingCache(recorded, "prefix"),
    )
    engine = object.__new__(BatchedEngine)
    engine._mllm_scheduler = scheduler

    cleared = await engine._clear_runtime_caches_on_owner()

    assert cleared == {"vision_cache": True, "prefix_cache": True}
    assert recorded == ["vision.clear", "prefix.clear", "mx.clear_cache"]
    assert threads == {threading.get_ident()}


def test_mllm_clear_runtime_caches_without_caches_does_not_touch_allocator(events):
    scheduler = object.__new__(MLLMScheduler)
    scheduler.batch_generator = None

    assert not any(scheduler.clear_runtime_caches().values())
    assert events == []


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["clear_prefix_cache", "clear_runtime_caches"])
@pytest.mark.parametrize("supplied_worker", [False, True])
async def test_standalone_clear_waits_for_legacy_prefix_cache_write(
    monkeypatch, supplied_worker, method
):
    """A clear during an existing-entry write must not invalidate its LRU key."""
    write_started = threading.Event()
    release_write = threading.Event()
    clear_dispatched = threading.Event()
    write_errors = []
    write_threads = []
    clear_threads = []

    class PausedLRU(OrderedDict):
        def move_to_end(self, key):
            write_started.set()
            assert release_write.wait(timeout=5)
            super().move_to_end(key)

        def clear(self):
            clear_threads.append(threading.get_ident())
            super().clear()
            clear_dispatched.set()

    cache = PrefixCacheManager(object())
    cache.store_cache([1, 2, 3], [])
    cache._lru = PausedLRU(cache._lru)
    scheduler = _bare_scheduler(prefix=cache)
    monkeypatch.setattr(engine_core_module, "bind_generation_streams", lambda: None)
    monkeypatch.setattr(
        engine_core_module,
        "capture_generation_streams",
        lambda: nullcontext(SimpleNamespace(retire=lambda: None)),
    )
    engine = object.__new__(EngineCore)
    engine.config = EngineConfig(step_interval=0)
    engine._running = True
    engine._steps_executed = 0
    engine.scheduler = scheduler
    core = object.__new__(AsyncEngineCore)
    core.engine = engine

    def step():
        write_threads.append(threading.get_ident())
        try:
            cache.store_cache([1, 2, 3], [])
        except Exception as error:
            write_errors.append(error)
        engine._running = False
        return SimpleNamespace(outputs=[], finished_request_ids=[])

    monkeypatch.setattr(scheduler, "step", step)
    monkeypatch.setattr(scheduler, "has_requests", lambda: True)
    monkeypatch.setattr(scheduler, "_close_batch_generator", lambda: None)
    monkeypatch.setattr(scheduler, "close_ssd_tier", lambda: None)

    submit = ThreadPoolExecutor.submit

    def track_submit(worker, operation, *args, **kwargs):
        future = submit(worker, operation, *args, **kwargs)
        if operation == getattr(scheduler, method):
            clear_dispatched.set()
        return future

    monkeypatch.setattr(ThreadPoolExecutor, "submit", track_submit)
    worker = ThreadPoolExecutor(max_workers=1) if supplied_worker else None
    engine._external_generation_worker = worker
    loop_task = asyncio.create_task(engine._engine_loop())
    clear_task = None
    try:
        assert await asyncio.to_thread(write_started.wait, 5)
        clear_task = asyncio.create_task(asyncio.to_thread(getattr(core, method)))
        assert await asyncio.to_thread(clear_dispatched.wait, 5)
        release_write.set()
        result = await asyncio.wait_for(clear_task, timeout=5)
        await asyncio.wait_for(loop_task, timeout=5)
    finally:
        release_write.set()
        engine._running = False
        if clear_task is not None:
            await clear_task
        await loop_task
        if worker is not None:
            worker.shutdown(wait=True)

    assert write_errors == []
    if method == "clear_runtime_caches":
        assert result["prefix_cache"] is True
    assert clear_threads == write_threads
    assert clear_threads[0] != threading.get_ident()
    assert len(cache) == 0
    assert cache.fetch_cache([1, 2, 3]) == (None, [1, 2, 3])


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["clear_prefix_cache", "clear_runtime_caches"])
async def test_clear_on_idle_generation_worker_does_not_resubmit(monkeypatch, method):
    """Owner-thread clears must complete even before the first scheduler step."""
    parked = asyncio.Event()

    class IdleEvent(asyncio.Event):
        async def wait(self):
            parked.set()
            return await super().wait()

    cache = PrefixCacheManager(object())
    cache.store_cache([1, 2, 3], [])
    engine = object.__new__(EngineCore)
    engine.config = EngineConfig(step_interval=10)
    engine._running = True
    engine._steps_executed = 0
    engine._request_event = IdleEvent()
    engine.scheduler = _bare_scheduler(prefix=cache)
    monkeypatch.setattr(engine.scheduler, "has_requests", lambda: False)
    monkeypatch.setattr(engine.scheduler, "_close_batch_generator", lambda: None)
    monkeypatch.setattr(engine.scheduler, "close_ssd_tier", lambda: None)
    monkeypatch.setattr(engine_core_module, "bind_generation_streams", lambda: None)
    core = object.__new__(AsyncEngineCore)
    core.engine = engine

    worker = ThreadPoolExecutor(max_workers=1)
    engine._external_generation_worker = worker
    owner_thread = worker.submit(threading.get_ident).result(timeout=5)
    submit = worker.submit

    def reject_reentrant_submission(operation, *args, **kwargs):
        assert threading.get_ident() != owner_thread, "owner would deadlock"
        return submit(operation, *args, **kwargs)

    monkeypatch.setattr(worker, "submit", reject_reentrant_submission)
    loop_task = asyncio.create_task(engine._engine_loop())
    try:
        await asyncio.wait_for(parked.wait(), timeout=5)
        await asyncio.wait_for(
            asyncio.wrap_future(worker.submit(getattr(core, method))), timeout=5
        )
        assert len(cache) == 0
    finally:
        engine._running = False
        engine._request_event.set()
        await loop_task
        worker.shutdown(wait=True)


def _idle_engine(monkeypatch, events, worker=None):
    """An engine whose loop parks without work until the test stops it."""
    parked = asyncio.Event()

    class IdleEvent(asyncio.Event):
        async def wait(self):
            parked.set()
            return await super().wait()

    engine = object.__new__(EngineCore)
    engine.config = EngineConfig(step_interval=10)
    engine._running = True
    engine._steps_executed = 0
    engine._request_event = IdleEvent()
    engine._external_generation_worker = worker
    engine.scheduler = _bare_scheduler(prefix=_RecordingCache(events, "prefix"))
    monkeypatch.setattr(engine.scheduler, "has_requests", lambda: False)
    monkeypatch.setattr(engine.scheduler, "_close_batch_generator", lambda: None)
    monkeypatch.setattr(engine.scheduler, "close_ssd_tier", lambda: None)
    monkeypatch.setattr(engine_core_module, "bind_generation_streams", lambda: None)
    monkeypatch.setattr(
        engine_core_module,
        "capture_generation_streams",
        lambda: nullcontext(SimpleNamespace(retire=lambda: None)),
    )
    return engine, parked


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["clear_prefix_cache", "clear_runtime_caches"])
async def test_clear_racing_worker_shutdown_waits_for_the_last_write(
    monkeypatch, events, method
):
    """A clear that read the worker just before shutdown must still succeed."""
    clear_has_worker = threading.Event()
    shutdown_started = threading.Event()
    clear_is_waiting = threading.Event()
    engine, parked = _idle_engine(monkeypatch, events)
    submit = ThreadPoolExecutor.submit
    shutdown = ThreadPoolExecutor.shutdown

    class SignallingCache(_RecordingCache):
        def clear(self):
            super().clear()
            clear_is_waiting.set()  # too early if the write is still running

    engine.scheduler.prefix_cache = SignallingCache(events, "prefix")

    def last_write():
        clear_is_waiting.wait(timeout=5)
        events.append("write")

    def racing_submit(executor, operation, *args, **kwargs):
        if operation == getattr(engine.scheduler, method):
            clear_has_worker.set()
            assert shutdown_started.wait(timeout=5)
        return submit(executor, operation, *args, **kwargs)

    def racing_shutdown(executor, wait=True, **kwargs):
        if shutdown_started.is_set():
            clear_is_waiting.set()
        else:
            # A cancelled step can still be running when the loop shuts down.
            submit(executor, last_write)
            shutdown(executor, wait=False)
            shutdown_started.set()
        shutdown(executor, wait=wait, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(ThreadPoolExecutor, "submit", racing_submit)
        patched.setattr(ThreadPoolExecutor, "shutdown", racing_shutdown)
        loop_task = asyncio.create_task(engine._engine_loop())
        clear_task = None
        try:
            await asyncio.wait_for(parked.wait(), timeout=5)
            clear_task = asyncio.create_task(asyncio.to_thread(getattr(engine, method)))
            assert await asyncio.to_thread(clear_has_worker.wait, 5)
        finally:
            engine._running = False
            engine._request_event.set()
            await loop_task
        await asyncio.wait_for(clear_task, timeout=5)

    assert events == ["write", "prefix.clear", "mx.clear_cache"]


@pytest.mark.anyio
async def test_owner_thread_clear_does_not_resubmit_while_the_loop_ends(
    monkeypatch, events
):
    """A clear on the supplied worker must not wait on itself during a stop."""
    clear_started = threading.Event()
    loop_ended = threading.Event()
    worker = ThreadPoolExecutor(max_workers=1)
    owner_thread = worker.submit(threading.get_ident).result(timeout=5)
    engine, _ = _idle_engine(monkeypatch, events, worker)
    submit = worker.submit
    clears = []

    def reject_reentrant_submission(operation, *args, **kwargs):
        assert threading.get_ident() != owner_thread, "owner would deadlock"
        return submit(operation, *args, **kwargs)

    def paused_get_ident():
        if clears:
            clear_started.set()
            assert loop_ended.wait(timeout=5)
        return threading.get_ident()

    def clear_during_teardown():
        clears.append(True)
        clears.append(worker.submit(engine.clear_prefix_cache))
        assert clear_started.wait(timeout=5)

    monkeypatch.setattr(worker, "submit", reject_reentrant_submission)
    monkeypatch.setattr(engine.scheduler, "close_ssd_tier", clear_during_teardown)
    monkeypatch.setattr(
        engine_core_module, "threading", SimpleNamespace(get_ident=paused_get_ident)
    )
    engine._running = False
    try:
        await asyncio.wait_for(engine._engine_loop(), timeout=10)
        loop_ended.set()
        await asyncio.wait_for(asyncio.wrap_future(clears[-1]), timeout=5)
    finally:
        loop_ended.set()
        worker.shutdown(wait=True)

    assert events == ["prefix.clear", "mx.clear_cache"]


@pytest.mark.anyio
@pytest.mark.parametrize("has_cache", [True, False])
async def test_mllm_clear_prefix_cache_on_owner_returns_the_outcome(has_cache):
    recorded = []
    scheduler = object.__new__(MLLMScheduler)
    scheduler.batch_generator = SimpleNamespace(
        prefix_cache=_RecordingCache(recorded, "prefix") if has_cache else None
    )
    engine = object.__new__(BatchedEngine)
    engine._mllm_scheduler = scheduler
    engine._engine = None

    assert await engine._clear_prefix_cache_on_owner() is has_cache
    assert recorded == (["prefix.clear"] if has_cache else [])
