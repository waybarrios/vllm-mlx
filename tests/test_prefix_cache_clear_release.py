# SPDX-License-Identifier: Apache-2.0
"""Prefix cache clears must serialize with writes and release Metal memory."""

import asyncio
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from vllm_mlx import scheduler as scheduler_module
from vllm_mlx import engine_core as engine_core_module
from vllm_mlx.engine_core import AsyncEngineCore, EngineConfig, EngineCore
from vllm_mlx.prefix_cache import PrefixCacheManager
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

    core = object.__new__(AsyncEngineCore)
    core.engine = FakeEngineCore()

    core.clear_prefix_cache()

    assert calls == ["clear_prefix_cache"]


def _bare_scheduler(memory_aware=None, prefix=None, block_aware=None):
    sched = object.__new__(Scheduler)
    sched.memory_aware_cache = memory_aware
    sched.prefix_cache = prefix
    sched.block_aware_cache = block_aware
    return sched


@pytest.mark.parametrize("which", ["memory_aware", "prefix"])
def test_clear_prefix_cache_releases_buffers_after_dropping_entries(events, which):
    sched = _bare_scheduler(**{which: _RecordingCache(events, which)})

    sched.clear_prefix_cache()

    assert events == [f"{which}.clear", "mx.clear_cache"]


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


@pytest.mark.anyio
@pytest.mark.parametrize("supplied_worker", [False, True])
async def test_standalone_clear_waits_for_legacy_prefix_cache_write(
    monkeypatch, supplied_worker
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
        if operation == scheduler.clear_prefix_cache:
            clear_dispatched.set()
        return future

    monkeypatch.setattr(ThreadPoolExecutor, "submit", track_submit)
    worker = ThreadPoolExecutor(max_workers=1) if supplied_worker else None
    engine._external_generation_worker = worker
    loop_task = asyncio.create_task(engine._engine_loop())
    clear_task = None
    try:
        assert await asyncio.to_thread(write_started.wait, 5)
        clear_task = asyncio.create_task(asyncio.to_thread(core.clear_prefix_cache))
        assert await asyncio.to_thread(clear_dispatched.wait, 5)
        release_write.set()
        await asyncio.wait_for(clear_task, timeout=5)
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
    assert clear_threads == write_threads
    assert clear_threads[0] != threading.get_ident()
    assert len(cache) == 0
    assert cache.fetch_cache([1, 2, 3]) == (None, [1, 2, 3])


@pytest.mark.anyio
async def test_clear_on_idle_generation_worker_does_not_resubmit(monkeypatch):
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
            asyncio.wrap_future(worker.submit(core.clear_prefix_cache)), timeout=5
        )
        assert len(cache) == 0
    finally:
        engine._running = False
        engine._request_event.set()
        await loop_task
        worker.shutdown(wait=True)
