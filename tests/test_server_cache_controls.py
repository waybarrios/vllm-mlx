# SPDX-License-Identifier: Apache-2.0
"""Tests for cache control endpoints."""

import asyncio
import json
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_cache_stats_includes_engine_cache(monkeypatch):
    import vllm_mlx.server as server

    fake_utils = types.ModuleType("mlx_vlm.utils")
    fake_utils.get_multimodal_kv_cache_stats = lambda: {"entries": 1}
    fake_utils.get_pixel_values_cache_stats = lambda: {"entries": 2}
    fake_utils.get_pil_cache_stats = lambda: {"entries": 3}

    class DummyEngine:
        def get_cache_stats(self):
            return {"prefix_cache": {"hits": 7, "misses": 2}}

    original_engine = server._engine
    original_api_key = server._api_key
    original_module = sys.modules.get("mlx_vlm.utils")
    try:
        server._engine = DummyEngine()
        server._api_key = None
        sys.modules["mlx_vlm.utils"] = fake_utils
        client = TestClient(server.app)

        response = client.get("/v1/cache/stats")
        assert response.status_code == 200
        assert response.json()["engine_cache"] == {
            "prefix_cache": {"hits": 7, "misses": 2}
        }
    finally:
        server._engine = original_engine
        server._api_key = original_api_key
        if original_module is not None:
            sys.modules["mlx_vlm.utils"] = original_module
        else:
            sys.modules.pop("mlx_vlm.utils", None)


def test_clear_cache_clears_engine_managed_runtime_caches(monkeypatch):
    import vllm_mlx.server as server

    calls = {"multimodal": 0, "pixel": 0, "engine": 0}
    fake_utils = types.ModuleType("mlx_vlm.utils")

    def clear_multimodal():
        calls["multimodal"] += 1

    def clear_pixel():
        calls["pixel"] += 1

    fake_utils.clear_multimodal_kv_cache = clear_multimodal
    fake_utils.clear_pixel_values_cache = clear_pixel

    class DummyEngine:
        def clear_runtime_caches(self):
            calls["engine"] += 1
            return {"prefix_cache": True}

    original_engine = server._engine
    original_api_key = server._api_key
    original_module = sys.modules.get("mlx_vlm.utils")
    try:
        server._engine = DummyEngine()
        server._api_key = None
        sys.modules["mlx_vlm.utils"] = fake_utils
        client = TestClient(server.app)

        response = client.delete("/v1/cache")
        assert response.status_code == 200
        assert response.json()["engine_cache"] == {"prefix_cache": True}
        assert calls == {"multimodal": 1, "pixel": 1, "engine": 1}
    finally:
        server._engine = original_engine
        server._api_key = original_api_key
        if original_module is not None:
            sys.modules["mlx_vlm.utils"] = original_module
        else:
            sys.modules.pop("mlx_vlm.utils", None)


def _prefix_cache():
    """A real prefix cache holding one entry."""
    from vllm_mlx.prefix_cache import PrefixCacheManager

    cache = PrefixCacheManager(object())
    cache.store_cache([1, 2, 3], [])
    assert len(cache) == 1
    return cache


def _scheduler(prefix_cache=None):
    """A real Scheduler with only its cache slots set; no model needed."""
    from vllm_mlx.scheduler import Scheduler

    scheduler = object.__new__(Scheduler)
    scheduler.block_aware_cache = None
    scheduler.memory_aware_cache = None
    scheduler.prefix_cache = prefix_cache
    return scheduler


class _CorelessTextEngine:
    """Stands in for a core with no ``clear_prefix_cache`` (the pre-#874 gap)."""

    def clear_runtime_caches(self):
        return None


def _text_engine(source, *, scheduler=None, core="real"):
    """A real text BatchedEngine whose clears run the real core chain.

    BatchedEngine -> AsyncEngineCore -> EngineCore -> Scheduler are the
    production classes; only model loading (start/stop) is skipped. ``core``
    is "real", "missing" (engine never started) or "coreless" (a core without
    a prefix-cache clear).
    """
    from vllm_mlx.engine.batched import BatchedEngine
    from vllm_mlx.engine_core import AsyncEngineCore, EngineCore

    class _ResidentBatchedEngine(BatchedEngine):
        def is_healthy(self):
            # These fixtures omit the background loop that health checks inspect.
            return True

        async def start(self):
            self._loaded = True

        async def stop(self):
            executor = self._generation_executor
            if executor is not None:
                executor.shutdown(wait=True)
                self._generation_executor = None
            self._loaded = False

    # A text-model config.json makes MLLM detection authoritative instead of
    # falling back to name patterns that could match the tmp path.
    config_path = Path(source) / "config.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
        )
    engine = _ResidentBatchedEngine(model_name=str(source))
    assert engine.is_mllm is False
    if core == "real":
        engine_core = object.__new__(EngineCore)
        engine_core.scheduler = scheduler if scheduler is not None else _scheduler()
        async_core = object.__new__(AsyncEngineCore)
        async_core.engine = engine_core
        engine._engine = async_core
    elif core == "coreless":
        engine._engine = _CorelessTextEngine()
    else:
        assert core == "missing"
    return engine


def _registry_manager(tmp_path, engines, *, loaded=None):
    """Build a real ModelManager whose factory returns ``engines[name](source)``.

    ``loaded`` (default: all) names the models made resident before the test.
    """
    from vllm_mlx.model_registry import (
        ContentionPolicy,
        ModelManager,
        RegisteredModel,
        RegistryManagerConfig,
        RegistryServeDefaults,
    )
    from vllm_mlx.utils.download import DownloadConfig

    registry = {}
    for name in engines:
        source = tmp_path / name
        source.mkdir()
        registry[name] = RegisteredModel(
            name=name, source=str(source), estimated_memory_bytes=1024**3
        )
    manager = ModelManager(
        RegistryManagerConfig(
            memory_budget_bytes=len(engines) * 1024**3,
            idle_unload_seconds=0.0,
            policy=ContentionPolicy(strategy="wait_then_fail", wait_timeout_s=1.0),
        ),
        registry,
        RegistryServeDefaults(
            continuous_batching=True,
            force_mllm=False,
            enable_mtp=False,
            prefill_step_size=2048,
            specprefill_enabled=False,
            specprefill_threshold=8192,
            specprefill_keep_pct=0.3,
            specprefill_backbone_pct=0.0,
            specprefill_draft_model=None,
            prefix_trie_cache=False,
            prefix_trie_cache_size=32,
            prefix_trie_cache_memory_mb=None,
            stream_interval=1,
            gpu_memory_utilization=0.9,
            scheduler_config=None,
            max_tokens=32768,
            download_config=DownloadConfig(),
        ),
        engine_factory=lambda config: engines[config.entry.name](
            config.resolved_source
        ),
    )

    async def _load():
        for name in engines if loaded is None else loaded:
            lease = await manager.acquire(name)
            await lease.release()

    asyncio.run(_load())
    return manager


@pytest.fixture
def registry_client(monkeypatch):
    import vllm_mlx.server as server

    calls = {"multimodal": 0, "pixel": 0}
    fake_utils = types.ModuleType("mlx_vlm.utils")

    def clear_multimodal():
        calls["multimodal"] += 1

    def clear_pixel():
        calls["pixel"] += 1

    fake_utils.clear_multimodal_kv_cache = clear_multimodal
    fake_utils.clear_pixel_values_cache = clear_pixel
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", fake_utils)
    monkeypatch.setattr(server, "_engine", None)
    monkeypatch.setattr(server, "_api_key", None)
    managers = []

    def _use(manager):
        managers.append(manager)
        monkeypatch.setattr(server, "_model_manager", manager)
        return TestClient(server.app)

    yield _use, calls

    async def _stop_engines():
        for manager in managers:
            for loaded in list(manager._loaded.values()):
                await loaded.engine.stop()

    asyncio.run(_stop_engines())


_RUNTIME_PREFIX_CLEARED = {
    "paged_cache": False,
    "memory_aware_cache": False,
    "prefix_cache": True,
}


def test_clear_cache_registry_mode_clears_every_loaded_engine(
    tmp_path, registry_client
):
    use, global_calls = registry_client
    caches = {"alpha": _prefix_cache(), "beta": _prefix_cache()}
    client = use(
        _registry_manager(
            tmp_path,
            {
                name: (
                    lambda source, cache=cache: _text_engine(
                        source, scheduler=_scheduler(cache)
                    )
                )
                for name, cache in caches.items()
            },
        )
    )

    response = client.delete("/v1/cache")

    assert response.status_code == 200
    assert response.json() == {
        "status": "cleared",
        "engine_caches": {
            "alpha": _RUNTIME_PREFIX_CLEARED,
            "beta": _RUNTIME_PREFIX_CLEARED,
        },
        "caches": ["multimodal_kv", "pixel_values", "pil_image"],
    }
    assert [len(cache) for cache in caches.values()] == [0, 0]
    assert global_calls == {"multimodal": 1, "pixel": 1}


def test_clear_cache_registry_mode_targets_one_engine(tmp_path, registry_client):
    use, global_calls = registry_client
    caches = {"alpha": _prefix_cache(), "beta": _prefix_cache()}
    client = use(
        _registry_manager(
            tmp_path,
            {
                name: (
                    lambda source, cache=cache: _text_engine(
                        source, scheduler=_scheduler(cache)
                    )
                )
                for name, cache in caches.items()
            },
        )
    )

    response = client.delete("/v1/cache", params={"model": "beta"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "cleared",
        "engine_caches": {"beta": _RUNTIME_PREFIX_CLEARED},
    }
    assert len(caches["alpha"]) == 1
    assert len(caches["beta"]) == 0
    # Process-wide mlx-vlm caches are shared by every model; a targeted
    # clear must not wipe them.
    assert global_calls == {"multimodal": 0, "pixel": 0}


@pytest.mark.parametrize("core", ["real", "missing"])
def test_runtime_clear_reports_engines_without_caches(tmp_path, registry_client, core):
    use, global_calls = registry_client
    client = use(
        _registry_manager(
            tmp_path,
            {
                "alpha": lambda source: _text_engine(
                    source, scheduler=_scheduler(_prefix_cache())
                ),
                "beta": lambda source: _text_engine(source, core=core),
            },
        )
    )

    targeted = client.delete("/v1/cache", params={"model": "beta"})
    assert targeted.status_code == 200
    assert targeted.json()["status"] == "not_supported"
    assert global_calls == {"multimodal": 0, "pixel": 0}
    assert client.delete("/v1/cache").json()["status"] == "partial"


def test_clear_cache_registry_mode_reports_a_failed_engine_clear(
    tmp_path, registry_client
):
    class _BrokenCache:
        def clear(self):
            raise RuntimeError("cache is wedged")

    use, _ = registry_client
    good = _prefix_cache()
    client = use(
        _registry_manager(
            tmp_path,
            {
                "alpha": lambda source: _text_engine(
                    source, scheduler=_scheduler(good)
                ),
                "beta": lambda source: _text_engine(
                    source, scheduler=_scheduler(_BrokenCache())
                ),
            },
        )
    )

    response = client.delete("/v1/cache")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial"
    assert body["engine_caches"] == {
        "alpha": _RUNTIME_PREFIX_CLEARED,
        "beta": {"error": "cache is wedged"},
    }
    assert len(good) == 0

    response = client.delete("/v1/cache", params={"model": "beta"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_supported",
        "engine_caches": {"beta": {"error": "cache is wedged"}},
    }


def test_clear_prefix_cache_registry_mode_clears_through_the_real_core(
    tmp_path, registry_client
):
    use, _ = registry_client
    caches = {"alpha": _prefix_cache(), "beta": _prefix_cache()}
    client = use(
        _registry_manager(
            tmp_path,
            {
                name: (
                    lambda source, cache=cache: _text_engine(
                        source, scheduler=_scheduler(cache)
                    )
                )
                for name, cache in caches.items()
            },
        )
    )

    response = client.delete("/v1/cache/prefix", params={"model": "alpha"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "cleared",
        "rewarm_scheduled": False,
        "models": {"alpha": {"status": "cleared"}},
    }
    assert len(caches["alpha"]) == 0
    assert len(caches["beta"]) == 1

    caches["alpha"].store_cache([4, 5], [])
    response = client.delete("/v1/cache/prefix")

    assert response.status_code == 200
    assert response.json() == {
        "status": "cleared",
        "rewarm_scheduled": False,
        "models": {"alpha": {"status": "cleared"}, "beta": {"status": "cleared"}},
    }
    assert [len(cache) for cache in caches.values()] == [0, 0]


@pytest.mark.parametrize(
    "unsupported",
    [
        pytest.param({"scheduler": None}, id="scheduler-without-prefix-cache"),
        pytest.param({"core": "coreless"}, id="core-without-prefix-clear"),
        pytest.param({"core": "missing"}, id="engine-without-core"),
    ],
)
def test_clear_prefix_cache_registry_mode_never_reports_an_unsupported_clear(
    tmp_path, registry_client, unsupported
):
    use, _ = registry_client
    cache = _prefix_cache()
    client = use(
        _registry_manager(
            tmp_path,
            {
                "alpha": lambda source: _text_engine(
                    source, scheduler=_scheduler(cache)
                ),
                "beta": lambda source: _text_engine(source, **unsupported),
            },
        )
    )

    response = client.delete("/v1/cache/prefix")

    assert response.status_code == 200
    assert response.json() == {
        "status": "partial",
        "rewarm_scheduled": False,
        "models": {
            "alpha": {"status": "cleared"},
            "beta": {"status": "not_supported"},
        },
    }
    assert len(cache) == 0

    response = client.delete("/v1/cache/prefix", params={"model": "beta"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_supported",
        "rewarm_scheduled": False,
        "models": {"beta": {"status": "not_supported"}},
    }


@pytest.mark.parametrize("path", ["/v1/cache", "/v1/cache/prefix"])
def test_cache_clear_registry_mode_rejects_unknown_or_unloaded_target(
    tmp_path, registry_client, path
):
    use, global_calls = registry_client
    caches = {"alpha": _prefix_cache(), "beta": _prefix_cache()}
    client = use(
        _registry_manager(
            tmp_path,
            {
                name: (
                    lambda source, cache=cache: _text_engine(
                        source, scheduler=_scheduler(cache)
                    )
                )
                for name, cache in caches.items()
            },
            loaded=["alpha"],
        )
    )

    unknown = client.delete(path, params={"model": "nope"})
    unloaded = client.delete(path, params={"model": "beta"})

    assert unknown.status_code == 404
    assert "does not exist" in unknown.json()["detail"]
    assert unloaded.status_code == 404
    assert "not loaded" in unloaded.json()["detail"]
    assert [len(cache) for cache in caches.values()] == [1, 1]
    assert global_calls == {"multimodal": 0, "pixel": 0}


def test_clear_prefix_cache_registry_mode_with_nothing_loaded(
    tmp_path, registry_client
):
    use, _ = registry_client
    client = use(
        _registry_manager(
            tmp_path, {"alpha": lambda source: _text_engine(source)}, loaded=[]
        )
    )

    response = client.delete("/v1/cache/prefix")

    assert response.status_code == 200
    assert response.json() == {
        "status": "no_engine",
        "rewarm_scheduled": False,
        "models": {},
    }


@pytest.mark.parametrize(
    ("scheduler_cache", "status"),
    [(_prefix_cache, "cleared"), (lambda: None, "not_supported")],
)
def test_clear_prefix_cache_single_model_mode_reports_the_core_outcome(
    monkeypatch, tmp_path, scheduler_cache, status
):
    import vllm_mlx.server as server

    cache = scheduler_cache()
    engine = _text_engine(tmp_path, scheduler=_scheduler(cache))
    monkeypatch.setattr(server, "_model_manager", None)
    monkeypatch.setattr(server, "_engine", engine)
    monkeypatch.setattr(server, "_api_key", None)
    monkeypatch.setattr(server, "_warm_prompts_path", None)
    client = TestClient(server.app)

    try:
        response = client.delete("/v1/cache/prefix")
    finally:
        asyncio.run(engine.stop())

    assert response.status_code == 200
    assert response.json() == {"status": status, "rewarm_scheduled": False}
    if cache is not None:
        assert len(cache) == 0
