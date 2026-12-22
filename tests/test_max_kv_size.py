# SPDX-License-Identifier: Apache-2.0
"""Tests for --max-kv-size CLI flag and SchedulerConfig plumbing."""

import pytest


class TestMaxKvSizeCLI:
    """Verify --max-kv-size argparse integration."""

    def _parse(self, args_list):
        """Build the serve parser and parse args."""
        from vllm_mlx.cli import create_parser

        parser = create_parser()
        return parser.parse_args(["serve", "test-model"] + args_list)

    def test_default_is_none(self):
        args = self._parse([])
        assert args.max_kv_size is None

    def test_explicit_value(self):
        args = self._parse(["--max-kv-size", "65536"])
        assert args.max_kv_size == 65536

    def test_with_continuous_batching(self):
        args = self._parse(["--continuous-batching", "--max-kv-size", "32768"])
        assert args.max_kv_size == 32768
        assert args.continuous_batching is True


class TestSchedulerConfigMaxKvSize:
    """Verify SchedulerConfig accepts and stores max_kv_size."""

    def test_default_zero(self):
        pytest.importorskip("mlx.core")
        from vllm_mlx.scheduler import SchedulerConfig

        config = SchedulerConfig()
        assert config.max_kv_size == 0

    def test_set_value(self):
        pytest.importorskip("mlx.core")
        from vllm_mlx.scheduler import SchedulerConfig

        config = SchedulerConfig(max_kv_size=65536)
        assert config.max_kv_size == 65536


class TestMLLMSchedulerConfigMaxKvSize:
    """Verify MLLMSchedulerConfig accepts and stores max_kv_size."""

    def test_default_zero(self):
        pytest.importorskip("mlx.core")
        from vllm_mlx.mllm_scheduler import MLLMSchedulerConfig

        config = MLLMSchedulerConfig()
        assert config.max_kv_size == 0

    def test_set_value(self):
        pytest.importorskip("mlx.core")
        from vllm_mlx.mllm_scheduler import MLLMSchedulerConfig

        config = MLLMSchedulerConfig(max_kv_size=32768)
        assert config.max_kv_size == 32768


def _tiny_language_model(kind):
    """A one-layer model whose prompt cache is flat or built by the model."""
    from types import SimpleNamespace

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.cache import KVCache

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [object()]
            self.caches = []

        def __call__(self, tokens, cache=None):
            kv = tokens.astype(mx.float32)[:, None, :, None]
            cache[0].update_and_fetch(kv, kv)
            if cache not in self.caches:
                self.caches.append(cache)
            return mx.zeros((*tokens.shape, 8))

    if kind == "model-owned":
        # Llama, Gemma and others ignore max_kv_size in mlx-lm this way.
        Model.make_cache = lambda self: [KVCache()]

    tokenizer = SimpleNamespace(
        bos_token=None,
        eos_token_id=7,
        clean_up_tokenization_spaces=False,
        chat_template=None,
        get_vocab=lambda: {},
        encode=lambda text, **_: [1] * len(text),
        decode=lambda tokens, **_: "x" * len(tokens),
        apply_chat_template=lambda messages, **_: messages[-1]["content"],
    )
    return Model(), tokenizer


class TestSimpleModeMaxKvSize:
    """``--max-kv-size`` without ``--continuous-batching``."""

    @pytest.mark.parametrize("flag, expected", [([], 0), (["--max-kv-size", "64"], 64)])
    def test_serve_passes_the_bound_to_simple_engine(
        self, monkeypatch, tmp_path, flag, expected
    ):
        pytest.importorskip("mlx.core")
        from vllm_mlx import cli, server
        from vllm_mlx.engine.simple import SimpleEngine

        (tmp_path / "config.json").write_text('{"model_type": "llama"}')

        async def start(self):
            return None

        monkeypatch.setattr(SimpleEngine, "start", start)
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
        # load_model and serve_command mutate module globals.
        for name, value in list(vars(server).items()):
            if name.startswith("_") and not name.startswith("__"):
                monkeypatch.setattr(server, name, value)

        args = cli.create_parser().parse_args(["serve", str(tmp_path), *flag])
        cli.serve_command(args)

        assert isinstance(server._engine, SimpleEngine)
        assert server._engine._max_kv_size == expected

    def test_registry_passes_the_bound_to_simple_engine(self, monkeypatch):
        import asyncio
        from types import SimpleNamespace

        pytest.importorskip("mlx.core")
        from vllm_mlx import model_registry
        from vllm_mlx.scheduler import SchedulerConfig

        built = {}

        class Engine:
            def __init__(self, **kwargs):
                built.update(kwargs)

            async def start(self):
                return None

        config = SimpleNamespace(
            continuous_batching=False, scheduler_config=SchedulerConfig(max_kv_size=64)
        )
        resolved = type("Resolved", (), {"__getattr__": lambda self, name: None})()
        vars(resolved).update(vars(config))
        manager = SimpleNamespace(
            _resolve_model_config=lambda entry, source: resolved, _engine_factory=None
        )
        monkeypatch.setattr(model_registry, "SimpleEngine", Engine)

        asyncio.run(
            model_registry.ModelManager._instantiate_model(manager, None, "model")
        )
        assert built["max_kv_size"] == 64

    @pytest.mark.parametrize("kind", ["flat", "model-owned"])
    @pytest.mark.parametrize("bound", [0, 8])
    @pytest.mark.parametrize("method", ["generate", "stream_generate"])
    def test_language_model_bounds_its_cache(self, kind, bound, method):
        pytest.importorskip("mlx.core")
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        from vllm_mlx.models.llm import MLXLanguageModel

        wrapper = MLXLanguageModel("test-model", max_kv_size=bound)
        wrapper.model, wrapper.tokenizer = _tiny_language_model(kind)
        wrapper._loaded = True

        result = getattr(wrapper, method)("a" * 20, max_tokens=4, temperature=0.0)
        if method == "stream_generate":
            assert len(list(result)) == 4

        ((layer,),) = wrapper.model.caches
        if bound:
            assert type(layer) is RotatingKVCache
            assert layer.max_size == bound
            assert layer.size() == bound
        else:
            assert type(layer) is KVCache

    @pytest.mark.parametrize("kind", ["flat", "model-owned"])
    def test_mllm_text_route_bounds_its_cache(self, kind):
        import asyncio

        pytest.importorskip("mlx.core")
        from mlx_lm.models.cache import RotatingKVCache

        from vllm_mlx.engine.simple import SimpleEngine

        async def run():
            engine = SimpleEngine("test-model", force_mllm=True, max_kv_size=8)
            engine._loaded = True
            engine._text_model, engine._text_tokenizer = _tiny_language_model(kind)
            stream = engine._stream_generate_text(
                [{"role": "user", "content": "a" * 20}], 4, 0.0, 1.0
            )
            outputs = [output async for output in stream]
            return engine._text_model.caches, outputs

        caches, outputs = asyncio.run(run())
        assert outputs[-1].completion_tokens == 4
        ((layer,),) = caches
        assert type(layer) is RotatingKVCache
        assert layer.max_size == 8

    @pytest.mark.parametrize("bound", [0, 8])
    @pytest.mark.parametrize("method", ["generate", "stream_generate"])
    def test_multimodal_model_bounds_its_cache(self, monkeypatch, bound, method):
        from types import SimpleNamespace

        mlx_vlm = pytest.importorskip("mlx_vlm")
        from mlx_vlm.models.cache import RotatingKVCache

        from vllm_mlx.models.mllm import MLXMultimodalLM

        seen = []

        def fake_generate(model, processor, prompt, image=None, **kwargs):
            seen.append(kwargs.get("prompt_cache"))
            return SimpleNamespace(text="x", prompt_tokens=1, generation_tokens=1)

        def fake_stream_generate(*args, **kwargs):
            yield fake_generate(*args, **kwargs)

        monkeypatch.setattr(mlx_vlm, "generate", fake_generate)
        monkeypatch.setattr(mlx_vlm, "stream_generate", fake_stream_generate)

        wrapper = MLXMultimodalLM("test-model", enable_cache=False, max_kv_size=bound)
        wrapper.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[object(), object()])
        )
        wrapper._loaded = True

        result = getattr(wrapper, method)("describe", max_tokens=4, temperature=0.0)
        if method == "stream_generate":
            list(result)

        (cache,) = seen
        if bound:
            assert [type(layer) for layer in cache] == [RotatingKVCache] * 2
            assert all(layer.max_size == bound for layer in cache)
        else:
            assert cache is None or all(
                type(layer) is not RotatingKVCache for layer in cache
            )

    def test_multimodal_stream_keeps_a_cache_it_was_given(self, monkeypatch):
        from types import SimpleNamespace

        mlx_vlm = pytest.importorskip("mlx_vlm")

        from vllm_mlx.models.mllm import MLXMultimodalLM

        seen = []

        def fake_stream_generate(*args, **kwargs):
            seen.append(kwargs.get("prompt_cache"))
            yield SimpleNamespace(text="x")

        monkeypatch.setattr(mlx_vlm, "stream_generate", fake_stream_generate)

        wrapper = MLXMultimodalLM("test-model", enable_cache=False, max_kv_size=8)
        wrapper.model = SimpleNamespace(language_model=SimpleNamespace(layers=[1]))
        wrapper._loaded = True
        given = [object()]

        list(wrapper.stream_generate("describe", max_tokens=4, prompt_cache=given))
        assert seen == [given]
