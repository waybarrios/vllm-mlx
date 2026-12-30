import json
import sys
from types import ModuleType, SimpleNamespace

import pytest


def _serve_args(**overrides):
    args = {
        "api_key": None,
        "auto_unload_idle_seconds": 0.0,
        "cache_memory_mb": None,
        "cache_memory_percent": 0.2,
        "chunked_prefill_tokens": 0,
        "completion_batch_size": 32,
        "continuous_batching": False,
        "default_min_p": None,
        "default_presence_penalty": None,
        "default_repetition_penalty": None,
        "default_temperature": None,
        "default_top_k": None,
        "default_top_p": None,
        "disable_prefix_cache": False,
        "download_retries": 0,
        "download_timeout": 1,
        "embedding_model": None,
        "embedding_max_length": None,
        "embedding_overflow_policy": "truncate",
        "enable_auto_tool_choice": False,
        "enable_metrics": False,
        "enable_mtp": False,
        "enable_prefix_cache": True,
        "gpu_memory_utilization": 0.9,
        "host": "127.0.0.1",
        "kv_cache_min_quantize_tokens": 256,
        "kv_cache_quantization": False,
        "kv_cache_quantization_bits": 8,
        "kv_cache_quantization_group_size": 64,
        "max_cache_blocks": 1000,
        "max_num_seqs": 32,
        "max_tokens": 16,
        "memory_budget_gb": None,
        "mcp_config": None,
        "mllm_prefill_step_size": None,
        "mllm": False,
        "model": "local-test-model",
        "models_config": None,
        "mtp_num_draft_tokens": 1,
        "mtp_optimistic": False,
        "no_memory_aware_cache": False,
        "offline": True,
        "paged_cache_block_size": 64,
        "port": 8000,
        "prefill_batch_size": 8,
        "prefill_step_size": 512,
        "prefix_cache_size": 100,
        "prefix_trie_cache": False,
        "prefix_trie_cache_size": 32,
        "prefix_trie_cache_memory_mb": None,
        "rate_limit": 0,
        "reasoning_parser": None,
        "served_model_name": None,
        "specprefill": False,
        "specprefill_backbone_pct": 0.0,
        "specprefill_draft_model": None,
        "specprefill_keep_pct": 0.3,
        "specprefill_threshold": 8192,
        "stream_interval": 1,
        "tool_call_parser": None,
        "timeout": 300,
        "lazy_load_model": False,
        "use_paged_cache": False,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


def test_continuous_batching_forwards_prefill_step_size_to_scheduler_config(
    monkeypatch,
):
    """Serve passes the LLM and MLLM prefill controls to SchedulerConfig."""
    import vllm_mlx

    pytest.importorskip("transformers")
    from vllm_mlx import cli

    captured = {}

    class SchedulerConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            captured["scheduler_config"] = self

    server = ModuleType("vllm_mlx.server")
    server._metrics = SimpleNamespace(configure=lambda **kwargs: None)
    server.RateLimiter = lambda **kwargs: SimpleNamespace(**kwargs)
    server.app = object()
    server.load_model = lambda *args, **kwargs: captured.update(load_model=kwargs)
    server.load_model_registry = lambda *args, **kwargs: None

    uvicorn = ModuleType("uvicorn")
    uvicorn.run = lambda *args, **kwargs: None

    model_registry = ModuleType("vllm_mlx.model_registry")
    model_registry.RegistryServeDefaults = lambda **kwargs: SimpleNamespace(**kwargs)

    scheduler = ModuleType("vllm_mlx.scheduler")
    scheduler.SchedulerConfig = SchedulerConfig

    api = ModuleType("vllm_mlx.api")
    api_utils = ModuleType("vllm_mlx.api.utils")
    api_utils.is_mllm_model = lambda model: False
    api_utils.MllmRouteUndetermined = RuntimeError
    api_utils.resolve_mllm_route = (
        lambda model_name, resolved_path=None, force_mllm=False: SimpleNamespace(
            is_mllm=force_mllm, source="explicit" if force_mllm else "pattern"
        )
    )

    utils = ModuleType("vllm_mlx.utils")
    download = ModuleType("vllm_mlx.utils.download")
    download.DownloadConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    download.ensure_model_downloaded = lambda *args, **kwargs: None

    for name, module in {
        "uvicorn": uvicorn,
        "vllm_mlx.server": server,
        "vllm_mlx.model_registry": model_registry,
        "vllm_mlx.scheduler": scheduler,
        "vllm_mlx.api": api,
        "vllm_mlx.api.utils": api_utils,
        "vllm_mlx.utils": utils,
        "vllm_mlx.utils.download": download,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(vllm_mlx, "server", server, raising=False)
    monkeypatch.setattr(vllm_mlx, "model_registry", model_registry, raising=False)
    monkeypatch.setattr(vllm_mlx, "scheduler", scheduler, raising=False)
    monkeypatch.setattr(vllm_mlx, "api", api, raising=False)
    monkeypatch.setattr(vllm_mlx, "utils", utils, raising=False)
    cli.serve_command(
        _serve_args(
            continuous_batching=True,
            mllm_prefill_step_size=256,
            prefill_step_size=512,
        )
    )

    assert captured["scheduler_config"].prefill_step_size == 512
    assert captured["scheduler_config"].mllm_prefill_step_size == 256


def test_serve_command_propagates_all_sampling_defaults(monkeypatch):
    from vllm_mlx import cli, server
    from vllm_mlx.utils import download

    monkeypatch.setattr(server, "_max_request_tokens", server._max_request_tokens)
    loaded = {}

    monkeypatch.setattr(
        download, "ensure_model_downloaded", lambda *args, **kwargs: "local-test-model"
    )
    monkeypatch.setattr(
        server,
        "load_model",
        lambda *args, **kwargs: loaded.update({"args": args, "kwargs": kwargs}),
    )
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)

    for attr in (
        "_default_temperature",
        "_default_top_p",
        "_default_top_k",
        "_default_min_p",
        "_default_presence_penalty",
        "_default_repetition_penalty",
    ):
        monkeypatch.setattr(server, attr, None)

    cli.serve_command(
        _serve_args(
            default_temperature=0.6,
            default_top_p=0.95,
            default_top_k=20,
            default_min_p=0.0,
            default_presence_penalty=0.0,
            default_repetition_penalty=1.0,
            specprefill_backbone_pct=0.25,
        )
    )

    assert server._default_temperature == 0.6
    assert server._default_top_p == 0.95
    assert server._default_top_k == 20
    assert server._default_min_p == 0.0
    assert server._default_presence_penalty == 0.0
    assert server._default_repetition_penalty == 1.0
    assert loaded["kwargs"]["specprefill_backbone_pct"] == 0.25


@pytest.mark.parametrize("value", ["0", "-1"])
def test_serve_parser_rejects_nonpositive_prefill_step_size(value, capsys):
    from vllm_mlx.cli import create_parser

    with pytest.raises(SystemExit) as exc:
        create_parser().parse_args(
            ["serve", "--model", "local-test-model", "--prefill-step-size", value]
        )

    assert exc.value.code == 2
    assert "--prefill-step-size must be a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize("value", [1, 512, 2048])
def test_serve_parser_accepts_positive_prefill_step_size(value):
    from vllm_mlx.cli import create_parser

    args = create_parser().parse_args(
        ["serve", "--model", "local-test-model", "--prefill-step-size", str(value)]
    )
    assert args.prefill_step_size == value


def test_serve_parser_defaults_prefill_step_size():
    from vllm_mlx.cli import create_parser

    args = create_parser().parse_args(["serve", "--model", "local-test-model"])
    assert args.prefill_step_size == 2048


def test_serve_parser_accepts_registered_step3p5_tool_parser():
    from vllm_mlx import cli

    parser = cli.create_parser()

    args = parser.parse_args(
        [
            "serve",
            "--model",
            "local-test-model",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "step3p5",
        ]
    )

    assert args.tool_call_parser == "step3p5"


def test_serve_parser_accepts_eagle3_mllm_draft_kind():
    """Eagle3 must be selectable as a distinct mlx-vlm draft algorithm."""
    from vllm_mlx import cli

    args = cli.create_parser().parse_args(
        [
            "serve",
            "--model",
            "local-test-model",
            "--mllm-draft-kind",
            "eagle3",
            "--eagle3-draft-bits",
            "4",
        ]
    )

    assert args.mllm_draft_kind == "eagle3"
    assert args.eagle3_draft_bits == 4


def test_serve_command_rejects_eagle3_batching_before_download(monkeypatch, capsys):
    """Eagle3 cannot reach model download when continuous batching is requested."""
    import vllm_mlx
    from vllm_mlx import cli
    from vllm_mlx.utils import download

    fake_server = ModuleType("vllm_mlx.server")
    fake_server.RateLimiter = object
    fake_server.app = object()
    fake_server._metrics = SimpleNamespace(configure=lambda **kwargs: None)
    fake_server.load_model = lambda *args, **kwargs: None
    fake_server.load_model_registry = lambda *args, **kwargs: None
    fake_registry = ModuleType("vllm_mlx.model_registry")
    fake_registry.RegistryServeDefaults = object
    monkeypatch.setitem(sys.modules, "vllm_mlx.server", fake_server)
    monkeypatch.setitem(sys.modules, "vllm_mlx.model_registry", fake_registry)
    monkeypatch.setattr(vllm_mlx, "server", fake_server, raising=False)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)

    monkeypatch.setattr(
        download,
        "ensure_model_downloaded",
        lambda *args, **kwargs: pytest.fail("model download must not start"),
    )

    with pytest.raises(SystemExit):
        cli.serve_command(
            _serve_args(
                mllm=True,
                mllm_draft_model="eagle3-drafter",
                mllm_draft_kind="eagle3",
                continuous_batching=True,
            )
        )

    assert (
        "Eagle3 uses SimpleEngine and cannot use continuous batching"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"mllm_draft_block_size": 1}, "Eagle3 draft block size must be at least 2"),
        ({"max_kv_size": 256}, "Eagle3 cannot enforce --max-kv-size"),
        (
            {"eagle3_draft_bits": 4, "mllm_draft_model": None},
            "--eagle3-draft-bits requires --mllm-draft-model",
        ),
    ],
)
def test_serve_command_rejects_eagle3_block_size_below_two_before_download(
    monkeypatch, capsys, overrides, message
):
    """Invalid Eagle3 settings must fail before a model download begins."""
    import vllm_mlx
    from vllm_mlx import cli
    from vllm_mlx.utils import download

    fake_server = ModuleType("vllm_mlx.server")
    fake_server.RateLimiter = object
    fake_server.app = object()
    fake_server._metrics = SimpleNamespace(configure=lambda **kwargs: None)
    fake_server.load_model = lambda *args, **kwargs: None
    fake_server.load_model_registry = lambda *args, **kwargs: None
    fake_registry = ModuleType("vllm_mlx.model_registry")
    fake_registry.RegistryServeDefaults = object
    monkeypatch.setitem(sys.modules, "vllm_mlx.server", fake_server)
    monkeypatch.setitem(sys.modules, "vllm_mlx.model_registry", fake_registry)
    monkeypatch.setattr(vllm_mlx, "server", fake_server, raising=False)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        download,
        "ensure_model_downloaded",
        lambda *args, **kwargs: pytest.fail("model download must not start"),
    )

    args = _serve_args(
        mllm=True, mllm_draft_model="eagle3-drafter", mllm_draft_kind="eagle3"
    )
    vars(args).update(overrides)
    with pytest.raises(SystemExit):
        cli.serve_command(args)

    assert message in capsys.readouterr().out


def test_memory_budget_help_describes_scope_and_limitations(capsys):
    from vllm_mlx.cli import create_parser

    with pytest.raises(SystemExit):
        create_parser().parse_args(["serve", "--help"])

    help_text = " ".join(capsys.readouterr().out.split())
    assert "registry manager model-weight residency budget" in help_text
    assert "not a total runtime-memory limit" in help_text
    assert "does not guarantee prevention of Metal/MLX OOM" in help_text


def test_serve_command_rejects_memory_budget_outside_registry_mode(capsys):
    from vllm_mlx import cli

    with pytest.raises(SystemExit):
        cli.serve_command(_serve_args(memory_budget_gb=8.0))

    assert "--memory-budget-gb requires --models-config" in capsys.readouterr().out


def test_serve_command_applies_memory_budget_override_end_to_end(tmp_path, monkeypatch):
    from vllm_mlx import cli, server

    monkeypatch.setattr(server, "_max_request_tokens", server._max_request_tokens)
    config_path = tmp_path / "models.yaml"
    config_path.write_text("""
manager:
  memory_budget_gb: 4
models:
  - name: test
    path: /tmp/test-model
""".strip())
    args = cli.create_parser().parse_args(
        [
            "serve",
            "--models-config",
            str(config_path),
            "--memory-budget-gb",
            "6.5",
            "--offline",
        ]
    )
    monkeypatch.setattr(server, "_model_manager", None)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)

    cli.serve_command(args)

    assert server._model_manager is not None
    assert server._model_manager.memory_budget_bytes == int(6.5 * (1024**3))


class TestServeCommandMllmRouting:
    """Regression coverage for issue #748, bound at the real single-model
    CLI call site (cli.serve_command), not just the lower-level detection
    helper.

    Before the fix, is_mllm_model() only inspected config.json for inputs
    that were already local directories, so a bare HF repo id like
    "mlx-community/Qwen3.8-27B-8bit" always fell through to
    MLLM_PATTERNS substring matching (which has no "Qwen3.8" entry) and
    silently loaded the text-only engine. serve_command now resolves the
    model first (reusing ensure_model_downloaded's own result) and
    decides routing from that resolved snapshot's config.json before
    calling load_model().
    """

    @staticmethod
    def _write_config(tmp_path, name, payload):
        model_dir = tmp_path / name
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(payload))
        return model_dir

    def test_cached_bare_repo_id_routes_via_config_not_pattern(
        self, tmp_path, monkeypatch, caplog
    ):
        """(a) A cached bare repo ID whose name matches no MLLM_PATTERNS
        entry, but whose resolved config.json declares vision_config,
        must route to the MLLM engine — with the decision attributed to
        config, not pattern matching."""
        from vllm_mlx import cli, server
        from vllm_mlx.utils import download

        monkeypatch.setattr(server, "_max_request_tokens", server._max_request_tokens)
        model_dir = self._write_config(
            tmp_path,
            "Qwen3.8-27B-8bit",
            {"model_type": "qwen3_8", "vision_config": {"hidden_size": 1024}},
        )
        loaded = {}
        monkeypatch.setattr(
            download, "ensure_model_downloaded", lambda *a, **k: model_dir
        )
        monkeypatch.setattr(
            server,
            "load_model",
            lambda *a, **k: loaded.update({"args": a, "kwargs": k}),
        )
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)

        with caplog.at_level("INFO"):
            cli.serve_command(_serve_args(model="mlx-community/Qwen3.8-27B-8bit"))

        # Identity stays the repo id; the snapshot travels separately as the
        # load path so name-keyed defaults never see the cache directory.
        assert loaded["args"][0] == "mlx-community/Qwen3.8-27B-8bit"
        assert loaded["kwargs"]["model_path"] == str(model_dir)
        assert loaded["kwargs"]["force_mllm"] is True
        assert "MLLM" in caplog.text
        assert "source=config" in caplog.text

    def test_uncached_metadata_failure_fails_closed(
        self, tmp_path, monkeypatch, capsys
    ):
        """(b) Resolution succeeds (a snapshot directory exists) but its
        config.json is unreadable/missing, and the repo id matches no
        legacy pattern either. Must refuse to silently default to the
        text-only engine — load_model must never be called."""
        from vllm_mlx import cli, server
        from vllm_mlx.utils import download

        monkeypatch.setattr(server, "_max_request_tokens", server._max_request_tokens)
        model_dir = tmp_path / "mystery-repo"
        model_dir.mkdir()  # resolved, but no config.json inside
        called = {}
        monkeypatch.setattr(
            download, "ensure_model_downloaded", lambda *a, **k: model_dir
        )
        monkeypatch.setattr(
            server, "load_model", lambda *a, **k: called.setdefault("load_model", True)
        )
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)

        with pytest.raises(SystemExit) as exc:
            cli.serve_command(_serve_args(model="someorg/mystery-repo"))

        assert exc.value.code == 1
        assert "someorg/mystery-repo" in capsys.readouterr().out
        assert "load_model" not in called

    def test_ordinary_text_only_repo_routes_llm(self, tmp_path, monkeypatch, caplog):
        """(c) An ordinary text-only repo, resolved config.json has no
        VLM markers and the name matches no legacy pattern: routes to the
        LLM engine, decision attributed to config."""
        from vllm_mlx import cli, server
        from vllm_mlx.utils import download

        monkeypatch.setattr(server, "_max_request_tokens", server._max_request_tokens)
        model_dir = self._write_config(
            tmp_path,
            "Qwen3.8-27B-8bit",
            {"model_type": "qwen3_8", "architectures": ["Qwen3ForCausalLM"]},
        )
        loaded = {}
        monkeypatch.setattr(
            download, "ensure_model_downloaded", lambda *a, **k: model_dir
        )
        monkeypatch.setattr(
            server,
            "load_model",
            lambda *a, **k: loaded.update({"args": a, "kwargs": k}),
        )
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)

        with caplog.at_level("INFO"):
            cli.serve_command(_serve_args(model="mlx-community/Qwen3.8-27B-8bit"))

        assert loaded["kwargs"]["force_mllm"] is False
        assert "LLM" in caplog.text
        assert "source=config" in caplog.text

    def test_explicit_mllm_flag_short_circuits_config(
        self, tmp_path, monkeypatch, caplog
    ):
        """--mllm still forces the MLLM route, and is reported as
        "explicit" rather than "config", even when a resolved config.json
        disagrees."""
        from vllm_mlx import cli, server
        from vllm_mlx.utils import download

        monkeypatch.setattr(server, "_max_request_tokens", server._max_request_tokens)
        model_dir = self._write_config(
            tmp_path,
            "text-model",
            {"architectures": ["Qwen3ForCausalLM"]},
        )
        loaded = {}
        monkeypatch.setattr(
            download, "ensure_model_downloaded", lambda *a, **k: model_dir
        )
        monkeypatch.setattr(
            server,
            "load_model",
            lambda *a, **k: loaded.update({"args": a, "kwargs": k}),
        )
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)

        with caplog.at_level("INFO"):
            cli.serve_command(_serve_args(model="mlx-community/text-model", mllm=True))

        assert loaded["kwargs"]["force_mllm"] is True
        assert "source=explicit" in caplog.text

    def test_snapshot_under_coder_path_keeps_thinking_default(
        self, tmp_path, monkeypatch
    ):
        """#780 review: with continuous batching, a non-Coder Qwen3 repo whose
        snapshot happens to live under a path containing "coder" must keep the
        enable_thinking=True default it had before resolve-before-route.

        Runs the real serve_command -> server.load_model -> BatchedEngine
        chain; only the download and the tokenizer are stubbed.
        """
        from vllm_mlx import cli, server
        from vllm_mlx.utils import download

        snapshot = (
            tmp_path
            / "Users"
            / "coder"
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--mlx-community--Qwen3-8B-4bit"
            / "snapshots"
            / "abc123"
        )
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
        )
        monkeypatch.setattr(
            download, "ensure_model_downloaded", lambda *a, **k: snapshot
        )
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
        # load_model mutates module globals; restore them after the test.
        for name in (
            "_engine",
            "_model_manager",
            "_model_name",
            "_model_path",
            "_model_is_mllm",
            "_default_model_key",
            "_default_max_tokens",
            "_max_request_tokens",
            "_force_mllm_model",
            "_auto_unload_idle_seconds",
            "_lazy_load_model",
            "_residency_manager",
            "_warm_prompts_path",
            "_tool_parser_instance",
        ):
            monkeypatch.setattr(server, name, getattr(server, name))
        monkeypatch.setattr(server, "_engine", None)
        monkeypatch.setattr(server, "_residency_manager", None)

        cli.serve_command(
            _serve_args(
                model="mlx-community/Qwen3-8B-4bit",
                continuous_batching=True,
                mllm_prefill_step_size=0,
            )
        )

        engine = server._engine
        seen = {}

        class _Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                seen.update(kwargs)
                return "prompt"

        engine._tokenizer = _Tokenizer()
        engine._apply_chat_template([{"role": "user", "content": "hi"}])

        assert seen["enable_thinking"] is True
        assert engine.model_name == "mlx-community/Qwen3-8B-4bit"
        assert server._model_name == "mlx-community/Qwen3-8B-4bit"
