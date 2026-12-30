# SPDX-License-Identifier: Apache-2.0
"""Tests for BatchedEngine generate() output."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vllm_mlx.engine.batched import _normalize_tool_call_arguments_for_template


class TestBatchedEngineGenerate:
    """Test BatchedEngine.generate() output fields."""

    def _make_engine(self):
        """Create a BatchedEngine instance with loading bypassed."""
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=False):
            engine = BatchedEngine("test-model")

        engine._loaded = True
        engine._is_mllm = False
        return engine

    def _make_mock_request_output(
        self,
        output_text="Paris",
        output_token_ids=None,
        prompt_tokens=10,
        completion_tokens=3,
        finish_reason="stop",
    ):
        """Build a mock RequestOutput (as returned by AsyncEngineCore)."""
        mock = MagicMock()
        mock.output_text = output_text
        mock.output_token_ids = (
            output_token_ids if output_token_ids is not None else [3681, 374, 279]
        )
        mock.prompt_tokens = prompt_tokens
        mock.completion_tokens = completion_tokens
        mock.finish_reason = finish_reason
        return mock

    @pytest.mark.anyio
    async def test_tokens_field_is_populated(self):
        """tokens should contain the output token IDs from AsyncEngineCore."""
        engine = self._make_engine()
        token_ids = [3681, 374, 279]
        mock_output = self._make_mock_request_output(output_token_ids=token_ids)

        mock_engine = MagicMock()
        mock_engine.generate = AsyncMock(return_value=mock_output)
        engine._engine = mock_engine

        result = await engine.generate(
            prompt="What is the capital of France?", max_tokens=10
        )

        assert result.tokens == token_ids

    @pytest.mark.anyio
    async def test_tokens_field_empty_when_no_tokens_generated(self):
        """tokens should be an empty list when output_token_ids is empty."""
        engine = self._make_engine()
        mock_output = self._make_mock_request_output(output_token_ids=[])

        mock_engine = MagicMock()
        mock_engine.generate = AsyncMock(return_value=mock_output)
        engine._engine = mock_engine

        result = await engine.generate(prompt="test", max_tokens=10)

        assert result.tokens == []

    @pytest.mark.anyio
    async def test_other_output_fields_still_populated(self):
        """Existing fields (text, prompt_tokens, etc.) must remain correct."""
        engine = self._make_engine()
        mock_output = self._make_mock_request_output(
            output_text="Paris",
            output_token_ids=[3681],
            prompt_tokens=7,
            completion_tokens=1,
            finish_reason="stop",
        )

        mock_engine = MagicMock()
        mock_engine.generate = AsyncMock(return_value=mock_output)
        engine._engine = mock_engine

        result = await engine.generate(prompt="Capital of France?", max_tokens=5)

        assert result.text == "Paris"
        assert result.prompt_tokens == 7
        assert result.completion_tokens == 1
        assert result.finish_reason == "stop"


class TestBatchedEngineCacheRestore:
    def _make_mllm_engine(self):
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=True):
            engine = BatchedEngine("test-mllm")

        engine._loaded = True
        engine._is_mllm = True
        return engine

    def test_load_cache_from_disk_bootstraps_mllm_batch_generator(self):
        engine = self._make_mllm_engine()

        prefix_cache = MagicMock()
        prefix_cache.load_from_disk.return_value = 2
        scheduler = MagicMock()
        scheduler.batch_generator = None

        def ensure_batch_generator():
            scheduler.batch_generator = MagicMock(prefix_cache=prefix_cache)

        scheduler._ensure_batch_generator.side_effect = ensure_batch_generator
        engine._mllm_scheduler = scheduler

        loaded = engine.load_cache_from_disk("/tmp/cache")

        assert loaded == 2
        scheduler._ensure_batch_generator.assert_called_once_with()
        prefix_cache.load_from_disk.assert_called_once_with("/tmp/cache")


class TestBatchedEngineAnthropicImages:
    """Anthropic images alongside tool calls must reach generation."""

    @pytest.mark.anyio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("source_type", ["base64", "url"])
    async def test_image_with_tool_use_reaches_generation(
        self, monkeypatch, stream, source_type
    ):
        from vllm_mlx.api.anthropic_adapter import anthropic_to_openai
        from vllm_mlx.api.anthropic_models import AnthropicRequest
        from vllm_mlx.engine.base import GenerationOutput
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=True):
            engine = BatchedEngine("test-mllm")
        engine._loaded = True

        source = (
            {"type": "base64", "media_type": "image/png", "data": "YWJj"}
            if source_type == "base64"
            else {"type": "url", "url": "https://example.com/image.png"}
        )
        expected_image = (
            "data:image/png;base64,YWJj"
            if source_type == "base64"
            else "https://example.com/image.png"
        )
        request = anthropic_to_openai(
            AnthropicRequest(
                model="test-mllm",
                max_tokens=16,
                messages=[
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "image", "source": source},
                            {
                                "type": "tool_use",
                                "id": "call_1",
                                "name": "zoom",
                                "input": {"scale": 2},
                            },
                        ],
                    }
                ],
            )
        )
        messages = [
            message.model_dump(exclude_none=True) for message in request.messages
        ]
        captured = {}

        def template(_messages, _tools, **kwargs):
            captured["num_images"] = kwargs["num_images"]
            return "fixture prompt"

        async def generate(**kwargs):
            captured["images"] = kwargs["images"]
            return GenerationOutput(text="ok", finished=True)

        async def stream_generate(**kwargs):
            yield await generate(**kwargs)

        monkeypatch.setattr(engine, "_apply_chat_template", template)
        monkeypatch.setattr(engine, "generate", generate)
        monkeypatch.setattr(engine, "stream_generate", stream_generate)
        if stream:
            outputs = [output async for output in engine.stream_chat(messages)]
        else:
            outputs = [await engine.chat(messages)]

        assert outputs[0].text == "ok"
        assert captured == {"num_images": 1, "images": [expected_image]}


class TestBatchedEngineVideo:
    @pytest.mark.anyio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("video_type", ["video_url", "video"])
    async def test_video_frames_match_prompt_placeholders(
        self, monkeypatch, stream, video_type
    ):
        import numpy as np

        from vllm_mlx.engine.base import GenerationOutput
        from vllm_mlx.engine.batched import BatchedEngine
        from vllm_mlx.models import mllm

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=True):
            engine = BatchedEngine("test-mllm")
        engine._loaded = True
        engine._processor = MagicMock()
        engine._processor.apply_chat_template.side_effect = (
            lambda messages, **_: " ".join(
                part["type"] for part in messages[0]["content"]
            )
        )
        video_url = "data:video/mp4;base64,YWJj"
        video = {"url": video_url} if video_type == "video_url" else video_url
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these"},
                    {"type": video_type, video_type: video},
                    {"type": "image_url", "image_url": {"url": "still"}},
                ],
            }
        ]
        paths = []

        def sample_video(path):
            paths.append(Path(path))
            assert paths[0].read_bytes() == b"abc"
            return [np.full((8, 8, 3), v, dtype=np.uint8) for v in (0, 255)]

        monkeypatch.setattr(mllm, "extract_video_frames_smart", sample_video)
        captured = {}

        async def generate(**kwargs):
            captured.update(kwargs)
            return GenerationOutput(text="ok", finished=True)

        async def stream_generate(**kwargs):
            yield await generate(**kwargs)

        monkeypatch.setattr(engine, "generate", generate)
        monkeypatch.setattr(engine, "stream_generate", stream_generate)
        if stream:
            async for _ in engine.stream_chat(messages):
                pass
        else:
            await engine.chat(messages)

        assert captured["prompt"] == "text image image image"
        assert captured["videos"] is None
        first, second, still = captured["images"]
        assert first != second
        assert still == "still"
        assert messages[0]["content"][1]["type"] == video_type
        assert len(paths) == 1 and not paths[0].exists()

    @pytest.mark.anyio
    async def test_video_decodes_are_bounded_and_keep_frame_order(self, monkeypatch):
        import asyncio
        import base64
        import threading
        from io import BytesIO
        from types import SimpleNamespace

        import numpy as np
        from PIL import Image

        from vllm_mlx.engine.batched import BatchedEngine
        from vllm_mlx.models import mllm

        engine = BatchedEngine(
            "test-mllm",
            force_mllm=True,
            scheduler_config=SimpleNamespace(max_num_seqs=1),
        )
        values = [0, 64, 128, 192]
        active = peak = 0
        lock = threading.Lock()
        release = threading.Event()

        def sample_video(path):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == len(values):
                    release.set()
            try:
                # Hold the first sample briefly so a missing limit exposes overlap.
                release.wait(timeout=0.25)
                release.set()
                value = Path(path).read_bytes()[0]
                return [np.full((8, 8, 3), v, np.uint8) for v in (value, 255 - value)]
            finally:
                with lock:
                    active -= 1

        monkeypatch.setattr(mllm, "extract_video_frames_smart", sample_video)

        async def decode(value):
            data = base64.b64encode(bytes([value])).decode()
            part = {"type": "video", "video": f"data:video/mp4;base64,{data}"}
            _, images, _, _ = await engine._extract_chat_media(
                [{"role": "user", "content": [part]}]
            )
            pixels = []
            for image in images:
                data = base64.b64decode(image.split(",", 1)[1])
                with Image.open(BytesIO(data)) as frame:
                    pixels.append(frame.getpixel((0, 0))[0])
            return pixels

        frames = await asyncio.gather(*(decode(v) for v in values))
        assert peak == 1
        assert frames == [[v, 255 - v] for v in values]

    def test_failed_video_sampling_cleans_up_temp_file(self, monkeypatch):
        from vllm_mlx.models import mllm

        paths = []

        def fail(path):
            paths.append(Path(path))
            raise ValueError("invalid video")

        monkeypatch.setattr(mllm, "extract_video_frames_smart", fail)
        part = {"type": "video", "video": "data:video/mp4;base64,YWJj"}
        with pytest.raises(ValueError, match="invalid video"):
            mllm.expand_video_parts([{"role": "user", "content": [part]}])
        assert len(paths) == 1 and not paths[0].exists()


class TestBatchedEngineMetalCacheLimit:
    def test_prefers_explicit_mlx_buffer_cache_limit(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", str(2 * 1024**3))

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 2 * 1024**3
        assert source == "MLX_BUFFER_CACHE_LIMIT"

    def test_scales_cache_limit_to_device_when_env_unset(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.delenv("MLX_BUFFER_CACHE_LIMIT", raising=False)

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 8 * 1024**3
        assert source == "device-scaled"

    def test_ignores_invalid_mlx_buffer_cache_limit(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", "invalid")

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 8 * 1024**3
        assert source == "device-scaled"

    def test_accepts_gigabyte_suffix(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", "8GB")

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 8 * 1024**3
        assert source == "MLX_BUFFER_CACHE_LIMIT"

    def test_accepts_megabyte_suffix(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", "8192MB")

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 8 * 1024**3
        assert source == "MLX_BUFFER_CACHE_LIMIT"

    def test_accepts_suffix_case_insensitive_and_whitespace(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", " 1.5 GB ")

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == int(1.5 * 1024**3)
        assert source == "MLX_BUFFER_CACHE_LIMIT"

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("256B", 256),
            ("1024kb", 1024 * 1024),
            ("512mb", 512 * 1024**2),
            ("2gb", 2 * 1024**3),
            ("1TB", 1024**4),
        ],
    )
    def test_accepts_all_supported_suffixes(self, monkeypatch, raw, expected):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", raw)

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == expected
        assert source == "MLX_BUFFER_CACHE_LIMIT"

    def test_rejects_unknown_suffix_with_fallback(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", "8XB")

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 8 * 1024**3
        assert source == "device-scaled"

    @pytest.mark.parametrize("raw", ["0", "0GB", "-1GB", "", "  "])
    def test_rejects_non_positive_and_empty_with_fallback(self, monkeypatch, raw):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", raw)

        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )

        assert limit == 8 * 1024**3
        assert source == "device-scaled"

    def test_huge_digit_string_suffix_overflow_falls_back(self, monkeypatch):
        from vllm_mlx.engine.batched import _resolve_metal_buffer_cache_limit

        huge = "9" * 400
        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", huge)
        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )
        assert limit == int(huge)
        assert source == "MLX_BUFFER_CACHE_LIMIT"

        monkeypatch.setenv("MLX_BUFFER_CACHE_LIMIT", huge + "GB")
        limit, source = _resolve_metal_buffer_cache_limit(
            max_recommended=16 * 1024**3,
            gpu_memory_utilization=0.5,
        )
        assert limit == 8 * 1024**3
        assert source == "device-scaled"

    def test_batched_engine_does_not_hardcode_32gb_cache_limit(self):
        source = Path(__file__).parents[1] / "vllm_mlx" / "engine" / "batched.py"
        content = source.read_text()

        assert "MLX_BUFFER_CACHE_LIMIT" in content
        assert "mx.set_cache_limit(32 * 1024 * 1024 * 1024)" not in content


class TestBatchedEngineAbortRequest:
    @pytest.mark.anyio
    async def test_abort_request_routes_to_mllm_scheduler(self):
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=True):
            engine = BatchedEngine("test-mllm")

        engine._mllm_scheduler = MagicMock()
        engine._mllm_scheduler.abort_request.return_value = True

        assert await engine.abort_request("req-1") is True
        engine._mllm_scheduler.abort_request.assert_called_once_with("req-1")

    @pytest.mark.anyio
    async def test_abort_request_routes_to_text_engine(self):
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=False):
            engine = BatchedEngine("test-model")

        engine._loaded = True
        engine._is_mllm = False
        engine._engine = MagicMock()
        engine._engine.abort_request.return_value = True

        assert await engine.abort_request("req-1") is True
        engine._engine.abort_request.assert_called_once_with("req-1")

    @pytest.mark.anyio
    async def test_abort_request_routes_to_async_text_engine(self):
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=False):
            engine = BatchedEngine("test-model")

        engine._loaded = True
        engine._is_mllm = False
        engine._engine = MagicMock()
        engine._engine.abort_request = AsyncMock(return_value=True)

        assert await engine.abort_request("req-1") is True
        engine._engine.abort_request.assert_awaited_once_with("req-1")

    @pytest.mark.anyio
    async def test_abort_request_returns_false_without_supported_engine(self):
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=False):
            engine = BatchedEngine("test-model")

        engine._loaded = True
        engine._is_mllm = False
        engine._engine = None

        assert await engine.abort_request("req-1") is False


class TestToolCallReplayNormalization:
    """Tests for OpenAI tool-call replay normalization before chat templating."""

    def test_parses_function_arguments_string_to_mapping(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Tokyo"}',
                        },
                    }
                ],
            }
        ]

        normalized = _normalize_tool_call_arguments_for_template(messages)

        assert normalized[0]["tool_calls"][0]["function"]["arguments"] == {
            "city": "Tokyo"
        }
        assert messages[0]["tool_calls"][0]["function"]["arguments"] == (
            '{"city": "Tokyo"}'
        )

    def test_wraps_non_mapping_arguments_for_template_items(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "echo",
                            "arguments": '["not", "object"]',
                        }
                    }
                ],
            }
        ]

        normalized = _normalize_tool_call_arguments_for_template(messages)

        assert normalized[0]["tool_calls"][0]["function"]["arguments"] == {
            "value": ["not", "object"]
        }

    def test_closes_dangling_think_before_raw_tool_call(self):
        messages = [
            {
                "role": "assistant",
                "content": (
                    "<think>Need the weather tool.\n"
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>\nParis\n</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
            }
        ]

        normalized = _normalize_tool_call_arguments_for_template(messages)
        content = normalized[0]["content"]

        assert "Need the weather tool.\n</think><tool_call>" in content
        assert "<tool_call>" not in content.split("</think>", 1)[0]
        assert messages[0]["content"].startswith("<think>Need")

    def test_normalizes_pydantic_style_messages_without_stringifying(self):
        class MessageLike:
            def model_dump(self, exclude_none=False):
                assert exclude_none is True
                return {
                    "role": "assistant",
                    "content": "plain response",
                    "unused": None,
                }

        normalized = _normalize_tool_call_arguments_for_template([MessageLike()])

        assert normalized == [{"role": "assistant", "content": "plain response"}]


class TestBatchedEngineStop:
    """stop() must actually release MLX's Metal buffer cache, not just drop
    Python references — otherwise idle-unload frees objects but not memory.
    """

    def _make_engine(self):
        from vllm_mlx.engine.batched import BatchedEngine

        with patch("vllm_mlx.engine.batched.is_mllm_model", return_value=False):
            engine = BatchedEngine("test-model")
        engine._loaded = True
        return engine

    @pytest.mark.anyio
    async def test_stop_calls_mx_clear_cache(self, monkeypatch):
        from vllm_mlx.engine import batched as batched_mod

        calls = {"count": 0}
        monkeypatch.setattr(
            batched_mod.mx,
            "clear_cache",
            lambda: calls.__setitem__("count", calls["count"] + 1),
        )

        engine = self._make_engine()

        await engine.stop()

        assert calls["count"] == 1
        assert engine._model is None
        assert engine._loaded is False
