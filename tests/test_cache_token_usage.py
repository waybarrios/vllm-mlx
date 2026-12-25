# SPDX-License-Identifier: Apache-2.0
"""Tests for surfacing prefix-cache reuse in the OpenAI-compatible usage.

The prefix cache already computes how many prompt tokens are served from the
KV/prefix cache; these tests lock in that the value is threaded all the way to
the client under ``usage.prompt_tokens_details.cached_tokens`` for both the
non-streaming and (the historically broken) streaming chat completion paths.
"""

import json
import platform
import sys

import pytest

from vllm_mlx.api.models import PromptTokensDetails, Usage
from vllm_mlx.engine.base import GenerationOutput
from vllm_mlx.output_collector import RequestOutputCollector
from vllm_mlx.request import Request, RequestOutput, SamplingParams


class TestCachedTokensDataModel:
    """Field plumbing through the data model layer."""

    def test_usage_prompt_tokens_details_defaults_none(self):
        assert Usage().prompt_tokens_details is None

    def test_usage_serializes_cached_tokens(self):
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=7),
        )
        assert usage.model_dump()["prompt_tokens_details"] == {"cached_tokens": 7}

    def test_request_output_carries_cached_tokens(self):
        out = RequestOutput(
            request_id="r", prompt_tokens=10, completion_tokens=2, cached_tokens=7
        )
        assert out.cached_tokens == 7
        assert out.usage["prompt_tokens_details"] == {"cached_tokens": 7}

    def test_generation_output_cached_tokens_default(self):
        assert GenerationOutput(text="x").cached_tokens is None

    def test_request_tracks_cached_tokens(self):
        req = Request(
            request_id="r",
            prompt="hi",
            sampling_params=SamplingParams(),
            cached_tokens=12,
        )
        assert req.cached_tokens == 12


class TestOutputCollectorMerge:
    """Aggregated streaming output must not drop the cache-reuse count."""

    def test_merge_keeps_request_owned_cached_tokens(self):
        # Every normal output carries the request-owned value, so the latest
        # output remains authoritative when the collector aggregates chunks.
        collector = RequestOutputCollector(aggregate=True)
        collector.put(
            RequestOutput(
                request_id="r", new_text="a", completion_tokens=1, cached_tokens=9
            )
        )
        collector.put(
            RequestOutput(
                request_id="r",
                new_text="b",
                completion_tokens=2,
                cached_tokens=9,
                finished=True,
            )
        )
        merged = collector.get_nowait()
        assert merged is not None
        assert merged.finished is True
        assert merged.cached_tokens == 9


@pytest.fixture
def isolated_cache(monkeypatch):
    monkeypatch.setenv("VLLM_MLX_ISOLATED_CACHE", "1")


@pytest.mark.usefixtures("isolated_cache")
class TestGetUsage:
    """The shared streaming usage builder surfaces cache reuse."""

    def test_get_usage_surfaces_cached_tokens(self):
        from vllm_mlx.server import get_usage

        usage = get_usage(
            GenerationOutput(
                text="x", prompt_tokens=10, completion_tokens=2, cached_tokens=7
            )
        )
        assert usage.prompt_tokens == 10
        assert usage.prompt_tokens_details is not None
        assert usage.prompt_tokens_details.cached_tokens == 7

    def test_get_usage_zero_cache(self):
        from vllm_mlx.server import get_usage

        usage = get_usage(
            GenerationOutput(
                text="x", prompt_tokens=10, completion_tokens=2, cached_tokens=0
            )
        )
        assert usage.prompt_tokens_details.cached_tokens == 0

    @pytest.mark.parametrize("value", [None, "15", True, -1])
    def test_get_usage_omits_unavailable_cache_accounting(self, value):
        from vllm_mlx.server import get_usage

        usage = get_usage(
            GenerationOutput(
                text="x", prompt_tokens=10, completion_tokens=2, cached_tokens=value
            )
        )
        assert "prompt_tokens_details" not in usage.model_dump()


@pytest.mark.usefixtures("isolated_cache")
class TestChatCompletionCachedTokens:
    """End-to-end: cached_tokens reaches the client on both paths."""

    @pytest.mark.anyio
    async def test_non_streaming_chat_surfaces_cached_tokens(self, monkeypatch):
        from vllm_mlx.server import (
            ChatCompletionRequest,
            Message,
            create_chat_completion,
        )
        import vllm_mlx.server as server

        class FakeEngine:
            model_name = "fake-engine"
            is_mllm = False
            preserve_native_tool_format = False

            async def chat(self, messages, **kwargs):
                return GenerationOutput(
                    text="ok",
                    prompt_tokens=20,
                    completion_tokens=4,
                    cached_tokens=15,
                    finish_reason="stop",
                )

        fake_engine = FakeEngine()

        async def fake_acquire(raw_request, **kwargs):
            return fake_engine

        async def fake_release(**kwargs):
            return None

        monkeypatch.setattr(server, "_validate_model_name", lambda _m: None)
        monkeypatch.setattr(server, "_acquire_default_engine_for_request", fake_acquire)
        monkeypatch.setattr(server, "_release_default_engine", fake_release)
        monkeypatch.setattr(server, "_model_name", "served-model")
        monkeypatch.setattr(server, "_default_max_tokens", 128)
        monkeypatch.setattr(server, "_default_timeout", 30.0)
        monkeypatch.setattr(server, "_enable_auto_tool_choice", False)
        monkeypatch.setattr(server, "_tool_call_parser", None)
        monkeypatch.setattr(server, "_tool_parser_instance", None)

        request = ChatCompletionRequest(
            model="served-model",
            messages=[Message(role="user", content="Hello")],
            max_tokens=16,
        )

        response = await create_chat_completion(request, raw_request=None)

        assert response.usage.prompt_tokens == 20
        assert response.usage.prompt_tokens_details is not None
        assert response.usage.prompt_tokens_details.cached_tokens == 15

    @pytest.mark.anyio
    async def test_streaming_chat_surfaces_cached_tokens(self, monkeypatch):
        """The finished streaming chunk must report cache reuse.

        This is the path that previously lost the value: the streamed chunks
        are consumed one at a time, so the finished chunk itself has to carry
        the preserved peak rather than relying on aggregation.
        """
        from vllm_mlx.server import (
            ChatCompletionRequest,
            Message,
            stream_chat_completion,
        )
        import vllm_mlx.server as server

        class FakeEngine:
            model_name = "fake-engine"

            async def stream_chat(self, messages, **kwargs):
                # Intermediate chunks stream text; the finished chunk carries the
                # preserved prefix-cache reuse count.
                yield GenerationOutput(
                    text="Hel", new_text="Hel", finished=False, cached_tokens=15
                )
                yield GenerationOutput(
                    text="Hello",
                    new_text="lo",
                    finished=True,
                    finish_reason="stop",
                    prompt_tokens=20,
                    completion_tokens=2,
                    cached_tokens=15,
                )

        monkeypatch.setattr(server, "_model_name", "served-model")
        monkeypatch.setattr(server, "_reasoning_parser", None)
        monkeypatch.setattr(server, "_enable_auto_tool_choice", False)
        monkeypatch.setattr(server, "_tool_call_parser", None)
        monkeypatch.setattr(server, "_tool_parser_instance", None)

        request = ChatCompletionRequest(
            model="served-model",
            messages=[Message(role="user", content="hi")],
            stream=True,
        )

        chunks = [
            chunk
            async for chunk in stream_chat_completion(
                FakeEngine(), request.messages, request
            )
        ]
        payloads = [
            json.loads(chunk.removeprefix("data: ").strip())
            for chunk in chunks
            if chunk != "data: [DONE]\n\n"
        ]

        usages = [p["usage"] for p in payloads if p.get("usage")]
        assert usages, "expected at least one chunk carrying usage"
        # Every usage-bearing chunk reports the cache reuse.
        for usage in usages:
            assert usage["prompt_tokens_details"] == {"cached_tokens": 15}


@pytest.mark.usefixtures("isolated_cache")
class TestAnthropicCachedTokens:
    """/v1/messages reports the same disjoint input counts in both modes."""

    @pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
    @pytest.mark.parametrize(
        "cached_tokens, expected",
        [
            (15, {"input_tokens": 5, "cache_read_input_tokens": 15}),
            (0, {"input_tokens": 20}),
            (None, {"input_tokens": 20}),
        ],
        ids=["hit", "miss", "unavailable"],
    )
    def test_messages_usage_excludes_cache_reads_from_input(
        self, monkeypatch, stream, cached_tokens, expected
    ):
        from fastapi.testclient import TestClient

        import vllm_mlx.server as server

        class FakeEngine:
            model_name = "fake-engine"
            is_mllm = False
            preserve_native_tool_format = False

            async def chat(self, messages, **kwargs):
                return GenerationOutput(
                    text="Hello",
                    prompt_tokens=20,
                    completion_tokens=2,
                    cached_tokens=cached_tokens,
                    finish_reason="stop",
                )

            async def stream_chat(self, messages, **kwargs):
                yield GenerationOutput(
                    text="Hel",
                    new_text="Hel",
                    prompt_tokens=20,
                    completion_tokens=1,
                    cached_tokens=cached_tokens,
                    finished=False,
                    finish_reason=None,
                )
                yield GenerationOutput(
                    text="Hello",
                    new_text="lo",
                    prompt_tokens=20,
                    completion_tokens=2,
                    cached_tokens=cached_tokens,
                    finished=True,
                    finish_reason="stop",
                )

        monkeypatch.setattr(server, "_engine", FakeEngine())
        monkeypatch.setattr(server, "_model_name", "served-model")
        monkeypatch.setattr(server, "_model_manager", None)
        monkeypatch.setattr(server, "_residency_manager", None)
        monkeypatch.setattr(server, "_default_timeout", 30.0)
        monkeypatch.setattr(server, "_default_max_tokens", 128)
        monkeypatch.setattr(server, "_api_key", None)
        monkeypatch.setattr(server, "_reasoning_parser", None)
        monkeypatch.setattr(server, "_enable_auto_tool_choice", False)
        monkeypatch.setattr(server, "_tool_call_parser", None)
        monkeypatch.setattr(server, "_tool_parser_instance", None)
        monkeypatch.setattr(
            server,
            "_rate_limiter",
            server.RateLimiter(requests_per_minute=60, enabled=False),
        )

        response = TestClient(server.app).post(
            "/v1/messages",
            json={
                "model": "served-model",
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert response.status_code == 200
        if stream:
            (usage,) = [
                event["usage"]
                for line in response.text.splitlines()
                if line.startswith("data: ")
                for event in [json.loads(line.removeprefix("data: "))]
                if event["type"] == "message_delta"
            ]
        else:
            usage = response.json()["usage"]
        assert usage == {**expected, "output_tokens": 2}


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires MLX (vllm_mlx.mllm_scheduler imports mlx.core)",
)
class TestAbortAndReuseRequestId:
    """Aborting a request must not leak cache accounting into a reused ID.

    The MLLM scheduler pools requests by ``request_id`` in several dicts
    (``requests``, ``running``, ``request_id_to_uid``/``uid_to_request_id``).
    A client is free to reuse a request ID once the previous request has
    finished/aborted; the request-lifetime contract is that ``add_request``
    always creates a brand-new ``MLLMRequest``, so ``cached_tokens`` and its
    cache count must start fresh at 0 rather than inheriting whatever the
    aborted request last reported.
    """

    def _make_scheduler(self):
        from vllm_mlx.mllm_scheduler import MLLMScheduler

        class FakeTokenizer:
            eos_token_id = None

            def encode(self, text):
                return [1, 2, 3]

        class FakeProcessor:
            tokenizer = FakeTokenizer()

        class FakeModel:
            config = None

        return MLLMScheduler(model=FakeModel(), processor=FakeProcessor())

    def test_abort_mid_flight_then_reuse_request_id_gives_fresh_peak(self):
        from vllm_mlx.request import RequestStatus

        scheduler = self._make_scheduler()
        request_id = "dup-request-id"

        scheduler.add_request(prompt="hello", request_id=request_id, max_tokens=8)
        first = scheduler.requests[request_id]

        # Simulate the request having progressed far enough to record a
        # prefix-cache hit before the client disconnects mid-flight.
        first.status = RequestStatus.RUNNING
        first.cached_tokens = 42
        scheduler.waiting.remove(first)
        scheduler.running[request_id] = first
        scheduler.request_id_to_uid[request_id] = 7
        scheduler.uid_to_request_id[7] = request_id

        assert scheduler.abort_request(request_id) is True

        # Abort must fully clear the ID from every bookkeeping structure --
        # a stale entry in any of these would let the old request's state
        # leak into the reused ID below.
        assert request_id not in scheduler.requests
        assert request_id not in scheduler.running
        assert request_id not in scheduler.request_id_to_uid
        assert 7 not in scheduler.uid_to_request_id

        # Client reuses the same request ID for an unrelated new request.
        scheduler.add_request(prompt="hello again", request_id=request_id, max_tokens=8)
        second = scheduler.requests[request_id]

        assert second is not first
        assert second.status == RequestStatus.WAITING
        assert second.cached_tokens == 0


@pytest.mark.parametrize(
    "value,expected",
    [(0, 0), (15, 15), (None, None), (-1, None), ("15", None), (True, None)],
)
def test_cache_usage_disclosure_requires_isolation(monkeypatch, value, expected):
    from vllm_mlx.api.models import public_cached_tokens

    monkeypatch.delenv("VLLM_MLX_ISOLATED_CACHE", raising=False)
    assert public_cached_tokens(value) is None
    monkeypatch.setenv("VLLM_MLX_ISOLATED_CACHE", "1")
    assert public_cached_tokens(value) == expected


class TestGetUsageEndpoints:
    """Run with the other GetUsage tests that require the full server stack."""

    @pytest.mark.parametrize(
        "endpoint", ["chat/completions", "completions", "responses", "messages"]
    )
    @pytest.mark.parametrize("stream", [False, True])
    def test_shared_cache_omits_exact_usage(self, monkeypatch, endpoint, stream):
        from fastapi.testclient import TestClient

        import vllm_mlx.server as server

        class SharedEngine:
            model_name = "served-model"
            is_mllm = False
            preserve_native_tool_format = False

            def __init__(self):
                self.prefixes = set()
                self.reads = []

            async def chat(self, messages=None, prompt=None, **kwargs):
                prefix = prompt or messages[-1]["content"]
                cached = 15 if prefix in self.prefixes else 0
                self.prefixes.add(prefix)
                self.reads.append(cached)
                return GenerationOutput(
                    text="ok",
                    new_text="ok",
                    finished=True,
                    finish_reason="stop",
                    prompt_tokens=20,
                    completion_tokens=2,
                    cached_tokens=cached,
                )

            async def stream_chat(self, *args, **kwargs):
                yield await self.chat(*args, **kwargs)

            generate = chat
            stream_generate = stream_chat

        engine = SharedEngine()
        monkeypatch.delenv("VLLM_MLX_ISOLATED_CACHE", raising=False)
        monkeypatch.setattr(server, "_engine", engine)
        monkeypatch.setattr(server, "_model_name", engine.model_name)
        monkeypatch.setattr(server, "_model_manager", None)
        monkeypatch.setattr(server, "_residency_manager", None)
        monkeypatch.setattr(server, "_api_key", None)
        monkeypatch.setattr(server, "_reasoning_parser", None)
        monkeypatch.setattr(server, "_enable_auto_tool_choice", False)

        body = {"model": engine.model_name, "stream": stream}
        if endpoint == "responses":
            body.update(input="Hello", store=False)
        elif endpoint == "completions":
            body.update(prompt="Hello")
        else:
            body.update(messages=[{"role": "user", "content": "Hello"}], max_tokens=16)

        responses = [
            TestClient(server.app).post(f"/v1/{endpoint}", json=body) for _ in range(2)
        ]
        assert engine.reads == [0, 15]
        for response in responses:
            assert response.status_code == 200
            assert "cached_tokens" not in response.text
            assert "cache_read_input_tokens" not in response.text
            if stream:
                events = [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                usages = [event.get("response", event).get("usage") for event in events]
                usage = [u for u in usages if u][-1]
            else:
                usage = response.json()["usage"]
            if endpoint == "messages":
                assert usage == {"input_tokens": 20, "output_tokens": 2}
            else:
                assert usage.get("prompt_tokens", usage.get("input_tokens")) == 20
                assert usage["total_tokens"] == 22

    @pytest.mark.usefixtures("isolated_cache")
    @pytest.mark.parametrize("value", [0, 15, None, "15", True])
    def test_responses_only_serializes_measured_counts(self, value):
        from vllm_mlx.server import ResponsesRequest, _build_response_object

        response = _build_response_object(
            ResponsesRequest(model="served-model", input="Hello"),
            output_items=[],
            prompt_tokens=20,
            completion_tokens=2,
            finish_reason="stop",
            cached_tokens=value,
        )
        usage = response.model_dump()["usage"]
        if type(value) is int:
            assert usage["input_tokens_details"] == {"cached_tokens": value}
        else:
            assert "input_tokens_details" not in usage

    @pytest.mark.parametrize("isolated", [False, True])
    def test_empty_completion_batch_omits_unmeasured_cache_usage(
        self, monkeypatch, isolated
    ):
        from fastapi.testclient import TestClient

        import vllm_mlx.server as server

        if isolated:
            monkeypatch.setenv("VLLM_MLX_ISOLATED_CACHE", "1")
        else:
            monkeypatch.delenv("VLLM_MLX_ISOLATED_CACHE", raising=False)
        monkeypatch.setattr(server, "_engine", object())
        monkeypatch.setattr(server, "_model_name", "served-model")
        monkeypatch.setattr(server, "_model_manager", None)
        monkeypatch.setattr(server, "_residency_manager", None)
        monkeypatch.setattr(server, "_api_key", None)

        response = TestClient(server.app).post(
            "/v1/completions", json={"model": "served-model", "prompt": []}
        )
        assert response.status_code == 200
        assert response.json()["usage"] == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
