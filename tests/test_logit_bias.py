# SPDX-License-Identifier: Apache-2.0
"""logit_bias token ids must exist in the model's vocabulary."""

import mlx.core as mx
import pytest
from fastapi.testclient import TestClient
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

import vllm_mlx.server as srv
from vllm_mlx.engine.base import GenerationOutput

# The ids have a gap, as in models whose added tokens start at a round number.
_VOCAB = {"a": 0, "b": 1, "c": 2, "added": 7}


class _RecordingEngine:
    model_name = "test-model"
    is_mllm = False
    preserve_native_tool_format = False

    def __init__(self):
        self.calls = []
        self.tokenizer = TokenizerWrapper(
            PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel(_VOCAB, unk_token="a"))
            )
        )

    async def chat(self, messages=None, **kwargs):
        self.calls.append(kwargs)
        return GenerationOutput(
            text="ok",
            new_text="ok",
            finished=True,
            finish_reason="stop",
            prompt_tokens=1,
            completion_tokens=1,
        )

    async def stream_chat(self, messages=None, **kwargs):
        yield await self.chat(**kwargs)


@pytest.fixture
def engine(monkeypatch):
    engine = _RecordingEngine()
    monkeypatch.setattr(srv, "_engine", engine)
    monkeypatch.setattr(srv, "_model_name", "test-model")
    monkeypatch.setattr(srv, "_reasoning_parser", None)
    monkeypatch.setattr(srv, "_enable_auto_tool_choice", False)
    monkeypatch.setattr(srv, "_tool_call_parser", None)
    monkeypatch.setattr(srv, "_tool_parser_instance", None)
    return engine


def _post(logit_bias, stream):
    return TestClient(srv.app).post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "logit_bias": logit_bias,
            "stream": stream,
        },
    )


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("token_id", ["-1", "3", "8", "999999999", str(2**70)])
def test_unknown_token_id_returns_400(engine, token_id, stream):
    response = _post({"1": 1.0, token_id: 5.0}, stream)

    assert response.status_code == 400, response.text
    assert response.json()["detail"].endswith(f"not in the vocabulary: {token_id}")
    assert engine.calls == []


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("bias", ["NaN", "Infinity", "-Infinity", '"-inf"', "1e999"])
def test_non_finite_bias_returns_400(engine, bias, stream):
    """json.dumps writes these literals, and the server's JSON parser takes them."""
    response = TestClient(srv.app, raise_server_exceptions=False).post(
        "/v1/chat/completions",
        content=(
            '{"model": "test-model", "messages": [{"role": "user", "content": "hi"}],'
            f' "stream": {str(stream).lower()}, "logit_bias": {{"1": {bias}}}}}'
        ),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "logit_bias value must be a finite number: 1"
    assert engine.calls == []


@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
def test_known_token_ids_bias_the_logits(engine, stream):
    response = _post({"0": -100.0, "7": 2.5}, stream)

    assert response.status_code == 200, response.text
    (processor,) = engine.calls[0]["logits_processors"]
    logits = processor(mx.array([1]), mx.zeros((1, 8)))
    assert logits.tolist() == [[-100.0, 0, 0, 0, 0, 0, 0, 2.5]]


def test_token_id_past_the_logits_is_ignored():
    """A tokenizer can have more tokens than the model has logits."""
    process = srv._make_logit_bias_processor({1: 2.0, 8: 5.0, 999_999_999: 5.0})

    for _ in range(2):
        assert process(mx.array([1]), mx.zeros((1, 4))).tolist() == [[0, 2.0, 0, 0]]


def test_no_token_id_inside_the_logits_leaves_them_unchanged():
    process = srv._make_logit_bias_processor({8: 5.0})

    assert process(mx.array([1]), mx.zeros((1, 4))).tolist() == [[0, 0, 0, 0]]
