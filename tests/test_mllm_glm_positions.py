# SPDX-License-Identifier: Apache-2.0
"""GLM-4.6V and GLM-OCR answers must not depend on earlier or parallel requests.

These models keep the positions of the last prompt on the language model. The
tests run the real mlx-vlm classes with tiny random weights (nothing is
downloaded) and compare with a plain forward pass over the whole sequence, with
no cache, no batching and the saved positions cleared.
"""

import importlib
import inspect
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx.utils import tree_map  # noqa: E402

from vllm_mlx.mllm_batch_generator import (  # noqa: E402
    MLLMBatchGenerator,
    MLLMBatchRequest,
    install_chunked_prefill_mllm,
)

pytestmark = pytest.mark.usefixtures("mlx_full_precision")

IMAGE, VIDEO, VISION_START, VISION_END = 60, 61, 62, 63
MROPE_SECTION = {"glm4v_moe": [1, 1, 2], "glm4v": [2, 1, 1], "glm_ocr": [4, 2, 2]}
TOKENS = 6


def _config(cls, values):
    """Build a config from the values that this mlx-vlm release knows."""
    known = inspect.signature(cls).parameters
    return cls(**{k: v for k, v in values.items() if k in known})


def _tiny_model(name):
    config = importlib.import_module(f"mlx_vlm.models.{name}.config")
    rope = {
        "type": "default",
        "rope_type": "default",
        "mrope_section": MROPE_SECTION[name],
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0 if name == "glm_ocr" else 0.5,
    }
    text = _config(
        config.TextConfig,
        dict(
            model_type=f"{name}_text",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=64,
            max_position_embeddings=2048,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-5,
            attention_bias=False,
            rope_theta=10000.0,
            rope_scaling=rope,
            rope_parameters=rope,
            partial_rotary_factor=0.5,
            # GLM-4.6V mixture of experts
            moe_intermediate_size=32,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            n_shared_experts=1,
            n_routed_experts=2,
            routed_scaling_factor=1.0,
            num_experts_per_tok=1,
            first_k_dense_replace=1,
            use_qk_norm=True,
        ),
    )
    vision = _config(
        config.VisionConfig,
        dict(
            model_type="glm_ocr_vision" if name == "glm_ocr" else name,
            depth=1,
            hidden_size=32,
            intermediate_size=32,
            num_heads=2,
            patch_size=4,
            image_size=32,
            out_hidden_size=64,
        ),
    )
    model_config = _config(
        config.ModelConfig,
        dict(
            text_config=text,
            vision_config=vision,
            model_type=name,
            vocab_size=64,
            hidden_size=64,
            image_token_id=IMAGE,
            video_token_id=VIDEO,
            vision_start_token_id=VISION_START,
            vision_end_token_id=VISION_END,
            image_start_token_id=VISION_START,
            image_end_token_id=VISION_END,
            eos_token_id=[0],
        ),
    )
    mx.random.seed(0)
    model = importlib.import_module(f"mlx_vlm.models.{name}").Model(model_config)
    model.update(
        tree_map(
            lambda p: mx.random.normal(p.shape) * 0.15 if p.ndim > 1 else p,
            model.parameters(),
        )
    )
    mx.eval(model.parameters())
    return model


def _tokens(seed, length):
    return [(seed * 7 + i * 13 + i * i * seed) % 57 for i in range(length)]


def _text(seed, length):
    return {"tokens": _tokens(seed, length)}


def _image(height=16, width=16):
    mx.random.seed(1)
    merged = height * width // 4
    return {
        "tokens": [
            *_tokens(4, 5),
            VISION_START,
            *[IMAGE] * merged,
            VISION_END,
            *_tokens(5, 9),
        ],
        "pixel_values": mx.random.normal((height * width, 3 * 2 * 4 * 4)),
        "image_grid_thw": mx.array([[1, height, width]]),
    }


def _clear_saved_positions(model):
    model.language_model._rope_deltas = None
    model.language_model._position_ids = None


def _plain_forward(model, prompt):
    """Greedy logprobs from whole-sequence passes, one row per new token."""
    tokens, rows = list(prompt["tokens"]), []
    media = {k: v for k, v in prompt.items() if k != "tokens"}
    for _ in range(TOKENS):
        _clear_saved_positions(model)
        if media:
            output = model(mx.array([tokens]), **media)
        else:
            output = model.language_model(mx.array([tokens]))
        logits = output.logits[0, -1]
        rows.append(logits - mx.logsumexp(logits))
        tokens.append(int(mx.argmax(logits).item()))
    _clear_saved_positions(model)
    return mx.stack(rows)


class _PreparedInputGenerator(MLLMBatchGenerator):
    """Takes requests whose tokens and pixels are already prepared."""

    def _preprocess_request(self, request):
        request.is_text_only = not request.images


@pytest.fixture
def make_generator(monkeypatch):
    language = pytest.importorskip("mlx_vlm.models.glm4v_moe.language")
    # Undo the process-wide GLM-4.6V patch after the test.
    monkeypatch.setattr(language.GLM4VModel, "__call__", language.GLM4VModel.__call__)
    monkeypatch.setattr(language.GLM4VModel, "_batch_patched", False, raising=False)
    generators = []

    def make(model, budget=0):
        generator = _PreparedInputGenerator(
            model, SimpleNamespace(tokenizer=SimpleNamespace(chat_template=None))
        )
        if budget:
            install_chunked_prefill_mllm(generator, budget=budget)
        generators.append(generator)
        return generator

    yield make
    for generator in generators:
        generator.close()


def _generate(generator, *prompts):
    requests = [
        MLLMBatchRequest(
            uid=-1,
            request_id=f"req-{i}",
            prompt="",
            max_tokens=TOKENS,
            temperature=0.0,
            input_ids=mx.array([prompt["tokens"]]),
            images=["prepared"] if "pixel_values" in prompt else None,
            pixel_values=prompt.get("pixel_values"),
            image_grid_thw=prompt.get("image_grid_thw"),
        )
        for i, prompt in enumerate(prompts)
    ]
    generator.insert(requests)
    rows = {request.request_id: [] for request in requests}
    for _ in range(100):
        for response in generator.next():
            assert response.finish_reason != "error"
            rows[response.request_id].append(response.logprobs.reshape(-1))
        if all(len(r) >= TOKENS for r in rows.values()):
            return [mx.stack(rows[request.request_id]) for request in requests]
    raise AssertionError("generation did not finish")


def _assert_same(result, expected):
    assert mx.allclose(result, expected, atol=1e-3).item()


@pytest.mark.parametrize("budget", [0, 16], ids=["blocking", "chunked"])
@pytest.mark.parametrize("name", list(MROPE_SECTION))
def test_first_text_request_after_load_is_correct(make_generator, name, budget):
    model = _tiny_model(name)
    prompt = _text(2, 33)
    expected = _plain_forward(model, prompt)
    generator = make_generator(model, budget)

    _assert_same(_generate(generator, prompt)[0], expected)
    _assert_same(_generate(generator, prompt)[0], expected)


@pytest.mark.parametrize("name", list(MROPE_SECTION))
def test_text_request_after_a_longer_image_request_is_correct(make_generator, name):
    model = _tiny_model(name)
    image, text = _image(), _text(1, 20)
    expected_image = _plain_forward(model, image)
    expected_text = _plain_forward(model, text)
    generator = make_generator(model)

    _assert_same(_generate(generator, image)[0], expected_image)
    _assert_same(_generate(generator, text)[0], expected_text)


def test_glm4v_moe_shorter_prompt_in_a_batch_ignores_its_padding(make_generator):
    model = _tiny_model("glm4v_moe")
    prompts = [_text(1, 20), _text(2, 33)]
    expected = [_plain_forward(model, prompt) for prompt in prompts]
    generator = make_generator(model)
    _generate(generator, prompts[0])  # not the first request after load

    for result, plain in zip(_generate(generator, *prompts), expected):
        _assert_same(result, plain)
