# SPDX-License-Identifier: Apache-2.0
"""Video requests through mlx-vlm's own video input, on a tiny random Qwen2-VL."""

import base64
import json

import pytest

cv2 = pytest.importorskip("cv2")
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

import numpy as np  # noqa: E402

from vllm_mlx.engine.simple import SimpleEngine  # noqa: E402
from vllm_mlx.models.mllm import (  # noqa: E402
    MLXMultimodalLM,
    _processor_handles_video,
)

SPECIAL = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
]
WORDS = ["[UNK]", "user", "assistant", *"abcdefghijklmnopqrst"]
VOCAB = {token: i for i, token in enumerate(SPECIAL + WORDS)}
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|> {{ m.role }} "
    "{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}"
    "{% if c.type == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
    "{% elif c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ c.text }}{% endif %}{% endfor %}{% endif %} <|im_end|> "
    "{% endfor %}<|im_start|> assistant "
    "{% if enable_thinking is false %}t {% endif %}"
    "{% if tools %}s t {% endif %}"
)
# The tokens of the prompt below around one video.
TEXT_TOKENS = 10


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A loadable Qwen2-VL checkpoint with random weights."""
    from mlx.utils import tree_flatten
    from mlx_vlm.models import qwen2_vl
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("qwen2-vl-tiny")
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="[UNK]",
        additional_special_tokens=SPECIAL,
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(path)

    config = {
        "model_type": "qwen2_vl",
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": len(VOCAB),
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        "image_token_id": VOCAB["<|image_pad|>"],
        "video_token_id": VOCAB["<|video_pad|>"],
        "vision_start_token_id": VOCAB["<|vision_start|>"],
        "eos_token_id": [VOCAB["<|im_end|>"]],
        "vision_config": {
            "model_type": "qwen2_vl",
            "depth": 1,
            "embed_dim": 32,
            "hidden_size": 32,
            "num_heads": 2,
            "patch_size": 14,
            "spatial_patch_size": 14,
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    pixels = {"min_pixels": 28 * 28, "max_pixels": 56 * 56}
    (path / "preprocessor_config.json").write_text(
        json.dumps({"patch_size": 14, "merge_size": 2, **pixels})
    )
    # Qwen2-VL can budget pixels per frame or per clip. Keep each frame at
    # one merged 2x2 patch so two frames produce exactly one video token.
    (path / "video_preprocessor_config.json").write_text(
        json.dumps({"min_pixels": 28 * 28, "max_pixels": 28 * 28})
    )

    mx.random.seed(0)
    model_config = qwen2_vl.ModelConfig.from_dict(dict(config))
    model_config.text_config = qwen2_vl.TextConfig.from_dict(config)
    model_config.vision_config = qwen2_vl.VisionConfig.from_dict(
        config["vision_config"]
    )
    model = qwen2_vl.Model(model_config)
    mx.save_safetensors(
        str(path / "model.safetensors"),
        dict(tree_flatten(model.parameters())),
        metadata={"format": "mlx"},
    )
    return path


@pytest.fixture
async def engine(checkpoint):
    engine = SimpleEngine(str(checkpoint), force_mllm=True)
    await engine.start()
    yield engine
    await engine.stop()


def _video(tmp_path, *, frames=40, value=0):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (56, 56))
    for _ in range(frames):
        writer.write(np.full((56, 56, 3), value, dtype=np.uint8))
    writer.release()
    data = base64.b64encode(path.read_bytes()).decode()
    return {
        "type": "video_url",
        "video_url": {"url": f"data:video/mp4;base64,{data}"},
    }


def _image():
    data = base64.b64encode(
        cv2.imencode(".png", np.zeros((56, 56, 3), dtype=np.uint8))[1].tobytes()
    ).decode()
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{data}"},
    }


async def _run(engine, *media, stream=False, **kwargs):
    content = [*media, {"type": "text", "text": " a b c"}]
    messages = [{"role": "user", "content": content}]
    kwargs = {"max_tokens": 4, "temperature": 0.0, **kwargs}
    if not stream:
        return await engine.chat(messages, **kwargs)
    chunks = [chunk async for chunk in engine.stream_chat(messages, **kwargs)]
    return chunks[-1]


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
async def test_video_request_generates(engine, tmp_path, stream):
    assert engine._model._video_native

    output = await _run(engine, _video(tmp_path), stream=stream)

    assert output.completion_tokens == 4
    assert output.finish_reason == "length"
    # 4 seconds at 2 fps are 8 frames, and two frames make one token here.
    assert output.prompt_tokens == TEXT_TOKENS + 4


def test_direct_chat_generates(checkpoint, tmp_path):
    """MLXMultimodalLM.chat() does not go through the streaming engine path."""
    model = MLXMultimodalLM(str(checkpoint))
    model.load()
    content = [_video(tmp_path), {"type": "text", "text": " a b c"}]

    output = model.chat(
        [{"role": "user", "content": content}], max_tokens=4, temperature=0.0
    )

    assert (output.prompt_tokens, output.completion_tokens) == (TEXT_TOKENS + 4, 4)
    assert output.text


@pytest.mark.anyio
async def test_frames_reach_the_model(engine, tmp_path):
    seen = []

    def record(_tokens, logits):
        seen.append(np.array(logits.astype(mx.float32)))
        return logits

    for value in (0, 255):
        video = _video(tmp_path, value=value)
        await _run(engine, video, max_tokens=1, logits_processors=[record])

    assert not np.allclose(seen[0], seen[-1])


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
async def test_sampling_controls_and_stop_are_applied(engine, tmp_path, stream):
    from vllm_mlx.server import _make_logit_bias_processor

    bias = _make_logit_bias_processor({VOCAB["t"]: 1000.0})
    video = _video(tmp_path)

    output = await _run(engine, video, stream=stream, logits_processors=[bias])
    assert output.text.split() == ["t"] * 4

    output = await _run(
        engine, video, stream=stream, logits_processors=[bias], stop=["t t"]
    )
    assert output.completion_tokens < 4
    assert output.finish_reason == "stop"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "options, frames",
    [({"video_fps": 1.0}, 4), ({"video_max_frames": 4}, 4), ({"video_fps": 4.0}, 16)],
)
async def test_frame_sampling_options(engine, tmp_path, options, frames):
    output = await _run(engine, _video(tmp_path), **options)

    assert output.prompt_tokens == TEXT_TOKENS + frames // 2


@pytest.mark.anyio
async def test_images_and_several_videos_in_one_request(engine, tmp_path):
    output = await _run(engine, _video(tmp_path), _image(), _video(tmp_path, frames=20))

    # Every further medium adds its start and end tokens.
    assert output.prompt_tokens == TEXT_TOKENS + 4 + (2 + 4) + (2 + 2)


@pytest.mark.anyio
async def test_chat_template_options_are_applied(engine, tmp_path):
    output = await _run(
        engine,
        _video(tmp_path),
        chat_template_kwargs={"enable_thinking": False, "tokenize": True},
    )

    assert output.prompt_tokens == TEXT_TOKENS + 4 + 1


@pytest.mark.anyio
async def test_reply_is_streamed_while_it_is_generated(engine, tmp_path, monkeypatch):
    """Closing the stream early must also stop the generation."""
    produced = []
    original = engine._model.stream_chat

    def stream_chat(**kwargs):
        for chunk in original(**kwargs):
            produced.append(chunk)
            yield chunk

    monkeypatch.setattr(engine._model, "stream_chat", stream_chat)
    content = [{"type": "text", "text": "hi"}, _video(tmp_path)]
    stream = engine.stream_chat(
        messages=[{"role": "user", "content": content}], max_tokens=20
    )

    await anext(stream)
    await stream.aclose()

    assert len(produced) == 1


@pytest.mark.anyio
async def test_tools_reach_the_chat_template(engine, tmp_path):
    tool = {"type": "function", "function": {"name": "f", "parameters": {}}}

    output = await _run(engine, _video(tmp_path), tools=[tool])

    assert output.prompt_tokens == TEXT_TOKENS + 4 + 2


def test_processor_must_take_videos():
    class Full:
        video_processor = object()

        def __call__(self, text=None, videos=None):
            pass

    class NoVideoProcessor(Full):
        video_processor = None

    class NoVideosArgument(Full):
        def __call__(self, text=None, **kwargs):
            pass

    assert _processor_handles_video(Full())
    assert not _processor_handles_video(NoVideoProcessor())
    assert not _processor_handles_video(NoVideosArgument())
