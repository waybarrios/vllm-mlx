# Multimodal Models (Images & Video)

vllm-mlx supports vision-language models for image and video understanding.

## Supported Models

- Qwen3-VL (recommended)
- Qwen2-VL
- Gemma 3
- LLaVA
- Idefics
- PaliGemma
- Pixtral
- Molmo
- DeepSeek-VL

## Starting a Multimodal Server

```bash
vllm-mlx serve mlx-community/Qwen3-VL-4B-Instruct-3bit --port 8000
```

Models with "VL", "Vision", or "mllm" in the name are auto-detected as multimodal.

## Eagle3 Draft Decoding

Eagle3 uses a smaller model to propose tokens. The target model checks
those proposals together. This can speed up a single request when enough
proposals are accepted. Use the drafter trained for your exact target.
The [tested pairs and measurements](#apple-silicon-measurements) below
cover greedy text generation on Apple Silicon.

### Start a server

Use `--mllm` to select the mlx-vlm backend even for text-only models.
This example enables drafting by default on Llama 3.1 8B Instruct and
exposes the model under the name `llama-eagle3`.

```bash
vllm-mlx serve mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
  --mllm \
  --served-model-name llama-eagle3 \
  --mllm-draft-model RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3 \
  --mllm-draft-kind eagle3 \
  --mllm-draft-block-size 4 \
  --eagle3-draft-bits 4 \
  --default-mllm-draft
```

### Compare drafting on and off

Send this request twice, changing `mllm_draft` to `false` for the second
request. Both use the same loaded target. If you omit the server flag
`--default-mllm-draft`, only requests with `"mllm_draft": true` use the drafter.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "llama-eagle3",
    "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists."}],
    "temperature": 0,
    "max_tokens": 96,
    "mllm_draft": true
  }'
```

Check the server configuration with `curl -sS http://127.0.0.1:8000/v1/status`.
For this example, expect `speculative.draft_kind` to be `eagle3`,
`speculative.draft_block_size` to be `4` and `speculative.draft_bits` to be `4`.
These fields describe server settings. A request can override the default.

### Choose a drafter and block size

`--eagle3-draft-bits` quantizes the drafter's linear projections to 4 or 8 bits
in memory. It leaves the target, embeddings and checkpoint files unchanged.
Omit it to use the original weights or an already quantized drafter. Quantization
can change which tokens the drafter proposes. The target verifies proposals.

For Qwen3 32B, use `mlx-community/Qwen3-32B-4bit` with
`RedHatAI/Qwen3-32B-speculator.eagle3` and block size 2.
For Llama 3.3 70B, use `mlx-community/Llama-3.3-70B-Instruct-4bit`
with `RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3` and block size 4.
When switching models, change the served name and the request's `model` field together.

Qwen3 uses mlx-vlm's exact affine verifier to preserve single-token
arithmetic during block verification. This requires a version that provides
`optimized_affine_linear`, tested with mlx-vlm 0.8.1.

Omit `--mllm-draft-block-size` to use the mlx-vlm default. An explicit
Eagle3 block size must be at least `2`.

### Compatibility and troubleshooting

Eagle3 runs on `SimpleEngine`. Continuous batching, paged batching caches,
model registry mode and lifecycle residency are unsupported. The CLI
rejects `--continuous-batching` with
`Error: Eagle3 uses SimpleEngine and cannot use continuous batching`.

Two configurations fail at startup. Gemma 4 MoE produced different greedy
tokens with Eagle3 in local testing. Use target-only generation for that
model. Omit `--max-kv-size` with Eagle3 because model-specific cache factories
can ignore the requested limit.

At startup, vllm-mlx checks that the requested checkpoint resolves to Eagle3
and that the target exposes the required rollback and capture-layer
capabilities. It also checks capture-layer bounds and compatible target hidden
and vocabulary sizes. Successful model construction by itself is not proof
that the target is supported at runtime.

The engine status and public `/v1/status` endpoint identify this configuration
under `speculative` with
`implementation: "mlx_vlm_eagle3"`, `draft_kind: "eagle3"`, and
`continuous_batching_supported: false`. The endpoint keeps its existing `mtp`
field. When quantization is requested, `speculative.draft_bits` reports the
selected width. The endpoint also reports Metal memory under `metal`, including
`peak_memory_gb`.

### Apple Silicon measurements

We tested one request at a time on an M5 Max with 128 GiB, MLX 0.33.0,
mlx-lm 0.31.3 and mlx-vlm 0.8.1. We kept both models loaded, alternated
drafting on and off, and reversed the order for each successive prompt.
Each run used five warmup pairs and 20 measured text prompts with a cap of
96 greedy tokens, 4-bit target weights and 4-bit draft projections.

Throughput includes prefill and generation. It excludes loading,
tokenization and HTTP. Compare the two modes within each row because the
baseline speed varied across runs. The p95 is the 19th of 20 sorted request
times. The Exact column counts prompts where every generated token ID matched.

| Target | Block | Target tokens/s | Eagle3 tokens/s | Change | Target p95 | Eagle3 p95 | Exact | Accepted / drafted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 3.1 8B | 4 | 102.13 | 117.92 | +15.5% | 969 ms | 1197 ms | 20/20 | 1037 / 2600 |
| Qwen3 8B | 2 | 100.60 | 101.94 | +1.3% | 982 ms | 1107 ms | 20/20 | 699 / 1207 |
| Mistral 7B v0.3 | 4 | 107.81 | 121.20 | +12.4% | 918 ms | 1209 ms | 20/20 | 1014 / 2648 |
| Qwen3 32B | 2 | 24.78 | 29.32 | +18.3% | 4242 ms | 3844 ms | 20/20 | 733 / 1176 |
| Qwen3 32B | 4 | 19.75 | 21.80 | +10.4% | 5341 ms | 6218 ms | 20/20 | 1034 / 2611 |
| Llama 3.3 70B | 4 | 9.27 | 13.06 | +40.8% | 10856 ms | 10281 ms | 20/20 | 1050 / 2434 |

Start with block size 4 for Llama 3.3 70B. It was faster on 19 of 20
prompts and reduced p95 latency. Use block size 2 for Qwen3 32B. It
improved throughput on every prompt and reduced p95 latency. At block
size 4, Qwen3 32B had higher p95 latency.
The 95% paired bootstrap intervals for throughput included zero for
Qwen3 8B, Mistral 7B and Qwen3 32B at block size 4. Check your own
workload before enabling drafting by default.

In separate processes the peak Metal allocation rose from 4.90 to 6.67 GB
for Llama 3.1 8B and from 4.98 to 6.88 GB for Qwen3 8B.

| Target checkpoint | Eagle3 checkpoint |
|---|---|
| [mlx-community/Meta-Llama-3.1-8B-Instruct-4bit](https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/tree/241a666dad6cb93c8ff213d39a7f34a36bf26db4) | [RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3](https://huggingface.co/RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3/tree/e888bb8aeacf3f5bd831d4ad44c73a01888b0b4c) |
| [mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/545dc4251c05440727734bcd94334791f6ab0192) | [RedHatAI/Qwen3-8B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/1bd6def50bb39f63760358017b4ce070929a5fb7) |
| [mlx-community/Mistral-7B-Instruct-v0.3-4bit](https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/tree/a4b8f870474b0eb527f466a03fbc187830d271f5) | [jburtoft/Mistral-7B-Instruct-v0.3-EAGLE3](https://huggingface.co/jburtoft/Mistral-7B-Instruct-v0.3-EAGLE3/tree/c861592d646cc7175291cdb548a057c2ecad1e6a) |
| [mlx-community/Qwen3-32B-4bit](https://huggingface.co/mlx-community/Qwen3-32B-4bit/tree/bcaaf7f538adf166c1080a2befdb4f6019f66639) | [RedHatAI/Qwen3-32B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-32B-speculator.eagle3/tree/9279c919c214d1187e01490d70786b1aea32f0b2) |
| [mlx-community/Llama-3.3-70B-Instruct-4bit](https://huggingface.co/mlx-community/Llama-3.3-70B-Instruct-4bit/tree/de2dfaf56839b7d0e834157d2401dee02726874d) | [RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3](https://huggingface.co/RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3/tree/f8082f1016bea58b35cf3747c6a1ce77aa1d1b60) |

The Mistral 7B result does not apply to Mistral Small 24B. The 24B
drafter we tried declared 40 layers but supplied one layer of weights
and lacked a draft-to-target token mapping. The loader rejected it.

### Apple Silicon validation protocol

1. Use the same fixed prompts, media inputs, generation limits, and random
   seed for target-only and Eagle3 runs. Record exact model and checkpoint
   revisions.
2. Run greedy target-only generation and greedy Eagle3 generation. Compare the
   complete generated token-ID sequences exactly, not only decoded text.
3. Read the checkpoint default block size from its config. If it differs from
   mlx-vlm's no-override behavior, pass that value explicitly with
   `--mllm-draft-block-size`. Warm up each mode, then collect at least 20
   measured runs per mode for block sizes `2`, `4`, and that checkpoint value.
4. Record median and p95 latency, output throughput, drafted tokens, accepted
   tokens, acceptance rate, mean accepted length, process RSS, and peak Metal
   allocation. Read the latter from `/v1/status` as `metal.peak_memory_gb` and
   keep raw status samples with the benchmark output.

## Image Analysis

### Via OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

# Image from URL
response = client.chat.completions.create(
    model="default",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
        ]
    }],
    max_tokens=256
)
print(response.choices[0].message.content)
```

Image requests honor `temperature` and `top_p` in both streaming and
non-streaming responses. For sampling, pass values such as `temperature=0.8`
and `top_p=0.9` to `client.chat.completions.create`; use `temperature=0.0`
for greedy decoding.

### Base64 Images

```python
import base64

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

base64_image = encode_image("photo.jpg")
response = client.chat.completions.create(
    model="default",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    }]
)
```

### Via curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
      ]
    }],
    "max_tokens": 256
  }'
```

## Video Analysis

### Via OpenAI SDK

```python
response = client.chat.completions.create(
    model="default",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What happens in this video?"},
            {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
        ]
    }],
    max_tokens=512
)
```

### Video Parameters

Control frame extraction via extra body parameters:

```python
response = client.chat.completions.create(
    model="default",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this video"},
            {"type": "video_url", "video_url": {"url": "video.mp4"}}
        ]
    }],
    extra_body={
        "video_fps": 2.0,
        "video_max_frames": 32
    }
)
```

### Via curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this video"},
        {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
      ]
    }],
    "video_fps": 2.0,
    "video_max_frames": 16
  }'
```

## Supported Formats

### Images

| Format | Example |
|--------|---------|
| URL | `{"type": "image_url", "image_url": {"url": "https://..."}}` |
| Local file | `{"type": "image_url", "image_url": {"url": "/path/to/image.jpg"}}` |
| Base64 | `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}` |

### Videos

| Format | Example |
|--------|---------|
| URL | `{"type": "video_url", "video_url": {"url": "https://..."}}` |
| Local file | `{"type": "video", "video": "/path/to/video.mp4"}` |
| Base64 | `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` |

### Remote URL safety

Remote image, video, and audio URLs are checked before each fetch and redirect
hop. URLs that resolve to localhost, link-local, private, or otherwise
non-global addresses are rejected with a generic client error while detailed
diagnostics stay in server logs.

This validation does not pin the IP address used by the later HTTP transport
connection. In environments where DNS rebinding or split-horizon DNS is in
scope, run vllm-mlx behind network egress controls or fetch media through a
trusted proxy that enforces the destination policy at connect time.

## Python API

```python
from vllm_mlx.models import MLXMultimodalLM

mllm = MLXMultimodalLM("mlx-community/Qwen3-VL-4B-Instruct-3bit")
mllm.load()

# Image
description = mllm.describe_image("photo.jpg")

# Video
description = mllm.describe_video("video.mp4", fps=2.0)

# Custom prompt
output = mllm.generate(
    prompt="Compare these images",
    images=["img1.jpg", "img2.jpg"]
)
```

## Performance Tips

### Images
- Smaller resolutions process faster (224x224 vs 1920x1080)
- Use appropriate resolution for your task

### Videos
- Lower FPS = faster processing
- Fewer frames = less memory usage
- 64 frames is practical maximum (96+ causes GPU timeout)

## Benchmarks

Tested on Apple M4 Max with 128 GB unified memory.

### Qwen3-VL-4B-Instruct-3bit

| Resolution | Time | Tokens | Speed | Memory |
|------------|------|--------|-------|--------|
| 224x224 | 0.87s | 124 | 143 tok/s | 2.6 GB |
| 448x448 | 1.01s | 107 | 106 tok/s | 3.1 GB |
| 768x768 | 1.42s | 127 | 89 tok/s | 3.4 GB |
| 1024x1024 | 1.85s | 116 | 63 tok/s | 3.6 GB |

### Qwen3-VL-8B-Instruct-4bit

| Resolution | Time | Tokens | Speed | Memory |
|------------|------|--------|-------|--------|
| 224x224 | 1.08s | 78 | 73 tok/s | 5.6 GB |
| 448x448 | 1.41s | 70 | 50 tok/s | 6.1 GB |
| 768x768 | 2.06s | 91 | 44 tok/s | 6.5 GB |
| 1024x1024 | 3.02s | 76 | 25 tok/s | 7.6 GB |

### Gemma 3 4B 4bit

| Resolution | Time | Tokens | Speed | Memory |
|------------|------|--------|-------|--------|
| 224x224 | 0.95s | 30 | 32 tok/s | 5.2 GB |
| 448x448 | 0.99s | 34 | 34 tok/s | 5.2 GB |
| 768x768 | 0.99s | 32 | 32 tok/s | 5.2 GB |
| 1024x1024 | 0.95s | 28 | 29 tok/s | 5.2 GB |

### Running Benchmarks

```bash
# Quick benchmark
vllm-mlx-bench --model mlx-community/Qwen3-VL-4B-Instruct-3bit --quick

# Full benchmark with more resolutions
vllm-mlx-bench --model mlx-community/Qwen3-VL-4B-Instruct-3bit

# Video benchmark
vllm-mlx-bench --model mlx-community/Qwen3-VL-4B-Instruct-3bit --video
```

## MLLM Cache

vllm-mlx includes a prefix cache system for multimodal models that can significantly speed up repeated requests with the same images.

### How It Works

When you send an image to the model, the vision encoder processes it into embeddings. This processing takes 1-2 seconds. The MLLM cache stores these embeddings along with the KV cache state, so subsequent requests with the same image skip the vision encoder entirely.

The cache uses content-based hashing (similar to LMCache) to identify identical images regardless of how they're provided (URL, base64, or file path).

### Enabling the Cache

```bash
# Enable with default settings (512 MB max)
vllm-mlx serve mlx-community/Qwen3-VL-4B-Instruct-3bit --enable-mllm-cache

# With custom memory limit
vllm-mlx serve mlx-community/Qwen3-VL-4B-Instruct-3bit \
    --enable-mllm-cache \
    --mllm-cache-max-mb 1024
```

### Python API

```python
from vllm_mlx.mllm_cache import MLLMPrefixCacheManager

# Create cache manager
cache = MLLMPrefixCacheManager(max_memory_mb=512)

# Store embeddings and KV cache after processing
cache.store(
    images=["photo.jpg"],
    prompt="Describe this image",
    vision_embeddings=embeddings,
    kv_cache=kv_state,
    num_tokens=128
)

# Fetch from cache on subsequent requests
entry, match_len = cache.fetch(images=["photo.jpg"], prompt="Describe this image")
if entry:
    # Use cached embeddings, skip vision encoder
    embeddings = entry.vision_embeddings
    kv_state = entry.kv_cache
```

### Cache Statistics

```python
stats = cache.get_stats()
print(f"Hit rate: {stats.hit_rate:.1%}")
print(f"Memory used: {stats.memory_used_mb:.1f} MB")
print(f"Tokens saved: {stats.tokens_saved}")
```

### Memory Management

The cache uses LRU (Least Recently Used) eviction when memory limit is reached. Each entry tracks:

- Vision embeddings size
- KV cache size per layer
- Access frequency for LRU ordering

When memory pressure occurs, least recently accessed entries are evicted first.

## Gradio Chat UI

For interactive multimodal chat:

```bash
vllm-mlx-chat --served-model-name mlx-community/Qwen3-VL-4B-Instruct-3bit
```

Supports drag-and-drop images and videos.
