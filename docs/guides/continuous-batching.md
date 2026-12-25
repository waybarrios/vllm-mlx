# Continuous Batching

Continuous batching enables higher throughput when serving multiple concurrent users.

## Enabling Continuous Batching

```bash
vllm-mlx serve mlx-community/Qwen3-0.6B-8bit --continuous-batching
```

## With Paged Cache

For memory-efficient prefix sharing:

```bash
vllm-mlx serve mlx-community/Qwen3-0.6B-8bit --continuous-batching --use-paged-cache
```

## How It Works

### Simple Mode (Default)
- One request at a time
- Maximum throughput for single user
- No overhead from batching

### Continuous Batching Mode
- Multiple requests processed together
- Better throughput for concurrent users
- Small overhead per request

### MLLM MTP and Prefill Notes

For multimodal models served through the batched MLLM scheduler, MTP is
currently a conservative greedy-only optimization. The MLLM MTP verifier is
used only when the active batch has one request, `temperature=0`, `top_p=1`,
`top_k=0`, `min_p=0`, and no request-local logits processors. Requests outside
that envelope fall back to the normal scheduler path instead of using MTP. This
keeps sampling correctness ahead of throughput until the MLLM verifier is
sampler-aware.

An external mlx-vlm assistant drafter can be configured for either simple or
continuous-batching mode:

```bash
vllm-mlx serve TARGET_MODEL \
  --mllm \
  --continuous-batching \
  --mllm-draft-model ASSISTANT_MODEL \
  --mllm-draft-kind mtp \
  --default-mllm-draft
```

`--default-mllm-draft` enables the assistant when a chat or completion request
does not specify an override. Send `"mllm_draft": false` to opt out for one
request, or `true` to opt in when the server default is disabled. Batched
assistant drafters currently require `--mllm-draft-kind mtp`. `/v1/status`
shows the configured model and default after startup. In continuous-batching
mode, it also adds runtime acceptance counters as requests run.

Eagle3 is a SimpleEngine-only draft implementation. It cannot be combined
with `--continuous-batching` or its paged batching caches. It is also not
supported in model registry mode or with lifecycle residency. If these options
are combined, startup fails with:

```
Error: Eagle3 uses SimpleEngine and cannot use continuous batching
```

Use the SimpleEngine command in the multimodal guide instead. Do not infer
runtime support from successful model construction alone. Startup checks the
Eagle3 checkpoint identity and target capabilities, including the rollback
API, capture layers, layer bounds, and compatible hidden and vocabulary sizes.

Injected Qwen3.5 and Qwen3.6 MTP checkpoints use the established post-norm
backbone state by default. A checkpoint qualified for pre-norm input can opt in
by setting `mtp_hidden_state_mode` to `pre_norm` in its `text_config`. Leave the
setting unset for existing checkpoints. Unknown values fall back to post-norm
and emit a warning.

Thinking/logits processors stay active by default for the whole request. The
experimental retirement-to-MTP handoff is opt-in via
`VLLM_MLX_ENABLE_THINKING_RETIREMENT_RESUME=1`; leave it unset unless you have
validated that the processor advertises a safe `is_retired` transition.

MLLM prefill uses the regular scheduler `prefill_step_size` unless a future
MLLM-specific override is provided. This value controls the language-model
prefill chunk size; image/video preprocessing remains per request.

MLX generation streams are thread-local. The runtime rebinds mlx-lm/mlx-vlm
generation streams at worker-entry boundaries so generation does not reuse a
stream created on a different thread. This is a correctness guard for worker
ownership, not a throughput feature.

### Paged Cache
- KV cache stored in fixed-size blocks
- Shared system prompts use same blocks
- Memory savings: 80%+ for 10+ concurrent users

## Performance Results

**Continuous Batching Results (M4 Max, 128GB):**

| Model | Single Request | Batch (5 req) | Speedup |
|-------|----------------|---------------|---------|
| Llama-3.2-1B-Instruct-4bit | 299.1 tok/s | 613.0 tok/s | **2.05x** |
| Llama-3.2-3B-Instruct-4bit | 137.6 tok/s | 208.1 tok/s | **1.51x** |
| Qwen3-0.6B-8bit | 328.1 tok/s | 1111.8 tok/s | **3.39x** |
| Qwen3-30B-A3B-4bit | 98.1 tok/s | 233.3 tok/s | **2.38x** |
| Qwen2.5-1.5B-Instruct-4bit | 196.9 tok/s | 322.2 tok/s | **1.64x** |

*Batching 5 concurrent requests shows 1.5-3x throughput improvement.*

## Streaming Performance

**Streaming Performance (M4 Max, 128GB):**

| Model | TTFT | Generation Speed |
|-------|------|------------------|
| Llama-3.2-1B-Instruct-4bit | ~4.6ms | 218.9 tok/s |
| Llama-3.2-3B-Instruct-4bit | ~10.7ms | 93.6 tok/s |
| Qwen3-0.6B-8bit | ~3.0ms | 328.5 tok/s |
| Qwen3-30B-A3B-4bit | ~10.2ms | 98.4 tok/s |
| Qwen2.5-1.5B-Instruct-4bit | ~7.1ms | 140.3 tok/s |

*TTFT = Time to First Token*

## Streaming Configuration

Control token delivery with `--stream-interval`:

```bash
# Every token (smoothest)
vllm-mlx serve model --continuous-batching --stream-interval 1

# Batch tokens (better for high-latency)
vllm-mlx serve model --continuous-batching --stream-interval 5
```

| Value | Behavior |
|-------|----------|
| `1` | Send every token immediately |
| `2-5` | Batch tokens before sending |
| `10+` | Maximum throughput, chunkier output |

## Memory Management

For large models, the prefix cache can consume significant memory. The memory-aware cache automatically manages this:

```bash
# Auto-detect (uses 20% of available RAM)
vllm-mlx serve model --continuous-batching

# Explicit limit
vllm-mlx serve model --continuous-batching --cache-memory-mb 2048

# Custom percentage
vllm-mlx serve model --continuous-batching --cache-memory-percent 0.10
```

| Option | Description |
|--------|-------------|
| `--cache-memory-mb` | Set explicit limit in MB |
| `--cache-memory-percent` | Fraction of available RAM (default: 0.20) |
| `--no-memory-aware-cache` | Use legacy entry-count based cache |

Each memory-aware prefix cache sets its own limit once, when the engine
initializes. By default it uses 20% of available RAM, with a minimum of
100 MiB. Set `--cache-memory-percent` to change the fraction. If the engine
cannot read available RAM, it applies the fraction to 8 GiB instead.
An explicit `--cache-memory-mb` overrides the percentage.

The limit stays fixed as available RAM changes. Each resident engine has a
separate budget, so the registry startup report shows the percentage policy
before the engines compute their individual limits.

## Prefix Cache

Prefix caching reuses KV cache for repeated prompts.

### How It Works

```
User 1: System prompt (500 tokens) → Creates 8 blocks
User 2: Same system prompt → Shares 8 blocks (ref_count++)
User N: Same system prompt → Shares 8 blocks (ref_count++)

Memory savings: 80%+ for 10+ concurrent users
```

### Cache Key Strategy

- **LLM**: `hash(prompt)`
- **Images**: `hash(image_content) + hash(prompt)`
- **Videos**: `hash(video_path) + hash(fps) + hash(max_frames) + hash(prompt)`

### Testing Prefix Cache

```bash
python tests/test_prefix_cache.py
```

```
======================================================================
  LLM PREFIX CACHE TEST
======================================================================
  Model: mlx-community/Qwen3-0.6B-8bit
  Expected behavior:
    - Same prompt → cache HIT
    - Different prompt → cache MISS or PREFIX_HIT (shared template tokens)
----------------------------------------------------------------------
  Results:
  Step   | Description         | Expected | Actual | Status
  -------+---------------------+----------+--------+-------
  1a     | First request       | MISS     | MISS   | PASS
  1b     | Same prompt         | HIT      | HIT    | PASS
  1c     | Different prompt    | MISS     | MISS   | PASS
  1d     | Return to prompt 1  | HIT      | HIT    | PASS
======================================================================
```

## Running Benchmarks

```bash
# Continuous batching benchmark
python tests/test_continuous_batching.py

# Prefix cache test
python tests/test_prefix_cache.py
```

## When to Use

| Scenario | Mode |
|----------|------|
| Single user, maximum speed | Simple (default) |
| Multiple concurrent users | `--continuous-batching` |
| Large models (7B+) | `--continuous-batching --cache-memory-mb 2048` |
| Production with shared prompts | `--continuous-batching --use-paged-cache` |

## Production Setup

```bash
vllm-mlx serve mlx-community/Qwen3-0.6B-8bit \
  --continuous-batching \
  --use-paged-cache \
  --port 8000
```
