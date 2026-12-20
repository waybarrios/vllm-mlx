# MTP and Eagle3

Both methods propose tokens that the target model checks before returning a response. Choose the method that matches your checkpoint and serving mode.

| What you have | How to start |
|---|---|
| A model with a built-in multi-token prediction (MTP) head | Use `--enable-mtp`. |
| A compatible external MTP assistant | Use `--mllm-draft-kind mtp`. See [continuous batching](continuous-batching.md) for scheduler limits. |
| An Eagle3 drafter trained for your target | Use `--mllm-draft-kind eagle3` with SimpleEngine for a single active request. |

## MTP

For native MTP, replace `TARGET_MODEL` with a checkpoint that includes MTP weights. For an external assistant, also replace `ASSISTANT_MODEL` with its matching checkpoint. Run one command at a time.

```bash
vllm-mlx serve TARGET_MODEL --enable-mtp
```

```bash
vllm-mlx serve TARGET_MODEL --mllm \
  --mllm-draft-model ASSISTANT_MODEL --mllm-draft-kind mtp
```

Send `"mllm_draft": true` in the chat request to use the external assistant. On the [tested revision](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825), you can add `--continuous-batching` for compatible MTP assistants. The batched verifier requires a single active greedy request.

## Eagle3 preview

!!! note "Check your installed version"
    The following example uses [PR #765](https://github.com/waybarrios/vllm-mlx/pull/765). Check that `vllm-mlx serve --help` lists `eagle3` and `--eagle3-draft-bits`. If either is missing, use the [tested revision](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825) in a separate environment.

Start with a matched target and drafter. The `--mllm` flag selects the mlx-vlm backend even for text models. Here the server enables drafting by default and quantizes only the draft projections in memory.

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

Set `--eagle3-draft-bits` to `4` or `8`. Omit it for a prequantized drafter. Explicit block sizes must be at least 2. Eagle3 does not support `--continuous-batching`, `--max-kv-size`, model registries or lazy loading. Gemma 4 MoE is blocked because greedy output differed in testing.

### Check a request

Inspect `speculative` in the status response. Repeat the chat request with `"mllm_draft": false` to compare with the target alone. Without `--default-mllm-draft`, opt in per request with `true`.

```bash
curl -sS http://127.0.0.1:8000/v1/status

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

## Eagle3 on an M5 Max

| Target | Block | Tokens/s | Change | p95 (s) |
|---|---:|---:|---:|---:|
| Llama 3.3 70B | 4 | 9.27 → 13.06 | +40.8% | 10.86 → 10.28 |
| Qwen3 32B | 2 | 24.78 → 29.32 | +18.3% | 4.24 → 3.84 |
| Qwen3 32B | 4 | 19.75 → 21.80 | +10.4% | 5.34 → 6.22 |
| Llama 3.1 8B | 4 | 102.13 → 117.92 | +15.5% | 0.97 → 1.20 |
| Mistral 7B v0.3 | 4 | 107.81 → 121.20 | +12.4% | 0.92 → 1.21 |
| Qwen3 8B | 2 | 100.60 → 101.94 | +1.3% | 0.98 → 1.11 |

Each row compares drafting off → on for the same 20 text prompts after five warmup pairs. Both models stayed loaded on a 128 GiB M5 Max. We used 4-bit targets, 4-bit draft projections and up to 96 greedy tokens per request. Throughput includes prefill. Compare within a row because the baseline varied between runs.

Start with block 4 for Llama 70B and block 2 for Qwen3 32B. Both improved throughput and p95 latency. The smaller models had higher p95 latency. All 11,476 generated token IDs matched the target across these six configurations. [See the exact checkpoints and test method](https://github.com/waybarrios/vllm-mlx/blob/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825/docs/guides/multimodal.md#apple-silicon-measurements).
