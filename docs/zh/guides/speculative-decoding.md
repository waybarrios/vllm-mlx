# MTP 与 Eagle3

这两种方法都会先提出候选词元，再由目标模型验证。请根据模型权重和请求处理方式选择。

| 现有模型 | 启动方式 |
|---|---|
| 内置多词元预测（MTP）头的模型 | 使用 `--enable-mtp`。 |
| 兼容的外部 MTP 辅助模型 | 使用 `--mllm-draft-kind mtp`。请参阅[连续批处理](continuous-batching.md)的限制。 |
| 专为目标模型训练的 Eagle3 辅助模型 | 使用 `--mllm-draft-kind eagle3` 和 SimpleEngine，一次处理一个活跃请求。 |

## MTP

使用原生 MTP 时，请将 `TARGET_MODEL` 替换为包含 MTP 权重的模型。使用外部辅助模型时，还需将 `ASSISTANT_MODEL` 替换为匹配的辅助模型。以下命令任选其一。

```bash
vllm-mlx serve TARGET_MODEL --enable-mtp
```

```bash
vllm-mlx serve TARGET_MODEL --mllm \
  --mllm-draft-model ASSISTANT_MODEL --mllm-draft-kind mtp
```

在聊天请求中设置 `"mllm_draft": true` 即可启用外部辅助模型。在[已验证的版本](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825)中，兼容的 MTP 辅助模型还支持 `--continuous-batching`。批处理验证器仅适用于单个活跃的贪心解码请求。

## Eagle3 预览版

!!! note "检查已安装的版本"
    以下示例使用 [PR #765](https://github.com/waybarrios/vllm-mlx/pull/765) 中的功能。请确认 `vllm-mlx serve --help` 列出了 `eagle3` 和 `--eagle3-draft-bits`。如果缺少其中一项，请在独立环境中使用[已验证的版本](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825)。

选择与目标模型匹配的辅助模型。即使是纯文本模型，也要用 `--mllm` 选择 mlx-vlm 后端。此示例默认启用 Eagle3，仅在内存中量化辅助模型的投影层。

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

将 `--eagle3-draft-bits` 设为 `4` 或 `8`。辅助模型已量化时请省略此选项。显式指定的块大小至少为 2。Eagle3 不支持 `--continuous-batching`、`--max-kv-size`、模型注册表或延迟加载。由于贪心解码测试的输出不一致，Gemma 4 MoE 已被禁用。

### 验证请求

查看状态响应中的 `speculative` 字段。将 `"mllm_draft": false` 用于第二次请求，与单独运行目标模型的结果比较。若未设置 `--default-mllm-draft`，可在单次请求中用 `true` 启用辅助模型。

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

## M5 Max 上的 Eagle3 测试

| 目标模型 | 块大小 | 词元/秒 | 变化 | p95（秒） |
|---|---:|---:|---:|---:|
| Llama 3.3 70B | 4 | 9.27 → 13.06 | +40.8% | 10.86 → 10.28 |
| Qwen3 32B | 2 | 24.78 → 29.32 | +18.3% | 4.24 → 3.84 |
| Qwen3 32B | 4 | 19.75 → 21.80 | +10.4% | 5.34 → 6.22 |
| Llama 3.1 8B | 4 | 102.13 → 117.92 | +15.5% | 0.97 → 1.20 |
| Mistral 7B v0.3 | 4 | 107.81 → 121.20 | +12.4% | 0.92 → 1.21 |
| Qwen3 8B | 2 | 100.60 → 101.94 | +1.3% | 0.98 → 1.11 |

每行从左到右分别为关闭和启用辅助模型的结果。预热 5 轮后，使用相同的 20 个文本提示进行配对测试。两个模型均常驻 128 GiB M5 Max 的内存中。目标模型和辅助模型投影层均为 4 位量化，每个请求使用贪心解码生成最多 96 个词元。吞吐量包含预填充时间。每轮基准速度不同，请在同一行内比较。

建议 Llama 70B 从块大小 4 开始，Qwen3 32B 从块大小 2 开始。两者的吞吐量和 p95 延迟均有改善，较小模型的 p95 延迟则有所上升。六组配置共生成 11,476 个词元，所有词元 ID 都与目标模型的输出一致。[查看模型版本和测试方法](https://github.com/waybarrios/vllm-mlx/blob/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825/docs/guides/multimodal.md#apple-silicon-measurements)。
