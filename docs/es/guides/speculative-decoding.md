# MTP y Eagle3

Ambos métodos proponen tokens que el modelo principal verifica antes de devolver la respuesta. Elige según el modelo que tengas y cómo atiendas las solicitudes.

| Si tienes | Cómo empezar |
|---|---|
| Un modelo con un cabezal de predicción de varios tokens (MTP) integrado | Usa `--enable-mtp`. |
| Un asistente MTP externo compatible | Usa `--mllm-draft-kind mtp`. Consulta las restricciones de los [lotes continuos](continuous-batching.md). |
| Un asistente Eagle3 entrenado para tu modelo | Usa `--mllm-draft-kind eagle3` con SimpleEngine para una sola solicitud activa. |

## MTP

Para usar MTP nativo, sustituye `TARGET_MODEL` por un modelo que incluya pesos MTP. Para usar un asistente externo, sustituye también `ASSISTANT_MODEL` por el modelo auxiliar correspondiente. Ejecuta un solo comando a la vez.

```bash
vllm-mlx serve TARGET_MODEL --enable-mtp
```

```bash
vllm-mlx serve TARGET_MODEL --mllm \
  --mllm-draft-model ASSISTANT_MODEL --mllm-draft-kind mtp
```

Envía `"mllm_draft": true` en la solicitud de chat para usar el asistente externo. En la [revisión probada](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825), puedes añadir `--continuous-batching` con asistentes MTP compatibles. El verificador por lotes requiere una sola solicitud activa con decodificación voraz.

## Versión preliminar de Eagle3

!!! note "Comprueba tu versión"
    El ejemplo usa el [PR #765](https://github.com/waybarrios/vllm-mlx/pull/765). Comprueba que `vllm-mlx serve --help` incluya `eagle3` y `--eagle3-draft-bits`. Si falta alguna opción, usa la [revisión probada](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825) en un entorno independiente.

El modelo principal y su asistente deben ser compatibles. La opción `--mllm` selecciona mlx-vlm incluso para modelos de texto. Este ejemplo activa Eagle3 de forma predeterminada y cuantiza en memoria solo las proyecciones del asistente.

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

Usa `4` u `8` en `--eagle3-draft-bits`. Omite la opción si el asistente ya está cuantizado. El tamaño de bloque mínimo es 2. Eagle3 no admite `--continuous-batching`, `--max-kv-size`, registros de modelos ni carga diferida. Gemma 4 MoE está bloqueado porque las pruebas con decodificación voraz produjeron resultados distintos.

### Comprueba una solicitud

Revisa el campo `speculative` en la respuesta de estado. Repite la solicitud con `"mllm_draft": false` para comparar con el modelo principal solo. Si omites `--default-mllm-draft`, activa el asistente con `true` en cada solicitud que lo necesite.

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

## Eagle3 en un M5 Max

| Modelo | Bloque | Tokens/s | Cambio | p95 (s) |
|---|---:|---:|---:|---:|
| Llama 3.3 70B | 4 | 9.27 → 13.06 | +40.8% | 10.86 → 10.28 |
| Qwen3 32B | 2 | 24.78 → 29.32 | +18.3% | 4.24 → 3.84 |
| Qwen3 32B | 4 | 19.75 → 21.80 | +10.4% | 5.34 → 6.22 |
| Llama 3.1 8B | 4 | 102.13 → 117.92 | +15.5% | 0.97 → 1.20 |
| Mistral 7B v0.3 | 4 | 107.81 → 121.20 | +12.4% | 0.92 → 1.21 |
| Qwen3 8B | 2 | 100.60 → 101.94 | +1.3% | 0.98 → 1.11 |

Cada fila compara el asistente desactivado → activado con las mismas 20 solicitudes de texto tras cinco pares de calentamiento. Ambos modelos permanecieron en memoria en un M5 Max de 128 GiB. Usamos modelos principales y proyecciones auxiliares de 4 bits, con hasta 96 tokens por solicitud a temperatura cero. La velocidad incluye el procesamiento inicial del texto. Compara dentro de cada fila porque la velocidad de referencia varió entre pruebas.

Empieza con un bloque de 4 para Llama 70B y de 2 para Qwen3 32B. En ambos casos mejoraron la velocidad y la latencia p95. En los modelos pequeños aumentó la latencia p95. Los 11 476 identificadores de tokens generados coincidieron con los del modelo principal. [Consulta los modelos exactos y el método de prueba](https://github.com/waybarrios/vllm-mlx/blob/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825/docs/guides/multimodal.md#apple-silicon-measurements).
