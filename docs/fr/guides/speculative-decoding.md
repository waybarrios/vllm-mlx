# MTP et Eagle3

Les deux méthodes proposent des tokens que le modèle principal vérifie avant de renvoyer la réponse. Le choix dépend des poids du modèle et du mode de traitement des requêtes.

| Modèle disponible | Option à utiliser |
|---|---|
| Modèle avec une tête intégrée de prédiction de plusieurs tokens (MTP) | Utilisez `--enable-mtp`. |
| Assistant MTP externe compatible | Utilisez `--mllm-draft-kind mtp`. Consultez les limites du [traitement continu](continuous-batching.md). |
| Assistant Eagle3 entraîné pour votre modèle | Utilisez `--mllm-draft-kind eagle3` avec SimpleEngine pour une seule requête active. |

## MTP

Pour le MTP natif, remplacez `TARGET_MODEL` par un modèle qui inclut les poids MTP. Pour un assistant externe, remplacez aussi `ASSISTANT_MODEL` par le modèle auxiliaire correspondant. Exécutez une seule commande à la fois.

```bash
vllm-mlx serve TARGET_MODEL --enable-mtp
```

```bash
vllm-mlx serve TARGET_MODEL --mllm \
  --mllm-draft-model ASSISTANT_MODEL --mllm-draft-kind mtp
```

Envoyez `"mllm_draft": true` dans la requête de chat pour utiliser l’assistant externe. Avec la [révision testée](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825), vous pouvez ajouter `--continuous-batching` pour les assistants MTP compatibles. La vérification par lots exige une seule requête active en décodage glouton.

## Eagle3 en avant-première

!!! note "Vérifiez votre version"
    Cet exemple utilise la [PR #765](https://github.com/waybarrios/vllm-mlx/pull/765). Vérifiez que `vllm-mlx serve --help` affiche `eagle3` et `--eagle3-draft-bits`. Si une option manque, utilisez la [révision testée](https://github.com/waybarrios/vllm-mlx/tree/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825) dans un environnement distinct.

Choisissez un assistant entraîné pour le modèle principal. L’option `--mllm` sélectionne mlx-vlm même pour les modèles de texte. Cet exemple active Eagle3 par défaut et quantifie en mémoire uniquement les projections de l’assistant.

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

Réglez `--eagle3-draft-bits` sur `4` ou `8`. Omettez cette option si l’assistant est déjà quantifié. La taille de bloc minimale est de 2. Eagle3 ne prend pas en charge `--continuous-batching`, `--max-kv-size`, les registres de modèles ou le chargement différé. Gemma 4 MoE est bloqué car les tests de décodage glouton ont produit des résultats différents.

### Vérifier une requête

Consultez le champ `speculative` de la réponse du serveur. Répétez la requête de chat avec `"mllm_draft": false` pour comparer avec le modèle principal seul. Sans `--default-mllm-draft`, activez l’assistant avec `true` pour chaque requête qui le nécessite.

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

## Eagle3 sur M5 Max

| Modèle | Bloc | Tokens/s | Variation | p95 (s) |
|---|---:|---:|---:|---:|
| Llama 3.3 70B | 4 | 9.27 → 13.06 | +40.8% | 10.86 → 10.28 |
| Qwen3 32B | 2 | 24.78 → 29.32 | +18.3% | 4.24 → 3.84 |
| Qwen3 32B | 4 | 19.75 → 21.80 | +10.4% | 5.34 → 6.22 |
| Llama 3.1 8B | 4 | 102.13 → 117.92 | +15.5% | 0.97 → 1.20 |
| Mistral 7B v0.3 | 4 | 107.81 → 121.20 | +12.4% | 0.92 → 1.21 |
| Qwen3 8B | 2 | 100.60 → 101.94 | +1.3% | 0.98 → 1.11 |

Chaque ligne compare les résultats sans puis avec l’assistant pour les mêmes 20 requêtes de texte après cinq paires de préchauffage. Les deux modèles sont restés en mémoire sur un M5 Max de 128 Gio. Les modèles principaux et les projections auxiliaires étaient quantifiés sur 4 bits, avec un maximum de 96 tokens par requête à température nulle. Le débit inclut le traitement initial du texte. Comparez les valeurs sur une même ligne car le débit de référence variait entre les essais.

Commencez avec un bloc de 4 pour Llama 70B et de 2 pour Qwen3 32B. Ces deux réglages ont amélioré le débit et la latence p95. La latence p95 a augmenté pour les modèles plus petits. Les 11 476 identifiants de tokens générés correspondaient à ceux du modèle principal. [Consulter les révisions exactes et la méthode de test](https://github.com/waybarrios/vllm-mlx/blob/a4dcb0182f9b20cf7a2e18ae5645cbee8f254825/docs/guides/multimodal.md#apple-silicon-measurements).
