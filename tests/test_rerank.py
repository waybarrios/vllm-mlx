# SPDX-License-Identifier: Apache-2.0
"""Tests for the /v1/rerank endpoint."""

import platform
import sys
from unittest.mock import MagicMock

import pytest

# Skip all tests if not on Apple Silicon
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires Apple Silicon",
)


# =============================================================================
# Unit Tests - Pydantic Models
# =============================================================================


class TestRerankModels:
    """Test rerank request/response Pydantic models."""

    def test_rerank_request_with_string_documents(self):
        """Test RerankRequest accepts a list of plain strings."""
        from vllm_mlx.api.models import RerankRequest

        req = RerankRequest(
            model="jina-reranker-v2",
            query="What is deep learning?",
            documents=["doc one", "doc two"],
        )
        assert req.model == "jina-reranker-v2"
        assert req.query == "What is deep learning?"
        assert req.documents == ["doc one", "doc two"]
        assert req.top_n is None
        assert req.return_documents is True

    def test_rerank_request_with_object_documents(self):
        """Test RerankRequest accepts a list of {text: ...} objects."""
        from vllm_mlx.api.models import RerankRequest

        req = RerankRequest(
            model="jina-reranker-v2",
            query="query",
            documents=[{"text": "alpha"}, {"text": "beta"}],
        )
        assert req.documents == [{"text": "alpha"}, {"text": "beta"}]

    def test_rerank_request_top_n_default_none(self):
        """Test that top_n defaults to None (return all)."""
        from vllm_mlx.api.models import RerankRequest

        req = RerankRequest(model="m", query="q", documents=["a"])
        assert req.top_n is None

    def test_rerank_result_serialization(self):
        """Test RerankResult serializes with correct fields."""
        from vllm_mlx.api.models import RerankResult

        result = RerankResult(
            index=2,
            relevance_score=0.95,
            document={"text": "hello"},
        )
        d = result.model_dump()
        assert d["index"] == 2
        assert d["relevance_score"] == 0.95
        assert d["document"] == {"text": "hello"}

    def test_rerank_result_without_document(self):
        """Test RerankResult when document is omitted."""
        from vllm_mlx.api.models import RerankResult

        result = RerankResult(index=0, relevance_score=0.5)
        d = result.model_dump()
        assert d["index"] == 0
        assert d["document"] is None

    def test_rerank_response_serialization(self):
        """Test RerankResponse serializes to Jina-compatible JSON."""
        from vllm_mlx.api.models import RerankResponse, RerankResult, RerankUsage

        response = RerankResponse(
            model="jina-reranker-v2",
            results=[
                RerankResult(index=1, relevance_score=0.9, document={"text": "best"}),
                RerankResult(index=0, relevance_score=0.1, document={"text": "worst"}),
            ],
            usage=RerankUsage(total_tokens=42),
        )
        d = response.model_dump()
        assert d["model"] == "jina-reranker-v2"
        assert len(d["results"]) == 2
        assert d["results"][0]["index"] == 1
        assert d["results"][0]["relevance_score"] == 0.9
        assert d["usage"]["total_tokens"] == 42


# =============================================================================
# Unit Tests - Reranker Adapter Contract
# =============================================================================


class TestRerankAdapterContract:
    """Test the base adapter interface and default sigmoid adapter."""

    def test_base_adapter_is_abstract(self):
        """Test that RerankAdapter cannot be instantiated directly."""
        from vllm_mlx.rerank import RerankAdapter

        with pytest.raises(TypeError):
            RerankAdapter()

    def test_sigmoid_adapter_normalize_maps_to_zero_one(self):
        """Test that SigmoidAdapter.normalize applies sigmoid correctly."""
        from vllm_mlx.rerank import SigmoidAdapter

        adapter = SigmoidAdapter()
        # sigmoid(0) = 0.5
        assert abs(adapter.normalize(0.0) - 0.5) < 1e-6
        # sigmoid(large positive) -> ~1.0
        assert adapter.normalize(10.0) > 0.999
        # sigmoid(large negative) -> ~0.0
        assert adapter.normalize(-10.0) < 0.001

    def test_sigmoid_adapter_extract_score_takes_first_logit(self):
        """Test that SigmoidAdapter.extract_score returns logits[0]."""
        from vllm_mlx.rerank import SigmoidAdapter

        adapter = SigmoidAdapter()
        # Simulate a logits array with shape (num_labels,)
        logits = [2.5, -1.0, 0.3]
        assert adapter.extract_score(logits) == 2.5

    def test_sigmoid_adapter_tokenize_pair_returns_dict(self):
        """Test that SigmoidAdapter.tokenize_pair produces a token dict."""
        from unittest.mock import MagicMock

        from vllm_mlx.rerank import SigmoidAdapter

        adapter = SigmoidAdapter()
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": [[101, 2054, 102, 3793, 102]],
            "attention_mask": [[1, 1, 1, 1, 1]],
        }
        result = adapter.tokenize_pair(mock_tokenizer, "query", "document", 8192)
        mock_tokenizer.assert_called_once_with(
            "query",
            "document",
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="np",
        )
        assert "input_ids" in result
        assert "attention_mask" in result


# =============================================================================
# Unit Tests - RerankEngine
# =============================================================================


class TestRerankEngine:
    """Test the RerankEngine model loading and scoring."""

    def test_engine_not_loaded_initially(self):
        """Test that a new engine reports is_loaded=False."""
        from vllm_mlx.rerank import RerankEngine

        engine = RerankEngine("test-model")
        assert engine.is_loaded is False

    def test_engine_model_name_stored(self):
        """Test that model_name is stored on construction."""
        from vllm_mlx.rerank import RerankEngine

        engine = RerankEngine("mlx-community/jina-reranker-v2-base-multilingual")
        assert engine.model_name == "mlx-community/jina-reranker-v2-base-multilingual"

    def test_score_pairs_returns_normalized_scores(self):
        """Test score_pairs returns sigmoid-normalized scores for each pair."""
        import math

        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        # Mock model: returns logits with shape (batch, num_labels)
        mock_model = MagicMock()
        # Simulate two pairs scored: logits [2.0, ...] and [-1.0, ...]
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[2.0, 0.5], [-1.0, 0.3]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": np.array([[1, 2, 3], [4, 5, 6]]),
            "attention_mask": np.array([[1, 1, 1], [1, 1, 1]]),
        }

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        scores, total_tokens = engine.score_pairs("test query", ["doc one", "doc two"])
        assert len(scores) == 2
        assert total_tokens == 6  # 3 tokens per pair
        expected_0 = 1.0 / (1.0 + math.exp(-2.0))
        expected_1 = 1.0 / (1.0 + math.exp(1.0))
        assert abs(scores[0] - expected_0) < 1e-6
        assert abs(scores[1] - expected_1) < 1e-6

    def test_score_pairs_resolves_max_length_from_config(self):
        """Positive: a large-context model tokenizes with its own max_length."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()
        mock_model.config = {"max_position_embeddings": 8192}
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[1.0, 0.0]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": np.array([[1, 2, 3]]),
            "attention_mask": np.array([[1, 1, 1]]),
        }

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        engine.score_pairs("query", ["doc"])
        assert mock_tokenizer.call_args.kwargs["max_length"] == 8192

    def test_score_pairs_defaults_to_512_without_config(self):
        """Negative: no usable config/tokenizer value falls back to 512."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()  # .config is a MagicMock (non-int)
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[1.0, 0.0]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        mock_tokenizer = MagicMock()
        # model_max_length as a non-int so the resolver rejects it too
        mock_tokenizer.model_max_length = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": np.array([[1, 2, 3]]),
            "attention_mask": np.array([[1, 1, 1]]),
        }

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        engine.score_pairs("query", ["doc"])
        assert mock_tokenizer.call_args.kwargs["max_length"] == 512

    def test_score_pairs_token_budget_batching(self):
        """Test that score_pairs splits work into batches by token budget."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model", token_budget=10)

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()

        # Each call returns 1 pair. We have 3 documents.
        # With token_budget=10 and each pair using 5 tokens, we get batches of 2 then 1.
        call_count = 0

        def mock_tokenize(query, doc, **kwargs):
            nonlocal call_count
            call_count += 1
            return {
                "input_ids": np.array([[1, 2, 3, 4, 5]]),
                "attention_mask": np.array([[1, 1, 1, 1, 1]]),
            }

        mock_tokenizer.side_effect = mock_tokenize

        def mock_forward(input_ids, **kwargs):
            # Return logits matching the batch dimension of input_ids
            batch_size = input_ids.shape[0]
            mock_logits = MagicMock()
            mock_logits.tolist.return_value = [[0.5]] * batch_size
            return MagicMock(logits=mock_logits)

        mock_model.side_effect = mock_forward

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        scores, total_tokens = engine.score_pairs("q", ["d1", "d2", "d3"])
        assert len(scores) == 3
        assert total_tokens == 15  # 3 docs * 5 tokens each
        # tokenizer called once per document (for budget estimation + scoring)
        assert call_count == 3

    def test_score_pairs_token_budget_counts_padding(self):
        """A long pair must not be batched with short pairs padded to its length."""
        import mlx.core as mx
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model", token_budget=20)
        shapes = []

        def mock_tokenize(query, doc, **kwargs):
            ids = np.array([[1] * int(doc)])
            return {"input_ids": ids, "attention_mask": np.ones_like(ids)}

        def mock_forward(input_ids, **kwargs):
            shapes.append(tuple(input_ids.shape))
            return MagicMock(logits=mx.sum(input_ids, axis=1, keepdims=True))

        engine._model = MagicMock(side_effect=mock_forward)
        engine._model.config = {}
        engine._tokenizer = MagicMock(side_effect=mock_tokenize)
        engine._adapter = SigmoidAdapter()

        lengths = [2, 2, 10, 2, 2, 2, 30, 3]
        scores, total_tokens = engine.score_pairs("q", [str(n) for n in lengths])

        assert all(rows == 1 or rows * width <= 20 for rows, width in shapes), shapes
        assert sum(rows for rows, _ in shapes) == len(lengths)
        assert len(shapes) < len(lengths)
        assert total_tokens == sum(lengths)
        adapter = engine._adapter
        assert scores == pytest.approx([adapter.normalize(n) for n in lengths])

    def test_score_pairs_returns_token_count(self):
        """Test that score_pairs returns total_tokens consistent with scoring."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[0.5], [0.3]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        mock_tokenizer = MagicMock()
        # Each pair tokenizes to 7 tokens
        mock_tokenizer.return_value = {
            "input_ids": np.array([[1, 2, 3, 4, 5, 6, 7]]),
            "attention_mask": np.array([[1, 1, 1, 1, 1, 1, 1]]),
        }

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        scores, total_tokens = engine.score_pairs("query", ["doc1", "doc2"])
        assert len(scores) == 2
        # 2 docs * 7 tokens each = 14
        assert total_tokens == 14

    def test_score_pairs_forwards_token_type_ids(self):
        """score_pairs forwards the tokenizer's token_type_ids to the model (#880)."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[0.5]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": np.array([[101, 2054, 102, 3793, 102]]),
            "attention_mask": np.array([[1, 1, 1, 1, 1]]),
            "token_type_ids": np.array([[0, 0, 0, 1, 1]]),
        }

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        engine.score_pairs("query", ["doc"])
        type_ids = mock_model.call_args.kwargs["token_type_ids"]
        assert type_ids.tolist() == [[0, 0, 0, 1, 1]]

    def test_score_pairs_pads_token_type_ids_in_batches(self):
        """Batched pairs get their token_type_ids padded with 0 like ids/mask."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[0.5], [0.3]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        encodings = {
            "short": {
                "input_ids": np.array([[1, 2, 3]]),
                "attention_mask": np.array([[1, 1, 1]]),
                "token_type_ids": np.array([[0, 0, 1]]),
            },
            "long": {
                "input_ids": np.array([[1, 2, 3, 4, 5]]),
                "attention_mask": np.array([[1, 1, 1, 1, 1]]),
                "token_type_ids": np.array([[0, 0, 0, 1, 1]]),
            },
        }
        mock_tokenizer = MagicMock(side_effect=lambda q, d, **kw: encodings[d])

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        engine.score_pairs("query", ["short", "long"])
        type_ids = mock_model.call_args.kwargs["token_type_ids"]
        # "short" is padded to the batch max length with type 0.
        assert type_ids.tolist() == [[0, 0, 1, 0, 0], [0, 0, 0, 1, 1]]

    def test_score_pairs_without_token_type_ids_passes_none(self):
        """RoBERTa/XLM-R tokenizers omit token_type_ids; the model gets None."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[0.5]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": np.array([[1, 2, 3]]),
            "attention_mask": np.array([[1, 1, 1]]),
        }

        engine._model = mock_model
        engine._tokenizer = mock_tokenizer
        engine._adapter = SigmoidAdapter()

        engine.score_pairs("query", ["doc"])
        assert mock_model.call_args.kwargs["token_type_ids"] is None

    def test_load_mlx_model_supports_bf16_safetensors(self, tmp_path, monkeypatch):
        """Test that _load_mlx_model reads bf16 safetensors via mx.load (#880)."""
        import json

        import mlx.core as mx

        import huggingface_hub
        from vllm_mlx.rerank import RerankEngine

        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "bert", "num_labels": 1})
        )
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"),
            {
                "classifier.weight": mx.array(
                    [[1.5, -2.25, 0.375, 3.0]], dtype=mx.bfloat16
                )
            },
        )
        monkeypatch.setattr(
            huggingface_hub, "snapshot_download", lambda name: str(tmp_path)
        )

        model = RerankEngine._load_mlx_model("fake/bf16-reranker")
        loaded = model.weights["classifier.weight"]
        assert loaded.dtype == mx.bfloat16
        assert loaded.tolist() == [[1.5, -2.25, 0.375, 3.0]]

    def test_score_pairs_fills_only_missing_token_type_rows(self):
        """A pair without segment IDs must not drop its neighbours' IDs."""
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        engine = RerankEngine("test-model")

        mock_model = MagicMock()
        mock_logits = MagicMock()
        mock_logits.tolist.return_value = [[0.5], [0.3]]
        mock_model.return_value = MagicMock(logits=mock_logits)

        encodings = {
            "segmented": {
                "input_ids": np.array([[1, 2, 3]]),
                "attention_mask": np.array([[1, 1, 1]]),
                "token_type_ids": np.array([[0, 0, 1]]),
            },
            "plain": {
                "input_ids": np.array([[1, 2, 3, 4]]),
                "attention_mask": np.array([[1, 1, 1, 1]]),
            },
        }

        engine._model = mock_model
        engine._tokenizer = MagicMock(side_effect=lambda q, d, **kw: encodings[d])
        engine._adapter = SigmoidAdapter()

        engine.score_pairs("query", ["segmented", "plain"])
        type_ids = mock_model.call_args.kwargs["token_type_ids"]
        assert type_ids.tolist() == [[0, 0, 1, 0], [0, 0, 0, 0]]

        encodings["empty"] = {
            **encodings["plain"],
            "token_type_ids": np.zeros((1, 0), dtype=int),
        }
        for documents in (["plain", "plain"], ["empty", "empty"], ["empty"]):
            engine.score_pairs("query", documents)
            assert mock_model.call_args.kwargs["token_type_ids"] is None

    def test_score_pairs_segment_ids_change_checkpoint_scores(
        self, tmp_path, monkeypatch
    ):
        """Segment IDs reach the forward pass of a loaded checkpoint (#880)."""
        import json

        import huggingface_hub
        import mlx.core as mx
        import numpy as np

        from vllm_mlx.rerank import RerankEngine, SigmoidAdapter

        config = {
            "model_type": "bert",
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 1,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "hidden_act": "gelu",
        }
        weights = _make_bert_weights(config)
        # Without a pooler, the classifier reads the segment row added at CLS.
        weights["bert.embeddings.token_type_embeddings.weight"] = mx.array(
            [[0.0] * 8, [1.0] + [0.0] * 7]
        )
        del weights["bert.pooler.dense.weight"], weights["bert.pooler.dense.bias"]
        weights["classifier.weight"] = mx.array([[0.5] + [0.0] * 7])
        (tmp_path / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
        monkeypatch.setattr(
            huggingface_hub, "snapshot_download", lambda name: str(tmp_path)
        )

        encoding = {
            "input_ids": np.array([[1, 2, 3, 4]]),
            "attention_mask": np.array([[1, 1, 1, 1]]),
        }
        encodings = {
            "segmented": {**encoding, "token_type_ids": np.array([[1, 0, 0, 0]])},
            "plain": encoding,
        }
        engine = RerankEngine("fake/tiny-reranker")
        engine._model = RerankEngine._load_mlx_model("fake/tiny-reranker")
        engine._tokenizer = MagicMock(side_effect=lambda q, d, **kw: encodings[d])
        engine._adapter = SigmoidAdapter()

        (segmented,), _ = engine.score_pairs("query", ["segmented"])
        (plain,), _ = engine.score_pairs("query", ["plain"])
        assert abs(segmented - plain) > 1e-3


# =============================================================================
# Unit Tests - Classifier Forward Pass
# =============================================================================


class TestClassifierForward:
    """Test the MLX classifier forward pass for cross-encoder models."""

    def test_classifier_forward_returns_logits_shape(self):
        """Test that classifier_forward returns logits with (batch, num_labels) shape."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        # Build minimal BERT-like weights
        vocab_size = 30
        hidden_size = 16
        num_heads = 2
        intermediate_size = 32
        num_labels = 1

        config = {
            "hidden_size": hidden_size,
            "num_attention_heads": num_heads,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": 1,
            "num_labels": num_labels,
            "vocab_size": vocab_size,
            "max_position_embeddings": 64,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "gelu",
        }

        weights = _make_bert_weights(config)

        input_ids = mx.array([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])
        attention_mask = mx.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])

        logits = classifier_forward(input_ids, attention_mask, weights, config)
        mx.eval(logits)

        assert logits.shape == (2, num_labels)

    def test_classifier_forward_different_num_labels(self):
        """Test forward pass with num_labels=3 (multi-class)."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        hidden_size = 8
        config = {
            "hidden_size": hidden_size,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 3,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "gelu",
        }

        weights = _make_bert_weights(config)

        input_ids = mx.array([[1, 2, 3]])
        attention_mask = mx.array([[1, 1, 1]])

        logits = classifier_forward(input_ids, attention_mask, weights, config)
        mx.eval(logits)

        assert logits.shape == (1, 3)

    @pytest.mark.parametrize(
        "hidden_act", ["gelu", "gelu_new", "gelu_fast", "relu", "silu", "swish"]
    )
    def test_classifier_forward_honors_supported_hidden_act(self, hidden_act):
        """Test forward pass accepts supported BERT-family hidden activations."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        config = {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 1,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": hidden_act,
        }
        weights = _make_bert_weights(config)

        logits = classifier_forward(
            mx.array([[1, 2, 3]]),
            mx.array([[1, 1, 1]]),
            weights,
            config,
        )
        mx.eval(logits)

        assert logits.shape == (1, 1)

    def test_classifier_forward_rejects_unsupported_hidden_act(self):
        """Test unsupported activations fail explicitly instead of falling back to GELU."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        config = {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 1,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "mish",
        }
        weights = _make_bert_weights(config)

        with pytest.raises(ValueError, match="Unsupported reranker hidden_act"):
            classifier_forward(
                mx.array([[1, 2, 3]]),
                mx.array([[1, 1, 1]]),
                weights,
                config,
            )

    def test_classifier_forward_supports_xlm_roberta_two_layer_head(self):
        """XLM-RoBERTa rerankers use dense -> tanh -> out_proj classifier heads."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        config = {
            "model_type": "xlm-roberta",
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 1,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "gelu",
            "pad_token_id": 1,
        }
        weights = _rename_bert_prefix(_make_bert_weights(config), "xlm-roberta")
        del weights["classifier.weight"]
        del weights["classifier.bias"]
        weights["classifier.dense.weight"] = mx.random.normal((8, 8)) * 0.02
        weights["classifier.dense.bias"] = mx.zeros((8,))
        weights["classifier.out_proj.weight"] = mx.random.normal((1, 8)) * 0.02
        weights["classifier.out_proj.bias"] = mx.zeros((1,))

        logits = classifier_forward(
            mx.array([[1, 2, 3]]),
            mx.array([[1, 1, 1]]),
            weights,
            config,
        )
        mx.eval(logits)

        assert logits.shape == (1, 1)

    def test_roberta_position_ids_use_padding_offset(self):
        """RoBERTa-family rerankers reserve pad position and offset real tokens."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import _position_ids_for_config

        config = {"model_type": "xlm-roberta", "pad_token_id": 1}
        input_ids = mx.array([[7, 8, 1, 1], [9, 10, 11, 1]])
        attention_mask = mx.array([[1, 1, 0, 0], [1, 1, 1, 0]])

        position_ids = _position_ids_for_config(config, input_ids, attention_mask)
        mx.eval(position_ids)

        assert position_ids.tolist() == [[2, 3, 1, 1], [2, 3, 4, 1]]

    def test_classifier_forward_uses_provided_token_type_ids(self):
        """Test that provided token_type_ids reach the token-type embeddings (#880).

        Zeroed segment IDs made BERT cross-encoders score documents as queries.
        """
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        config = {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 1,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "gelu",
        }
        weights = _make_bert_weights(config)
        # Distinct token-type rows make segment IDs visible in the logits.
        # Drop the pooler and use a fixed classifier direction so the
        # assertion does not depend on random encoder weights.
        weights["bert.embeddings.token_type_embeddings.weight"] = mx.array(
            [[0.0] * 8, [1.0] + [0.0] * 7]
        )
        weights.pop("bert.pooler.dense.weight")
        weights.pop("bert.pooler.dense.bias")
        weights["classifier.weight"] = mx.array([[0.5] + [0.0] * 7])
        weights["classifier.bias"] = mx.zeros((1,))

        input_ids = mx.array([[1, 2, 3, 4]])
        attention_mask = mx.array([[1, 1, 1, 1]])

        # Segment the CLS position so the difference reaches the head
        # directly instead of through weak attention weights.
        logits_segmented = classifier_forward(
            input_ids,
            attention_mask,
            weights,
            config,
            token_type_ids=mx.array([[1, 0, 0, 0]]),
        )
        logits_none = classifier_forward(
            input_ids, attention_mask, weights, config, token_type_ids=None
        )
        logits_zeros = classifier_forward(
            input_ids,
            attention_mask,
            weights,
            config,
            token_type_ids=mx.zeros_like(input_ids),
        )
        mx.eval(logits_segmented, logits_none, logits_zeros)

        # None falls back to zeros.
        assert logits_none.tolist()[0] == pytest.approx(
            logits_zeros.tolist()[0], abs=1e-6
        )
        # Segment IDs change the output.
        delta = mx.abs(logits_segmented - logits_none)
        mx.eval(delta)
        assert float(delta[0][0]) > 1e-3

    @pytest.mark.parametrize("rows, outside", [(1, 1), (2, 2), (2, -1)])
    def test_classifier_forward_uses_row_zero_for_unknown_segments(self, rows, outside):
        """Segment IDs outside the token-type table must not be looked up."""
        import mlx.core as mx

        from vllm_mlx.rerank_forward import classifier_forward

        config = {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_labels": 1,
            "vocab_size": 20,
            "max_position_embeddings": 32,
            "type_vocab_size": rows,
            "hidden_act": "gelu",
        }
        weights = _make_bert_weights(config)
        # A view into a larger buffer makes the out-of-bounds row nonzero.
        table = mx.array([[0.0] * 8, *[[1.0] + [0.0] * 7] * 2])
        weights["bert.embeddings.token_type_embeddings.weight"] = table[:rows]
        del weights["bert.pooler.dense.weight"], weights["bert.pooler.dense.bias"]
        weights["classifier.weight"] = mx.array([[0.5] + [0.0] * 7])

        input_ids = mx.array([[1, 2, 3, 4]])
        attention_mask = mx.array([[1, 1, 1, 1]])
        logits = classifier_forward(
            input_ids,
            attention_mask,
            weights,
            config,
            token_type_ids=mx.array([[outside, 0, outside, outside]]),
        )
        expected = classifier_forward(input_ids, attention_mask, weights, config)

        assert logits.tolist()[0] == pytest.approx(expected.tolist()[0], abs=1e-6)


def _make_bert_weights(config: dict) -> dict:
    """Build minimal random BERT-style weights for testing."""
    import mlx.core as mx

    h = config["hidden_size"]
    inter = config["intermediate_size"]
    vocab = config["vocab_size"]
    max_pos = config["max_position_embeddings"]
    type_vocab = config["type_vocab_size"]
    num_labels = config["num_labels"]
    n_layers = config["num_hidden_layers"]

    w = {}
    # Embeddings
    w["bert.embeddings.word_embeddings.weight"] = mx.random.normal((vocab, h)) * 0.02
    w["bert.embeddings.position_embeddings.weight"] = (
        mx.random.normal((max_pos, h)) * 0.02
    )
    w["bert.embeddings.token_type_embeddings.weight"] = (
        mx.random.normal((type_vocab, h)) * 0.02
    )
    w["bert.embeddings.LayerNorm.weight"] = mx.ones((h,))
    w["bert.embeddings.LayerNorm.bias"] = mx.zeros((h,))

    for i in range(n_layers):
        prefix = f"bert.encoder.layer.{i}"
        # Self-attention
        for proj in ["query", "key", "value"]:
            w[f"{prefix}.attention.self.{proj}.weight"] = (
                mx.random.normal((h, h)) * 0.02
            )
            w[f"{prefix}.attention.self.{proj}.bias"] = mx.zeros((h,))
        w[f"{prefix}.attention.output.dense.weight"] = mx.random.normal((h, h)) * 0.02
        w[f"{prefix}.attention.output.dense.bias"] = mx.zeros((h,))
        w[f"{prefix}.attention.output.LayerNorm.weight"] = mx.ones((h,))
        w[f"{prefix}.attention.output.LayerNorm.bias"] = mx.zeros((h,))
        # FFN
        w[f"{prefix}.intermediate.dense.weight"] = mx.random.normal((inter, h)) * 0.02
        w[f"{prefix}.intermediate.dense.bias"] = mx.zeros((inter,))
        w[f"{prefix}.output.dense.weight"] = mx.random.normal((h, inter)) * 0.02
        w[f"{prefix}.output.dense.bias"] = mx.zeros((h,))
        w[f"{prefix}.output.LayerNorm.weight"] = mx.ones((h,))
        w[f"{prefix}.output.LayerNorm.bias"] = mx.zeros((h,))

    # Pooler
    w["bert.pooler.dense.weight"] = mx.random.normal((h, h)) * 0.02
    w["bert.pooler.dense.bias"] = mx.zeros((h,))

    # Classifier
    w["classifier.weight"] = mx.random.normal((num_labels, h)) * 0.02
    w["classifier.bias"] = mx.zeros((num_labels,))

    return w


def _rename_bert_prefix(weights: dict, new_prefix: str) -> dict:
    renamed = {}
    for key, value in weights.items():
        renamed[key.replace("bert.", f"{new_prefix}.", 1)] = value
    return renamed


# =============================================================================
# Integration Tests - FastAPI Endpoint
# =============================================================================


class TestRerankEndpoint:
    """Test the /v1/rerank endpoint via TestClient."""

    @pytest.fixture()
    def client(self):
        """Create a FastAPI test client."""
        from fastapi.testclient import TestClient

        from vllm_mlx.server import app

        return TestClient(app)

    def test_rerank_returns_sorted_results(self, client):
        """Test that /v1/rerank returns results sorted by relevance_score descending."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        # doc 0 gets low score, doc 1 gets high score, doc 2 gets mid score
        mock_engine.score_pairs.return_value = ([0.1, 0.9, 0.5], 30)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "What is deep learning?",
                    "documents": ["bad match", "great match", "ok match"],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 3
        # Sorted descending by score
        assert body["results"][0]["index"] == 1
        assert body["results"][0]["relevance_score"] == 0.9
        assert body["results"][1]["index"] == 2
        assert body["results"][1]["relevance_score"] == 0.5
        assert body["results"][2]["index"] == 0
        assert body["results"][2]["relevance_score"] == 0.1

    def test_rerank_top_n(self, client):
        """Test that top_n limits returned results."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        mock_engine.score_pairs.return_value = ([0.1, 0.9, 0.5], 20)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "query",
                    "documents": ["a", "b", "c"],
                    "top_n": 2,
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 2
        assert body["results"][0]["relevance_score"] == 0.9
        assert body["results"][1]["relevance_score"] == 0.5

    def test_rerank_top_n_exceeds_documents_returns_400(self, client):
        """Test that top_n > len(documents) returns 400."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "query",
                    "documents": ["a", "b"],
                    "top_n": 5,
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 400
        assert "top_n" in resp.json()["detail"]

    def test_rerank_return_documents_false(self, client):
        """Test that return_documents=false omits document text."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        mock_engine.score_pairs.return_value = ([0.7], 5)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "q",
                    "documents": ["d"],
                    "return_documents": False,
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()
        assert body["results"][0]["document"] is None

    def test_rerank_preserves_object_documents(self, client):
        """Test that object documents preserve original structure."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        mock_engine.score_pairs.return_value = ([0.8, 0.3], 10)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "q",
                    "documents": [
                        {"text": "alpha", "metadata": "extra1"},
                        {"text": "beta", "metadata": "extra2"},
                    ],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()
        # Results sorted by score descending; index 0 (0.8) first
        assert body["results"][0]["index"] == 0
        assert body["results"][0]["document"]["text"] == "alpha"
        assert body["results"][0]["document"]["metadata"] == "extra1"

    def test_rerank_empty_documents_returns_400(self, client):
        """Test that empty document list returns 400."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "q",
                    "documents": [],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 400

    def test_rerank_usage_tokens(self, client):
        """Test that usage.total_tokens is included in response."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        mock_engine.score_pairs.return_value = ([0.5], 42)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "q",
                    "documents": ["d"],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        assert resp.json()["usage"]["total_tokens"] == 42

    def test_rerank_model_locked_rejects_different_model(self, client):
        """Test that a locked reranker model rejects requests for different models."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "locked-reranker"

        original_engine = srv._rerank_engine
        original_locked = srv._rerank_model_locked
        srv._rerank_engine = mock_engine
        srv._rerank_model_locked = "locked-reranker"

        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "other-reranker",
                    "query": "q",
                    "documents": ["d"],
                },
            )
            assert resp.status_code == 400
            body = resp.json()
            assert "locked-reranker" in body["detail"]
            assert "other-reranker" in body["detail"]
        finally:
            srv._rerank_engine = original_engine
            srv._rerank_model_locked = original_locked

    def test_rerank_no_engine_returns_503(self, client):
        """Test that requesting rerank without a loaded engine returns 404."""
        import vllm_mlx.server as srv

        original = srv._rerank_engine
        srv._rerank_engine = None
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "any-model",
                    "query": "q",
                    "documents": ["d"],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 404
        assert "--rerank-model" in resp.json()["detail"]

    def test_rerank_empty_query_returns_400(self, client):
        """Test that an empty query returns 400."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "",
                    "documents": ["d"],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 400
        assert "Query" in resp.json()["detail"]


# =============================================================================
# Unit Tests - CLI Argument
# =============================================================================


class TestRerankCLI:
    """Test that --rerank-model CLI arg is registered."""

    def test_rerank_model_arg_exists(self):
        """Test that the serve subcommand accepts --rerank-model."""
        from vllm_mlx.cli import build_parser

        parser = build_parser()
        # Parse with --rerank-model; should not raise
        args = parser.parse_args(
            [
                "serve",
                "test-model",
                "--rerank-model",
                "mlx-community/jina-reranker-v2-base-multilingual",
            ]
        )
        assert args.rerank_model == "mlx-community/jina-reranker-v2-base-multilingual"

    def test_rerank_model_arg_default_none(self):
        """Test that --rerank-model defaults to None."""
        from vllm_mlx.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["serve", "test-model"])
        assert args.rerank_model is None


# =============================================================================
# Integration Tests - Full Round-Trip
# =============================================================================


class TestRerankIntegration:
    """Full round-trip tests exercising the endpoint with mocked RerankEngine."""

    @pytest.fixture()
    def client(self):
        from fastapi.testclient import TestClient

        from vllm_mlx.server import app

        return TestClient(app)

    def test_full_roundtrip_string_documents(self, client):
        """Test full request/response cycle with string documents."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        mock_engine.score_pairs.return_value = ([0.2, 0.8, 0.5], 45)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "machine learning",
                    "documents": [
                        "Cooking recipes for beginners",
                        "Introduction to neural networks",
                        "History of computer science",
                    ],
                    "top_n": 2,
                    "return_documents": True,
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()

        # Verify structure
        assert "model" in body
        assert body["model"] == "test-reranker"
        assert "results" in body
        assert "usage" in body
        assert body["usage"]["total_tokens"] == 45

        # Verify top_n
        assert len(body["results"]) == 2

        # Verify sorting (descending by score)
        assert (
            body["results"][0]["relevance_score"]
            >= body["results"][1]["relevance_score"]
        )

        # Verify index preservation
        assert body["results"][0]["index"] == 1  # "Introduction to neural networks"
        assert body["results"][1]["index"] == 2  # "History of computer science"

        # Verify documents included
        assert (
            body["results"][0]["document"]["text"] == "Introduction to neural networks"
        )
        assert body["results"][1]["document"]["text"] == "History of computer science"

    def test_full_roundtrip_object_documents(self, client):
        """Test full request/response cycle with object documents preserving metadata."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"
        mock_engine.score_pairs.return_value = ([0.9, 0.1], 20)

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "test-reranker",
                    "query": "q",
                    "documents": [
                        {"text": "relevant doc", "id": "doc-001", "source": "arxiv"},
                        {"text": "irrelevant doc", "id": "doc-002", "source": "wiki"},
                    ],
                },
            )
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 2

        # First result should be index 0 (score 0.9)
        top = body["results"][0]
        assert top["index"] == 0
        assert top["document"]["text"] == "relevant doc"
        assert top["document"]["id"] == "doc-001"
        assert top["document"]["source"] == "arxiv"

    def test_rerank_model_appears_in_v1_models(self, client):
        """Test that a loaded reranker model appears in /v1/models."""
        import vllm_mlx.server as srv

        mock_engine = MagicMock()
        mock_engine.model_name = "test-reranker"

        original = srv._rerank_engine
        srv._rerank_engine = mock_engine
        try:
            resp = client.get("/v1/models")
        finally:
            srv._rerank_engine = original

        assert resp.status_code == 200
        body = resp.json()
        reranker_models = [
            m for m in body["data"] if m.get("owned_by") == "vllm-mlx-reranker"
        ]
        assert len(reranker_models) == 1
        assert reranker_models[0]["id"] == "test-reranker"


# =============================================================================
# Slow Integration Test - Real Model
# =============================================================================


@pytest.mark.slow
class TestRerankRealModel:
    """Regression coverage for issue #880 against the real checkpoint."""

    @pytest.fixture(scope="class")
    def engine(self):
        pytest.importorskip("mlx")
        from vllm_mlx.rerank import RerankEngine

        eng = RerankEngine("cross-encoder/ms-marco-MiniLM-L6-v2")
        eng.load()
        return eng

    def test_document_segment_ranks_relevant_document_first(self, engine):
        """Test that pair-segmented scoring matches HF transformers (#880).

        HF reference (sigmoid): 0.000150 / 0.000011 / 0.010027. Zeroed
        token_type_ids produced 0.000108 / 0.000881 / 0.000513 and ranked
        the irrelevant "Paris" document first.
        """
        scores, _ = engine.score_pairs(
            "How do I cap MLX memory use?",
            [
                "Use mx.set_memory_limit to bound the allocator.",
                "Paris is the capital of France.",
                "mx.set_cache_limit limits the buffer cache size in MLX.",
            ],
        )
        assert scores[2] > scores[0] > scores[1]
        assert abs(scores[2] - 0.010027) < 5e-4
        assert abs(scores[1] - 0.000011) < 5e-4
