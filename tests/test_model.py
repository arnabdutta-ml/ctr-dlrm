"""Tests for DLRM model architecture and components."""

import tempfile

import torch
import pytest

from src.models.components.embedding import SparseEmbedding
from src.models.components.mlp import BottomMLP, TopMLP, build_mlp
from src.models.components.interaction import DotInteraction
from src.models.dlrm import DLRM


BATCH_SIZE = 32
EMBEDDING_DIM = 16
NUM_SPARSE = 26
NUM_DENSE = 13
TABLE_SIZES = [100] * NUM_SPARSE


class TestSparseEmbedding:
    def test_output_shapes(self):
        emb = SparseEmbedding(TABLE_SIZES, embedding_dim=EMBEDDING_DIM)
        x = torch.randint(0, 100, (BATCH_SIZE, NUM_SPARSE))
        out = emb(x)
        assert len(out) == NUM_SPARSE
        for t in out:
            assert t.shape == (BATCH_SIZE, EMBEDDING_DIM)

    def test_output_dimension_matches_config(self):
        emb = SparseEmbedding([50, 200, 1000], embedding_dim=32)
        x = torch.randint(0, 50, (4, 3))
        out = emb(x)
        assert len(out) == 3
        assert all(t.shape == (4, 32) for t in out)


class TestBottomMLP:
    def test_output_shape(self):
        mlp = BottomMLP(dense_dim=NUM_DENSE, layer_sizes=[64, 32, EMBEDDING_DIM])
        x = torch.randn(BATCH_SIZE, NUM_DENSE)
        out = mlp(x)
        assert out.shape == (BATCH_SIZE, EMBEDDING_DIM)

    def test_output_dim_attribute(self):
        mlp = BottomMLP(dense_dim=13, layer_sizes=[128, 64])
        assert mlp.output_dim == 64


class TestTopMLP:
    def test_output_shape(self):
        mlp = TopMLP(input_dim=100, layer_sizes=[64, 32, 1])
        x = torch.randn(BATCH_SIZE, 100)
        out = mlp(x)
        assert out.shape == (BATCH_SIZE, 1)


class TestBuildMLP:
    def test_basic_mlp(self):
        mlp = build_mlp(10, [32, 16, 1])
        x = torch.randn(4, 10)
        out = mlp(x)
        assert out.shape == (4, 1)

    def test_with_batch_norm(self):
        mlp = build_mlp(10, [32, 16], use_batch_norm=True)
        x = torch.randn(8, 10)
        out = mlp(x)
        assert out.shape == (8, 16)

    def test_with_dropout(self):
        mlp = build_mlp(10, [32, 16], dropout=0.5)
        x = torch.randn(4, 10)
        mlp.eval()
        out = mlp(x)
        assert out.shape == (4, 16)

    def test_sigmoid_activation(self):
        mlp = build_mlp(10, [1], final_activation="sigmoid")
        x = torch.randn(4, 10)
        out = mlp(x)
        assert torch.all(out >= 0) and torch.all(out <= 1)


class TestDotInteraction:
    def test_output_shape(self):
        num_features = 1 + NUM_SPARSE  # 27
        interaction = DotInteraction(num_features=num_features)
        dense_emb = torch.randn(BATCH_SIZE, EMBEDDING_DIM)
        sparse_embs = [torch.randn(BATCH_SIZE, EMBEDDING_DIM) for _ in range(NUM_SPARSE)]
        out = interaction(dense_emb, sparse_embs)

        expected_triu = num_features * (num_features + 1) // 2  # 378
        expected_dim = expected_triu + EMBEDDING_DIM
        assert out.shape == (BATCH_SIZE, expected_dim)

    def test_get_output_dim(self):
        interaction = DotInteraction(num_features=27)
        # 27*28/2 = 378, + embedding_dim
        assert interaction.get_output_dim(16) == 378 + 16
        assert interaction.get_output_dim(64) == 378 + 64

    def test_small_interaction(self):
        interaction = DotInteraction(num_features=3)
        dense = torch.randn(2, 8)
        sparse = [torch.randn(2, 8), torch.randn(2, 8)]
        out = interaction(dense, sparse)
        # 3*4/2 = 6 interaction terms + 8 embedding_dim = 14
        assert out.shape == (2, 14)


class TestDLRM:
    @pytest.fixture
    def model(self):
        return DLRM(
            dense_dim=NUM_DENSE,
            embedding_table_sizes=TABLE_SIZES,
            embedding_dim=EMBEDDING_DIM,
            bottom_mlp_sizes=[64, 32, EMBEDDING_DIM],
            top_mlp_sizes=[128, 64, 1],
            dropout=0.0,
        )

    def test_forward_shape(self, model):
        dense = torch.randn(BATCH_SIZE, NUM_DENSE)
        sparse = torch.randint(0, 100, (BATCH_SIZE, NUM_SPARSE))
        logits = model(dense, sparse)
        assert logits.shape == (BATCH_SIZE, 1)

    def test_predict_probabilities(self, model):
        dense = torch.randn(BATCH_SIZE, NUM_DENSE)
        sparse = torch.randint(0, 100, (BATCH_SIZE, NUM_SPARSE))
        probs = model.predict(dense, sparse)
        assert probs.shape == (BATCH_SIZE, 1)
        assert torch.all(probs >= 0) and torch.all(probs <= 1)

    def test_full_batch_size(self, model):
        """Test with the standard training batch size."""
        bs = 2048
        dense = torch.randn(bs, NUM_DENSE)
        sparse = torch.randint(0, 100, (bs, NUM_SPARSE))
        logits = model(dense, sparse)
        assert logits.shape == (bs, 1)

    def test_parameter_counts(self, model):
        counts = model.count_parameters()
        assert counts["total"] > 0
        assert counts["sparse_embedding"] > 0
        assert counts["bottom_mlp"] > 0
        assert counts["top_mlp"] > 0
        # Embedding params should dominate
        assert counts["sparse_embedding"] > counts["bottom_mlp"]

    def test_backward_pass(self, model):
        """Verify gradients flow through all components."""
        dense = torch.randn(4, NUM_DENSE)
        sparse = torch.randint(0, 100, (4, NUM_SPARSE))
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

        logits = model(dense, sparse)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.squeeze(1), labels
        )
        loss.backward()

        # Check gradients exist for all parameter groups
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_save_and_load(self, model):
        dense = torch.randn(4, NUM_DENSE)
        sparse = torch.randint(0, 100, (4, NUM_SPARSE))

        model.eval()
        with torch.no_grad():
            original_out = model(dense, sparse)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save(model.state_dict(), f.name)
            model2 = DLRM(
                dense_dim=NUM_DENSE,
                embedding_table_sizes=TABLE_SIZES,
                embedding_dim=EMBEDDING_DIM,
                bottom_mlp_sizes=[64, 32, EMBEDDING_DIM],
                top_mlp_sizes=[128, 64, 1],
            )
            model2.load_state_dict(torch.load(f.name, weights_only=True))
            model2.eval()
            with torch.no_grad():
                loaded_out = model2(dense, sparse)

        torch.testing.assert_close(original_out, loaded_out)

    def test_bottom_mlp_output_matches_embedding_dim(self, model):
        assert model.bottom_mlp.output_dim == EMBEDDING_DIM

    def test_assertion_on_mismatched_dims(self):
        """Bottom MLP output must match embedding_dim."""
        with pytest.raises(AssertionError):
            DLRM(
                embedding_dim=64,
                bottom_mlp_sizes=[128, 32],  # 32 != 64
            )
