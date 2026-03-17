"""Deep Learning Recommendation Model (DLRM) — full assembly.

Reference: "Deep Learning Recommendation Model for Personalization and
Recommendation Systems" (arXiv:1906.00091)

Architecture:
1. Dense features  -> Bottom MLP   -> dense_embedding  (batch, emb_dim)
2. Sparse features -> Embedding Tables -> 26 x (batch, emb_dim)
3. All 27 embeddings -> DotInteraction -> (batch, interaction_dim)
4. Interaction output -> Top MLP -> sigmoid -> P(click)  (batch, 1)
"""

import torch
import torch.nn as nn

from src.models.components.embedding import SparseEmbedding
from src.models.components.interaction import DotInteraction
from src.models.components.mlp import BottomMLP, TopMLP


class DLRM(nn.Module):
    """Deep Learning Recommendation Model.

    Combines bottom MLP (for dense features), embedding tables (for sparse
    features), dot-product feature interactions, and a top MLP for final
    click probability prediction.
    """

    def __init__(
        self,
        dense_dim: int = 13,
        embedding_table_sizes: list[int] | None = None,
        embedding_dim: int = 64,
        bottom_mlp_sizes: list[int] | None = None,
        top_mlp_sizes: list[int] | None = None,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
    ):
        """
        Args:
            dense_dim: number of dense input features (13 for Criteo).
            embedding_table_sizes: list of num_embeddings per sparse feature.
                Length must equal the number of sparse features (26 for Criteo).
            embedding_dim: dimension of all embedding vectors. The bottom MLP
                output must match this so dot products are valid.
            bottom_mlp_sizes: layer sizes for the bottom MLP. Last element
                must equal embedding_dim.
            top_mlp_sizes: layer sizes for the top MLP. Last element should
                be 1 (binary prediction).
            dropout: dropout rate for MLP hidden layers.
            use_batch_norm: whether to use batch normalization in MLPs.
        """
        super().__init__()

        if embedding_table_sizes is None:
            embedding_table_sizes = [1_000_000] * 26
        if bottom_mlp_sizes is None:
            bottom_mlp_sizes = [256, 128, embedding_dim]
        if top_mlp_sizes is None:
            top_mlp_sizes = [512, 256, 1]

        # Ensure bottom MLP output matches embedding_dim
        assert bottom_mlp_sizes[-1] == embedding_dim, (
            f"Bottom MLP output ({bottom_mlp_sizes[-1]}) must equal "
            f"embedding_dim ({embedding_dim})"
        )

        self.embedding_dim = embedding_dim
        num_sparse = len(embedding_table_sizes)
        num_features = 1 + num_sparse  # 1 for dense + num_sparse

        # Components
        self.bottom_mlp = BottomMLP(
            dense_dim=dense_dim,
            layer_sizes=bottom_mlp_sizes,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
        )

        self.sparse_embedding = SparseEmbedding(
            embedding_table_sizes=embedding_table_sizes,
            embedding_dim=embedding_dim,
        )

        self.interaction = DotInteraction(num_features=num_features)

        interaction_output_dim = self.interaction.get_output_dim(embedding_dim)

        self.top_mlp = TopMLP(
            input_dim=interaction_output_dim,
            layer_sizes=top_mlp_sizes,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
        )

    def forward(
        self,
        dense_features: torch.Tensor,
        sparse_features: torch.Tensor,
    ) -> torch.Tensor:
        """Full DLRM forward pass.

        Args:
            dense_features: FloatTensor of shape (batch_size, dense_dim).
            sparse_features: LongTensor of shape (batch_size, num_sparse).

        Returns:
            FloatTensor of shape (batch_size, 1) — raw logits (pre-sigmoid).
            Use BCEWithLogitsLoss for training, or apply sigmoid for probabilities.
        """
        # 1. Dense features through bottom MLP -> (batch, embedding_dim)
        dense_emb = self.bottom_mlp(dense_features)

        # 2. Sparse features through embedding tables -> list of (batch, embedding_dim)
        sparse_embs = self.sparse_embedding(sparse_features)

        # 3. Dot-product interactions -> (batch, interaction_dim)
        interaction_out = self.interaction(dense_emb, sparse_embs)

        # 4. Top MLP -> (batch, 1) logits
        logits = self.top_mlp(interaction_out)

        return logits

    def predict(
        self,
        dense_features: torch.Tensor,
        sparse_features: torch.Tensor,
    ) -> torch.Tensor:
        """Predict click probabilities (applies sigmoid to logits).

        Args:
            dense_features: FloatTensor of shape (batch_size, dense_dim).
            sparse_features: LongTensor of shape (batch_size, num_sparse).

        Returns:
            FloatTensor of shape (batch_size, 1) — probabilities in [0, 1].
        """
        logits = self.forward(dense_features, sparse_features)
        return torch.sigmoid(logits)

    def count_parameters(self) -> dict[str, int]:
        """Count parameters by component."""
        counts = {}
        counts["bottom_mlp"] = sum(
            p.numel() for p in self.bottom_mlp.parameters()
        )
        counts["sparse_embedding"] = sum(
            p.numel() for p in self.sparse_embedding.parameters()
        )
        counts["top_mlp"] = sum(
            p.numel() for p in self.top_mlp.parameters()
        )
        counts["interaction"] = sum(
            p.numel() for p in self.interaction.parameters()
        )
        counts["total"] = sum(counts.values())
        return counts
