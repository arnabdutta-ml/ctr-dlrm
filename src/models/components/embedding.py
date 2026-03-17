"""Embedding tables for sparse categorical features in DLRM."""

import torch
import torch.nn as nn


class SparseEmbedding(nn.Module):
    """Embedding tables for the 26 sparse categorical features.

    Each sparse feature gets its own embedding table. Input indices (from
    feature hashing) are looked up to produce dense embedding vectors.
    This is where most of the model parameters live — 26 tables with
    potentially millions of entries each.

    The output embeddings are all the same dimension so they can interact
    with each other (and with the bottom MLP output) via dot products in
    the interaction layer.
    """

    def __init__(
        self,
        embedding_table_sizes: list[int],
        embedding_dim: int = 64,
    ):
        """
        Args:
            embedding_table_sizes: number of entries per embedding table
                (one per sparse feature, typically 26 values).
            embedding_dim: dimension of each embedding vector. Must match
                the bottom MLP output dimension for dot-product interactions.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_tables = len(embedding_table_sizes)

        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=size, embedding_dim=embedding_dim)
            for size in embedding_table_sizes
        ])

        # Xavier uniform initialization for stable training
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, sparse_features: torch.Tensor) -> list[torch.Tensor]:
        """Look up embeddings for each sparse feature.

        Args:
            sparse_features: LongTensor of shape (batch_size, num_sparse_features)
                containing hashed indices into each embedding table.

        Returns:
            List of num_tables tensors, each of shape (batch_size, embedding_dim).
        """
        return [
            self.embeddings[i](sparse_features[:, i])
            for i in range(self.num_tables)
        ]
